package resp

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"net"
	"sync"
	"sync/atomic"
	"time"
)

// Conn is a single Redis connection.
//
// It is not safe for concurrent use, by design: RESP is a request/response
// protocol over a stream, so two goroutines writing commands to one connection
// interleave their bytes and two goroutines reading replies race for whose reply
// is whose. The Pool below is what makes concurrency safe, by handing out
// exclusive ownership.
type Conn struct {
	nc net.Conn
	br *bufio.Reader
	wb []byte // reusable command buffer

	// poisoned marks a connection whose stream position is no longer known.
	//
	// This is the central safety mechanism of the package. Once set, the
	// connection must never serve another request: the bytes of a previous
	// reply may still be in flight, and delivering them to the next borrower
	// means one tenant reading another tenant's admission decision. Pool.Put
	// closes a poisoned connection rather than returning it.
	poisoned bool

	// createdAt supports the pool's max-lifetime recycling.
	createdAt time.Time
}

// Dial opens a connection and performs the optional handshake.
//
// The handshake is AUTH then SELECT, in that order, because a server requiring
// authentication rejects SELECT until AUTH has succeeded. Both are sent as
// ordinary commands on the fresh connection.
func Dial(ctx context.Context, addr, username, password string, db int, timeout time.Duration) (*Conn, error) {
	d := net.Dialer{Timeout: timeout}
	nc, err := d.DialContext(ctx, "tcp", addr)
	if err != nil {
		return nil, fmt.Errorf("resp: dial %s: %w", addr, err)
	}
	// Disable Nagle. A limiter's Redis round trip is a small command followed by
	// a small reply, which is precisely the pattern Nagle delays: it holds a
	// small write waiting for more data to coalesce, adding tens of milliseconds
	// to a call whose entire budget is a millisecond.
	if tc, ok := nc.(*net.TCPConn); ok {
		_ = tc.SetNoDelay(true)
	}
	c := &Conn{
		nc:        nc,
		br:        bufio.NewReaderSize(nc, 64*1024),
		wb:        make([]byte, 0, 4096),
		createdAt: time.Now(),
	}
	if password != "" {
		args := []Arg{String("AUTH")}
		if username != "" {
			args = append(args, String(username))
		}
		args = append(args, String(password))
		if _, err := c.Do(ctx, timeout, args...); err != nil {
			c.Close()
			// The password must not appear in the error: this string is logged.
			return nil, fmt.Errorf("resp: AUTH failed: %w", err)
		}
	}
	if db != 0 {
		if _, err := c.Do(ctx, timeout, String("SELECT"), Int(int64(db))); err != nil {
			c.Close()
			return nil, fmt.Errorf("resp: SELECT %d: %w", db, err)
		}
	}
	return c, nil
}

// Poisoned reports whether this connection's stream position is unknown.
func (c *Conn) Poisoned() bool { return c.poisoned }

// Close closes the underlying socket.
func (c *Conn) Close() error { return c.nc.Close() }

// Do sends one command and reads one reply.
//
// The deadline covers the whole write-then-read exchange rather than each half,
// which is what a caller with a request budget actually wants to bound.
//
// An error *reply* from Redis is returned as a non-nil error with the
// connection left clean and reusable. Any other error — a write failure, a read
// timeout, a protocol violation — poisons the connection, because in all three
// cases it is unknown how many bytes of the exchange completed.
func (c *Conn) Do(ctx context.Context, timeout time.Duration, args ...Arg) (Value, error) {
	if c.poisoned {
		return Value{}, errors.New("resp: connection is poisoned and must not be reused")
	}
	buf, err := AppendCommand(c.wb[:0], args...)
	if err != nil {
		return Value{}, err
	}
	c.wb = buf

	deadline := time.Now().Add(timeout)
	if dl, ok := ctx.Deadline(); ok && dl.Before(deadline) {
		deadline = dl
	}
	if err := c.nc.SetDeadline(deadline); err != nil {
		c.poisoned = true
		return Value{}, err
	}

	if _, err := c.nc.Write(buf); err != nil {
		// A partial write leaves a fragment of a command in the server's input
		// buffer, which it will try to parse as the start of the next one.
		c.poisoned = true
		return Value{}, fmt.Errorf("resp: write: %w", err)
	}

	v, err := NewReader(c.br).ReadValue()
	if err != nil {
		// Includes read timeouts. A timeout is the dangerous case precisely
		// because the reply may arrive a microsecond later and sit in the
		// buffer, so this connection can never be trusted again.
		c.poisoned = true
		return Value{}, fmt.Errorf("resp: read: %w", err)
	}
	if replyErr := v.Error(); replyErr != nil {
		// A complete, well-framed error reply. The connection is fine.
		return v, replyErr
	}
	return v, nil
}

// Pool is a fixed-capacity connection pool.
//
// It is a channel of idle connections plus a semaphore, which gives borrowers
// FIFO-ish fairness and a hard cap on concurrent connections. The cap matters
// for a limiter: without one, a traffic spike opens a connection per in-flight
// request and the limiter's own resource use becomes the outage.
type Pool struct {
	addr     string
	username string
	password string
	db       int

	dialTimeout time.Duration
	opTimeout   time.Duration
	maxLifetime time.Duration

	idle chan *Conn
	sem  chan struct{}

	closeOnce sync.Once
	closed    chan struct{}

	stats Stats
}

// PoolOptions configures a Pool.
type PoolOptions struct {
	Addr     string
	Username string
	Password string
	DB       int

	// Size is the maximum number of concurrent connections.
	Size int

	// DialTimeout bounds connection establishment (including the handshake).
	DialTimeout time.Duration

	// OpTimeout bounds a single command exchange when the caller's context has
	// no earlier deadline.
	OpTimeout time.Duration

	// MaxLifetime recycles a connection after this age. Zero disables
	// recycling. Its purpose is not leak defence but topology change: a
	// connection to a node that has been demoted or replaced behind a virtual IP
	// stays established indefinitely, so a bounded lifetime is what eventually
	// moves traffic to the current primary.
	MaxLifetime time.Duration
}

// Stats counts pool events. All fields are read with atomics and are safe to
// sample from another goroutine.
type Stats struct {
	Dials     atomic.Int64
	Reuses    atomic.Int64
	Poisoned  atomic.Int64
	Recycled  atomic.Int64
	WaitCount atomic.Int64
}

// NewPool creates a pool. No connection is opened until the first Get, so a
// process can start with Redis down and recover when it comes back rather than
// failing to boot.
func NewPool(o PoolOptions) *Pool {
	if o.Size <= 0 {
		o.Size = 16
	}
	if o.DialTimeout <= 0 {
		o.DialTimeout = 2 * time.Second
	}
	if o.OpTimeout <= 0 {
		o.OpTimeout = 1 * time.Second
	}
	return &Pool{
		addr:        o.Addr,
		username:    o.Username,
		password:    o.Password,
		db:          o.DB,
		dialTimeout: o.DialTimeout,
		opTimeout:   o.OpTimeout,
		maxLifetime: o.MaxLifetime,
		idle:        make(chan *Conn, o.Size),
		sem:         make(chan struct{}, o.Size),
		closed:      make(chan struct{}),
	}
}

// OpTimeout reports the pool's default per-command timeout.
func (p *Pool) OpTimeout() time.Duration { return p.opTimeout }

// Stats returns the pool's counters.
func (p *Pool) Stats() *Stats { return &p.stats }

// Get borrows a connection, blocking until one is free, the context is done, or
// the pool is closed. The caller must return it with Put.
func (p *Pool) Get(ctx context.Context) (*Conn, error) {
	select {
	case <-p.closed:
		return nil, errors.New("resp: pool is closed")
	default:
	}

	// Acquire a slot first. Holding a slot is what bounds total connections;
	// whether that slot is filled by an idle connection or a fresh dial is a
	// separate question answered below.
	select {
	case p.sem <- struct{}{}:
	default:
		// The pool is saturated, so this borrower will wait. Counting that
		// separately from the fast path is what makes saturation visible in
		// metrics instead of showing up only as latency.
		p.stats.WaitCount.Add(1)
		select {
		case p.sem <- struct{}{}:
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-p.closed:
			return nil, errors.New("resp: pool is closed")
		}
	}

	for {
		select {
		case c := <-p.idle:
			if c.poisoned {
				// Defence in depth: Put already refuses to enqueue a poisoned
				// connection, so reaching here means an invariant broke.
				c.Close()
				continue
			}
			if p.maxLifetime > 0 && time.Since(c.createdAt) > p.maxLifetime {
				c.Close()
				p.stats.Recycled.Add(1)
				continue
			}
			p.stats.Reuses.Add(1)
			return c, nil
		default:
		}
		break
	}

	c, err := Dial(ctx, p.addr, p.username, p.password, p.db, p.dialTimeout)
	if err != nil {
		// Release the slot: no connection was created to occupy it.
		<-p.sem
		return nil, err
	}
	p.stats.Dials.Add(1)
	return c, nil
}

// Put returns a connection to the pool.
//
// A poisoned connection is closed rather than reused. This is the enforcement
// point for the package's central rule, and it is deliberately not the caller's
// decision to make: every path that could desynchronize the stream sets the
// flag inside Conn.Do, so a caller cannot forget to check.
func (p *Pool) Put(c *Conn) {
	if c == nil {
		return
	}
	defer func() { <-p.sem }()

	if c.poisoned {
		p.stats.Poisoned.Add(1)
		c.Close()
		return
	}
	select {
	case <-p.closed:
		c.Close()
		return
	default:
	}
	// Clear the socket deadline before parking the connection. A deadline set
	// for the last command stays armed on an idle socket, so the next borrower
	// would inherit an already-expired deadline and see an instant timeout.
	_ = c.nc.SetDeadline(time.Time{})
	select {
	case p.idle <- c:
	default:
		// Cannot happen while idle is sized to the semaphore, but closing is
		// the safe response to an unexpected state rather than blocking.
		c.Close()
	}
}

// Do borrows a connection, runs one command, and returns the connection.
func (p *Pool) Do(ctx context.Context, args ...Arg) (Value, error) {
	c, err := p.Get(ctx)
	if err != nil {
		return Value{}, err
	}
	defer p.Put(c)
	return c.Do(ctx, p.opTimeout, args...)
}

// Close closes the pool and every idle connection. Connections currently on
// loan are closed by Put when they come back.
func (p *Pool) Close() error {
	p.closeOnce.Do(func() {
		close(p.closed)
		for {
			select {
			case c := <-p.idle:
				c.Close()
			default:
				return
			}
		}
	})
	return nil
}
