package resp

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"net"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// The pool is tested against a fake Redis on a loopback listener rather than
// against a real redis-server.
//
// That is not a convenience choice: the properties this file exists to check are
// failures a real server does not produce on demand. The one that matters most —
// a reply that arrives after the caller's read deadline and therefore sits
// unread on the socket — needs a server that can be told to be late by exactly
// the wrong amount. The enforcement tests in internal/limiter use a real Redis
// for the semantics that only Redis defines; this file uses a fake for the
// failure injection that only a fake allows.
//
// The fake parses commands with this package's own Reader. That is deliberate
// circularity with a bound on it: resp_test.go pins the codec against fixed byte
// strings, so by the time these tests run, "the reader decodes an array of bulk
// strings correctly" is already established and reusing it here keeps the fake
// small.

// fakeServer is a scriptable stand-in for Redis on 127.0.0.1.
type fakeServer struct {
	t    *testing.T
	ln   net.Listener
	Addr string

	handle func(sc *serverConn)

	accepted atomic.Int64
	live     atomic.Int64
	maxLive  atomic.Int64

	mu       sync.Mutex
	conns    []*serverConn
	commands [][]string

	done     chan struct{}
	stopOnce sync.Once
	wg       sync.WaitGroup
}

// serverConn is one accepted connection, from the server's side.
type serverConn struct {
	s  *fakeServer
	nc net.Conn
	br *bufio.Reader

	// ID is the 1-based accept order, which is how a test says "the second
	// connection the pool opened".
	ID int64

	// done is closed when the handler returns, which happens when the client's
	// socket goes away. Waiting on it is how a test asserts that a poisoned
	// connection was really closed rather than merely dropped from the idle list.
	done    chan struct{}
	readErr atomic.Value
}

func newFakeServer(t *testing.T, handle func(sc *serverConn)) *fakeServer {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen: %v", err)
	}
	s := &fakeServer{
		t:      t,
		ln:     ln,
		Addr:   ln.Addr().String(),
		handle: handle,
		done:   make(chan struct{}),
	}
	s.wg.Add(1)
	go s.acceptLoop()
	t.Cleanup(s.Stop)
	return s
}

func (s *fakeServer) acceptLoop() {
	defer s.wg.Done()
	for {
		nc, err := s.ln.Accept()
		if err != nil {
			return
		}
		id := s.accepted.Add(1)
		n := s.live.Add(1)
		for {
			m := s.maxLive.Load()
			if n <= m || s.maxLive.CompareAndSwap(m, n) {
				break
			}
		}
		sc := &serverConn{
			s:    s,
			nc:   nc,
			br:   bufio.NewReaderSize(nc, 64*1024),
			ID:   id,
			done: make(chan struct{}),
		}
		s.mu.Lock()
		s.conns = append(s.conns, sc)
		s.mu.Unlock()

		s.wg.Add(1)
		go func() {
			defer s.wg.Done()
			defer close(sc.done)
			defer s.live.Add(-1)
			defer nc.Close()
			s.handle(sc)
		}()
	}
}

// Stop shuts the server down and waits for every handler to return.
//
// It closes the accepted sockets as well as the listener so a handler parked in a
// read cannot outlive the test — a goroutine calling t.Errorf after the test has
// finished panics, so the wait has to be real.
func (s *fakeServer) Stop() {
	s.stopOnce.Do(func() {
		close(s.done)
		_ = s.ln.Close()
		s.mu.Lock()
		for _, sc := range s.conns {
			_ = sc.nc.Close()
		}
		s.mu.Unlock()
		s.wg.Wait()
	})
}

// Accepted reports how many connections the server has accepted in total, which
// is the pool's dial count seen from the other side.
func (s *fakeServer) Accepted() int64 { return s.accepted.Load() }

// MaxLive reports the high-water mark of simultaneously open connections, which
// is what the pool's Size is supposed to bound.
func (s *fakeServer) MaxLive() int64 { return s.maxLive.Load() }

// Commands returns every command the server has received, in arrival order
// across all connections.
func (s *fakeServer) Commands() [][]string {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make([][]string, len(s.commands))
	copy(out, s.commands)
	return out
}

func (s *fakeServer) record(args []string) {
	s.mu.Lock()
	s.commands = append(s.commands, args)
	s.mu.Unlock()
}

// WaitConn blocks until the server has accepted at least id connections and
// returns the id'th one.
func (s *fakeServer) WaitConn(id int64) *serverConn {
	s.t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		s.mu.Lock()
		if int64(len(s.conns)) >= id {
			sc := s.conns[id-1]
			s.mu.Unlock()
			return sc
		}
		s.mu.Unlock()
		time.Sleep(time.Millisecond)
	}
	s.t.Fatalf("server never accepted connection %d (accepted %d)", id, s.Accepted())
	return nil
}

// ReadCommand reads one command frame and records it.
func (sc *serverConn) ReadCommand() ([]string, error) {
	v, err := NewReader(sc.br).ReadValue()
	if err != nil {
		sc.readErr.Store(errBox{err})
		return nil, err
	}
	if v.Kind != KindArray {
		err := fmt.Errorf("client sent a %s, want an array of bulk strings", v.Kind)
		sc.readErr.Store(errBox{err})
		return nil, err
	}
	args := make([]string, 0, len(v.Elems))
	for _, e := range v.Elems {
		if e.Kind != KindBulkString {
			err := fmt.Errorf("client sent a %s argument, want a bulk string", e.Kind)
			sc.readErr.Store(errBox{err})
			return nil, err
		}
		args = append(args, string(e.Str))
	}
	sc.s.record(args)
	return args, nil
}

// Write sends raw bytes, letting a test emit a partial or malformed reply.
func (sc *serverConn) Write(raw string) error {
	_, err := sc.nc.Write([]byte(raw))
	return err
}

// Pause sleeps, but wakes early when the server is stopping.
func (sc *serverConn) Pause(d time.Duration) {
	select {
	case <-time.After(d):
	case <-sc.s.done:
	}
}

// ReadErr returns the error that ended this connection's command loop.
func (sc *serverConn) ReadErr() error {
	if b, ok := sc.readErr.Load().(errBox); ok {
		return b.err
	}
	return nil
}

// WaitClosed blocks until the handler has returned, i.e. the client's socket is
// gone.
func (sc *serverConn) WaitClosed(timeout time.Duration) bool {
	select {
	case <-sc.done:
		return true
	case <-time.After(timeout):
		return false
	}
}

// errBox lets an error be stored in an atomic.Value, which requires a single
// concrete type.
type errBox struct{ err error }

// serveLoop builds a handler that answers each command with reply(). Returning
// an empty string closes the connection, which is how a test simulates a server
// hanging up mid-conversation.
func serveLoop(reply func(sc *serverConn, args []string) string) func(*serverConn) {
	return func(sc *serverConn) {
		for {
			args, err := sc.ReadCommand()
			if err != nil {
				return
			}
			out := reply(sc, args)
			if out == "" {
				return
			}
			if err := sc.Write(out); err != nil {
				return
			}
		}
	}
}

// alwaysOK answers every command with +OK.
func alwaysOK() func(*serverConn) {
	return serveLoop(func(sc *serverConn, args []string) string { return "+OK\r\n" })
}

// bulk encodes s as a RESP bulk string.
func bulk(s string) string { return "$" + strconv.Itoa(len(s)) + "\r\n" + s + "\r\n" }

// newTestPool builds a pool pointing at s with short, test-scale timeouts.
func newTestPool(t *testing.T, s *fakeServer, mutate ...func(*PoolOptions)) *Pool {
	t.Helper()
	o := PoolOptions{
		Addr:        s.Addr,
		Size:        4,
		DialTimeout: 2 * time.Second,
		OpTimeout:   2 * time.Second,
	}
	for _, m := range mutate {
		m(&o)
	}
	p := NewPool(o)
	t.Cleanup(func() { p.Close() })
	return p
}

func bg() (context.Context, context.CancelFunc) {
	return context.WithTimeout(context.Background(), 10*time.Second)
}

func TestConnDoSendsACommandAndReadsItsReply(t *testing.T) {
	s := newFakeServer(t, serveLoop(func(sc *serverConn, args []string) string {
		if len(args) == 2 && args[0] == "ECHO" {
			return bulk(args[1])
		}
		return "+PONG\r\n"
	}))

	ctx, cancel := bg()
	defer cancel()
	c, err := Dial(ctx, s.Addr, "", "", 0, time.Second)
	if err != nil {
		t.Fatalf("Dial: %v", err)
	}
	defer c.Close()

	v, err := c.Do(ctx, time.Second, String("ECHO"), String("hello world"))
	if err != nil {
		t.Fatalf("Do: %v", err)
	}
	if v.Kind != KindBulkString || v.Text() != "hello world" {
		t.Errorf("reply = %s, want bulk-string %q", showValue(v), "hello world")
	}
	if c.Poisoned() {
		t.Error("a successful exchange poisoned the connection")
	}

	// The command must arrive as an array of bulk strings — the fake's
	// ReadCommand rejects anything else — with the argument intact.
	cmds := s.Commands()
	if len(cmds) != 1 || cmds[0][0] != "ECHO" || cmds[0][1] != "hello world" {
		t.Errorf("server received %v, want [[ECHO hello world]]", cmds)
	}
}

func TestPoolReusesAnIdleConnection(t *testing.T) {
	s := newFakeServer(t, alwaysOK())
	p := newTestPool(t, s)

	ctx, cancel := bg()
	defer cancel()
	for i := 0; i < 5; i++ {
		if _, err := p.Do(ctx, String("PING")); err != nil {
			t.Fatalf("Do %d: %v", i, err)
		}
	}
	if got := p.Stats().Dials.Load(); got != 1 {
		t.Errorf("Dials = %d, want 1; the pool is not reusing connections", got)
	}
	if got := p.Stats().Reuses.Load(); got != 4 {
		t.Errorf("Reuses = %d, want 4", got)
	}
	if got := s.Accepted(); got != 1 {
		t.Errorf("server accepted %d connections, want 1", got)
	}
	if got := p.Stats().Poisoned.Load(); got != 0 {
		t.Errorf("Poisoned = %d, want 0", got)
	}
}

// TestALateReplyPoisonsTheConnectionSoTheNextBorrowerCannotReadIt is the test
// this package exists for.
//
// The failure it reproduces: a server writes part of a reply, stalls past the
// caller's read deadline, and then finishes writing. The caller has already
// given up, so those bytes sit unread on the socket. If that connection went
// back into the idle list, the NEXT borrower would write its own command and
// then read the PREVIOUS borrower's reply — in this limiter, one tenant being
// handed another tenant's admission decision. It would not look like a bug; it
// would look like a slightly generous limiter.
//
// The assertion is therefore not "an error was returned" but "the second
// borrower got its own reply, on a connection that is provably not the first
// one".
func TestALateReplyPoisonsTheConnectionSoTheNextBorrowerCannotReadIt(t *testing.T) {
	const (
		clientTimeout = 150 * time.Millisecond
		serverStall   = 600 * time.Millisecond
		staleReply    = "STALE-REPLY-FOR-THE-FIRST-CALLER"
		freshReply    = "FRESH-REPLY-FOR-THE-SECOND-CALLER"
	)

	// Two shapes of lateness, because they fail differently and only one of them
	// is caught by anything downstream.
	//
	// A truncated frame at least produces a protocol error on the next read, so a
	// reusing pool would fail loudly. The second scenario is the one that must
	// never be reachable: the bytes left on the socket form a COMPLETE, VALID
	// reply, so a pool that reused the connection hands the next borrower a
	// well-formed value with no error anywhere. That is a wrong admission decision
	// that no amount of error handling downstream can detect.
	scenarios := []struct {
		name  string
		stall func(sc *serverConn)
	}{
		{
			name: "a frame truncated by the deadline",
			stall: func(sc *serverConn) {
				_ = sc.Write("+" + staleReply[:6])
				sc.Pause(serverStall)
				_ = sc.Write(staleReply[6:] + "\r\n")
			},
		},
		{
			name: "a complete frame that arrives after the deadline",
			stall: func(sc *serverConn) {
				sc.Pause(serverStall)
				_ = sc.Write("+" + staleReply + "\r\n")
			},
		},
	}

	for _, tc := range scenarios {
		t.Run(tc.name, func(t *testing.T) {
			s := newFakeServer(t, func(sc *serverConn) {
				switch sc.ID {
				case 1:
					if _, err := sc.ReadCommand(); err != nil {
						return
					}
					tc.stall(sc)
					// Keep serving, so that if the pool DID reuse this connection the
					// test observes the stale bytes rather than a closed socket. A
					// handler that hung up here would mask the bug it must catch.
					serveLoop(func(sc *serverConn, args []string) string {
						return bulk("SHOULD-NEVER-BE-SEEN")
					})(sc)
				default:
					serveLoop(func(sc *serverConn, args []string) string {
						return "+" + freshReply + "\r\n"
					})(sc)
				}
			})

			p := newTestPool(t, s, func(o *PoolOptions) {
				o.Size = 2
				o.OpTimeout = clientTimeout
			})

			ctx, cancel := bg()
			defer cancel()

			// First borrower: gives up mid-reply.
			c1, err := p.Get(ctx)
			if err != nil {
				t.Fatalf("first Get: %v", err)
			}
			start := time.Now()
			_, err = c1.Do(ctx, clientTimeout, String("PING"))
			if err == nil {
				t.Fatal("Do returned nil error despite the server stalling past the deadline")
			}
			// It must be an I/O failure and not an error reply: only the former
			// poisons, so a misclassification here would silently disarm the whole
			// mechanism.
			var re *ReplyError
			if errors.As(err, &re) {
				t.Fatalf("a stalled read was classified as an error reply: %v", err)
			}
			if elapsed := time.Since(start); elapsed > serverStall {
				t.Errorf("Do took %v, longer than the server's stall; the deadline was not applied", elapsed)
			}
			if !c1.Poisoned() {
				t.Fatal("a read timeout did not poison the connection: the next borrower could read the late reply")
			}

			sc1 := s.WaitConn(1)
			p.Put(c1)

			// Put must CLOSE a poisoned connection, not park it.
			if n := len(p.idle); n != 0 {
				t.Fatalf("idle list holds %d connections after returning a poisoned one, want 0", n)
			}
			if got := p.Stats().Poisoned.Load(); got != 1 {
				t.Errorf("Poisoned = %d, want 1", got)
			}
			if !sc1.WaitClosed(2 * time.Second) {
				t.Error("the poisoned connection's socket was never closed; it is still holding the late reply")
			}

			// Let the late reply finish being written (into a closed socket, now).
			time.Sleep(serverStall)

			// Second borrower: must get a fresh connection and its OWN reply.
			c2, err := p.Get(ctx)
			if err != nil {
				t.Fatalf("second Get: %v", err)
			}
			defer p.Put(c2)
			if c2 == c1 {
				t.Fatal("Get handed back the poisoned connection")
			}
			v, err := c2.Do(ctx, 2*time.Second, String("PING"))
			if err != nil {
				t.Fatalf("second Do: %v", err)
			}
			// The assertion that names the actual harm.
			if got := v.Text(); got != freshReply {
				t.Fatalf("second borrower read %q, want %q: the previous caller's reply was cross-delivered",
					got, freshReply)
			}

			// And the counters must show a fresh dial rather than a reuse, which is
			// what makes the assertion above meaningful: if Reuses were 1, the test
			// would be passing for the wrong reason.
			if got := p.Stats().Dials.Load(); got != 2 {
				t.Errorf("Dials = %d, want 2", got)
			}
			if got := p.Stats().Reuses.Load(); got != 0 {
				t.Errorf("Reuses = %d, want 0; the poisoned connection was reused", got)
			}
		})
	}
}

// TestAPoisonedConnectionRefusesFurtherCommands is the second half of the
// guarantee: even if a caller ignores the error and reuses the Conn directly
// without going through the pool, the connection refuses to serve. The poison
// flag is checked at the top of Do, not only by Pool.Put.
func TestAPoisonedConnectionRefusesFurtherCommands(t *testing.T) {
	s := newFakeServer(t, func(sc *serverConn) {
		if _, err := sc.ReadCommand(); err != nil {
			return
		}
		// Garbage: a type byte the codec does not know.
		_ = sc.Write("!not a resp frame\r\n")
		// Then stay open, so a second command would otherwise be answerable.
		serveLoop(func(sc *serverConn, args []string) string { return "+OK\r\n" })(sc)
	})

	ctx, cancel := bg()
	defer cancel()
	c, err := Dial(ctx, s.Addr, "", "", 0, time.Second)
	if err != nil {
		t.Fatalf("Dial: %v", err)
	}
	defer c.Close()

	if _, err := c.Do(ctx, time.Second, String("PING")); err == nil {
		t.Fatal("Do accepted a malformed reply")
	}
	if !c.Poisoned() {
		t.Fatal("a protocol error did not poison the connection")
	}

	_, err = c.Do(ctx, time.Second, String("PING"))
	if err == nil {
		t.Fatal("a poisoned connection served a second command")
	}
	if !strings.Contains(err.Error(), "poisoned") {
		t.Errorf("second Do error = %v, want it to name the poisoning", err)
	}
	// And nothing was written for the refused command: the server must have seen
	// exactly one.
	if got := len(s.Commands()); got != 1 {
		t.Errorf("server received %d commands, want 1; the refused command was still written", got)
	}
}

// TestAProtocolErrorPoisonsTheConnection covers the same rule at the pool level:
// garbage on the wire means the stream position is unknown, so the connection is
// discarded rather than returned. A codec that "recovered" from garbage by
// skipping to the next CRLF would be resynchronizing onto a boundary it cannot
// know is real.
func TestAProtocolErrorPoisonsTheConnection(t *testing.T) {
	garbage := []string{
		"!unknown type byte\r\n",
		"+bare LF\n",
		"$abc\r\nfoo\r\n",
		"$-7\r\n",
		"random text with no framing at all\r\n",
		"*2\r\n$3\r\nfoo\r\n",  // an array that under-delivers, then the socket idles
		"$10\r\nshort\r\n",     // a payload shorter than declared
		"%1\r\n+k\r\n!bad\r\n", // a malformed element inside an aggregate
	}
	for _, g := range garbage {
		t.Run(strconv.Quote(g), func(t *testing.T) {
			s := newFakeServer(t, func(sc *serverConn) {
				if _, err := sc.ReadCommand(); err != nil {
					return
				}
				_ = sc.Write(g)
				// Hang up, so an under-delivered aggregate fails on EOF rather than
				// waiting out the deadline and slowing the suite down.
				_ = sc.nc.Close()
			})
			p := newTestPool(t, s, func(o *PoolOptions) { o.Size = 1; o.OpTimeout = time.Second })

			ctx, cancel := bg()
			defer cancel()
			c, err := p.Get(ctx)
			if err != nil {
				t.Fatalf("Get: %v", err)
			}
			v, err := c.Do(ctx, time.Second, String("PING"))
			if err == nil {
				t.Fatalf("Do on %q returned %s, want an error", g, showValue(v))
			}
			// Crucially it must not be a *ReplyError: that classification is what
			// decides whether the connection survives.
			var re *ReplyError
			if errors.As(err, &re) {
				t.Errorf("garbage %q was classified as an error reply (%v), so the connection would be reused", g, re)
			}
			if !c.Poisoned() {
				t.Fatalf("garbage %q did not poison the connection", g)
			}
			p.Put(c)
			if n := len(p.idle); n != 0 {
				t.Errorf("idle list holds %d connections, want 0", n)
			}
			if got := p.Stats().Poisoned.Load(); got != 1 {
				t.Errorf("Poisoned = %d, want 1", got)
			}
		})
	}
}

// TestAnErrorReplyDoesNotPoisonTheConnection is the boundary of the poisoning
// rule, and it is as important as the rule itself. A -NOSCRIPT is how the script
// loader learns it must re-register its Lua, and it arrives on every Redis
// failover; if that closed the connection, a failover would turn into a
// connection storm on top of an already-degraded server.
func TestAnErrorReplyDoesNotPoisonTheConnection(t *testing.T) {
	s := newFakeServer(t, serveLoop(func(sc *serverConn, args []string) string {
		if args[0] == "EVALSHA" {
			return "-NOSCRIPT No matching script. Please use EVAL.\r\n"
		}
		if args[0] == "BADTYPE" {
			return "-WRONGTYPE Operation against a key holding the wrong kind of value\r\n"
		}
		return "+OK\r\n"
	}))
	p := newTestPool(t, s, func(o *PoolOptions) { o.Size = 1 })

	ctx, cancel := bg()
	defer cancel()

	for _, cmd := range []string{"EVALSHA", "BADTYPE"} {
		c, err := p.Get(ctx)
		if err != nil {
			t.Fatalf("Get: %v", err)
		}
		v, err := c.Do(ctx, time.Second, String(cmd))
		if err == nil {
			t.Fatalf("%s: Do returned nil error for an error reply", cmd)
		}
		// The Value is still returned alongside the error: it is a successful
		// decode of a message that conveys failure.
		if v.Kind != KindError {
			t.Errorf("%s: Kind = %s, want error", cmd, v.Kind)
		}
		var re *ReplyError
		if !errors.As(err, &re) {
			t.Fatalf("%s: error = %v, want a *ReplyError", cmd, err)
		}
		if c.Poisoned() {
			t.Fatalf("%s: an error reply poisoned the connection", cmd)
		}
		p.Put(c)
		if n := len(p.idle); n != 1 {
			t.Fatalf("%s: idle list holds %d connections, want 1 (the connection was discarded)", cmd, n)
		}
	}

	// The same connection must still serve a normal command afterwards.
	v, err := p.Do(ctx, String("PING"))
	if err != nil {
		t.Fatalf("Do after error replies: %v", err)
	}
	if v.Text() != "OK" {
		t.Errorf("reply = %s, want +OK", showValue(v))
	}
	if got := p.Stats().Dials.Load(); got != 1 {
		t.Errorf("Dials = %d, want 1: an error reply caused a redial", got)
	}
	if got := p.Stats().Poisoned.Load(); got != 0 {
		t.Errorf("Poisoned = %d, want 0", got)
	}
	if got := s.Accepted(); got != 1 {
		t.Errorf("server accepted %d connections, want 1", got)
	}
}

// TestADeadSocketPoisonsRatherThanFailingQuietly covers the write half of the
// exchange. A partial write leaves a command fragment in the server's input
// buffer, which the server will try to parse as the beginning of the next
// command — so the connection is no more trustworthy after a failed write than
// after a failed read.
//
// The socket is closed underneath the Conn, which is the only deterministic way
// to make a loopback write fail. Depending on where the failure surfaces
// (SetDeadline or Write) a different branch of Do runs; both must poison, which
// is what this asserts rather than pinning one branch.
func TestADeadSocketPoisonsRatherThanFailingQuietly(t *testing.T) {
	s := newFakeServer(t, alwaysOK())
	p := newTestPool(t, s, func(o *PoolOptions) { o.Size = 1 })

	ctx, cancel := bg()
	defer cancel()
	c, err := p.Get(ctx)
	if err != nil {
		t.Fatalf("Get: %v", err)
	}
	// Kill the socket out from under the connection.
	if err := c.nc.Close(); err != nil {
		t.Fatalf("close underlying socket: %v", err)
	}

	v, err := c.Do(ctx, time.Second, String("PING"))
	if err == nil {
		t.Fatalf("Do on a dead socket returned %s, want an error", showValue(v))
	}
	var re *ReplyError
	if errors.As(err, &re) {
		t.Errorf("an I/O failure was classified as an error reply: %v", err)
	}
	if !c.Poisoned() {
		t.Fatal("an I/O failure did not poison the connection")
	}
	p.Put(c)
	if n := len(p.idle); n != 0 {
		t.Errorf("idle list holds %d connections, want 0", n)
	}

	// The pool must recover: the slot was released, so the next Get dials.
	if _, err := p.Do(ctx, String("PING")); err != nil {
		t.Fatalf("Do after a dead connection: %v", err)
	}
	if got := p.Stats().Dials.Load(); got != 2 {
		t.Errorf("Dials = %d, want 2", got)
	}
}

// TestTheCallersContextDeadlineShortensTheOperationDeadline matters because the
// pool's OpTimeout is a ceiling, not the budget. A request that has 20ms left
// must not sit on a socket for the pool's full second: that turns one slow Redis
// into a queue of requests holding pool slots, which is how a limiter becomes
// the outage it was installed to prevent.
func TestTheCallersContextDeadlineShortensTheOperationDeadline(t *testing.T) {
	s := newFakeServer(t, func(sc *serverConn) {
		if _, err := sc.ReadCommand(); err != nil {
			return
		}
		// Never reply.
		<-sc.s.done
	})
	p := newTestPool(t, s, func(o *PoolOptions) { o.Size = 1; o.OpTimeout = 30 * time.Second })

	c, err := p.Get(context.Background())
	if err != nil {
		t.Fatalf("Get: %v", err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 100*time.Millisecond)
	defer cancel()

	start := time.Now()
	if _, err := c.Do(ctx, 30*time.Second, String("PING")); err == nil {
		t.Fatal("Do returned nil error although the server never replied")
	}
	elapsed := time.Since(start)
	if elapsed > 5*time.Second {
		t.Fatalf("Do took %v; the context deadline was ignored in favour of the timeout", elapsed)
	}
	if !c.Poisoned() {
		t.Error("a deadline-driven read failure did not poison the connection")
	}
	p.Put(c)
}

// TestPoolCapsConcurrentConnectionsAtSize checks the bound from the server's
// side, which is the only side that can be fooled. Without a cap, a traffic
// spike opens a connection per in-flight request and the limiter's own file
// descriptors become the failure.
func TestPoolCapsConcurrentConnectionsAtSize(t *testing.T) {
	const (
		size    = 3
		workers = 40
	)
	s := newFakeServer(t, serveLoop(func(sc *serverConn, args []string) string {
		// A small delay so requests genuinely overlap; without it the first
		// connection could serialise everything and the cap would be untested.
		sc.Pause(5 * time.Millisecond)
		return "+OK\r\n"
	}))
	p := newTestPool(t, s, func(o *PoolOptions) { o.Size = size; o.OpTimeout = 5 * time.Second })

	var wg sync.WaitGroup
	start := make(chan struct{})
	errs := make(chan error, workers)
	for i := 0; i < workers; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			<-start
			ctx, cancel := bg()
			defer cancel()
			if _, err := p.Do(ctx, String("PING")); err != nil {
				errs <- err
			}
		}()
	}
	close(start)
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Fatalf("Do: %v", err)
	}

	if got := s.MaxLive(); got > size {
		t.Errorf("%d connections were open simultaneously, want at most Size=%d", got, size)
	}
	if got := s.Accepted(); got > size {
		t.Errorf("the pool dialled %d times, want at most Size=%d", got, size)
	}
	if got := p.Stats().Dials.Load(); got > size {
		t.Errorf("Dials = %d, want at most %d", got, size)
	}
	// With 40 goroutines contending for 3 slots, some of them must have waited,
	// and that has to be visible as a counter rather than only as latency.
	if got := p.Stats().WaitCount.Load(); got == 0 {
		t.Error("WaitCount = 0 although 40 goroutines contended for 3 slots")
	}
}

// TestWaitCountCountsBorrowersThatHadToWait pins the counter deterministically,
// rather than relying on the scheduler as the test above necessarily does.
func TestWaitCountCountsBorrowersThatHadToWait(t *testing.T) {
	s := newFakeServer(t, alwaysOK())
	p := newTestPool(t, s, func(o *PoolOptions) { o.Size = 1 })

	ctx, cancel := bg()
	defer cancel()
	held, err := p.Get(ctx)
	if err != nil {
		t.Fatalf("Get: %v", err)
	}
	if got := p.Stats().WaitCount.Load(); got != 0 {
		t.Fatalf("WaitCount = %d after an uncontended Get, want 0", got)
	}

	got := make(chan *Conn, 1)
	go func() {
		c, err := p.Get(ctx)
		if err != nil {
			t.Errorf("waiting Get: %v", err)
			got <- nil
			return
		}
		got <- c
	}()

	// The waiter must be counted before it is served.
	deadline := time.Now().Add(5 * time.Second)
	for p.Stats().WaitCount.Load() == 0 && time.Now().Before(deadline) {
		time.Sleep(time.Millisecond)
	}
	if n := p.Stats().WaitCount.Load(); n != 1 {
		t.Fatalf("WaitCount = %d while a borrower is blocked, want 1", n)
	}

	p.Put(held)
	select {
	case c := <-got:
		if c == nil {
			t.Fatal("the blocked Get failed")
		}
		if c != held {
			t.Error("the waiter got a new connection rather than the released one")
		}
		p.Put(c)
	case <-time.After(5 * time.Second):
		t.Fatal("the blocked Get never completed after Put released the slot")
	}
}

// TestGetRespectsContextCancellationWhenSaturated. A borrower whose caller has
// already given up must stop waiting; otherwise a saturated pool accumulates
// goroutines for requests nobody is listening to any more.
func TestGetRespectsContextCancellationWhenSaturated(t *testing.T) {
	s := newFakeServer(t, alwaysOK())
	p := newTestPool(t, s, func(o *PoolOptions) { o.Size = 1 })

	held, err := p.Get(context.Background())
	if err != nil {
		t.Fatalf("Get: %v", err)
	}

	t.Run("explicit cancel", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		done := make(chan error, 1)
		go func() {
			_, err := p.Get(ctx)
			done <- err
		}()
		// Cancel only once the borrower is actually blocked, so the test exercises
		// the waiting path and not the fast path.
		deadline := time.Now().Add(5 * time.Second)
		for p.Stats().WaitCount.Load() == 0 && time.Now().Before(deadline) {
			time.Sleep(time.Millisecond)
		}
		cancel()
		select {
		case err := <-done:
			if !errors.Is(err, context.Canceled) {
				t.Errorf("Get error = %v, want context.Canceled", err)
			}
		case <-time.After(5 * time.Second):
			t.Fatal("Get ignored context cancellation")
		}
	})

	t.Run("deadline", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
		defer cancel()
		start := time.Now()
		if _, err := p.Get(ctx); !errors.Is(err, context.DeadlineExceeded) {
			t.Errorf("Get error = %v, want context.DeadlineExceeded", err)
		}
		if elapsed := time.Since(start); elapsed > 3*time.Second {
			t.Errorf("Get blocked for %v past its deadline", elapsed)
		}
	})

	// A cancelled Get must not have consumed the slot it never got: releasing the
	// held connection has to make the pool usable again. A leaked semaphore token
	// would show up here as a permanent hang, which in production is a limiter
	// that stops answering after a burst of cancellations.
	p.Put(held)
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if _, err := p.Do(ctx, String("PING")); err != nil {
		t.Fatalf("the pool did not recover after cancelled Gets: %v", err)
	}
}

// TestCloseUnblocksABorrowerWaitingForASlot is the shutdown race. A borrower
// blocked on a saturated pool when Close is called must be released with an
// error: if it only woke on its context, a shutdown would hang for as long as
// the slowest in-flight request's timeout, and a borrower whose context has no
// deadline at all would hang forever and block process exit.
func TestCloseUnblocksABorrowerWaitingForASlot(t *testing.T) {
	s := newFakeServer(t, alwaysOK())
	p := newTestPool(t, s, func(o *PoolOptions) { o.Size = 1 })

	// Saturate the pool and keep the connection on loan, so the only way out of
	// the wait below is Close.
	held, err := p.Get(context.Background())
	if err != nil {
		t.Fatalf("Get: %v", err)
	}
	defer p.Put(held)

	done := make(chan error, 1)
	go func() {
		// context.Background() deliberately: no deadline, so a Close that did not
		// wake waiters would hang this goroutine for the rest of the run.
		_, err := p.Get(context.Background())
		done <- err
	}()

	// Wait until the borrower is genuinely parked in the saturated branch.
	deadline := time.Now().Add(5 * time.Second)
	for p.Stats().WaitCount.Load() == 0 && time.Now().Before(deadline) {
		time.Sleep(time.Millisecond)
	}
	if p.Stats().WaitCount.Load() == 0 {
		t.Fatal("the borrower never reached the saturated wait")
	}

	if err := p.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	select {
	case err := <-done:
		if err == nil {
			t.Fatal("the blocked Get returned a connection from a closed pool")
		}
		if !strings.Contains(err.Error(), "closed") {
			t.Errorf("error = %v, want it to say the pool is closed", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("Close did not wake a borrower blocked on a saturated pool")
	}
}

// TestMaxLifetimeRecyclesAnAgedConnection. The purpose is topology change, not
// leak defence: a connection to a node that has been demoted or replaced behind
// a virtual IP stays established indefinitely, and a bounded lifetime is what
// eventually moves traffic to the current primary.
func TestMaxLifetimeRecyclesAnAgedConnection(t *testing.T) {
	s := newFakeServer(t, alwaysOK())
	p := newTestPool(t, s, func(o *PoolOptions) {
		o.Size = 1
		o.MaxLifetime = 60 * time.Millisecond
	})

	ctx, cancel := bg()
	defer cancel()
	if _, err := p.Do(ctx, String("PING")); err != nil {
		t.Fatalf("first Do: %v", err)
	}
	sc1 := s.WaitConn(1)

	// Age past the lifetime while the connection sits idle.
	time.Sleep(150 * time.Millisecond)

	if _, err := p.Do(ctx, String("PING")); err != nil {
		t.Fatalf("second Do: %v", err)
	}
	if got := p.Stats().Recycled.Load(); got != 1 {
		t.Errorf("Recycled = %d, want 1", got)
	}
	if got := p.Stats().Dials.Load(); got != 2 {
		t.Errorf("Dials = %d, want 2", got)
	}
	if got := p.Stats().Reuses.Load(); got != 0 {
		t.Errorf("Reuses = %d, want 0; an over-age connection was reused", got)
	}
	if !sc1.WaitClosed(2 * time.Second) {
		t.Error("the recycled connection's socket was not closed")
	}
	// A recycled connection is not a poisoned one: conflating them would make a
	// healthy lifetime rotation look like a protocol failure in the metrics.
	if got := p.Stats().Poisoned.Load(); got != 0 {
		t.Errorf("Poisoned = %d, want 0", got)
	}

	// A connection used again inside its lifetime is reused, so the test above is
	// measuring the age check and not simply "the pool never reuses".
	p2 := newTestPool(t, s, func(o *PoolOptions) { o.Size = 1; o.MaxLifetime = time.Hour })
	for i := 0; i < 3; i++ {
		if _, err := p2.Do(ctx, String("PING")); err != nil {
			t.Fatalf("young-connection Do %d: %v", i, err)
		}
	}
	if got := p2.Stats().Recycled.Load(); got != 0 {
		t.Errorf("Recycled = %d for a young connection, want 0", got)
	}
	if got := p2.Stats().Reuses.Load(); got != 2 {
		t.Errorf("Reuses = %d, want 2", got)
	}
}

// TestPutClearsTheSocketDeadline. A deadline set for the last command stays armed
// on an idle socket, so a connection parked with an expired deadline is a
// booby-trap for its next borrower.
//
// Honest caveat, because it changes what this test is worth: Conn.Do calls
// SetDeadline at the top of every exchange, so today an expired parked deadline
// is re-armed before it can do damage, and the black-box half of this test would
// pass even if Put stopped clearing it. The white-box half is therefore the real
// assertion — a zero-length Write is refused with a timeout on a socket whose
// deadline has passed and accepted on one whose deadline is cleared, which is a
// direct observation of the flag Put is responsible for.
func TestPutClearsTheSocketDeadline(t *testing.T) {
	s := newFakeServer(t, alwaysOK())
	p := newTestPool(t, s, func(o *PoolOptions) { o.Size = 1 })

	ctx, cancel := bg()
	defer cancel()
	c, err := p.Get(ctx)
	if err != nil {
		t.Fatalf("Get: %v", err)
	}
	// A short deadline that will have expired by the time the connection is
	// borrowed again.
	if _, err := c.Do(ctx, 80*time.Millisecond, String("PING")); err != nil {
		t.Fatalf("Do: %v", err)
	}
	p.Put(c)
	time.Sleep(200 * time.Millisecond)

	// White-box: with the deadline cleared this write is a no-op that succeeds;
	// with an expired deadline still armed it fails with i/o timeout.
	if _, err := c.nc.Write(nil); err != nil {
		t.Errorf("the parked connection still has an armed deadline: %v", err)
	}

	// Black-box: the next borrower gets the same connection and a working
	// exchange, not an instant timeout.
	c2, err := p.Get(ctx)
	if err != nil {
		t.Fatalf("second Get: %v", err)
	}
	if c2 != c {
		t.Fatal("expected the same connection back; the test is not exercising a parked socket")
	}
	v, err := c2.Do(ctx, 2*time.Second, String("PING"))
	if err != nil {
		t.Fatalf("Do on a re-borrowed connection: %v", err)
	}
	if v.Text() != "OK" {
		t.Errorf("reply = %s, want +OK", showValue(v))
	}
	p.Put(c2)
}

func TestCloseClosesIdleConnectionsAndRefusesFurtherGets(t *testing.T) {
	s := newFakeServer(t, alwaysOK())
	p := newTestPool(t, s, func(o *PoolOptions) { o.Size = 2 })

	ctx, cancel := bg()
	defer cancel()
	// Two connections into the idle list.
	c1, err := p.Get(ctx)
	if err != nil {
		t.Fatalf("Get 1: %v", err)
	}
	c2, err := p.Get(ctx)
	if err != nil {
		t.Fatalf("Get 2: %v", err)
	}
	if _, err := c1.Do(ctx, time.Second, String("PING")); err != nil {
		t.Fatalf("Do 1: %v", err)
	}
	if _, err := c2.Do(ctx, time.Second, String("PING")); err != nil {
		t.Fatalf("Do 2: %v", err)
	}
	p.Put(c1)
	p.Put(c2)
	sc1, sc2 := s.WaitConn(1), s.WaitConn(2)

	if err := p.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if !sc1.WaitClosed(2*time.Second) || !sc2.WaitClosed(2*time.Second) {
		t.Error("Close left idle sockets open")
	}
	if _, err := p.Get(ctx); err == nil {
		t.Error("Get succeeded after Close")
	} else if !strings.Contains(err.Error(), "closed") {
		t.Errorf("Get error = %v, want it to say the pool is closed", err)
	}
	if _, err := p.Do(ctx, String("PING")); err == nil {
		t.Error("Do succeeded after Close")
	}
	// Close must be idempotent: a shutdown path that calls it twice must not
	// panic on a double channel close.
	if err := p.Close(); err != nil {
		t.Errorf("second Close: %v", err)
	}
}

// TestPutAfterCloseClosesTheConnection covers the shutdown race: a request in
// flight when Close is called returns its connection afterwards, and that
// connection must be closed rather than parked in a pool nobody will drain.
func TestPutAfterCloseClosesTheConnection(t *testing.T) {
	s := newFakeServer(t, alwaysOK())
	p := newTestPool(t, s, func(o *PoolOptions) { o.Size = 1 })

	ctx, cancel := bg()
	defer cancel()
	c, err := p.Get(ctx)
	if err != nil {
		t.Fatalf("Get: %v", err)
	}
	if _, err := c.Do(ctx, time.Second, String("PING")); err != nil {
		t.Fatalf("Do: %v", err)
	}
	sc := s.WaitConn(1)

	if err := p.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	p.Put(c) // on loan when the pool closed
	if !sc.WaitClosed(2 * time.Second) {
		t.Error("Put after Close parked the connection instead of closing it")
	}
	if n := len(p.idle); n != 0 {
		t.Errorf("idle list holds %d connections after Close, want 0", n)
	}
}

func TestPutNilIsSafe(t *testing.T) {
	s := newFakeServer(t, alwaysOK())
	p := newTestPool(t, s, func(o *PoolOptions) { o.Size = 1 })
	// A nil Put must not panic and must not consume a semaphore slot it never
	// held — the latter would deadlock the pool, so the following Do is the real
	// assertion.
	p.Put(nil)
	ctx, cancel := bg()
	defer cancel()
	if _, err := p.Do(ctx, String("PING")); err != nil {
		t.Fatalf("Do after Put(nil): %v", err)
	}
}

// TestGetDiscardsAPoisonedConnectionFoundInTheIdleList exercises the
// defence-in-depth branch. Put already refuses to enqueue a poisoned connection,
// so reaching this code means an invariant broke — and the response has to be
// "close it and dial", not "hand it out and hope".
func TestGetDiscardsAPoisonedConnectionFoundInTheIdleList(t *testing.T) {
	s := newFakeServer(t, alwaysOK())
	p := newTestPool(t, s, func(o *PoolOptions) { o.Size = 2 })

	ctx, cancel := bg()
	defer cancel()
	c, err := p.Get(ctx)
	if err != nil {
		t.Fatalf("Get: %v", err)
	}
	// Forge the broken invariant: a poisoned connection sitting in the idle list.
	c.poisoned = true
	p.idle <- c
	<-p.sem // the injected connection does not hold a slot

	got, err := p.Get(ctx)
	if err != nil {
		t.Fatalf("Get: %v", err)
	}
	defer p.Put(got)
	if got == c {
		t.Fatal("Get handed out a poisoned connection from the idle list")
	}
	if !s.WaitConn(1).WaitClosed(2 * time.Second) {
		t.Error("the poisoned connection was dropped without being closed")
	}
	if _, err := got.Do(ctx, time.Second, String("PING")); err != nil {
		t.Fatalf("the replacement connection does not work: %v", err)
	}
}

// TestConcurrentPoolDoDeliversEachReplyToItsOwnCaller is the property test for
// the whole package, run under -race.
//
// Every request carries a token unique to its goroutine and the server echoes
// that token back, so a reply delivered to the wrong caller is detected as a
// mismatch rather than merely as an absence of crashes. A test that only sent
// PING would pass even if the pool shuffled replies between callers, which is
// the one bug it most needs to catch.
func TestConcurrentPoolDoDeliversEachReplyToItsOwnCaller(t *testing.T) {
	s := newFakeServer(t, serveLoop(func(sc *serverConn, args []string) string {
		if len(args) == 2 && args[0] == "ECHO" {
			return bulk(args[1])
		}
		return "-ERR the test server only speaks ECHO\r\n"
	}))
	p := newTestPool(t, s, func(o *PoolOptions) { o.Size = 4; o.OpTimeout = 10 * time.Second })

	const (
		workers = 12
		perWork = 60
	)
	var wg sync.WaitGroup
	fail := make(chan string, workers*perWork)
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			for i := 0; i < perWork; i++ {
				want := fmt.Sprintf("worker-%d-request-%d", w, i)
				ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
				v, err := p.Do(ctx, String("ECHO"), String(want))
				cancel()
				if err != nil {
					fail <- fmt.Sprintf("worker %d request %d: %v", w, i, err)
					return
				}
				if got := v.Text(); got != want {
					fail <- fmt.Sprintf("worker %d request %d: got %q, want %q: a reply was cross-delivered", w, i, got, want)
					return
				}
			}
		}(w)
	}
	wg.Wait()
	close(fail)
	for msg := range fail {
		t.Error(msg)
	}

	if got := s.MaxLive(); got > 4 {
		t.Errorf("%d simultaneous connections, want at most 4", got)
	}
	if got := p.Stats().Poisoned.Load(); got != 0 {
		t.Errorf("Poisoned = %d under a clean concurrent load, want 0", got)
	}
	if got := len(s.Commands()); got != workers*perWork {
		t.Errorf("server received %d commands, want %d", got, workers*perWork)
	}
}

func TestHandshakeSendsAuthBeforeSelect(t *testing.T) {
	tests := []struct {
		name     string
		username string
		password string
		db       int
		want     [][]string
	}{
		{"no credentials and db 0 sends nothing", "", "", 0, nil},
		{"password only", "", "hunter2", 0, [][]string{{"AUTH", "hunter2"}}},
		{"username and password", "default", "hunter2", 0, [][]string{{"AUTH", "default", "hunter2"}}},
		{"db only", "", "", 3, [][]string{{"SELECT", "3"}}},
		// The order is the point: a server requiring authentication rejects SELECT
		// until AUTH has succeeded, so a handshake that sent SELECT first would fail
		// against exactly the servers where credentials matter.
		{"auth before select", "default", "hunter2", 7, [][]string{
			{"AUTH", "default", "hunter2"},
			{"SELECT", "7"},
		}},
		// A username without a password is not an AUTH: sending a one-argument AUTH
		// with only a username would be a malformed command.
		{"username without password", "default", "", 0, nil},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			s := newFakeServer(t, alwaysOK())
			ctx, cancel := bg()
			defer cancel()
			c, err := Dial(ctx, s.Addr, tc.username, tc.password, tc.db, 2*time.Second)
			if err != nil {
				t.Fatalf("Dial: %v", err)
			}
			defer c.Close()

			got := s.Commands()
			if len(got) != len(tc.want) {
				t.Fatalf("handshake sent %v, want %v", got, tc.want)
			}
			for i := range tc.want {
				if strings.Join(got[i], " ") != strings.Join(tc.want[i], " ") {
					t.Errorf("command %d = %v, want %v", i, got[i], tc.want[i])
				}
			}
			// The db argument must be plain decimal, not a float: SELECT 1e+01 is
			// not a valid database index.
			for _, cmd := range got {
				if cmd[0] == "SELECT" && strings.ContainsAny(cmd[1], "eE.+") {
					t.Errorf("SELECT argument %q is not plain decimal", cmd[1])
				}
			}
		})
	}
}

// TestFailedAuthDoesNotLeakThePassword is a security test. The Dial error is
// logged on startup and on every reconnect, and a Redis password in a log line
// is a credential in a log aggregator that a much wider set of people can read
// than can read the configuration.
func TestFailedAuthDoesNotLeakThePassword(t *testing.T) {
	const password = "s3cret-redis-password-do-not-log"
	s := newFakeServer(t, serveLoop(func(sc *serverConn, args []string) string {
		if args[0] == "AUTH" {
			return "-WRONGPASS invalid username-password pair or user is disabled.\r\n"
		}
		return "+OK\r\n"
	}))

	ctx, cancel := bg()
	defer cancel()
	c, err := Dial(ctx, s.Addr, "default", password, 3, 2*time.Second)
	if err == nil {
		c.Close()
		t.Fatal("Dial succeeded despite a failed AUTH")
	}
	msg := err.Error()
	if strings.Contains(msg, password) {
		t.Errorf("the password appears in the Dial error: %q", msg)
	}
	if !strings.Contains(msg, "AUTH failed") {
		t.Errorf("error = %q, want it to name the failing step", msg)
	}
	// The class must still be reachable, so a caller can distinguish bad
	// credentials from an unreachable server without parsing the message.
	if !IsPrefix(err, "WRONGPASS") {
		t.Errorf("IsPrefix(err, WRONGPASS) = false for %v", err)
	}
	// A failed handshake must not leave SELECT to run on an unauthenticated
	// connection, and must not leave the socket open.
	for _, cmd := range s.Commands() {
		if cmd[0] == "SELECT" {
			t.Error("SELECT was sent after AUTH failed")
		}
	}
	if !s.WaitConn(1).WaitClosed(2 * time.Second) {
		t.Error("a failed handshake left the socket open")
	}
}

func TestFailedSelectIsReportedAndClosesTheConnection(t *testing.T) {
	s := newFakeServer(t, serveLoop(func(sc *serverConn, args []string) string {
		if args[0] == "SELECT" {
			return "-ERR DB index is out of range\r\n"
		}
		return "+OK\r\n"
	}))
	ctx, cancel := bg()
	defer cancel()
	c, err := Dial(ctx, s.Addr, "", "", 99, 2*time.Second)
	if err == nil {
		c.Close()
		t.Fatal("Dial succeeded despite a failed SELECT")
	}
	if !strings.Contains(err.Error(), "SELECT 99") {
		t.Errorf("error = %v, want it to name the database", err)
	}
	if !s.WaitConn(1).WaitClosed(2 * time.Second) {
		t.Error("a failed SELECT left the socket open")
	}
}

// TestDialFailureDoesNotLeakAPoolSlot. A pool that lost a slot per failed dial
// would deadlock permanently after Size failures — so an outage that Redis
// recovered from would leave the limiter wedged until it was restarted.
func TestDialFailureDoesNotLeakAPoolSlot(t *testing.T) {
	// A listener opened and immediately closed gives an address that is
	// guaranteed to refuse connections quickly, unlike an arbitrary unused port.
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen: %v", err)
	}
	deadAddr := ln.Addr().String()
	ln.Close()

	p := NewPool(PoolOptions{Addr: deadAddr, Size: 2, DialTimeout: time.Second, OpTimeout: time.Second})
	defer p.Close()

	for i := 0; i < 6; i++ {
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		_, err := p.Get(ctx)
		cancel()
		if err == nil {
			t.Fatalf("attempt %d: Get succeeded against a closed port", i)
		}
		if errors.Is(err, context.DeadlineExceeded) {
			t.Fatalf("attempt %d: Get blocked instead of failing to dial; a slot was leaked", i)
		}
		if !strings.Contains(err.Error(), "dial") {
			t.Errorf("attempt %d: error = %v, want a dial failure", i, err)
		}
	}
	// The semaphore must be empty again: every failed dial released its slot.
	if n := len(p.sem); n != 0 {
		t.Errorf("%d semaphore slots are still held after 6 failed dials, want 0", n)
	}
}

func TestNewPoolDefaults(t *testing.T) {
	p := NewPool(PoolOptions{Addr: "127.0.0.1:1"})
	defer p.Close()
	if got := cap(p.idle); got != 16 {
		t.Errorf("default Size = %d, want 16", got)
	}
	if got := cap(p.sem); got != cap(p.idle) {
		t.Errorf("semaphore capacity %d != idle capacity %d; the cap would not bound connections", got, cap(p.idle))
	}
	if got := p.dialTimeout; got != 2*time.Second {
		t.Errorf("default DialTimeout = %v, want 2s", got)
	}
	if got := p.OpTimeout(); got != time.Second {
		t.Errorf("default OpTimeout = %v, want 1s", got)
	}
	if p.Stats() == nil {
		t.Error("Stats() = nil")
	}

	// A negative size must be corrected rather than producing a pool with a
	// zero-capacity semaphore, which would block every borrower forever.
	neg := NewPool(PoolOptions{Addr: "127.0.0.1:1", Size: -5})
	defer neg.Close()
	if cap(neg.sem) <= 0 {
		t.Error("a negative Size produced a pool that can never hand out a connection")
	}
}

// TestPoolDoReturnsTheConnectionEvenWhenTheCommandFails. Pool.Do is the only
// entry point most callers use, so a slot leaked on the error path is a leak on
// the path that runs during an incident.
func TestPoolDoReturnsTheConnectionEvenWhenTheCommandFails(t *testing.T) {
	s := newFakeServer(t, serveLoop(func(sc *serverConn, args []string) string {
		return "-ERR always fails\r\n"
	}))
	p := newTestPool(t, s, func(o *PoolOptions) { o.Size = 1 })

	ctx, cancel := bg()
	defer cancel()
	for i := 0; i < 4; i++ {
		if _, err := p.Do(ctx, String("PING")); err == nil {
			t.Fatalf("attempt %d: expected an error reply", i)
		}
	}
	if n := len(p.sem); n != 0 {
		t.Errorf("%d slots still held after 4 failing commands, want 0", n)
	}
	// An error reply leaves the connection usable, so all four ran on one socket.
	if got := s.Accepted(); got != 1 {
		t.Errorf("server accepted %d connections, want 1", got)
	}
}

// TestAppendCommandBufferIsReusedAcrossCommands guards the write buffer that
// Conn.Do keeps between calls. If the buffer were appended to instead of reset,
// the second command would carry the first one on its back and the server would
// answer twice — leaving one reply unread on the socket, which is the desync
// this package refuses to allow.
func TestAppendCommandBufferIsReusedAcrossCommands(t *testing.T) {
	s := newFakeServer(t, serveLoop(func(sc *serverConn, args []string) string {
		return bulk(strings.Join(args, "|"))
	}))
	ctx, cancel := bg()
	defer cancel()
	c, err := Dial(ctx, s.Addr, "", "", 0, time.Second)
	if err != nil {
		t.Fatalf("Dial: %v", err)
	}
	defer c.Close()

	want := []string{"GET|first-key", "SET|k|a-much-longer-value-than-before", "DEL|x"}
	for i, w := range want {
		var v Value
		switch i {
		case 0:
			v, err = c.Do(ctx, time.Second, String("GET"), String("first-key"))
		case 1:
			v, err = c.Do(ctx, time.Second, String("SET"), String("k"), String("a-much-longer-value-than-before"))
		default:
			v, err = c.Do(ctx, time.Second, String("DEL"), String("x"))
		}
		if err != nil {
			t.Fatalf("command %d: %v", i, err)
		}
		if got := v.Text(); got != w {
			t.Fatalf("command %d: server saw %q, want %q", i, got, w)
		}
	}
	if got := len(s.Commands()); got != len(want) {
		t.Errorf("server received %d commands, want %d", got, len(want))
	}
}

// TestDoRejectsAnEmptyCommandWithoutTouchingTheSocket. Encoding happens before
// the deadline is set and before anything is written, so a caller mistake must
// not cost a connection: the socket is untouched and therefore still clean.
func TestDoRejectsAnEmptyCommandWithoutTouchingTheSocket(t *testing.T) {
	s := newFakeServer(t, alwaysOK())
	p := newTestPool(t, s, func(o *PoolOptions) { o.Size = 1 })

	ctx, cancel := bg()
	defer cancel()
	c, err := p.Get(ctx)
	if err != nil {
		t.Fatalf("Get: %v", err)
	}
	if _, err := c.Do(ctx, time.Second); err == nil {
		t.Fatal("Do with no arguments succeeded")
	}
	// The critical part: an encoder rejection is the caller's bug, not a stream
	// desynchronization, so poisoning here would throw away a healthy connection
	// on every such mistake.
	if c.Poisoned() {
		t.Error("a command that was never written poisoned the connection")
	}
	if got := len(s.Commands()); got != 0 {
		t.Errorf("server received %d commands, want 0", got)
	}
	// And the connection still works.
	if _, err := c.Do(ctx, time.Second, String("PING")); err != nil {
		t.Fatalf("Do after a rejected command: %v", err)
	}
	p.Put(c)
}

// TestAFailedWritePoisonsTheConnection covers the write branch specifically. A
// partial write leaves a command fragment in the server's input buffer which the
// server parses as the start of the NEXT command, so the two sides disagree about
// where the stream is — the same class of desync as a late reply, reached from the
// other direction.
//
// The write is forced to fail by shutting down the server's read side and sending
// a payload far larger than the socket buffers, so the kernel cannot absorb it.
func TestAFailedWritePoisonsTheConnection(t *testing.T) {
	// Returning immediately closes the socket (the accept loop closes it on
	// handler exit), so a subsequent large write gets EPIPE or ECONNRESET rather
	// than being buffered.
	s := newFakeServer(t, func(sc *serverConn) {})

	ctx, cancel := bg()
	defer cancel()
	c, err := Dial(ctx, s.Addr, "", "", 0, time.Second)
	if err != nil {
		t.Fatalf("Dial: %v", err)
	}
	defer c.Close()
	if !s.WaitConn(1).WaitClosed(2 * time.Second) {
		t.Fatal("the server did not close the connection")
	}

	// 8 MiB overflows the send buffer, so the write cannot complete locally.
	huge := String(strings.Repeat("x", 8<<20))
	var lastErr error
	for i := 0; i < 5 && lastErr == nil; i++ {
		// The first write after a remote close often succeeds (the RST has not
		// arrived yet), so retry until it fails. Each attempt is a fresh Do, and
		// the loop stops at the first error.
		_, lastErr = c.Do(ctx, 2*time.Second, String("SET"), String("k"), huge)
	}
	if lastErr == nil {
		t.Skip("could not make a loopback write fail; the write-poisoning path is covered by TestADeadSocketPoisonsRatherThanFailingQuietly")
	}
	var re *ReplyError
	if errors.As(lastErr, &re) {
		t.Errorf("a write failure was classified as an error reply: %v", lastErr)
	}
	if !c.Poisoned() {
		t.Fatalf("a failed write did not poison the connection (err = %v)", lastErr)
	}
}

// TestGetPrefersAnIdleConnectionOverDialingWhenSlotsAreFree exercises the loop in
// Get that drains stale entries. Two idle connections are parked and then both
// are borrowed: neither borrow may dial, which is what proves the idle list is
// consulted before the dialer rather than alongside it.
func TestGetPrefersAnIdleConnectionOverDialingWhenSlotsAreFree(t *testing.T) {
	s := newFakeServer(t, alwaysOK())
	p := newTestPool(t, s, func(o *PoolOptions) { o.Size = 2 })

	ctx, cancel := bg()
	defer cancel()
	a, err := p.Get(ctx)
	if err != nil {
		t.Fatalf("Get a: %v", err)
	}
	b, err := p.Get(ctx)
	if err != nil {
		t.Fatalf("Get b: %v", err)
	}
	if _, err := a.Do(ctx, time.Second, String("PING")); err != nil {
		t.Fatalf("Do a: %v", err)
	}
	if _, err := b.Do(ctx, time.Second, String("PING")); err != nil {
		t.Fatalf("Do b: %v", err)
	}
	p.Put(a)
	p.Put(b)
	if n := len(p.idle); n != 2 {
		t.Fatalf("idle list holds %d connections, want 2", n)
	}

	dialsBefore := p.Stats().Dials.Load()
	for i := 0; i < 2; i++ {
		c, err := p.Get(ctx)
		if err != nil {
			t.Fatalf("re-Get %d: %v", i, err)
		}
		defer p.Put(c)
	}
	if got := p.Stats().Dials.Load(); got != dialsBefore {
		t.Errorf("Dials went from %d to %d; Get dialled while idle connections were available", dialsBefore, got)
	}
	if got := p.Stats().Reuses.Load(); got != 2 {
		t.Errorf("Reuses = %d, want 2", got)
	}
	if got := s.Accepted(); got != 2 {
		t.Errorf("server accepted %d connections, want 2", got)
	}
}

// TestPutClosesAConnectionItCannotPark covers the "cannot happen" branch: the
// idle channel is sized to the semaphore, so a full idle list means an invariant
// broke. Closing is the right response to an unexpected state — blocking would
// hang the caller's request path, and dropping the connection without closing it
// would leak a file descriptor on every occurrence.
func TestPutClosesAConnectionItCannotPark(t *testing.T) {
	s := newFakeServer(t, alwaysOK())
	p := newTestPool(t, s, func(o *PoolOptions) { o.Size = 1 })

	ctx, cancel := bg()
	defer cancel()
	c, err := p.Get(ctx)
	if err != nil {
		t.Fatalf("Get: %v", err)
	}
	if _, err := c.Do(ctx, time.Second, String("PING")); err != nil {
		t.Fatalf("Do: %v", err)
	}
	sc := s.WaitConn(1)

	// Fill the idle list behind Put's back, so the park attempt cannot succeed.
	filler, err := Dial(ctx, s.Addr, "", "", 0, time.Second)
	if err != nil {
		t.Fatalf("dial filler: %v", err)
	}
	defer filler.Close()
	p.idle <- filler

	p.Put(c)
	if !sc.WaitClosed(2 * time.Second) {
		t.Error("Put dropped a connection it could not park without closing it: a descriptor leak")
	}
}
