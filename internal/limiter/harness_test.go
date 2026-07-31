package limiter

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"sync/atomic"
	"testing"
	"time"

	"github.com/harsha-moparthy/tpmgate/internal/resp"
	"github.com/harsha-moparthy/tpmgate/internal/rscript"
)

// The enforcement core is tested against a real Redis, not a fake.
//
// A fake would be faster and would run anywhere, and it would also be useless
// for the properties that matter. Every claim this package makes rests on Redis
// semantics that a fake would have to reimplement and would therefore be free to
// get wrong in the same direction as the code under test: script atomicity, the
// exact behaviour of TIME, and — the one that actually bit during development —
// Lua 5.1's silent loss of precision above 2^53. A test suite that verified the
// limiter against a Go reimplementation of the Lua would have passed while the
// real thing miscounted.
//
// So the suite starts a real redis-server on a free port, in its own directory,
// with persistence off. If no redis-server binary exists the tests SKIP rather
// than fail: a contributor without Redis installed should not see a red suite
// for an environment problem. CI installs Redis, so the skip cannot hide a
// regression there.

// redisBinary finds a redis-server, preferring an explicit override.
func redisBinary() string {
	if p := os.Getenv("TPMGATE_TEST_REDIS"); p != "" {
		return p
	}
	for _, cand := range []string{
		"redis-server",
		"/opt/homebrew/bin/redis-server",
		"/opt/homebrew/opt/redis/bin/redis-server",
		"/usr/local/bin/redis-server",
		"/usr/bin/redis-server",
	} {
		if p, err := exec.LookPath(cand); err == nil {
			return p
		}
		if _, err := os.Stat(cand); err == nil {
			return cand
		}
	}
	return ""
}

// portCounter hands each server in a package run a distinct port. Tests may run
// in parallel, and two servers racing for one port produce a failure that looks
// like a limiter bug.
var portCounter atomic.Int32

func nextPort() int {
	// A high, uncommon base to stay clear of anything the developer is running.
	return 17600 + int(portCounter.Add(1))
}

// testRedis is a redis-server owned by one test.
type testRedis struct {
	Addr string
	cmd  *exec.Cmd
	dir  string
}

// startRedis launches a server, or skips the test if none is available.
func startRedis(t *testing.T) *testRedis {
	t.Helper()
	bin := redisBinary()
	if bin == "" {
		t.Skip("no redis-server binary found; set TPMGATE_TEST_REDIS to run the enforcement tests")
	}
	dir := t.TempDir()
	port := nextPort()

	cmd := exec.Command(bin,
		"--port", strconv.Itoa(port),
		"--dir", dir,
		// Persistence off. These tests do not exercise durability, and an RDB
		// snapshot mid-test would add latency spikes that look like limiter
		// stalls.
		"--save", "",
		"--appendonly", "no",
		// Bind loopback only: a test fixture must not be reachable off-box.
		"--bind", "127.0.0.1",
		"--logfile", filepath.Join(dir, "redis.log"),
	)
	if err := cmd.Start(); err != nil {
		t.Fatalf("start redis: %v", err)
	}
	r := &testRedis{Addr: "127.0.0.1:" + strconv.Itoa(port), cmd: cmd, dir: dir}
	t.Cleanup(r.stop)

	// Wait for readiness by connecting, rather than sleeping a fixed duration:
	// a fixed sleep is either slower than necessary or flaky on a loaded machine.
	deadline := time.Now().Add(10 * time.Second)
	for time.Now().Before(deadline) {
		ctx, cancel := context.WithTimeout(context.Background(), 300*time.Millisecond)
		c, err := resp.Dial(ctx, r.Addr, "", "", 0, 300*time.Millisecond)
		cancel()
		if err == nil {
			pctx, pcancel := context.WithTimeout(context.Background(), time.Second)
			_, perr := c.Do(pctx, time.Second, resp.String("PING"))
			pcancel()
			c.Close()
			if perr == nil {
				return r
			}
		}
		time.Sleep(20 * time.Millisecond)
	}
	logs, _ := os.ReadFile(filepath.Join(dir, "redis.log"))
	t.Fatalf("redis did not become ready on %s; log:\n%s", r.Addr, logs)
	return nil
}

func (r *testRedis) stop() {
	if r.cmd != nil && r.cmd.Process != nil {
		_ = r.cmd.Process.Kill()
		_, _ = r.cmd.Process.Wait()
	}
}

// Kill stops the server so a test can exercise the unreachable-Redis paths.
func (r *testRedis) Kill(t *testing.T) {
	t.Helper()
	r.stop()
	r.cmd = nil
}

// fixture is a limiter wired to a fresh Redis.
type fixture struct {
	T       *testing.T
	Redis   *testRedis
	Pool    *resp.Pool
	Loader  *rscript.Loader
	Lim     *Limiter
	Limit   Limit
	CLI     string
	counter atomic.Int64
}

// newFixture builds the standard test setup: a 1000-tokens-per-minute tenant.
//
// The window is a real minute rather than a compressed one. Shortening it would
// make the refill arithmetic run over a range the production configuration never
// uses, and the clamps in the refill path are sensitive to that range — a test
// on a 100ms window would not exercise the same code path as a limiter on a
// 60s window. Time is never slept in these tests; where refill matters, the
// bucket state is manipulated directly.
func newFixture(t *testing.T, mutate ...func(*Config)) *fixture {
	t.Helper()
	r := startRedis(t)
	pool := resp.NewPool(resp.PoolOptions{
		Addr:        r.Addr,
		Size:        16,
		DialTimeout: 2 * time.Second,
		OpTimeout:   2 * time.Second,
	})
	t.Cleanup(func() { pool.Close() })

	loader, err := rscript.NewLoader(pool)
	if err != nil {
		t.Fatalf("new loader: %v", err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	if err := loader.Load(ctx); err != nil {
		t.Fatalf("load scripts: %v", err)
	}

	cfg := Config{
		KeyPrefix:          "test",
		HoldTTL:            30 * time.Second,
		MaxRequestDuration: 10 * time.Second,
		LazySweepMax:       8,
		IdleKeyTTL:         time.Hour,
		OnRedisError:       PolicyFailClosed,
	}
	for _, m := range mutate {
		m(&cfg)
	}
	lim, err := New(loader, cfg, nil)
	if err != nil {
		t.Fatalf("new limiter: %v", err)
	}
	return &fixture{
		T:      t,
		Redis:  r,
		Pool:   pool,
		Loader: loader,
		Lim:    lim,
		Limit:  Limit{TokensPerWindow: 1000, Window: time.Minute, Burst: 1000},
	}
}

// ctx returns a bounded context for a single operation.
func (f *fixture) ctx() (context.Context, context.CancelFunc) {
	return context.WithTimeout(context.Background(), 15*time.Second)
}

// nextID returns a unique request id.
func (f *fixture) nextID(prefix string) string {
	return fmt.Sprintf("%s-%d", prefix, f.counter.Add(1))
}

// admit is a convenience wrapper that fails the test on a transport error.
func (f *fixture) admit(tenant string, est int64) Result {
	f.T.Helper()
	return f.admitID(tenant, f.nextID(tenant), est)
}

func (f *fixture) admitID(tenant, id string, est int64) Result {
	f.T.Helper()
	ctx, cancel := f.ctx()
	defer cancel()
	res, err := f.Lim.Admit(ctx, f.Limit, Request{
		Tenant:          tenant,
		ID:              id,
		EstimatedTokens: est,
		PromptTokens:    est / 2,
	})
	if err != nil {
		f.T.Fatalf("admit %s/%s: %v", tenant, id, err)
	}
	return res
}

// settle is a convenience wrapper that fails the test on a transport error.
func (f *fixture) settle(tenant, id string, actual int64, billable bool) Settlement {
	f.T.Helper()
	ctx, cancel := f.ctx()
	defer cancel()
	s, err := f.Lim.Settle(ctx, f.Limit, tenant, id, actual, billable)
	if err != nil {
		f.T.Fatalf("settle %s/%s: %v", tenant, id, err)
	}
	return s
}

// inspect reads a tenant's state without mutating it.
func (f *fixture) inspect(tenant string) State {
	f.T.Helper()
	ctx, cancel := f.ctx()
	defer cancel()
	st, err := f.Lim.Inspect(ctx, f.Limit, tenant)
	if err != nil {
		f.T.Fatalf("inspect %s: %v", tenant, err)
	}
	return st
}

// raw runs an arbitrary Redis command, for tests that need to manipulate bucket
// state directly instead of waiting for real time to pass.
func (f *fixture) raw(args ...resp.Arg) resp.Value {
	f.T.Helper()
	ctx, cancel := f.ctx()
	defer cancel()
	v, err := f.Pool.Do(ctx, args...)
	if err != nil {
		f.T.Fatalf("raw command: %v", err)
	}
	return v
}

// keys returns the Redis keys for a tenant.
func (f *fixture) keys(tenant string) Keys {
	return KeysFor(f.Lim.Config().KeyPrefix, tenant)
}

// backdateBucket rewinds a tenant's bucket timestamp by d, which is how these
// tests exercise refill without sleeping. The alternative — sleeping for a
// fraction of a 60-second window — would make the suite take minutes and would
// still only test a sliver of the refill range.
func (f *fixture) backdateBucket(tenant string, d time.Duration) {
	f.T.Helper()
	k := f.keys(tenant)
	v := f.raw(resp.String("HGET"), resp.String(k.Bucket), resp.String("ts"))
	if v.IsNull() {
		f.T.Fatalf("backdate: tenant %s has no bucket yet", tenant)
	}
	ts, err := v.Int64()
	if err != nil {
		f.T.Fatalf("backdate: parse ts: %v", err)
	}
	f.raw(resp.String("HSET"), resp.String(k.Bucket), resp.String("ts"),
		resp.Int(ts-d.Microseconds()))
}

// expireReservations rewinds every outstanding reservation's expiry so the sweep
// treats it as abandoned.
func (f *fixture) expireReservations(tenant string) {
	f.T.Helper()
	k := f.keys(tenant)
	ids := f.raw(resp.String("ZRANGE"), resp.String(k.Index), resp.Int(0), resp.Int(-1))
	for _, e := range ids.Elems {
		f.raw(resp.String("ZADD"), resp.String(k.Index), resp.Int(1), resp.Bytes(e.Str))
		// The packed record's expiry field must move too: the lazy sweep in
		// admit.lua reads the index for candidates but the record is what carries
		// the held amount, and a test that moved only one of the two would be
		// exercising a state the real system never produces.
		rec := f.raw(resp.String("HGET"), resp.String(k.Resv), resp.Bytes(e.Str))
		if rec.IsNull() {
			continue
		}
		var held, expiry, prompt int64
		if _, err := fmt.Sscanf(string(rec.Str), "%d:%d:%d", &held, &expiry, &prompt); err != nil {
			f.T.Fatalf("expireReservations: unparseable record %q: %v", rec.Str, err)
		}
		f.raw(resp.String("HSET"), resp.String(k.Resv), resp.Bytes(e.Str),
			resp.String(fmt.Sprintf("%d:%d:%d", held, 1, prompt)))
	}
}

// storedBucket reads the persisted bucket fields, without the refill projection
// Inspect applies.
//
// Inspect deliberately reports refill-projected availability (see inspect.lua),
// which for a bucket below capacity grows by one token per 60ms of wall time on
// the standard fixture. That is the right behaviour for an operator and the
// wrong instrument for assertions of the form "operation X must not move the
// bucket": comparing two projections taken at different times races the clock,
// not X. The stored fields change only when a script writes them, which is
// exactly the property those tests pin — and equality on the stored value is
// also the stronger claim, since a tolerance wide enough to absorb refill would
// let a real one-token double-credit slip through.
//
// Values are returned in the script's scaled units (token·µs); the tests that
// use this compare them for equality only, so the unit never matters.
func (f *fixture) storedBucket(tenant string) (avail, resv int64) {
	f.T.Helper()
	k := f.keys(tenant)
	v := f.raw(resp.String("HMGET"), resp.String(k.Bucket),
		resp.String("avail"), resp.String("resv"))
	if len(v.Elems) != 2 {
		f.T.Fatalf("storedBucket: HMGET returned %d fields, want 2", len(v.Elems))
	}
	parse := func(e resp.Value, name string) int64 {
		if e.IsNull() {
			return 0
		}
		n, err := e.Int64()
		if err != nil {
			f.T.Fatalf("storedBucket: parse %s %q: %v", name, e.Str, err)
		}
		return n
	}
	return parse(v.Elems[0], "avail"), parse(v.Elems[1], "resv")
}
