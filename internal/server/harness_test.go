package server

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"sync/atomic"
	"testing"
	"time"

	"github.com/harsha-moparthy/tpmgate/internal/limiter"
	"github.com/harsha-moparthy/tpmgate/internal/resp"
	"github.com/harsha-moparthy/tpmgate/internal/rscript"
)

// The server tests run against a real Redis for the same reason the limiter's do: the
// properties under test are about the interaction between the handler's exit paths and
// the reservation protocol, and a mocked limiter would define that interaction away.
// Tests SKIP rather than fail when no redis-server is installed, so a contributor
// without it does not see a red suite for an environment problem; CI installs it.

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

var portCounter atomic.Int32

// newTestLimiter starts a Redis and returns a limiter over it.
//
// Each test gets its own server, so one test's keyspace cannot influence another's —
// which matters here because several tests assert on absolute counter values.
func newTestLimiter(t *testing.T) (*resp.Pool, *limiter.Limiter) {
	t.Helper()
	bin := redisBinary()
	if bin == "" {
		t.Skip("no redis-server binary found; set TPMGATE_TEST_REDIS to run the server tests")
	}
	dir := t.TempDir()
	port := 18400 + int(portCounter.Add(1))

	cmd := exec.Command(bin,
		"--port", strconv.Itoa(port),
		"--dir", dir,
		"--save", "",
		"--appendonly", "no",
		"--bind", "127.0.0.1",
		"--logfile", filepath.Join(dir, "redis.log"),
	)
	if err := cmd.Start(); err != nil {
		t.Fatalf("start redis: %v", err)
	}
	t.Cleanup(func() {
		if cmd.Process != nil {
			_ = cmd.Process.Kill()
			_, _ = cmd.Process.Wait()
		}
	})

	addr := "127.0.0.1:" + strconv.Itoa(port)
	deadline := time.Now().Add(10 * time.Second)
	ready := false
	for time.Now().Before(deadline) {
		ctx, cancel := context.WithTimeout(context.Background(), 300*time.Millisecond)
		c, err := resp.Dial(ctx, addr, "", "", 0, 300*time.Millisecond)
		cancel()
		if err == nil {
			pctx, pcancel := context.WithTimeout(context.Background(), time.Second)
			_, perr := c.Do(pctx, time.Second, resp.String("PING"))
			pcancel()
			c.Close()
			if perr == nil {
				ready = true
				break
			}
		}
		time.Sleep(20 * time.Millisecond)
	}
	if !ready {
		logs, _ := os.ReadFile(filepath.Join(dir, "redis.log"))
		t.Fatalf("redis did not become ready on %s; log:\n%s", addr, logs)
	}

	pool := resp.NewPool(resp.PoolOptions{
		Addr: addr, Size: 16,
		DialTimeout: 2 * time.Second, OpTimeout: 2 * time.Second,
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

	lim, err := limiter.New(loader, limiter.Config{
		KeyPrefix:          "srvtest",
		HoldTTL:            5 * time.Minute,
		MaxRequestDuration: 2 * time.Minute,
		LazySweepMax:       8,
		IdleKeyTTL:         time.Hour,
		OnRedisError:       limiter.PolicyFailClosed,
	}, nil)
	if err != nil {
		t.Fatalf("new limiter: %v", err)
	}
	return pool, lim
}
