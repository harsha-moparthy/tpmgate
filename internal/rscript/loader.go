package rscript

import (
	"context"
	"crypto/sha1"
	"embed"
	"encoding/hex"
	"fmt"
	"sync"

	"github.com/harsha-moparthy/tpmgate/internal/resp"
)

// The scripts are embedded rather than read from disk at startup.
//
// A limiter that loads its enforcement logic from a file path can be started
// with a stale or missing script directory, and the failure mode is a process
// that boots fine and then rejects (or admits) everything. Embedding makes the
// scripts part of the binary, so the version of the logic is the version of the
// build, and there is no deployment step that can skew them.
//
//go:embed lua/*.lua
var luaFS embed.FS

// Script names.
const (
	NameAdmit     = "admit"
	NameReconcile = "reconcile"
	NameSweep     = "sweep"
	NameInspect   = "inspect"
)

// scriptNames is the set loaded at startup, in a fixed order so that load
// failures are reported deterministically rather than in map order.
var scriptNames = []string{NameAdmit, NameReconcile, NameSweep, NameInspect}

// Script is one loaded Lua script, identified by the SHA-1 Redis computes over
// its source. The digest is computed locally and matched against the one Redis
// returns from SCRIPT LOAD, so a mismatch (which would mean the source Redis
// holds is not the source in this binary) is caught at load time.
type Script struct {
	Name   string
	Source string
	SHA    string
}

// Loader owns the script set and runs them.
//
// It is safe for concurrent use. The digests are computed once at construction
// and never change — a script's digest is a pure function of its source, so
// there is no state to protect beyond the one-time load, which is why the mutex
// only guards the "has this been loaded into this server" bookkeeping.
type Loader struct {
	pool    *resp.Pool
	scripts map[string]*Script

	mu     sync.Mutex
	loaded bool
}

// NewLoader computes the digest of every embedded script.
//
// The digests are computed here, before any connection to Redis exists, so a
// malformed embed (a missing file, an empty script) fails at construction rather
// than on the first request.
func NewLoader(pool *resp.Pool) (*Loader, error) {
	l := &Loader{pool: pool, scripts: make(map[string]*Script, len(scriptNames))}
	for _, name := range scriptNames {
		src, err := luaFS.ReadFile("lua/" + name + ".lua")
		if err != nil {
			return nil, fmt.Errorf("rscript: embedded script %q: %w", name, err)
		}
		if len(src) == 0 {
			return nil, fmt.Errorf("rscript: embedded script %q is empty", name)
		}
		sum := sha1.Sum(src)
		l.scripts[name] = &Script{
			Name:   name,
			Source: string(src),
			SHA:    hex.EncodeToString(sum[:]),
		}
	}
	return l, nil
}

// Script returns a loaded script by name.
func (l *Loader) Script(name string) (*Script, bool) {
	s, ok := l.scripts[name]
	return s, ok
}

// Load pushes every script into the server's script cache.
//
// Calling this at startup means the first real request pays a 40-byte EVALSHA
// rather than a multi-kilobyte EVAL, and — more usefully — a syntactically
// invalid script is reported at boot instead of on the first admission. Redis
// compiles on SCRIPT LOAD, so a typo in the Lua is a startup failure here.
func (l *Loader) Load(ctx context.Context) error {
	c, err := l.pool.Get(ctx)
	if err != nil {
		return err
	}
	defer l.pool.Put(c)
	return l.loadOn(ctx, c)
}

func (l *Loader) loadOn(ctx context.Context, c *resp.Conn) error {
	for _, name := range scriptNames {
		s := l.scripts[name]
		v, err := c.Do(ctx, l.pool.OpTimeout(), resp.String("SCRIPT"), resp.String("LOAD"), resp.String(s.Source))
		if err != nil {
			return fmt.Errorf("rscript: SCRIPT LOAD %s: %w", name, err)
		}
		got := v.Text()
		if got != s.SHA {
			// Redis and this binary disagree about the script's identity. That
			// should be impossible — both are SHA-1 over the same bytes — so
			// treating it as a hard failure rather than adopting the server's
			// digest is the right call: something is wrong that a silent
			// reassignment would hide.
			return fmt.Errorf("rscript: %s digest mismatch: local %s, redis %s", name, s.SHA, got)
		}
	}
	l.mu.Lock()
	l.loaded = true
	l.mu.Unlock()
	return nil
}

// Run evaluates a script by digest, reloading and retrying once on NOSCRIPT.
//
// NOSCRIPT means the server's script cache no longer holds this digest, which
// happens on a Redis restart, after SCRIPT FLUSH, or on a failover to a replica
// that never had the script pushed to it. Without recovery, any of those turns
// into a total limiter outage that only a redeploy of every gateway node fixes —
// so the recovery is not an optimization, it is what makes a Redis restart a
// blip instead of an incident.
//
// The retry is bounded at one attempt. A second NOSCRIPT after a successful
// reload on the same connection means something is wrong that retrying will not
// fix (a server flushing scripts continuously, say), and an unbounded retry loop
// there would turn a broken server into a busy-loop against it.
func (l *Loader) Run(ctx context.Context, name string, keys []string, args []resp.Arg) (resp.Value, error) {
	s, ok := l.scripts[name]
	if !ok {
		return resp.Value{}, fmt.Errorf("rscript: unknown script %q", name)
	}

	c, err := l.pool.Get(ctx)
	if err != nil {
		return resp.Value{}, err
	}
	defer l.pool.Put(c)

	v, err := l.evalOn(ctx, c, s, keys, args)
	if err == nil {
		return v, nil
	}
	if !resp.IsPrefix(err, "NOSCRIPT") {
		return resp.Value{}, err
	}
	// A NOSCRIPT is a well-formed error reply, so the connection is clean and
	// can be reused for the reload and the retry.
	if lerr := l.loadOn(ctx, c); lerr != nil {
		return resp.Value{}, fmt.Errorf("rscript: reload after NOSCRIPT: %w", lerr)
	}
	return l.evalOn(ctx, c, s, keys, args)
}

func (l *Loader) evalOn(ctx context.Context, c *resp.Conn, s *Script, keys []string, args []resp.Arg) (resp.Value, error) {
	cmd := make([]resp.Arg, 0, 3+len(keys)+len(args))
	cmd = append(cmd, resp.String("EVALSHA"), resp.String(s.SHA), resp.Int(int64(len(keys))))
	for _, k := range keys {
		cmd = append(cmd, resp.String(k))
	}
	cmd = append(cmd, args...)
	return c.Do(ctx, l.pool.OpTimeout(), cmd...)
}

// RunOn evaluates a script on a caller-supplied connection.
//
// This exists for the benchmark's pipelined paths and for tests that need
// several scripts to run on one connection. It does not reload on NOSCRIPT,
// because the caller owns the connection and its error handling.
func (l *Loader) RunOn(ctx context.Context, c *resp.Conn, name string, keys []string, args []resp.Arg) (resp.Value, error) {
	s, ok := l.scripts[name]
	if !ok {
		return resp.Value{}, fmt.Errorf("rscript: unknown script %q", name)
	}
	return l.evalOn(ctx, c, s, keys, args)
}
