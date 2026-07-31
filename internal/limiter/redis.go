package limiter

import (
	"context"
	"errors"
	"fmt"
	"strconv"
	"strings"
	"time"

	"github.com/harsha-moparthy/tpmgate/internal/resp"
	"github.com/harsha-moparthy/tpmgate/internal/rscript"
)

// Keys are the three Redis keys holding one tenant's state.
//
// The tenant identifier is wrapped in a Redis Cluster hash tag ({...}), which
// forces all three keys to the same slot. Without it the three keys hash
// independently, land on different nodes, and every script that declares all
// three is rejected with CROSSSLOT — so a limiter that works on a single node
// fails the moment someone puts it behind a cluster. This project does not claim
// cluster support (the README says so plainly), but the key layout is not the
// reason it does not, and paying one character now avoids a redesign later.
type Keys struct {
	Bucket string // HASH: avail, ts, resv, and the counters
	Resv   string // HASH: request id -> packed reservation record
	Index  string // ZSET: request id -> expiry, for sweeping
}

// KeysFor builds the key set for a tenant.
//
// The tenant string is sanitized rather than used verbatim. It arrives from a
// request, and a tenant containing a brace would open a second hash tag and
// silently reroute that tenant's keys to a different slot — meaning the three
// keys stop being co-located and the scripts start failing for that tenant
// alone. Sanitizing here, in the one place keys are built, is what makes that
// unreachable from any call site.
func KeysFor(prefix, tenant string) Keys {
	t := sanitizeTenant(tenant)
	base := prefix + ":{" + t + "}"
	return Keys{
		Bucket: base + ":b",
		Resv:   base + ":r",
		Index:  base + ":x",
	}
}

// maxTenantKeyLen bounds the tenant portion of a key.
//
// A tenant identifier is client-supplied, so without a bound a caller can mint
// megabyte-long keys: Redis stores the key itself, so that is memory growth
// driven directly by request content. Truncation could collide two long tenants
// onto one bucket, so the tail is replaced with a hash of the full value, which
// keeps distinct tenants distinct while bounding the length.
const maxTenantKeyLen = 128

// sanitizeTenant makes a tenant identifier safe to embed in a Redis key.
func sanitizeTenant(t string) string {
	needsEscape := false
	for i := 0; i < len(t); i++ {
		c := t[i]
		// Allow the conservative set that is unambiguous in a Redis key and in a
		// log line. Anything else — including whitespace, braces, and any
		// non-ASCII byte — is escaped.
		ok := (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
			(c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.'
		if !ok {
			needsEscape = true
			break
		}
	}
	if !needsEscape && len(t) <= maxTenantKeyLen {
		return t
	}
	var b strings.Builder
	b.Grow(len(t) + 8)
	for i := 0; i < len(t); i++ {
		c := t[i]
		ok := (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
			(c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.'
		if ok {
			b.WriteByte(c)
		} else {
			b.WriteByte('%')
			const hex = "0123456789abcdef"
			b.WriteByte(hex[c>>4])
			b.WriteByte(hex[c&0x0f])
		}
	}
	s := b.String()
	if len(s) > maxTenantKeyLen {
		// Keep a readable prefix for operators, and append a digest of the whole
		// original so two long tenants sharing a prefix do not share a bucket.
		s = s[:maxTenantKeyLen-17] + "~" + fnv64(t)
	}
	return s
}

// fnv64 is FNV-1a as 16 hex digits. It is used only to keep long tenant keys
// distinct, never for security, so a non-cryptographic hash is the right choice
// and saying so here prevents someone later assuming otherwise.
func fnv64(s string) string {
	const (
		offset = 14695981039346656037
		prime  = 1099511628211
	)
	h := uint64(offset)
	for i := 0; i < len(s); i++ {
		h ^= uint64(s[i])
		h *= prime
	}
	return strconv.FormatUint(h, 16)
}

// Limiter enforces token limits against Redis.
//
// It holds no per-tenant state. That is the property that makes the limiter
// horizontally scalable: any node can serve any tenant's request, and adding a
// node does not multiply anyone's effective limit. It is also why 5.01's
// in-process budget could not simply be reused — the state has to live somewhere
// all nodes see.
type Limiter struct {
	loader *rscript.Loader
	cfg    Config

	// obs is optional instrumentation. A nil Observer is a valid,
	// fully-functional limiter, so tests do not have to wire metrics.
	obs Observer
}

// Observer receives the events an operator needs to see. It is an interface here
// rather than a concrete metrics dependency so that the enforcement core does not
// import the metrics registry, which keeps this package testable without one.
type Observer interface {
	ObserveDecision(tenant string, d Decision, latency time.Duration, res Result)
	ObserveSettlement(tenant string, s Settlement, latency time.Duration)
	ObserveRedisError(op string, err error)
	ObserveSweep(reclaimedTokens, swept int64)
}

// New creates a Limiter over a loaded script set.
func New(loader *rscript.Loader, cfg Config, obs Observer) (*Limiter, error) {
	cfg = cfg.withDefaults()
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	if loader == nil {
		return nil, errors.New("limiter: nil script loader")
	}
	return &Limiter{loader: loader, cfg: cfg, obs: obs}, nil
}

// Config returns the limiter's configuration.
func (l *Limiter) Config() Config { return l.cfg }

// Admit decides whether a request may proceed, taking a reservation if so.
//
// A DecisionAdmit result obliges the caller to call Settle exactly once, with
// the true token count if one became known. Failing to settle is not a
// correctness hazard — the sweep reclaims the hold after HoldTTL — but it costs
// the tenant that capacity until then, so the settle call belongs in a defer
// alongside the response write, not at the end of the happy path.
func (l *Limiter) Admit(ctx context.Context, lim Limit, req Request) (Result, error) {
	start := time.Now()
	if err := req.Validate(); err != nil {
		return Result{}, err
	}
	if err := lim.Validate(); err != nil {
		return Result{}, err
	}

	keys := KeysFor(l.cfg.KeyPrefix, req.Tenant)
	args := []resp.Arg{
		resp.Int(lim.TokensPerWindow),
		resp.Int(lim.Capacity()),
		resp.Int(lim.windowMicros()),
		resp.String(req.ID),
		resp.Int(req.EstimatedTokens),
		resp.Int(l.cfg.HoldTTL.Microseconds()),
		resp.Int(int64(l.cfg.LazySweepMax)),
		resp.Int(req.PromptTokens),
		resp.Int(l.cfg.IdleKeyTTL.Milliseconds()),
		resp.String("0"), // dryRun
	}

	v, err := l.loader.Run(ctx, rscript.NameAdmit, []string{keys.Bucket, keys.Resv, keys.Index}, args)
	if err != nil {
		if l.obs != nil {
			l.obs.ObserveRedisError("admit", err)
		}
		return l.onRedisError(ctx, err, req, lim, start)
	}

	res, perr := parseAdmit(v, lim.windowMicros())
	if perr != nil {
		// A reply this code cannot parse is not a rejection and must not be
		// reported as one: the script may well have taken a reservation, so
		// treating it as a reject would leak that hold *and* mislead the caller.
		// It goes down the Redis-error path, which at least applies the
		// operator's stated policy.
		if l.obs != nil {
			l.obs.ObserveRedisError("admit_parse", perr)
		}
		return l.onRedisError(ctx, perr, req, lim, start)
	}
	res.ReservedFor = req.EstimatedTokens

	if l.obs != nil {
		l.obs.ObserveDecision(req.Tenant, res.Decision, time.Since(start), res)
		if res.Swept > 0 {
			l.obs.ObserveSweep(0, res.Swept)
		}
	}
	return res, nil
}

// Peek evaluates admission without reserving.
//
// It is for operators and for the queue's feasibility pre-check, and it is
// explicitly NOT for callers to use as a guard before Admit. A "peek then admit"
// sequence reintroduces exactly the race the atomic script exists to eliminate:
// between the two calls another node can take the room. The name is Peek rather
// than Check to make that misuse less inviting, and this comment says it outright
// because a helper that looks like a pre-check will otherwise be used as one.
func (l *Limiter) Peek(ctx context.Context, lim Limit, req Request) (Result, error) {
	if err := lim.Validate(); err != nil {
		return Result{}, err
	}
	if req.ID == "" {
		// Peek does not write, so any id is safe; use one that cannot collide
		// with a real reservation and would be recognisable in a keyspace dump.
		req.ID = "__peek__"
	}
	keys := KeysFor(l.cfg.KeyPrefix, req.Tenant)
	args := []resp.Arg{
		resp.Int(lim.TokensPerWindow),
		resp.Int(lim.Capacity()),
		resp.Int(lim.windowMicros()),
		resp.String(req.ID),
		resp.Int(req.EstimatedTokens),
		resp.Int(l.cfg.HoldTTL.Microseconds()),
		resp.Int(0), // no sweeping on a read-only path
		resp.Int(req.PromptTokens),
		resp.Int(l.cfg.IdleKeyTTL.Milliseconds()),
		resp.String("1"), // dryRun
	}
	v, err := l.loader.Run(ctx, rscript.NameAdmit, []string{keys.Bucket, keys.Resv, keys.Index}, args)
	if err != nil {
		if l.obs != nil {
			l.obs.ObserveRedisError("peek", err)
		}
		return Result{}, err
	}
	return parseAdmit(v, lim.windowMicros())
}

// Settle reconciles a reservation against the tokens actually used.
//
// It is idempotent: settling an already-settled reservation reports
// Settled=false and changes nothing. That is what makes it safe to call from
// both the completion path and a deferred cleanup, which is the only way to
// guarantee it is called at all — a settlement that only happens on the happy
// path is a leak on every error.
//
// billable=false returns the whole hold. It is for a request that cost the
// tenant nothing: rejected upstream before generation, or failed in a way the
// provider does not charge for. Charging for those would bill a tenant for the
// infrastructure's own failure.
func (l *Limiter) Settle(ctx context.Context, lim Limit, tenant, reqID string, actualTokens int64, billable bool) (Settlement, error) {
	start := time.Now()
	if tenant == "" || reqID == "" {
		return Settlement{}, errors.New("limiter: settle requires a tenant and a request id")
	}
	if err := lim.Validate(); err != nil {
		return Settlement{}, err
	}

	keys := KeysFor(l.cfg.KeyPrefix, tenant)
	billFlag := "0"
	if billable {
		billFlag = "1"
	}
	args := []resp.Arg{
		resp.Int(lim.TokensPerWindow),
		resp.Int(lim.Capacity()),
		resp.Int(lim.windowMicros()),
		resp.String(reqID),
		resp.Int(actualTokens),
		resp.Int(l.cfg.IdleKeyTTL.Milliseconds()),
		resp.String(billFlag),
	}

	v, err := l.loader.Run(ctx, rscript.NameReconcile, []string{keys.Bucket, keys.Resv, keys.Index}, args)
	if err != nil {
		if l.obs != nil {
			l.obs.ObserveRedisError("settle", err)
		}
		// A failed settlement is reported as an error rather than absorbed by
		// the fail-open policy. The policy is about whether to *admit* traffic
		// the limiter cannot account for; it has no bearing on a hold that
		// already exists. The hold stays outstanding and the sweep reclaims it
		// after HoldTTL — capacity the tenant loses temporarily, which is the
		// conservative direction and self-healing without a retry.
		return Settlement{}, fmt.Errorf("limiter: settle %s: %w", reqID, err)
	}

	s, perr := parseSettle(v, lim.windowMicros())
	if perr != nil {
		return Settlement{}, perr
	}
	if l.obs != nil {
		l.obs.ObserveSettlement(tenant, s, time.Since(start))
	}
	return s, nil
}

// onRedisError applies the configured policy.
func (l *Limiter) onRedisError(ctx context.Context, cause error, req Request, lim Limit, start time.Time) (Result, error) {
	// A cancelled or expired caller context is not a Redis failure and must not
	// consume the fail-open policy: the client is gone, so admitting or
	// rejecting is moot, and reporting it as a limiter outage would corrupt the
	// error metrics an operator uses to judge Redis's health.
	if ctxErr := ctx.Err(); ctxErr != nil && (errors.Is(cause, context.Canceled) || errors.Is(cause, context.DeadlineExceeded)) {
		return Result{}, cause
	}
	switch l.cfg.OnRedisError {
	case PolicyFailOpen:
		res := Result{
			Decision:       DecisionAdmit,
			CapacityTokens: lim.Capacity(),
			ReservedFor:    req.EstimatedTokens,
			FailedOpen:     true,
		}
		if l.obs != nil {
			l.obs.ObserveDecision(req.Tenant, res.Decision, time.Since(start), res)
		}
		// The error is returned alongside an admitting result. The caller serves
		// the request and can log that the limit was not enforced for it; a
		// caller that ignores the error still behaves correctly. Returning only
		// the result would make a fail-open admission indistinguishable from an
		// enforced one, which is how an operator comes to believe a limit held
		// through an outage it did not.
		return res, &UnenforcedError{Cause: cause}
	case PolicyFailClosed:
		return Result{Decision: DecisionReject, CapacityTokens: lim.Capacity()},
			&UnavailableError{Cause: cause}
	default:
		// Unreachable: Validate rejects PolicyUnset at construction.
		return Result{}, fmt.Errorf("limiter: no error policy configured: %w", cause)
	}
}

// UnenforcedError accompanies a request admitted without enforcement because
// Redis was unreachable and the policy is fail-open. It is an error the caller
// may ignore for control flow but should record.
type UnenforcedError struct{ Cause error }

func (e *UnenforcedError) Error() string {
	return "limiter: admitted without enforcement (redis unavailable): " + e.Cause.Error()
}
func (e *UnenforcedError) Unwrap() error { return e.Cause }

// UnavailableError accompanies a rejection caused by Redis being unreachable
// under a fail-closed policy. It is distinct from a genuine rate-limit rejection
// because the correct client response differs: a 503 (the limiter is down, this
// is not your fault) rather than a 429 (you are over your limit).
type UnavailableError struct{ Cause error }

func (e *UnavailableError) Error() string {
	return "limiter: rejected because the limiter is unavailable: " + e.Cause.Error()
}
func (e *UnavailableError) Unwrap() error { return e.Cause }

// scaledToTokens converts the scripts' internal unit back to tokens.
//
// The scripts work in "scaled units" of tokens × windowMicros so that refill is
// exact integer arithmetic (see admit.lua). Callers think in tokens, so the
// conversion happens here, at the boundary.
//
// The division truncates toward zero for positive values, which under-reports a
// tenant's headroom by less than one token — the conservative direction for a
// number that gates admission. For a negative available balance (a tenant in
// debt after an under-estimated request settled) truncation moves toward zero,
// which would under-report the debt, so that case rounds away from zero instead.
// The asymmetry is deliberate: both directions round toward "less capacity for
// the tenant", so a rounding artifact can never manufacture headroom.
func scaledToTokens(scaled, windowUs int64) int64 {
	if windowUs <= 0 {
		return 0
	}
	if scaled >= 0 {
		return scaled / windowUs
	}
	neg := -scaled
	q := neg / windowUs
	if neg%windowUs != 0 {
		q++
	}
	return -q
}

// parseAdmit decodes admit.lua's reply and converts it into token units.
//
// The script returns its large integers as decimal strings rather than as Lua
// numbers, and this is where they become exact int64s. See the rscript package
// doc: a Lua number above 2^53 loses precision silently, so the string round
// trip is not defensive style, it is the mechanism that keeps the accounting
// exact.
func parseAdmit(v resp.Value, windowUs int64) (Result, error) {
	const want = 8
	if v.Kind != resp.KindArray || len(v.Elems) < want {
		return Result{}, fmt.Errorf("limiter: admit reply was %s with %d elements, want a %d-element array", v.Kind, len(v.Elems), want)
	}
	fields := make([]int64, want)
	for i := 0; i < want; i++ {
		n, err := v.Elems[i].Int64()
		if err != nil {
			return Result{}, fmt.Errorf("limiter: admit reply element %d: %w", i, err)
		}
		fields[i] = n
	}

	d := Decision(fields[0])
	switch d {
	case DecisionAdmit, DecisionReject, DecisionInfeasible, DecisionDuplicate:
	default:
		return Result{}, fmt.Errorf("limiter: admit returned unknown decision code %d", fields[0])
	}

	return Result{
		Decision:         d,
		AvailableTokens:  scaledToTokens(fields[1], windowUs),
		ReservedTokens:   scaledToTokens(fields[2], windowUs),
		RetryAfter:       time.Duration(fields[3]) * time.Microsecond,
		Swept:            fields[4],
		ServerTimeMicros: fields[5],
		CapacityTokens:   scaledToTokens(fields[6], windowUs),
	}, nil
}

// parseSettle decodes reconcile.lua's reply and converts it into token units.
func parseSettle(v resp.Value, windowUs int64) (Settlement, error) {
	const want = 5
	if v.Kind != resp.KindArray || len(v.Elems) < want {
		return Settlement{}, fmt.Errorf("limiter: settle reply was %s with %d elements, want a %d-element array", v.Kind, len(v.Elems), want)
	}
	fields := make([]int64, want)
	for i := 0; i < want; i++ {
		n, err := v.Elems[i].Int64()
		if err != nil {
			return Settlement{}, fmt.Errorf("limiter: settle reply element %d: %w", i, err)
		}
		fields[i] = n
	}
	s := Settlement{
		AvailableTokens: scaledToTokens(fields[1], windowUs),
		ReservedTokens:  scaledToTokens(fields[2], windowUs),
		HeldTokens:      scaledToTokens(fields[3], windowUs),
		ActualTokens:    scaledToTokens(fields[4], windowUs),
	}
	switch fields[0] {
	case 1:
		s.Settled = true
		s.Reason = "settled"
	case 0:
		s.Settled = false
		s.Reason = "unknown"
	case -1:
		// A negative token count was reported. The script refused it rather than
		// clamping, because clamping would convert a caller bug — or a hostile
		// client reporting a negative count to mint capacity — into a
		// plausible-looking zero-cost settlement.
		s.Settled = false
		s.Reason = "negative"
	default:
		return Settlement{}, fmt.Errorf("limiter: settle returned unknown status code %d", fields[0])
	}
	return s, nil
}
