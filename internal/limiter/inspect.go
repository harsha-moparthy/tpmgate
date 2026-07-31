package limiter

import (
	"context"
	"fmt"
	"strconv"

	"github.com/harsha-moparthy/tpmgate/internal/resp"
	"github.com/harsha-moparthy/tpmgate/internal/rscript"
)

// State is a tenant's limiter state at a moment in time, refill applied.
type State struct {
	// Exists is false when the tenant has no bucket in Redis, in which case the
	// remaining fields describe the bucket they would get on their first
	// request: full. Reporting a hypothetical rather than zeroes is the honest
	// answer to "what is this tenant's headroom?" — the answer is "all of it".
	Exists bool

	AvailableTokens int64
	ReservedTokens  int64
	CapacityTokens  int64

	// Outstanding is the number of unsettled reservations, and Expired how many
	// of those are past their hold TTL and awaiting the sweep. A persistently
	// non-zero Expired means the sweeper is not keeping up or a node died
	// holding reservations.
	Outstanding int64
	Expired     int64

	// ServerTimeMicros is Redis's clock, the authoritative timestamp for
	// correlating state across nodes whose own clocks differ.
	ServerTimeMicros int64

	// Counters are the per-tenant lifetime tallies the scripts maintain. They
	// are monotonic within a key's lifetime and reset when the idle TTL expires
	// the key — which is stated here because a dashboard built on them will show
	// a discontinuity for a tenant that went quiet, and that is expected rather
	// than a bug.
	Counters Counters
}

// Counters are the per-tenant tallies read from the bucket hash.
type Counters struct {
	Admit      int64
	Reject     int64
	Infeasible int64
	Duplicate  int64

	Settle        int64
	SettleUnknown int64
	SettleCorrupt int64
	Swept         int64

	// Under and Over count settlements where the estimate was low or high. They
	// are kept separate rather than netted into one signed total, because a
	// signed total near zero is indistinguishable from an estimator with no
	// error when it may in fact be one that is wildly wrong in both directions
	// and cancelling.
	Under int64
	Over  int64

	TokensReserved int64
	TokensActual   int64
	TokensUnder    int64
	TokensOver     int64
	TokensSwept    int64
}

// EstimatorErrorTokens returns the net signed error in tokens: positive means
// the estimator ran low overall. Callers that need to know whether the estimator
// is *accurate* rather than *unbiased* must look at TokensUnder and TokensOver
// separately, for the reason given on those fields.
func (c Counters) EstimatorErrorTokens() int64 { return c.TokensUnder - c.TokensOver }

// Inspect reads a tenant's state without mutating it.
//
// The refill is applied to the returned value but never written back. A plain
// read of the stored bucket would report an idle tenant's headroom as whatever
// it was when their traffic stopped, so a dashboard would show a tenant pinned
// at zero who in fact has a full bucket. Persisting the refill instead would
// make a monitoring scrape indistinguishable from traffic. See inspect.lua.
func (l *Limiter) Inspect(ctx context.Context, lim Limit, tenant string) (State, error) {
	if tenant == "" {
		return State{}, fmt.Errorf("limiter: inspect requires a tenant")
	}
	if err := lim.Validate(); err != nil {
		return State{}, err
	}
	keys := KeysFor(l.cfg.KeyPrefix, tenant)
	args := []resp.Arg{
		resp.Int(lim.TokensPerWindow),
		resp.Int(lim.Capacity()),
		resp.Int(lim.windowMicros()),
	}
	v, err := l.loader.Run(ctx, rscript.NameInspect, []string{keys.Bucket, keys.Resv, keys.Index}, args)
	if err != nil {
		if l.obs != nil {
			l.obs.ObserveRedisError("inspect", err)
		}
		return State{}, err
	}
	return parseInspect(v, lim.windowMicros())
}

func parseInspect(v resp.Value, windowUs int64) (State, error) {
	const want = 8
	if v.Kind != resp.KindArray || len(v.Elems) < want {
		return State{}, fmt.Errorf("limiter: inspect reply was %s with %d elements, want %d", v.Kind, len(v.Elems), want)
	}
	num := func(i int) (int64, error) {
		n, err := v.Elems[i].Int64()
		if err != nil {
			return 0, fmt.Errorf("limiter: inspect reply element %d: %w", i, err)
		}
		return n, nil
	}
	exists, err := num(0)
	if err != nil {
		return State{}, err
	}
	availScaled, err := num(1)
	if err != nil {
		return State{}, err
	}
	resvScaled, err := num(2)
	if err != nil {
		return State{}, err
	}
	capScaled, err := num(3)
	if err != nil {
		return State{}, err
	}
	nowUs, err := num(4)
	if err != nil {
		return State{}, err
	}
	outstanding, err := num(5)
	if err != nil {
		return State{}, err
	}
	expired, err := num(6)
	if err != nil {
		return State{}, err
	}

	st := State{
		Exists:           exists == 1,
		AvailableTokens:  scaledToTokens(availScaled, windowUs),
		ReservedTokens:   scaledToTokens(resvScaled, windowUs),
		CapacityTokens:   scaledToTokens(capScaled, windowUs),
		ServerTimeMicros: nowUs,
		Outstanding:      outstanding,
		Expired:          expired,
	}

	// The counters arrive as a flat name, value, name, value list — which is how
	// the script builds them, and how Redis sends a Lua table of strings.
	cv := v.Elems[7]
	if cv.Kind != resp.KindArray {
		return State{}, fmt.Errorf("limiter: inspect counters were %s, want an array", cv.Kind)
	}
	for i := 0; i+1 < len(cv.Elems); i += 2 {
		name := cv.Elems[i].Text()
		raw := cv.Elems[i+1].Text()
		n, perr := strconv.ParseInt(raw, 10, 64)
		if perr != nil {
			return State{}, fmt.Errorf("limiter: inspect counter %q had unparseable value %q", name, raw)
		}
		switch name {
		case "n_admit":
			st.Counters.Admit = n
		case "n_reject":
			st.Counters.Reject = n
		case "n_infeasible":
			st.Counters.Infeasible = n
		case "n_duplicate":
			st.Counters.Duplicate = n
		case "n_settle":
			st.Counters.Settle = n
		case "n_settle_unknown":
			st.Counters.SettleUnknown = n
		case "n_settle_corrupt":
			st.Counters.SettleCorrupt = n
		case "n_swept":
			st.Counters.Swept = n
		case "n_under":
			st.Counters.Under = n
		case "n_over":
			st.Counters.Over = n
		case "tok_reserved":
			st.Counters.TokensReserved = n
		case "tok_actual":
			st.Counters.TokensActual = n
		case "tok_under":
			st.Counters.TokensUnder = n
		case "tok_over":
			st.Counters.TokensOver = n
		case "tok_swept":
			st.Counters.TokensSwept = n
		default:
			// An unrecognised counter is ignored rather than an error: a newer
			// script adding a counter must not break an older binary reading it.
			// The reverse case — a counter this code expects and the script no
			// longer sets — reads as zero, which is why every counter here is
			// one whose absence is indistinguishable from "nothing happened".
		}
	}
	return st, nil
}

// SweepResult reports one batch of reclamation.
type SweepResult struct {
	// Swept is the number of reservations reclaimed in this batch.
	Swept int64

	// ReclaimedTokens is the capacity returned to the tenant's bucket.
	ReclaimedTokens int64

	// Remaining is how many expired reservations are still waiting, which is what
	// tells the caller whether to run another batch. Returning it rather than
	// having the caller guess is what lets a large backlog drain without either
	// stalling Redis in one enormous script or running a fixed number of rounds
	// that may be too few.
	Remaining int64

	// BucketMissing is true when the reservations outlived their bucket, which
	// happens if the bucket was evicted under maxmemory. The records are dropped
	// without crediting anything: losing the reclaim is safe because a fresh
	// bucket starts full, whereas crediting into a bucket that does not exist
	// would resurrect it at an arbitrary level.
	BucketMissing bool
}

// Sweep reclaims one bounded batch of expired reservations for a tenant.
//
// The batch is bounded because Redis evaluates scripts on a single thread and
// does not preempt them: an unbounded sweep of a large backlog would stall every
// other tenant's admission decision for its duration, which moves the outage
// rather than containing it. Callers loop while Remaining > 0, yielding the
// server between batches.
func (l *Limiter) Sweep(ctx context.Context, lim Limit, tenant string, batch int) (SweepResult, error) {
	if tenant == "" {
		return SweepResult{}, fmt.Errorf("limiter: sweep requires a tenant")
	}
	if err := lim.Validate(); err != nil {
		return SweepResult{}, err
	}
	if batch <= 0 {
		batch = 128
	}
	keys := KeysFor(l.cfg.KeyPrefix, tenant)
	args := []resp.Arg{
		resp.Int(lim.TokensPerWindow),
		resp.Int(lim.Capacity()),
		resp.Int(lim.windowMicros()),
		resp.Int(int64(batch)),
		resp.Int(l.cfg.IdleKeyTTL.Milliseconds()),
	}
	v, err := l.loader.Run(ctx, rscript.NameSweep, []string{keys.Bucket, keys.Resv, keys.Index}, args)
	if err != nil {
		if l.obs != nil {
			l.obs.ObserveRedisError("sweep", err)
		}
		return SweepResult{}, err
	}
	const want = 5
	if v.Kind != resp.KindArray || len(v.Elems) < want {
		return SweepResult{}, fmt.Errorf("limiter: sweep reply was %s with %d elements, want %d", v.Kind, len(v.Elems), want)
	}
	fields := make([]int64, want)
	for i := 0; i < want; i++ {
		n, ferr := v.Elems[i].Int64()
		if ferr != nil {
			return SweepResult{}, fmt.Errorf("limiter: sweep reply element %d: %w", i, ferr)
		}
		fields[i] = n
	}
	res := SweepResult{
		Swept:           fields[0],
		ReclaimedTokens: scaledToTokens(fields[2], lim.windowMicros()),
		Remaining:       fields[3],
		BucketMissing:   fields[4] == 1,
	}
	if l.obs != nil && res.Swept > 0 {
		l.obs.ObserveSweep(res.ReclaimedTokens, res.Swept)
	}
	return res, nil
}

// SweepAll drains a tenant's expired reservations, in bounded batches, until
// none remain or the context is done.
//
// maxRounds caps the loop so a pathological state (reservations being created as
// fast as they are swept) cannot spin forever holding a Redis connection.
func (l *Limiter) SweepAll(ctx context.Context, lim Limit, tenant string, batch, maxRounds int) (SweepResult, error) {
	if maxRounds <= 0 {
		maxRounds = 64
	}
	var total SweepResult
	for round := 0; round < maxRounds; round++ {
		if err := ctx.Err(); err != nil {
			return total, err
		}
		r, err := l.Sweep(ctx, lim, tenant, batch)
		if err != nil {
			return total, err
		}
		total.Swept += r.Swept
		total.ReclaimedTokens += r.ReclaimedTokens
		total.BucketMissing = total.BucketMissing || r.BucketMissing
		total.Remaining = r.Remaining
		if r.Swept == 0 || r.Remaining == 0 {
			return total, nil
		}
	}
	return total, nil
}
