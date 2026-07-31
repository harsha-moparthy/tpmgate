// Package priors estimates the half of a request's cost that does not exist yet.
//
// # Why this package exists
//
// A tokens-per-minute limiter must decide whether a request fits before the request
// runs. internal/tokens can estimate the prompt side, because the prompt is text that
// has already arrived. The completion side is different in kind: it is not unmeasured,
// it is *undetermined*. Nobody — not the limiter, not the provider, not the model —
// knows how many tokens a completion will be until generation stops.
//
// So the limiter reserves a prediction and settles against the truth when the stream
// ends. This package is the prediction, and the correction: every settled request
// feeds its real completion length back in, so the next prediction for that tenant is
// made from that tenant's own observed behaviour rather than from a global constant.
//
// # The direction of error is not symmetric, and this package is biased on purpose
//
// Over-estimating and under-estimating are not two flavours of the same mistake.
//
// Over-estimating rejects a request that would have fit. The tenant receives a 429
// carrying a limit, an available count, and a Retry-After (see limiter.Result), so the
// error is visible at the moment it happens and the tenant can act on it. It costs
// throughput.
//
// Under-estimating admits a request the limit cannot pay for. By the time anyone could
// notice, the tokens have already been generated — settlement can charge them (and
// this limiter does, driving the bucket negative rather than forgiving the debt) but it
// cannot un-spend them. Nobody sees it in real time. The tenant silently received more
// tokens per minute than it was sold, and the first symptom is a capacity plan built
// on a number that was never true.
//
// That asymmetry is why this package tracks a high quantile of observed completion
// lengths rather than the mean. Completion length distributions are strongly
// right-skewed: a coding assistant's median answer might be 200 tokens with a p95 of
// 2500 and a p99 of 6000. Reserving the mean would under-reserve nearly half of all
// requests and would under-reserve the expensive ones by an order of magnitude, which
// is the worst possible place to be wrong.
//
// # What is guaranteed and what is only bounded
//
// GUARANTEED — when the client sets max_tokens (or max_completion_tokens) and that cap
// is at or below what the prior would have reserved, the reservation is a true upper
// bound on the completion. max_tokens is enforced by the provider, so
// actual <= max_tokens = reserved, with no slack term. Reserve reports this case as
// Bounded, and it is the only case in which this package returns something that is not
// a prediction.
//
// BOUNDED, NOT GUARANTEED — everything else. A p95 reserve is exceeded by roughly one
// request in twenty, by construction; that is what the ninety-fifth percentile means.
// The residual is deliberately left to the limiter's settlement path, which measures
// it (internal/ledger reports over-admission as a fraction of the limit) rather than
// pretending it is zero. Raising Config.QuantilePercent toward 100 shrinks it at a
// direct cost in admitted throughput; the knob is exposed rather than chosen for the
// operator because the right point depends on whether the limit protects a cost budget
// with headroom or a hard capacity ceiling.
//
// NOT CLAIMED — accuracy for a tenant whose traffic is a mixture. A tenant that sends
// both one-line classifications and long code generations on the same model has a
// bimodal completion distribution, and one p95 over the mixture over-reserves the
// short requests and under-reserves nothing (the p95 sits above the short mode). The
// throughput cost is real and this package does not fix it: the fix is a finer key
// than (tenant, model), which would require the caller to supply a route or workload
// label, and inventing one here would be guessing at the caller's taxonomy.
//
// # The statistic, and the memory it costs
//
// Computing an exact quantile requires the sample it is a quantile of. The options and
// why this one:
//
//   - Exact quantile over all history. O(n) memory per (tenant, model), unbounded in
//     request count. Not an option in a process that must not grow without limit.
//   - A streaming quantile estimator (P², t-digest, KLL). O(1) or O(log n) memory, at
//     the cost of an *approximate* quantile. Rejected for two specific reasons rather
//     than on general suspicion. First, P²'s error is worst exactly where this package
//     needs to be right: in the upper tail, at small sample counts, and immediately
//     after a distribution shift — it interpolates between five markers and a shift
//     drags the markers slowly. Second, and decisively, P² cannot forget. It has no
//     mechanism for aging out an observation, so a tenant that changed its prompt
//     template a month ago would carry the old tail forever. Adaptation is a hard
//     requirement here (see below), and an estimator that cannot forget cannot adapt.
//   - A bounded sliding window of the last W observations. CHOSEN. O(W) memory per
//     key, and the quantile it computes is EXACT — over the window. That framing is
//     the honest one: this is not an approximate quantile of all history, it is an
//     exact quantile of a truncated recent sample. The approximation has moved from
//     "which quantile" to "over which sample", where it is far easier to reason about
//     and to test.
//
// The costs of that choice, stated rather than buried:
//
//	MEMORY. Two W-element uint32 slices per tracked key — the ring in arrival order and
//	a scratch buffer for sorting. At the default W=128 and MaxKeys=4096 that is roughly
//	4MB of samples plus map and list overhead. Both numbers are configuration, and
//	MaxKeys is a hard bound rather than a hint (see Config.MaxKeys).
//
//	SAMPLING ERROR. The p95 of 128 samples is a noisy estimate of the population p95;
//	for a smooth distribution its own spread is a few percent, and for a heavy-tailed
//	one it is more. Worse, nearest-rank selection over a finite window is slightly
//	*anti*-conservative: index 121 of 128 sorted samples has expected population
//	coverage 122/129 = 94.6%, not 95%. Config.SafetyPercent exists to cover that gap
//	and the tail beyond it, and defaults to a multiplier rather than 100 for exactly
//	this reason.
//
//	CPU. Recomputing the quantile sorts W elements, O(W log W). It runs on Observe — the
//	stream-end path, where no client is waiting — and never on the admission path, which
//	reads a cached integer. Measured on an M4 Pro at the default W=128: Observe 725ns,
//	Reserve 47ns, both zero-allocation (BenchmarkObserve, BenchmarkReserve). An
//	insertion-maintained sorted window would make the update an O(W) memmove instead and
//	was rejected — 725ns on a path that already did a network round trip and a full
//	generation is not worth a second invariant to keep correct.
//
// # Adaptation, and why its asymmetry is a feature
//
// A count-based window forgets: an observation is gone once W newer ones have arrived.
// The adaptation speed that produces is asymmetric, and in the direction we want.
//
// When a tenant's completions get LONGER, the new large values land in the top slots of
// the sorted window immediately. At W=128 and p95 the reserve reads index 121, leaving 6
// slots above it, so 7 new large observations push the new workload down to the reserve
// index. Adaptation upward — the safety-critical direction — takes a handful of requests.
//
// When a tenant's completions get SHORTER, the old large values must be flushed out of
// the top 5% of the window before the reserve falls, which takes roughly W observations.
// Adaptation downward is slow. That is the correct trade: being slow to stop
// over-reserving costs throughput, being slow to start over-reserving costs accounting
// integrity.
//
// TestAdaptsUpwardQuicklyAfterAWorkloadShift and TestAdaptsDownwardEventually measure
// both directions on the default configuration rather than leaving the asymmetry as a
// claim: 7 observations up, 122 down, a ratio of about 17x.
//
// A second mechanism covers what windowing cannot: Config.MaxAge distrusts a prior
// whose newest observation is old, falling back to the cold-start default. The
// limitation this leaves is worth naming — a very low-QPS tenant's window can span
// hours, so its quantile mixes traffic from different eras, and MaxAge only helps once
// the tenant goes fully quiet. Fixing that properly needs a timestamp per sample,
// which is 50% more memory per key for an accuracy gain that only reaches tenants
// sending fewer than W requests per MaxAge. It is not done here.
//
// # Hostile inputs
//
// Two of this package's three inputs are attacker-influenced and it is built for that.
//
// The tenant and model strings arrive from the request, so a map keyed by them is a
// memory-growth primitive reachable from an unauthenticated-ish request path. The
// table is a hard-bounded LRU (Config.MaxKeys) and, separately, the admission path
// never allocates an entry — only Observe does, and Observe runs after a request has
// actually completed upstream. See Table.
//
// The observed completion length arrives from the provider. It is clamped to
// MaxReserve rather than trusted, because a single reported 10^9 would otherwise
// become a reservation that rejects every subsequent request from that tenant — a
// self-inflicted outage caused by a field this process does not control. Using a
// quantile rather than a maximum makes this robust in a way a high-water-mark design is
// not: at W=128 and p95 there are 6 samples above the reserve index, so up to 6 poisoned
// observations cannot move the reserve at all.
//
// That robustness is BOUNDED, not absolute, and the boundary is exactly the headroom: a
// seventh poisoned observation does move the reserve, up to Config.Ceiling.
// TestQuantileIsRobustToPoisonedObservations asserts both halves, so the claim in this
// paragraph cannot quietly become stronger than the code.
package priors

import (
	"container/list"
	"fmt"
	"slices"
	"sync"
	"time"

	"github.com/harsha-moparthy/tpmgate/internal/clock"
	"github.com/harsha-moparthy/tpmgate/internal/tokens"
)

// MaxReserve is the ceiling on every number this package will ever reserve, and the
// clamp applied to every observation it records.
//
// It is a self-protection bound, not a statement about any model's context window. Both
// of the inputs it guards are outside this process's control: a client may send
// max_tokens=2147483647, and a provider may report a completion length that is a bug
// rather than a measurement. Reserving either would take a tenant's whole bucket and
// keep it, so every path funnels through this clamp.
//
// The honest consequence, because it inverts a guarantee: when a client's max_tokens
// exceeds MaxReserve, the clamped reserve is NOT an upper bound on the completion, and
// Reserve reports Bounded=false for that case rather than claiming otherwise.
const MaxReserve = 262_144

// Basis names where a reserve came from. It exists so that an operator looking at a
// rejection can tell "we measured this tenant" from "we guessed", and so that the
// share of admissions running on a guess is a metric rather than a mystery — a fleet
// where 60% of reserves are BasisCold has a prior table that is being evicted or a
// MaxAge that is too short, and neither is visible from the reserve values alone.
type Basis int

// Basis values. The zero value is BasisCold, the conservative one, so a Reserve that
// was never populated does not read as trusted evidence.
const (
	// BasisCold means there is no usable history: no entry for this (tenant, model),
	// or fewer than Config.MinSamples observations in it. The reserve is
	// Config.ColdReserve, a documented policy default rather than evidence.
	BasisCold Basis = iota
	// BasisStale means an entry exists with enough samples but its newest observation
	// is older than Config.MaxAge. Distinguished from BasisCold because the remedies
	// differ: cold means traffic is new, stale means traffic stopped and came back.
	BasisStale
	// BasisPrior means the reserve is the observed quantile for this (tenant, model).
	BasisPrior
	// BasisCap means the client's max_tokens was the binding constraint, so the
	// reserve is a true upper bound on the completion.
	BasisCap
)

// String renders the basis for logs and metric labels. The values are stable
// lower-case identifiers because they are intended as label values.
func (b Basis) String() string {
	switch b {
	case BasisCold:
		return "cold"
	case BasisStale:
		return "stale"
	case BasisPrior:
		return "prior"
	case BasisCap:
		return "cap"
	default:
		return fmt.Sprintf("basis(%d)", int(b))
	}
}

// Trusted reports whether the reserve was derived from evidence about this request
// rather than from a policy default.
func (b Basis) Trusted() bool { return b == BasisPrior || b == BasisCap }

// Reserve is a completion-side estimate together with everything needed to judge how
// much to believe it.
//
// It is a value type carrying facts rather than a formatted message, and no method on
// it allocates unless it has to. That matters because it is produced on the admission
// path, once per request, ahead of a network round trip whose latency budget this
// package is a line item in.
//
// The zero value is deliberately not usable as a reservation: Tokens is 0, which
// "fits" in any bucket, and BasisCold says so. Nothing in this package returns a zero
// Reserve — Table.Reserve always returns at least 1 token — and a caller that
// constructs one by hand is making an admission bypass.
type Reserve struct {
	// Tokens is the completion tokens to reserve. Always >= 1 when produced by this
	// package.
	Tokens int

	// Bounded reports that Tokens is a true upper bound on the completion, which
	// happens exactly when the client's max_tokens was the binding constraint and was
	// itself within MaxReserve. When false, Tokens is a prediction that will be
	// exceeded some of the time; see the package doc.
	Bounded bool

	// Basis names where the number came from.
	Basis Basis

	// Samples is how many observations were in the window this was computed from, 0
	// when there was no usable window. Exposed because a reserve from 9 samples and a
	// reserve from 900 are different objects, and a caller that cannot tell them apart
	// will trust the wrong one.
	Samples int

	// Quantile is the raw windowed quantile in tokens, before SafetyPercent and the
	// floor/ceiling/cap clamps. 0 when Basis is BasisCold or BasisStale. It is the
	// number to look at when asking why a reserve is what it is: a Quantile of 200
	// against a Tokens of 4096 says the cap is doing all the work.
	Quantile int

	// MaxTokens is the client's cap as supplied, 0 if unset. Kept even when it was not
	// binding, so that a log line about an over-reservation shows whether a cap was
	// available to tighten it.
	MaxTokens int
}

// String renders the reserve for logs, keeping the basis attached to the number so the
// number cannot be quoted without it.
func (r Reserve) String() string {
	kind := "predicted"
	if r.Bounded {
		kind = "hard bound"
	}
	return fmt.Sprintf("%d completion tokens (%s, basis=%s, samples=%d)",
		r.Tokens, kind, r.Basis, r.Samples)
}

// Untrusted reasons. These are constants rather than formatted strings because
// Estimate runs on the admission path and a Sprintf there would allocate on every
// request from a tenant with no history — which is every request during a cold start,
// i.e. precisely when the process is least able to afford it. The tenant and model are
// omitted for the same reason and because the caller supplied them.
const (
	reasonCold  = "no observed completion-length history for this tenant and model; reserved the configured cold-start default, which is a policy choice and not evidence"
	reasonStale = "observed completion-length history for this tenant and model is older than the configured max age; reserved the cold-start default rather than trusting a memory"
)

// Estimate converts the reserve into the tokens.Estimate that admission adds to the
// prompt side.
//
// Unknown is set for BasisCold and BasisStale only. That is a considered line and it is
// worth stating where it falls: a windowed p95 over this tenant's own recent
// completions is *evidence* about this request even though it is not a bound, so it is
// not flagged. A cold-start default is a constant that happens to be in the right
// units, so it is. Flagging both would make the flag useless (it would be set on
// nearly every request), and flagging neither would let a policy default be reported
// to an operator as a measurement.
func (r Reserve) Estimate() tokens.Estimate {
	switch r.Basis {
	case BasisCold:
		return tokens.Estimate{TokenCount: r.Tokens, Unknown: true, UnknownReason: reasonCold}
	case BasisStale:
		return tokens.Estimate{TokenCount: r.Tokens, Unknown: true, UnknownReason: reasonStale}
	default:
		return tokens.Estimate{TokenCount: r.Tokens}
	}
}

// Config parameterises the completion-length estimator.
//
// Every field has a defensible default (see DefaultConfig) and every field is exposed,
// because each one trades throughput against accounting integrity and that trade is
// the operator's to make, not this package's.
type Config struct {
	// Window is how many recent observations each (tenant, model) retains.
	//
	// It sets three things at once, which is why it is one knob rather than three:
	// the memory per key (2 * Window * 4 bytes), the sampling error of the quantile
	// (smaller Window, noisier), and the adaptation speed (see the package doc — a
	// larger Window is slower to forget in both directions).
	//
	// It must be large enough that the requested quantile has samples above it. At
	// Window=128 and QuantilePercent=95 there are 6 samples above the reserve index,
	// which is what makes a handful of poisoned observations unable to move the reserve.
	// Validate enforces a minimum relationship rather than leaving that to a comment.
	Window int

	// QuantilePercent is the percentile of the window to reserve, 1-100.
	//
	// 100 means "the largest observation in the window", which is a windowed
	// high-water mark: maximally conservative, and maximally sensitive to one bad
	// observation from the provider. 95 is the default because it leaves headroom
	// above the reserve index for outlier rejection while still sitting well into the
	// tail.
	QuantilePercent int

	// SafetyPercent scales the windowed quantile, as a percentage (110 = quantile *
	// 1.1). Must be >= 100.
	//
	// It is not a fudge factor for nerves. It covers two specific, quantified gaps:
	// nearest-rank selection over a finite window has expected coverage
	// (index+1)/(Window+1), which is slightly below the requested percentile; and the
	// requests above the quantile are, by definition of a right-skewed distribution,
	// larger than it — reserving exactly the p95 under-reserves the 5% that exceed it
	// by their full excess.
	SafetyPercent int

	// MinSamples is how many observations a window needs before it is trusted at all.
	//
	// This guards the failure mode that makes online priors dangerous. The first three
	// completions of the morning are one-word acknowledgements, the prior says
	// "reserve 12 tokens", and the fourth request generates 4000 tokens the limit has
	// already spent. A cold prior must fail toward the conservative default, never
	// toward the tiny sample it happens to hold. Must be >= 1.
	MinSamples int

	// MaxAge distrusts a prior whose newest observation is older than this, falling
	// back to ColdReserve with BasisStale. Zero disables the check.
	//
	// A prior describes a workload that existed when it was recorded. After long
	// enough, trusting it is trusting a memory: the tenant may have changed its
	// prompt template, its model, or its product.
	MaxAge time.Duration

	// ColdReserve is what to reserve when there is no trusted prior.
	//
	// It is a policy choice and is documented as one rather than dressed up as a
	// measurement. It has to be large enough that a typical answer fits under it — so
	// that a new tenant's first requests are conservatively reserved rather than
	// silently under-reserved — and small enough that one uncapped request from an
	// unknown tenant cannot consume a whole minute's allowance by itself. Operators
	// who care about the cold-start window should have their clients send max_tokens,
	// which replaces this guess with a hard bound (see Table.Reserve).
	ColdReserve int

	// Floor is the smallest reserve a trusted prior may produce.
	//
	// Without it, a tenant whose completions are all a single word converges to a
	// reserve of a few tokens, and a few tokens per request against a per-minute limit
	// is effectively unlimited admissions — so one prompt-template change on that
	// tenant's side turns thousands of already-admitted requests into a large
	// unaccounted overshoot. The floor bounds how far the prior can wander from the
	// cost of merely serving a request.
	//
	// It is applied BEFORE the max_tokens cap, so a client asking for 10 tokens gets a
	// 10-token reserve rather than being floored up past its own hard bound. See
	// Table.Reserve for the full order of operations.
	Floor int

	// Ceiling caps what a trusted prior may produce, independently of MaxReserve.
	// MaxReserve stops an absurd number; Ceiling is the operator's statement about
	// what a plausible completion is on their traffic.
	Ceiling int

	// MaxKeys bounds the number of (tenant, model) pairs tracked.
	//
	// This is a security bound, not a tuning knob. Both halves of the key come from
	// the request, so an unbounded map is a remote memory-growth primitive. At MaxKeys
	// the least-recently-observed entry is evicted; see Table for what that degrades
	// to and what it does not.
	MaxKeys int

	// Clock is the time source, defaulting to clock.Real. Injected so that MaxAge is
	// tested by advancing a variable rather than by sleeping — which matters here
	// because a realistic MaxAge is measured in hours.
	Clock clock.Clock
}

// DefaultConfig returns a configuration tuned for interactive chat and light agent
// traffic. The numbers are choices, not measurements, and each one's reasoning is on
// the field it sets.
func DefaultConfig() Config {
	return Config{
		Window:          128,
		QuantilePercent: 95,
		SafetyPercent:   110,
		MinSamples:      8,
		MaxAge:          time.Hour,
		ColdReserve:     1024,
		Floor:           64,
		Ceiling:         8192,
		MaxKeys:         4096,
	}
}

// withDefaults fills in the optional fields. Only Clock is optional; everything else
// must be set explicitly, because a zero Window or a zero MaxKeys silently defaulted
// is how an unbounded map gets shipped.
func (c Config) withDefaults() Config {
	if c.Clock == nil {
		c.Clock = clock.Real{}
	}
	return c
}

// minWindowHeadroom is how many samples must sit above the quantile index, and
// therefore the relationship Validate enforces between Window and QuantilePercent.
//
// The point of the requirement is outlier rejection: with headroom h, it takes more
// than h poisoned observations from a misbehaving provider to move the reserve at all.
// 3 is the smallest number for which that sentence is worth saying. Setting
// QuantilePercent=100 deliberately opts out (a windowed maximum has no headroom by
// definition), and Validate permits it while the field's own doc names the cost.
const minWindowHeadroom = 3

// Validate rejects a configuration that would produce a prior that cannot be trusted
// or a table that cannot be bounded.
//
// It is exported and called by New so that a bad configuration fails at startup rather
// than at the first uncapped request from a tenant whose prior has not warmed up —
// which, for a limiter, means failing in production hours after the deploy that caused
// it.
func (c Config) Validate() error {
	switch {
	case c.Window < 1:
		return fmt.Errorf("priors: Config.Window must be >= 1, got %d", c.Window)
	case c.QuantilePercent < 1 || c.QuantilePercent > 100:
		return fmt.Errorf("priors: Config.QuantilePercent must be in 1..100, got %d", c.QuantilePercent)
	case c.SafetyPercent < 100:
		return fmt.Errorf("priors: Config.SafetyPercent must be >= 100 (a multiplier below 1 would make the estimate anti-conservative), got %d", c.SafetyPercent)
	case c.MinSamples < 1:
		return fmt.Errorf("priors: Config.MinSamples must be >= 1, got %d", c.MinSamples)
	case c.MinSamples > c.Window:
		return fmt.Errorf("priors: Config.MinSamples (%d) exceeds Window (%d), so no prior could ever be trusted", c.MinSamples, c.Window)
	case c.MaxAge < 0:
		return fmt.Errorf("priors: Config.MaxAge must be >= 0, got %v", c.MaxAge)
	case c.ColdReserve <= 0:
		return fmt.Errorf("priors: Config.ColdReserve must be > 0 (a zero reserve fits in any bucket), got %d", c.ColdReserve)
	case c.ColdReserve > MaxReserve:
		return fmt.Errorf("priors: Config.ColdReserve (%d) exceeds MaxReserve (%d)", c.ColdReserve, MaxReserve)
	case c.Floor < 1:
		return fmt.Errorf("priors: Config.Floor must be >= 1 (a zero reserve fits in any bucket), got %d", c.Floor)
	case c.Ceiling < c.Floor:
		return fmt.Errorf("priors: Config.Ceiling (%d) must be >= Floor (%d)", c.Ceiling, c.Floor)
	case c.Ceiling > MaxReserve:
		return fmt.Errorf("priors: Config.Ceiling (%d) exceeds MaxReserve (%d)", c.Ceiling, MaxReserve)
	case c.MaxKeys < 1:
		return fmt.Errorf("priors: Config.MaxKeys must be >= 1, got %d", c.MaxKeys)
	}
	if c.QuantilePercent < 100 {
		if h := c.Window - 1 - quantileIndex(c.Window, c.QuantilePercent); h < minWindowHeadroom {
			return fmt.Errorf(
				"priors: Window %d at QuantilePercent %d leaves only %d sample(s) above the quantile, "+
					"so %d bad observation(s) from a provider would move the reserve; need >= %d "+
					"(enlarge Window or lower QuantilePercent)",
				c.Window, c.QuantilePercent, h, h+1, minWindowHeadroom)
		}
	}
	return nil
}

// quantileIndex returns the 0-based index into a sorted slice of n samples for the
// given percentile, by nearest-rank selection: index = ceil(n*p/100) - 1.
//
// Nearest-rank rather than linear interpolation between neighbours, for a reason
// specific to a distributed limiter rather than out of laziness. Interpolation needs
// division, and three gateway nodes computing the same interpolation in a different
// order must not reserve different amounts against one shared bucket. Selecting an
// actual observed sample also keeps the reserve a number that really happened, which
// is what makes a reserve explicable to the tenant it was applied to.
//
// The cost is a discretisation: for small n the achievable quantiles are coarse, and
// the selected index's expected population coverage is (index+1)/(n+1), which is below
// the requested percentile. Config.SafetyPercent covers that; see its doc.
func quantileIndex(n, percent int) int {
	if n <= 0 {
		return 0
	}
	idx := (n*percent+99)/100 - 1
	if idx < 0 {
		idx = 0
	}
	if idx >= n {
		idx = n - 1
	}
	return idx
}

// Key identifies a prior. Both halves come from the request, which is why Table bounds
// how many distinct ones it will hold.
type Key struct {
	Tenant string
	Model  string
}

// Prior is the bounded sliding-window completion-length estimator for one
// (tenant, model) pair.
//
// Safe for concurrent use. The lock is a plain Mutex rather than an RWMutex: the read
// path is a handful of integer loads, far too short for reader parallelism to repay
// the extra bookkeeping, and every request performs one read and one write so writers
// are not rare.
type Prior struct {
	cfg    Config
	tenant string
	model  string

	mu sync.Mutex

	// ring holds the last len(ring) observations in arrival order; next is where the
	// following one lands and filled is how many slots are valid. uint32 because every
	// observation is clamped to MaxReserve on the way in, which halves the memory
	// against int64 for samples that cannot exceed 2^18.
	ring   []uint32
	next   int
	filled int

	// sortbuf is scratch for the quantile computation, retained so that recomputing
	// does not allocate. It is the second of the two W-element slices the package doc
	// accounts for.
	sortbuf []uint32

	// qtile is the cached windowed quantile in tokens, recomputed on every Observe.
	//
	// Caching here is what keeps the O(W log W) sort off the admission path: the
	// quantile can only change when an observation arrives, and observations arrive on
	// the stream-end path where no client is waiting on the result.
	qtile int
	// wmin and wmax are the extremes of the current window, kept for Stat. Free, since
	// the sorted scratch buffer has them at both ends.
	wmin, wmax int

	// observed is the lifetime observation count, which keeps rising after the window
	// is full. Distinct from filled, and both are reported: filled says how much
	// evidence backs the current number, observed says how long this key has been
	// live.
	observed int64
	lastObs  time.Time
}

// NewPrior builds a standalone prior, for callers and tests that manage a single
// (tenant, model) pair. Most callers want a Table.
func NewPrior(tenant, model string, cfg Config) (*Prior, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	return newPrior(tenant, model, cfg.withDefaults()), nil
}

func newPrior(tenant, model string, cfg Config) *Prior {
	return &Prior{
		cfg:     cfg,
		tenant:  tenant,
		model:   model,
		ring:    make([]uint32, cfg.Window),
		sortbuf: make([]uint32, cfg.Window),
	}
}

// A nil *Prior is a valid value meaning "no history exists for this key".
//
// Every method below tolerates it, because Table.Lookup deliberately returns nil
// rather than creating an entry (see Table) and threading a nil check through every
// caller of a nil-returning lookup is how one of them ends up missing it. Reserve on a
// nil prior returns the cold-start default, which is the conservative answer.

// Tenant returns the tenant this prior belongs to, or "" if the prior is nil.
func (p *Prior) Tenant() string {
	if p == nil {
		return ""
	}
	return p.tenant
}

// Model returns the model this prior belongs to, or "" if the prior is nil.
func (p *Prior) Model() string {
	if p == nil {
		return ""
	}
	return p.model
}

// Observe folds one real completion length into the window, evicting the oldest
// observation when the window is full, and recomputes the cached quantile.
//
// Non-positive observations are ignored rather than recorded as zero. A request that
// failed, was cancelled, or was refused upstream produced no evidence about how long a
// completion is, and folding zeros in would drag the reserve down precisely when a
// provider is unhealthy and requests are dying early — i.e. it would arrange to
// under-reserve at the moment the retry storm arrives.
//
// Observations above MaxReserve are clamped rather than discarded: that something
// enormous happened is real information, its exact magnitude past the clamp is not
// usable. See MaxReserve for why the clamp exists at all.
func (p *Prior) Observe(completionTokens int) {
	if p == nil || completionTokens <= 0 {
		return
	}
	if completionTokens > MaxReserve {
		completionTokens = MaxReserve
	}
	now := p.cfg.Clock.Now()

	p.mu.Lock()
	defer p.mu.Unlock()

	p.ring[p.next] = uint32(completionTokens)
	p.next++
	if p.next == len(p.ring) {
		p.next = 0
	}
	if p.filled < len(p.ring) {
		p.filled++
	}
	p.observed++
	p.lastObs = now
	p.recompute()
}

// ObserveUsage folds a provider-reported usage record into the prior.
//
// CompletionTokens is used as-is because every provider that emits hidden reasoning
// tokens already includes them in that field (see tokens.Usage). A prior fed the
// visible text length instead would under-reserve a reasoning model by more than an
// order of magnitude, which is the single largest mistake available on this path.
func (p *Prior) ObserveUsage(u *tokens.Usage) {
	if p == nil || u == nil {
		return
	}
	p.Observe(u.CompletionTokens)
}

// recompute refreshes the cached quantile from the window. Caller holds p.mu.
func (p *Prior) recompute() {
	n := p.filled
	if n == 0 {
		p.qtile, p.wmin, p.wmax = 0, 0, 0
		return
	}
	buf := p.sortbuf[:n]
	copy(buf, p.ring[:n])
	slices.Sort(buf)
	p.qtile = int(buf[quantileIndex(n, p.cfg.QuantilePercent)])
	p.wmin, p.wmax = int(buf[0]), int(buf[n-1])
}

// Reserve returns the completion tokens to reserve for a request against this prior,
// honouring the client's max_tokens cap (0 meaning unset).
//
// # The order of operations is the substance of this function
//
//  1. the windowed quantile, or ColdReserve if the window is too small or too old
//  2. scale by SafetyPercent
//  3. clamp into [Floor, Ceiling]
//  4. clamp down to max_tokens, if the client set one
//  5. clamp into [1, MaxReserve]
//
// Step 4 comes after step 3, and that ordering is the whole point. max_tokens is a
// hard ceiling the provider enforces, so once it binds, the reserve is an upper bound
// on the completion and nothing above it can be justified — including a Floor meant to
// stop a chatty-tenant prior from wandering toward zero. A client that asks for 10
// tokens should have 10 reserved, not 64. Applying Floor after the cap would break the
// one guarantee this package can make.
//
// # Why min(prior, cap) and not the cap alone
//
// Reserving max_tokens unconditionally is also safe, and it is simpler, and it is what
// a first version should probably do. It is rejected here because it is safe in a way
// that costs most of the limiter's usefulness. Clients set max_tokens as a runaway
// guard, not as a prediction: max_tokens=4096 with an 80-token answer is entirely
// ordinary. Reserving 4096 for it means a tenant with a 100k TPM limit admits about 24
// requests a minute instead of about a thousand — a 40x self-inflicted throttle. The
// settlement path releases the unused reservation, but not until the stream ends, so
// for the whole duration of every request the tenant is capped at a concurrency it
// never agreed to.
//
// So this package deliberately trades "always a hard bound" for "a hard bound when the
// cap binds, a p95 prediction otherwise", and leaves the residual to the settlement
// and reconciliation path that measures it. That trade is stated in the package doc
// under what is guaranteed and what is only bounded, and Reserve.Bounded reports which
// of the two the caller is holding.
func (p *Prior) Reserve(maxTokens int) Reserve {
	if maxTokens < 0 {
		// A negative cap is not a cap. Treating it as one would produce a
		// zero-or-negative reserve, which fits in every bucket.
		maxTokens = 0
	}

	if p == nil {
		// A nil prior has no configuration to read, so it falls back to the package
		// default rather than to zero. Table.Reserve does not route through here for a
		// missing key precisely because it *does* have a configured ColdReserve; see
		// its comment.
		return applyCap(Reserve{Tokens: DefaultConfig().ColdReserve, Basis: BasisCold}, maxTokens)
	}

	now := p.cfg.Clock.Now()

	p.mu.Lock()
	q, n, last := p.qtile, p.filled, p.lastObs
	p.mu.Unlock()

	switch {
	case n < p.cfg.MinSamples:
		return applyCap(Reserve{Tokens: p.cfg.ColdReserve, Basis: BasisCold, Samples: n}, maxTokens)
	case p.cfg.MaxAge > 0 && now.Sub(last) > p.cfg.MaxAge:
		return applyCap(Reserve{Tokens: p.cfg.ColdReserve, Basis: BasisStale, Samples: n}, maxTokens)
	}

	// int64 for the scaling multiply: q is bounded by MaxReserve and SafetyPercent by
	// nothing in particular, and a silently negative reserve from an overflow would be
	// an admission bypass, because a negative estimate fits in any bucket.
	v := int(int64(q) * int64(p.cfg.SafetyPercent) / 100)
	if v < p.cfg.Floor {
		v = p.cfg.Floor
	}
	if v > p.cfg.Ceiling {
		v = p.cfg.Ceiling
	}
	return applyCap(Reserve{Tokens: v, Basis: BasisPrior, Samples: n, Quantile: q}, maxTokens)
}

// applyCap performs steps 4 and 5 of the order documented on Prior.Reserve, and is the
// single place that decides whether a reserve is a hard bound.
//
// Bounded is computed against the caller's original maxTokens rather than against the
// MaxReserve-clamped version, so a client that sends max_tokens=10^9 gets
// Bounded=false: the reserve was clamped below the cap, so the cap is not a bound on
// anything this package returned. Claiming otherwise would be the one lie this package
// exists not to tell.
func applyCap(r Reserve, maxTokens int) Reserve {
	r.MaxTokens = maxTokens
	if maxTokens > 0 {
		eff := maxTokens
		if eff > MaxReserve {
			eff = MaxReserve
		}
		if eff < r.Tokens {
			r.Tokens = eff
		}
		if r.Tokens >= maxTokens {
			r.Bounded = true
			r.Basis = BasisCap
		}
	}
	if r.Tokens < 1 {
		r.Tokens = 1
	}
	if r.Tokens > MaxReserve {
		r.Tokens = MaxReserve
	}
	return r
}

// Stat is a point-in-time view of one prior, for the metrics scrape and for an
// operator asking why a reserve is what it is.
type Stat struct {
	Tenant string
	Model  string
	// Samples is how many observations are in the window right now (at most
	// Config.Window).
	Samples int
	// Observed is the lifetime observation count, which keeps rising after the window
	// fills. Samples says how much evidence backs the current number; Observed says
	// how long this key has been live, and the two diverging is how you see that a key
	// is being windowed rather than warming up.
	Observed int64
	// Quantile is the raw windowed quantile in tokens, before scaling and clamping.
	Quantile int
	// Min and Max are the extremes of the current window. The gap between Quantile and
	// Max is the tail this package is deliberately not reserving for.
	Min, Max int
	// LastObserved is when the newest observation arrived; zero if none.
	LastObserved time.Time
	// Reserve is what Reserve(0) would return right now — the uncapped reserve, since
	// a cap is a property of a request rather than of the prior.
	Reserve Reserve
}

// Snapshot returns the prior's current state. Allocates nothing beyond the returned
// value; intended for a metrics scrape rather than the request path.
func (p *Prior) Snapshot() Stat {
	if p == nil {
		return Stat{}
	}
	p.mu.Lock()
	st := Stat{
		Tenant:       p.tenant,
		Model:        p.model,
		Samples:      p.filled,
		Observed:     p.observed,
		Quantile:     p.qtile,
		Min:          p.wmin,
		Max:          p.wmax,
		LastObserved: p.lastObs,
	}
	p.mu.Unlock()
	st.Reserve = p.Reserve(0)
	return st
}

// Table is the bounded, concurrency-safe collection of per-(tenant, model) priors.
//
// # Lookup never allocates; only Observe does
//
// The split between Reserve/Lookup (read-only) and Observe (may allocate) is a
// security decision rather than an aesthetic one, and it is the reason this type does
// not offer a get-or-create.
//
// Both halves of the key come from the request. A get-or-create on the admission path
// would let a client allocate a prior per request by varying the model string, and
// since admission happens before the request costs anybody anything, that is a
// memory-growth primitive with no price attached. Observe runs on the stream-end path,
// after a request has actually completed upstream — the client has paid real tokens for
// the privilege of creating an entry, and MaxKeys bounds it even then.
//
// # Eviction, and what it does and does not cost
//
// The table is an LRU over MaxKeys entries, and recency is driven by Observe rather than
// by Reserve. That choice buys a cheap admission path — refreshing recency there would
// take the table's write lock on every request, serialising every tenant's admission
// behind one mutex to maintain an ordering that is only ever read when the table is
// full — and it costs one case, which is worth naming rather than glossing:
//
// A tenant being read but not observed can be evicted while still active. Concretely: a
// tenant whose requests are all being REJECTED calls Reserve every time and Observe
// never, so its prior ages out of the LRU and is eventually evicted. When its traffic
// recovers it starts from the cold default. That degradation is in the conservative
// direction and it resolves after MinSamples completions, so it is accepted; a design
// that refreshed on read would trade a permanent per-request lock acquisition for it.
//
// Eviction degrades a tenant to the cold-start default, which is conservative — it
// costs that tenant throughput, and it does not produce a wrong reserve. The
// adversarial case is worth naming rather than leaving implicit: a client that varies
// the model string across many completed requests can churn the table and evict
// legitimate tenants' priors, degrading them to the default. The damage is a
// throughput regression rather than an accounting failure, and the attack costs the
// attacker a real completed request per eviction. A caller that wants to close it
// should validate model names against the set it actually routes to, upstream of here;
// this package cannot, because it does not know that set. What this package does not
// do is bound entries per tenant, so one tenant with MaxKeys distinct model names can
// evict every other tenant. That is a real limitation and it is the reason the model
// allowlist belongs upstream.
type Table struct {
	cfg Config

	// One mutex, not an RWMutex and not sharded. The critical section is a map lookup
	// plus a list splice; per-prior window updates happen outside it. An RWMutex would
	// not help because every request performs one read and one write here, so writers
	// are not rare. Sharding would help under extreme concurrency but the LRU order is
	// global, and per-shard LRUs evict by shard occupancy rather than by recency, which
	// would silently make eviction unfair across tenants.
	mu      sync.Mutex
	entries map[Key]*list.Element // value type is *Prior
	lru     *list.List            // front is most recently observed
	evicted int64
}

// New builds a prior table. It validates cfg so that a misconfiguration fails at
// startup rather than at the first request that needs a reserve.
func New(cfg Config) (*Table, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	cfg = cfg.withDefaults()
	return &Table{
		cfg:     cfg,
		entries: make(map[Key]*list.Element, min(cfg.MaxKeys, 1024)),
		lru:     list.New(),
	}, nil
}

// Config returns the effective configuration, including the defaulted clock.
func (t *Table) Config() Config { return t.cfg }

// Lookup returns the prior for a (tenant, model) pair, or nil if none exists. It never
// allocates an entry; see Table's doc for why that is load-bearing. A nil result is a
// valid receiver for every Prior method.
func (t *Table) Lookup(tenant, model string) *Prior {
	t.mu.Lock()
	el := t.entries[Key{Tenant: tenant, Model: model}]
	t.mu.Unlock()
	if el == nil {
		return nil
	}
	return el.Value.(*Prior)
}

// Reserve returns the completion reserve for one request. maxTokens is the client's
// cap, 0 if unset.
//
// This is the admission-path entry point. It performs one bounded critical section on
// the table and one on the prior, allocates nothing, and never creates an entry, so a
// client cannot grow this table by sending requests that are then rejected.
func (t *Table) Reserve(tenant, model string, maxTokens int) Reserve {
	pr := t.Lookup(tenant, model)
	if pr == nil {
		// Not Prior.Reserve on a nil receiver: that path cannot see this table's
		// configured ColdReserve, and silently reserving the package default when the
		// operator configured something else would make the cold-start behaviour
		// depend on whether the key happened to exist.
		return applyCap(Reserve{Tokens: t.cfg.ColdReserve, Basis: BasisCold}, maxTokens)
	}
	return pr.Reserve(maxTokens)
}

// ReserveFor is Reserve with the cap read from the request, honouring both the
// max_tokens and max_completion_tokens spellings (see tokens.ChatRequest).
//
// model is passed separately from req.Model because a gateway in front of this limiter
// may route aliases: the client asks for "fast-chat" and the prior that matters is the
// one for whatever upstream model was actually chosen. Keying on the alias would pool
// the completion-length distributions of every model the alias can route to, which is
// the bimodal-mixture problem in the package doc, self-inflicted.
func (t *Table) ReserveFor(tenant, model string, req *tokens.ChatRequest) Reserve {
	return t.Reserve(tenant, model, req.EffectiveMaxTokens())
}

// EstimateRequest is the one call admission needs: the prompt side from internal/tokens
// and the completion side from this tenant's prior, kept separate so that a caller
// investigating a rejection can see which half was responsible.
//
// tokens.EstimateRequest.Total() folds them, propagating untrustworthiness from either
// side — an uncounted image on the prompt side or a cold prior on the completion side
// both make the total a number to treat with suspicion, and the caller gets to see
// which.
func (t *Table) EstimateRequest(tenant, model string, req *tokens.ChatRequest) tokens.EstimateRequest {
	return tokens.EstimateRequest{
		Prompt:     tokens.EstimatePrompt(req, model),
		Completion: t.ReserveFor(tenant, model, req).Estimate(),
	}
}

// Observe folds a real completion length into the prior for a (tenant, model) pair,
// creating the entry if necessary and evicting the least-recently-observed entry if
// the table is full.
//
// Called from the stream-end path. Non-positive lengths are ignored; see Prior.Observe.
func (t *Table) Observe(tenant, model string, completionTokens int) {
	if completionTokens <= 0 {
		return
	}
	key := Key{Tenant: tenant, Model: model}

	t.mu.Lock()
	el, ok := t.entries[key]
	if ok {
		t.lru.MoveToFront(el)
	} else {
		if len(t.entries) >= t.cfg.MaxKeys {
			t.evictOldestLocked()
		}
		el = t.lru.PushFront(newPrior(tenant, model, t.cfg))
		t.entries[key] = el
	}
	pr := el.Value.(*Prior)
	t.mu.Unlock()

	// Deliberately outside the table lock. The prior has its own mutex, and holding
	// the table's lock across a window update — which sorts Window elements — would
	// serialise every tenant's accounting behind one map for the duration of a sort.
	//
	// The consequence, since it is a real one: pr can be evicted between the unlock
	// and this call, in which case the observation lands in an orphan that is then
	// garbage collected. It is a lost observation, not a corrupted one, and it takes
	// MaxKeys concurrent observations of distinct new keys to arrange.
	pr.Observe(completionTokens)
}

// ObserveUsage is Observe with a provider usage record. See Prior.ObserveUsage for why
// CompletionTokens is used as-is.
func (t *Table) ObserveUsage(tenant, model string, u *tokens.Usage) {
	if u == nil {
		return
	}
	t.Observe(tenant, model, u.CompletionTokens)
}

// evictOldestLocked removes the least-recently-observed entry. Caller holds t.mu.
func (t *Table) evictOldestLocked() {
	el := t.lru.Back()
	if el == nil {
		return
	}
	pr := el.Value.(*Prior)
	t.lru.Remove(el)
	delete(t.entries, Key{Tenant: pr.tenant, Model: pr.model})
	t.evicted++
}

// Len returns the number of tracked (tenant, model) pairs.
func (t *Table) Len() int {
	t.mu.Lock()
	n := len(t.entries)
	t.mu.Unlock()
	return n
}

// Evicted returns how many entries have been evicted because the table was at MaxKeys.
//
// It is exposed because saturation is invisible from the reserve values alone: an
// evicted tenant looks exactly like a new one, and a fleet quietly serving most of its
// traffic on the cold-start default is a throughput problem nobody would find without
// this counter.
func (t *Table) Evicted() int64 {
	t.mu.Lock()
	n := t.evicted
	t.mu.Unlock()
	return n
}

// Snapshot returns a stat per tracked prior, in no particular order. Allocates;
// intended for the metrics scrape and an admin surface, not the request path.
func (t *Table) Snapshot() []Stat {
	t.mu.Lock()
	priors := make([]*Prior, 0, len(t.entries))
	for _, el := range t.entries {
		priors = append(priors, el.Value.(*Prior))
	}
	t.mu.Unlock()

	// Snapshot each prior outside the table lock, for the same reason Observe updates
	// outside it.
	out := make([]Stat, 0, len(priors))
	for _, pr := range priors {
		out = append(out, pr.Snapshot())
	}
	return out
}
