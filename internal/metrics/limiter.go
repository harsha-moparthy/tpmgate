package metrics

import (
	"sync"
	"sync/atomic"
	"time"
)

// Decision is the outcome of an admission attempt, as a metric label value.
//
// It is a named type over a closed set of constants rather than a bare string so
// that a call site cannot invent a ninth outcome, and so that the set of things
// that can happen to a request is written down in one place. The set mirrors what
// the enforcement path can actually return, including the outcomes that are not
// the limiter's own decision (a queue timeout, a Redis error), because an
// operator dividing rejects by total needs the denominator to be complete.
type Decision string

// The outcomes an admission attempt can have.
//
// The distinctions here are the ones that change what an operator does:
//
//   - Reject means the tenant is over its limit right now and a retry may
//     succeed. Infeasible means the request is larger than the bucket's entire
//     capacity and no amount of waiting will help — the client must shrink the
//     request or the limit must change. Collapsing the two would hide a
//     permanently broken caller inside normal throttling.
//   - Duplicate means the request id already held a reservation, i.e. a retry
//     arrived for a request that was already admitted. It is a success from the
//     client's point of view but it is not a new admission, so it is neither.
//   - Queued, QueueTimeout and QueueFull are three distinct fates of a request
//     that did not fit immediately. A rise in QueueFull is a capacity problem; a
//     rise in QueueTimeout with a stable QueueFull is a latency problem.
//   - Error means the limiter could not decide (Redis unreachable, a malformed
//     reply). It is counted as its own outcome and never folded into Reject,
//     because "we throttled you" and "we do not know" require different
//     responses and a fail-open configuration makes them opposite in effect.
const (
	DecisionAdmit        Decision = "admit"
	DecisionReject       Decision = "reject"
	DecisionInfeasible   Decision = "infeasible"
	DecisionDuplicate    Decision = "duplicate"
	DecisionQueued       Decision = "queued"
	DecisionQueueTimeout Decision = "queue_timeout"
	DecisionQueueFull    Decision = "queue_full"
	DecisionError        Decision = "error"
)

// TokenKind labels the token counters.
type TokenKind string

// The token flows worth counting separately.
//
// Reserved and Actual are the two halves of the estimate/settle cycle: the sum
// of Over minus the sum of Under is the accumulated bias of the estimator, and
// the sum of Under is the raw material for this project's over-admission bound.
// Swept counts tokens reclaimed from reservations whose holder died, which is a
// different thing from tokens returned by a normal settlement even though both
// increase headroom — conflating them would make a crash loop look like a
// pessimistic estimator.
const (
	TokensReserved TokenKind = "reserved"
	TokensActual   TokenKind = "actual"
	TokensOver     TokenKind = "over"
	TokensUnder    TokenKind = "under"
	TokensSwept    TokenKind = "swept"
)

// PoolEvent labels the connection-pool counter.
//
// These mirror resp.Stats. Poisoned is the one to watch: a nonzero rate means
// connections are being discarded because their stream position became unknown,
// which is the failure the resp package is built to make safe. The counter
// existing is how "safe" is distinguished from "not happening".
type PoolEvent string

// Connection pool events.
const (
	PoolDial     PoolEvent = "dials"
	PoolReuse    PoolEvent = "reuses"
	PoolPoisoned PoolEvent = "poisoned"
	PoolRecycled PoolEvent = "recycled"
	PoolWait     PoolEvent = "waits"
)

// RedisOp names the Redis interaction being measured.
//
// The values are the four Lua scripts plus the non-script commands the limiter
// issues. They come from this codebase, not from a request, so they are bounded
// by construction — but they are still collapsed through a closed set for the
// same reason as everything else here: the guarantee is worth more when it holds
// for every label on the family rather than for the ones someone remembered.
type RedisOp string

// Redis operations.
const (
	OpAdmit      RedisOp = "admit"
	OpReconcile  RedisOp = "reconcile"
	OpSweep      RedisOp = "sweep"
	OpInspect    RedisOp = "inspect"
	OpScriptLoad RedisOp = "script_load"
	OpPing       RedisOp = "ping"
)

// RedisErrorKind classifies a Redis failure.
//
// Deliberately NOT the error message, and deliberately not the raw error prefix
// from the server either. The prefix ("NOSCRIPT", "WRONGTYPE", ...) is chosen by
// the server, and a confused or compromised server can emit arbitrary prefixes —
// which would make the label's cardinality a property of something outside this
// process. The threat is milder than a client-supplied label but the mechanism is
// identical, so the same closed-set treatment applies.
type RedisErrorKind string

// Redis failure classes. Protocol, IO and Timeout are the three that poison a
// connection (see the resp package): they are separated because a timeout under
// load is a capacity story, while a protocol error is a bug or a wrong server.
const (
	ErrKindTimeout   RedisErrorKind = "timeout"
	ErrKindProtocol  RedisErrorKind = "protocol"
	ErrKindIO        RedisErrorKind = "io"
	ErrKindPool      RedisErrorKind = "pool"
	ErrKindNoScript  RedisErrorKind = "noscript"
	ErrKindLoading   RedisErrorKind = "loading"
	ErrKindReadOnly  RedisErrorKind = "readonly"
	ErrKindOOM       RedisErrorKind = "oom"
	ErrKindWrongType RedisErrorKind = "wrongtype"
	ErrKindReply     RedisErrorKind = "reply"
)

// UnknownLabel is the value every unrecognised label collapses to.
//
// One shared constant rather than per-family sentinels, so a dashboard query for
// "everything we could not classify" is one expression.
const UnknownLabel = "unknown"

// OtherLabel is used for enum-valued labels whose value was not in the closed
// set. It is distinct from UnknownLabel so that "a tenant we do not know" and
// "an outcome this build does not know about" do not look like the same event on
// a graph: the first is routine, the second means code and metric set disagree.
const OtherLabel = "other"

var (
	validDecisions = map[Decision]struct{}{
		DecisionAdmit: {}, DecisionReject: {}, DecisionInfeasible: {},
		DecisionDuplicate: {}, DecisionQueued: {}, DecisionQueueTimeout: {},
		DecisionQueueFull: {}, DecisionError: {},
	}
	validTokenKinds = map[TokenKind]struct{}{
		TokensReserved: {}, TokensActual: {}, TokensOver: {},
		TokensUnder: {}, TokensSwept: {},
	}
	validPoolEvents = map[PoolEvent]struct{}{
		PoolDial: {}, PoolReuse: {}, PoolPoisoned: {},
		PoolRecycled: {}, PoolWait: {},
	}
	validRedisOps = map[RedisOp]struct{}{
		OpAdmit: {}, OpReconcile: {}, OpSweep: {},
		OpInspect: {}, OpScriptLoad: {}, OpPing: {},
	}
	validErrorKinds = map[RedisErrorKind]struct{}{
		ErrKindTimeout: {}, ErrKindProtocol: {}, ErrKindIO: {}, ErrKindPool: {},
		ErrKindNoScript: {}, ErrKindLoading: {}, ErrKindReadOnly: {},
		ErrKindOOM: {}, ErrKindWrongType: {}, ErrKindReply: {},
	}
)

// Bucket layouts, defined here rather than inline so that the reasoning for each
// one is written next to it.
var (
	// DecisionLatencyBuckets covers the limiter's own decision path: sub-100us
	// when the answer is local (infeasible, a cached rejection) and one Redis
	// round trip otherwise.
	//
	// The resolution is densest below 5ms because that is where the distribution
	// actually sits, and a coarse layout there would make an interpolated p99 a
	// property of the bucket edges. The top bound is 1s: a decision slower than
	// that has already failed the request in every practical configuration, so
	// finer resolution above it would describe an outage in more detail without
	// changing what anyone does about it.
	DecisionLatencyBuckets = []float64{
		0.0001, 0.00025, 0.0005, 0.001, 0.0025, 0.005,
		0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1,
	}

	// QueueWaitBuckets covers time spent waiting for headroom, which is a
	// different scale entirely from the decision itself: a queued request waits
	// for a token bucket to refill, so the natural unit is milliseconds to tens
	// of seconds rather than microseconds.
	//
	// The top bound is 30s because a wait beyond that exceeds any sane client
	// timeout — the request is gone and only the shape of the tail below the
	// timeout carries information.
	QueueWaitBuckets = []float64{
		0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5,
		1, 2, 5, 10, 20, 30,
	}

	// EstimatorErrorBuckets holds actual/estimate ratios.
	//
	// The layout is asymmetric and dense around 1.0 on purpose. The question this
	// metric answers is "is the estimator biased, and in which direction", and
	// the answer lives in the difference between 0.9 and 1.1 — a log-spaced
	// layout would put both in the same bucket and report nothing. Ratios above
	// 2 all mean the same thing operationally (the estimate was badly low, the
	// bucket was overdrawn), so they get coarse buckets.
	//
	// Ratio, not difference: a 500-token error on a 500-token estimate and on a
	// 50,000-token estimate are the same absolute number and completely
	// different problems.
	EstimatorErrorBuckets = []float64{
		0.1, 0.25, 0.5, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5, 2, 3, 5, 10,
	}
)

// Limiter is the limiter's metric set, defined in one place so that a metric's
// name, help text, labels and bucket layout are decided once rather than
// scattered across the code that records them.
//
// Every vector is pre-resolved at construction, so recording an observation on
// the admission path is an atomic add on a pointer looked up at startup — not a
// map lookup keyed by a freshly-built label string.
//
// # Label cardinality, and why the vectors are not the public API
//
// Cardinality is the way a metrics layer takes down the process it is measuring:
// every distinct label combination is a permanently retained series, so a label
// whose values come from client input is an unbounded memory leak. In the
// sibling gateway project this was a real finding, not a hypothetical: a model
// name taken straight from a request body reached a metric label, which meant any
// authenticated caller could exhaust memory by sending a fresh random name per
// request, with a 404 as the only visible symptom.
//
// The same hazard exists here and is worse, because the tenant identifier is the
// primary label on almost every family in this set and it arrives with the
// request. So the fix is structural rather than advisory: the vectors are
// unexported, and every path that can write a tenant label goes through a
// recording method that runs the value through tenantLabel first. A call site
// cannot reintroduce the leak by forgetting, because a call site cannot reach the
// vector. That is the whole reason this type has methods instead of public
// fields.
//
// The rules for this set:
//
//   - tenant: collapsed to UnknownLabel unless registered via RegisterTenants.
//   - decision, kind, event, op: closed enums, collapsed to OtherLabel.
//   - Never a request id, never an error string, never a Redis error prefix.
type Limiter struct {
	reg *Registry

	// tenants is the allowlist, held as a copy-on-write map behind an atomic
	// pointer. Reads happen on every recorded observation and writes happen on
	// configuration load, so a RWMutex would put a shared cache line in the path
	// of every admission for the sake of a write that happens at startup.
	tenants atomic.Pointer[map[string]struct{}]
	// regMu serialises the read-modify-write in RegisterTenants. Without it two
	// concurrent registrations can each copy the same base map and the second
	// store silently discards the first one's tenants.
	regMu sync.Mutex

	decisions      *CounterVec
	tokens         *CounterVec
	outstanding    *GaugeVec
	available      *GaugeVec
	decisionLat    *HistogramVec
	queueWait      *HistogramVec
	queueDepth     *GaugeVec
	estimatorError *HistogramVec
	redisErrors    *CounterVec
	redisLatency   *HistogramVec
	poolEvents     *CounterVec
	sweeperRuns    *CounterVec
	sweeperTokens  *CounterVec
}

// NewLimiter builds the limiter metric set on a fresh registry.
func NewLimiter() *Limiter { return NewLimiterOn(NewRegistry()) }

// NewLimiterOn builds the metric set on an existing registry, for a process that
// exposes other metrics on the same endpoint.
func NewLimiterOn(r *Registry) *Limiter {
	l := &Limiter{
		reg: r,

		decisions: r.Counter("tpmgate_decisions_total",
			"Admission outcomes by tenant and decision. The decision label is a closed "+
				"set; reject means over-limit and retryable, infeasible means larger than "+
				"the bucket can ever hold, error means the limiter could not decide."),
		tokens: r.Counter("tpmgate_tokens_total",
			"Tokens by tenant and flow. reserved is what estimates claimed, actual is what "+
				"requests reported, over and under are the settlement corrections in each "+
				"direction, swept is reclaimed from reservations whose holder never settled."),
		outstanding: r.Gauge("tpmgate_reservations_outstanding",
			"Reservations currently held and not yet settled, per tenant. A value that "+
				"stays high while traffic is idle means settlements are being lost and the "+
				"sweeper is doing the work reconciliation should have done."),
		available: r.Gauge("tpmgate_bucket_available_tokens",
			"Tokens available in the tenant's bucket, refill applied, net of outstanding "+
				"reservations. Published from the read-only inspect path so that scraping "+
				"cannot advance the bucket's clock."),

		decisionLat: r.Histogram("tpmgate_decision_latency_seconds",
			"Time to reach an admission decision, by decision. Labelled by decision and "+
				"not by tenant: the shape differs sharply between a local infeasible check "+
				"and a Redis round trip, and mixing them makes both unreadable. NOTE: "+
				"quantiles from this histogram are interpolated and bucket-bounded; the "+
				"exact figures this project reports come from cmd/tpmbench.",
			DecisionLatencyBuckets),
		queueWait: r.Histogram("tpmgate_queue_wait_seconds",
			"Time a queued request waited before being admitted, timing out, or being "+
				"dropped. Per tenant, because a queue that is fair overall can still be "+
				"starving one tenant.", QueueWaitBuckets),
		queueDepth: r.Gauge("tpmgate_queue_depth",
			"Requests currently waiting for headroom, per tenant."),

		estimatorError: r.Histogram("tpmgate_estimator_error_ratio",
			"Actual tokens divided by estimated tokens, per settled request. 1.0 is a "+
				"perfect estimate, above 1.0 means the estimate was low and the bucket was "+
				"overdrawn. Unlabelled: this is a property of the estimator, not of a tenant.",
			EstimatorErrorBuckets),

		redisErrors: r.Counter("tpmgate_redis_errors_total",
			"Redis failures by operation and failure class. The class is a closed set, "+
				"never the server's error text."),
		redisLatency: r.Histogram("tpmgate_redis_latency_seconds",
			"Redis round-trip time by operation, measured around the call including the "+
				"wait for a pooled connection, because a borrower blocked on a saturated "+
				"pool is latency the request actually experienced.",
			DefaultLatencyBucketsSeconds),

		poolEvents: r.Counter("tpmgate_pool_events_total",
			"Connection pool events. A nonzero poisoned rate means connections were "+
				"discarded because their stream position became unknown, which is the "+
				"desynchronization the resp package exists to contain."),

		sweeperRuns: r.Counter("tpmgate_sweeper_runs_total",
			"Background sweeper passes."),
		sweeperTokens: r.Counter("tpmgate_sweeper_reclaimed_total",
			"Reservations reclaimed by the background sweeper because their holder never "+
				"settled. Counted in reservations, not tokens; the tokens are in "+
				"tpmgate_tokens_total{kind=\"swept\"}."),
	}
	empty := make(map[string]struct{})
	l.tenants.Store(&empty)
	return l
}

// Registry returns the underlying registry, for the /metrics handler.
func (l *Limiter) Registry() *Registry { return l.reg }

// RegisterTenants declares tenant identifiers that may appear as label values.
//
// Call it at startup from the configured tenant list, and again after a
// configuration reload. Registration is additive: a tenant removed from the
// config keeps its existing series, because deleting a series that a dashboard
// is still querying turns a graph into a gap, and the set of configured tenants
// is bounded anyway.
//
// Empty identifiers are dropped rather than registered, so that a blank tenant
// field cannot become a legitimate-looking label value.
func (l *Limiter) RegisterTenants(ids ...string) {
	l.regMu.Lock()
	defer l.regMu.Unlock()
	cur := *l.tenants.Load()
	next := make(map[string]struct{}, len(cur)+len(ids))
	for k := range cur {
		next[k] = struct{}{}
	}
	for _, id := range ids {
		if id == "" {
			continue
		}
		next[id] = struct{}{}
	}
	l.tenants.Store(&next)
}

// KnownTenant reports whether id would survive as a label value.
func (l *Limiter) KnownTenant(id string) bool {
	_, ok := (*l.tenants.Load())[id]
	return ok
}

// tenantLabel collapses an unregistered tenant identifier to UnknownLabel.
//
// This is the enforcement point for the cardinality rule, and it is inside the
// recording helpers rather than at the call sites for a specific reason: a rule
// that every caller must remember is a rule that holds until someone adds a
// twelfth call site. Here, forgetting is not possible — the vectors are
// unexported, so the only way to record is through a method that already did
// this.
//
// An empty allowlist collapses EVERY tenant, which looks unhelpful and is
// deliberate. The alternative — pass values through until someone registers
// something — means the one deployment that forgot to wire RegisterTenants is
// exactly the deployment without the protection, i.e. the safety property is
// absent precisely where it was needed. A dashboard that reads tenant="unknown"
// everywhere is a bug report someone files on day one; an unbounded label is an
// out-of-memory kill at 3am with no obvious cause.
func (l *Limiter) tenantLabel(id string) string {
	if _, ok := (*l.tenants.Load())[id]; ok {
		return id
	}
	return UnknownLabel
}

func decisionLabel(d Decision) string {
	if _, ok := validDecisions[d]; ok {
		return string(d)
	}
	return OtherLabel
}

// RecordDecision counts an admission outcome and records how long reaching it
// took.
//
// Latency and outcome are recorded together because they are one event, and a
// path that increments the counter without the histogram produces a rate whose
// latency is silently sampled from the other paths only. A negative duration is
// dropped from the histogram (it can only come from a mismeasurement) while the
// counter still increments: losing a latency sample is better than poisoning the
// distribution, and losing the count would understate the rejection rate.
//
// Use CountDecision for an outcome whose latency is not meaningful or is already
// captured elsewhere.
func (l *Limiter) RecordDecision(tenant string, d Decision, latency time.Duration) {
	dl := decisionLabel(d)
	l.decisions.With(Labels{"tenant": l.tenantLabel(tenant), "decision": dl}).Inc()
	if latency >= 0 {
		l.decisionLat.With(Labels{"decision": dl}).Observe(latency.Seconds())
	}
}

// CountDecision counts an outcome without a latency observation.
//
// This exists for outcomes recorded by something other than the decision path —
// a queue timeout, for instance, whose meaningful duration is the queue wait and
// is already in tpmgate_queue_wait_seconds. Passing a zero duration to
// RecordDecision instead would put a fabricated sub-100us sample into the
// decision-latency histogram and drag its low buckets down.
func (l *Limiter) CountDecision(tenant string, d Decision) {
	l.decisions.With(Labels{"tenant": l.tenantLabel(tenant), "decision": decisionLabel(d)}).Inc()
}

// AddTokens adds to a tenant's token counter for the given flow. A negative n is
// dropped by Counter.Add rather than panicking.
func (l *Limiter) AddTokens(tenant string, kind TokenKind, n float64) {
	k := string(kind)
	if _, ok := validTokenKinds[kind]; !ok {
		k = OtherLabel
	}
	l.tokens.With(Labels{"tenant": l.tenantLabel(tenant), "kind": k}).Add(n)
}

// SetOutstanding publishes the number of unsettled reservations for a tenant.
func (l *Limiter) SetOutstanding(tenant string, n float64) {
	l.outstanding.With(Labels{"tenant": l.tenantLabel(tenant)}).Set(n)
}

// SetAvailableTokens publishes a tenant's current headroom.
//
// Set, not Add: headroom is authoritative on the Redis side, where a Lua script
// computes it from the server clock. Accumulating deltas locally would let this
// gauge drift away from the value the limiter actually enforces, and a monitor
// that disagrees with the enforcer is worse than no monitor — it makes the
// enforcer look broken.
func (l *Limiter) SetAvailableTokens(tenant string, n float64) {
	l.available.With(Labels{"tenant": l.tenantLabel(tenant)}).Set(n)
}

// ObserveQueueWait records how long a request waited for headroom.
func (l *Limiter) ObserveQueueWait(tenant string, d time.Duration) {
	if d < 0 {
		return
	}
	l.queueWait.With(Labels{"tenant": l.tenantLabel(tenant)}).Observe(d.Seconds())
}

// SetQueueDepth publishes the number of requests waiting for a tenant.
func (l *Limiter) SetQueueDepth(tenant string, n float64) {
	l.queueDepth.With(Labels{"tenant": l.tenantLabel(tenant)}).Set(n)
}

// ObserveEstimatorError records actual/estimate for one settled request.
//
// A zero or negative estimate is dropped instead of being recorded as +Inf or
// NaN. Division by zero in Go yields infinity silently, and an +Inf observation
// would land in the histogram's overflow bucket where it inflates the count and
// makes the sum useless forever — a permanent corruption of the metric caused by
// one request with no estimate. A non-billable request (actual == 0) is also
// dropped: a ratio of zero is not an estimator error, it is an absent
// measurement.
func (l *Limiter) ObserveEstimatorError(estimated, actual float64) {
	if estimated <= 0 || actual <= 0 {
		return
	}
	l.estimatorError.With(nil).Observe(actual / estimated)
}

func opLabel(op RedisOp) string {
	if _, ok := validRedisOps[op]; ok {
		return string(op)
	}
	return OtherLabel
}

// RecordRedisError counts a Redis failure by operation and class.
func (l *Limiter) RecordRedisError(op RedisOp, kind RedisErrorKind) {
	k := string(kind)
	if _, ok := validErrorKinds[kind]; !ok {
		k = OtherLabel
	}
	l.redisErrors.With(Labels{"op": opLabel(op), "kind": k}).Inc()
}

// ObserveRedisLatency records a Redis round trip.
func (l *Limiter) ObserveRedisLatency(op RedisOp, d time.Duration) {
	if d < 0 {
		return
	}
	l.redisLatency.With(Labels{"op": opLabel(op)}).Observe(d.Seconds())
}

// RecordPoolEvent counts one connection-pool event.
func (l *Limiter) RecordPoolEvent(e PoolEvent) {
	l.AddPoolEvents(e, 1)
}

// AddPoolEvents adds n to a pool event counter.
//
// The delta form exists because resp.Pool keeps its own atomic counters and the
// natural way to publish them is to diff the snapshot against the previous one,
// rather than to thread a metrics handle through the pool's hot path. Passing
// absolute totals to a counter would be the bug here: a Counter only ever adds,
// so feeding it a running total makes the exported value the sum of every
// snapshot ever taken.
func (l *Limiter) AddPoolEvents(e PoolEvent, n float64) {
	ev := string(e)
	if _, ok := validPoolEvents[e]; !ok {
		ev = OtherLabel
	}
	l.poolEvents.With(Labels{"event": ev}).Add(n)
}

// RecordSweep counts one sweeper pass and the reservations it reclaimed.
//
// The pass is counted even when it reclaims nothing, because "the sweeper is
// running and finding nothing" and "the sweeper has stopped running" are the two
// hypotheses an operator needs to distinguish when outstanding reservations are
// climbing, and only the runs counter separates them.
func (l *Limiter) RecordSweep(reclaimed float64) {
	l.sweeperRuns.With(nil).Inc()
	if reclaimed > 0 {
		l.sweeperTokens.With(nil).Add(reclaimed)
	}
}

// ObserveSeconds is a small helper so callers pass a Duration and the metric
// stays in the seconds unit Prometheus conventions require.
//
// Recording milliseconds into a metric named _seconds is a classic and
// surprisingly durable bug: every dashboard and alert threshold silently becomes
// wrong by 1000x, and nothing fails. Funnelling durations through one helper is
// how this codebase avoids having that conversion written out in a dozen places.
func ObserveSeconds(h *Histogram, d time.Duration) {
	if h == nil {
		return
	}
	h.Observe(d.Seconds())
}

// ObserveMicroseconds records a microsecond count into a seconds-valued
// histogram.
//
// This one is specific to this project and earns its place: the Lua scripts
// work entirely in microseconds because Lua 5.1 has no integer type and
// microsecond integers are the largest unit that stays exact under 2^53 (see
// the rscript package doc). So every duration that crosses the Redis boundary
// arrives as an int64 count of microseconds, and every one of those is a
// division by 1e6 waiting to be written as a division by 1e3. One helper, one
// place to be wrong, one test.
func ObserveMicroseconds(h *Histogram, us int64) {
	if h == nil || us < 0 {
		return
	}
	h.Observe(float64(us) / 1e6)
}
