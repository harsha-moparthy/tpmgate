// Package wfq is the waiting room: it holds requests that were rejected for lack
// of tokens but could succeed shortly, and decides the order in which they retry.
//
// # Why a waiting room at all
//
// Without one, a request that arrives a moment before its tenant's bucket refills
// is rejected, and the client's only recourse is to retry — which means the client
// implements the waiting, badly. Clients retry on fixed intervals, or immediately,
// or not at all; the aggregate is a thundering herd against a limiter that is
// already at its limit. Holding the request server-side for a bounded time converts
// that into one orderly queue, and — this is the part that makes it worth building
// rather than buying — lets the ORDER be chosen rather than left to whoever's retry
// timer fires first.
//
// # The two failure modes, which pull in opposite directions
//
// A naive FIFO waiting room has a specific pathology. A request needing 50,000
// tokens sits at the head; it cannot be admitted yet. Behind it, twenty requests
// needing 100 tokens each could be admitted right now. FIFO makes all twenty wait
// for the one — HEAD-OF-LINE BLOCKING — and the small requests' latency becomes a
// function of the largest request in the system rather than of their own size.
//
// The obvious fix is to always admit the smallest request that fits. That is worse.
// A tenant sending a steady stream of small requests will keep the bucket drained
// just enough that the large request never fits, forever: STARVATION. And a large
// request that never runs is not a slow feature, it is a broken one — a customer
// whose 50k-token document summarisation times out every time will reasonably
// conclude the product does not work.
//
// Both are avoided by two mechanisms that turn out to be enough on their own, which
// is worth stating because the obvious third mechanism actively broke things:
//
//  1. START-TIME FAIR QUEUEING on a virtual clock. Each request is assigned a
//     virtual finish time when it is enqueued; the scheduler serves the smallest.
//     A tenant's finish times advance by tokens/weight per request, so a tenant
//     consuming twice the tokens advances twice as fast and yields service to
//     tenants whose clocks are behind. This gives each tenant a share proportional
//     to weight with no explicit rate computation anywhere.
//
//     It also provides NO STARVATION for free, which is the part that is easy to
//     miss. A waiter's finish time is fixed at enqueue, while every later request
//     from that tenant gets a LARGER one — so a long-waiting request becomes its
//     tenant's minimum and stays there, getting first refusal on every token that
//     frees up. New arrivals cannot overtake it however small they are.
//
//  2. PER-WAITER RETRY BACKOFF, which is what prevents head-of-line blocking. When
//     the minimum-finish-time waiter is offered and does not fit, its next-attempt
//     time moves out by the limiter's own RetryAfter. It is not eligible again for a
//     while, so the scheduler moves to the next candidate — a request that cannot be
//     admitted yields the scheduler WITHOUT losing its queue position.
//
// # The mechanism this package tried and removed
//
// An earlier version added an exponentially-growing "age credit" subtracted from a
// waiter's virtual finish time, on the theory that a long-waiting large request needs
// help overtaking a stream of small ones. It was measured against a scarce bucket and
// admitted a weight-8 tenant and a weight-1 tenant in exactly equal numbers — 10 and
// 10.
//
// The reason is a units error worth recording. The credit was denominated in tokens,
// while virtual finish times are denominated in tokens/weight. Within a few aging
// intervals the credit exceeded the entire spread of finish times across the queue, so
// the ordering collapsed to first-come-first-served and the weighting — still present
// in the code, still covered by a passing test that only checked it did not crash —
// had no observable effect whatsoever. It was removed rather than retuned, because
// mechanism 1 already provides the property it was added for. TestWeightedShare now
// measures the share under scarcity, which is the condition under which a scheduler's
// policy is the only thing that decides anything.
//
// # What this package deliberately does NOT do
//
// It does not call Redis. Admission is attempted through an Admitter the caller
// supplies, which keeps every fairness property here testable with no server
// running and no clock skew — and, more importantly, keeps the scheduling policy in
// one place rather than smeared across the enforcement path.
//
// It also does not busy-poll. A waiting room that retries in a tight loop hammers
// Redis exactly when Redis is most loaded, turning a fairness mechanism into a
// denial of service against the thing it depends on. Retries are driven by the
// RetryAfter the limiter itself reports, which is the limiter telling the queue
// when asking again could possibly succeed.
package wfq

import (
	"context"
	"fmt"
	"time"

	"github.com/harsha-moparthy/tpmgate/internal/clock"
)

// Outcome is why a waiter left the queue.
type Outcome string

// Outcomes. Each maps to a different HTTP status and a different instruction to the
// client, which is why they are distinguished rather than collapsed into a boolean.
const (
	// OutcomeAdmitted means the request got its tokens.
	OutcomeAdmitted Outcome = "admitted"

	// OutcomeTimeout means the wait deadline passed. The client waited and still
	// did not fit; retrying later may work.
	OutcomeTimeout Outcome = "timeout"

	// OutcomeQueueFull means the waiting room was at capacity. Distinct from a
	// timeout because the remedy differs: the tenant is not necessarily over their
	// limit, the limiter is saturated.
	OutcomeQueueFull Outcome = "queue_full"

	// OutcomeTenantFull means this tenant's own share of the room was at capacity.
	// Distinct from OutcomeQueueFull because it is a per-tenant fairness bound
	// doing its job rather than a global overload — an operator reading a spike of
	// these should look at one tenant, not at capacity.
	OutcomeTenantFull Outcome = "tenant_queue_full"

	// OutcomeCancelled means the client went away.
	OutcomeCancelled Outcome = "cancelled"

	// OutcomeInfeasible means the request can never fit, so it was never enqueued.
	// Queueing it would occupy a slot until its deadline while a satisfiable request
	// could have used it.
	OutcomeInfeasible Outcome = "infeasible"

	// OutcomeError means the admitter failed in a way that is not a rejection.
	OutcomeError Outcome = "error"
)

// Admitted reports whether the request may proceed.
func (o Outcome) Admitted() bool { return o == OutcomeAdmitted }

// Item is a request waiting for tokens.
type Item struct {
	// Tenant and ID identify the request.
	Tenant string
	ID     string

	// Tokens is the estimated cost, and the quantity fair queueing shares out. Using
	// the estimate rather than a request count is the whole point of this project: a
	// tenant sending one 50k-token request has consumed as much of the resource as
	// one sending five hundred 100-token requests, and a scheduler that counted
	// requests would treat them as 1 versus 500.
	Tokens int64

	// Weight is the tenant's share relative to others. A tenant with weight 2
	// receives roughly twice the tokens per unit time of a tenant with weight 1 when
	// both are backlogged. Zero or negative means 1.
	Weight int64

	// Payload carries caller data through the queue untouched. It exists so the
	// caller does not need a side table keyed by request id.
	Payload any
}

// EffectiveWeight returns the weight, defaulting to 1.
func (i Item) EffectiveWeight() int64 {
	if i.Weight <= 0 {
		return 1
	}
	return i.Weight
}

// Verdict is what an Admitter reports.
type Verdict struct {
	// Admitted is true when the request got its tokens.
	Admitted bool

	// Infeasible is true when the request can never fit. The queue removes such a
	// waiter immediately rather than letting it wait for a condition that cannot
	// occur.
	Infeasible bool

	// RetryAfter is how long until the request could fit. The queue uses it to
	// schedule the next attempt instead of polling, which is what keeps a backlogged
	// waiting room from hammering Redis.
	RetryAfter time.Duration

	// Result carries the caller's own decision payload back out.
	Result any
}

// Admitter attempts admission for one item.
//
// It is an interface, and the queue never calls Redis itself, so every fairness
// property in this package is testable with no server running. Try must be safe for
// concurrent use: the queue calls it from the scheduler goroutine only, but a
// caller may share one Admitter across queues.
type Admitter interface {
	Try(ctx context.Context, item Item) (Verdict, error)
}

// AdmitterFunc adapts a function to Admitter.
type AdmitterFunc func(ctx context.Context, item Item) (Verdict, error)

// Try calls f.
func (f AdmitterFunc) Try(ctx context.Context, item Item) (Verdict, error) { return f(ctx, item) }

// Config configures a Queue.
type Config struct {
	// MaxDepth bounds the whole waiting room. It is required: an unbounded queue
	// converts a rate-limit rejection into an out-of-memory kill, which is a strictly
	// worse failure because the rejection was recoverable and the kill takes every
	// tenant down.
	MaxDepth int

	// MaxDepthPerTenant bounds one tenant's occupancy. Required for the same class of
	// reason: without it one tenant fills the room and every other tenant sees
	// OutcomeQueueFull, so the global bound protects memory but not fairness.
	MaxDepthPerTenant int

	// MaxWait bounds one request's stay. It must be shorter than the client's own
	// timeout, or the client gives up first and the slot was held for nothing.
	MaxWait time.Duration

	// MinRetryInterval floors the gap between admission attempts for one waiter.
	//
	// Without a floor, a limiter reporting RetryAfter=0 (which it does when the
	// shortfall is a fraction of a token) would produce a tight retry loop against
	// Redis from every waiter simultaneously — a fairness mechanism turned into a
	// denial of service against the thing it depends on.
	MinRetryInterval time.Duration

	// MaxRetryInterval caps the gap, so a stale RetryAfter cannot park a waiter for
	// longer than its own deadline.
	MaxRetryInterval time.Duration

	// Clock is the time source. Injected so tests advance time deliberately instead
	// of sleeping: the fairness properties here are about behaviour over tens of
	// seconds, and a suite that verified them by sleeping would either take minutes
	// or verify them over a window too short to be the real one.
	Clock clock.Clock
}

// Defaults.
const (
	DefaultMaxDepth          = 1024
	DefaultMaxDepthPerTenant = 128
	DefaultMaxWait           = 10 * time.Second
	DefaultMinRetryInterval  = 5 * time.Millisecond
	DefaultMaxRetryInterval  = time.Second
)

func (c Config) withDefaults() Config {
	if c.MaxDepth <= 0 {
		c.MaxDepth = DefaultMaxDepth
	}
	if c.MaxDepthPerTenant <= 0 {
		c.MaxDepthPerTenant = DefaultMaxDepthPerTenant
	}
	if c.MaxWait <= 0 {
		c.MaxWait = DefaultMaxWait
	}
	if c.MinRetryInterval <= 0 {
		c.MinRetryInterval = DefaultMinRetryInterval
	}
	if c.MaxRetryInterval <= 0 {
		c.MaxRetryInterval = DefaultMaxRetryInterval
	}
	if c.Clock == nil {
		c.Clock = clock.Real{}
	}
	return c
}

// Validate rejects a config that would remove a bound.
func (c Config) Validate() error {
	if c.MaxDepthPerTenant > c.MaxDepth {
		return fmt.Errorf("wfq: MaxDepthPerTenant (%d) exceeds MaxDepth (%d), so the per-tenant bound can never bind and one tenant can fill the room",
			c.MaxDepthPerTenant, c.MaxDepth)
	}
	if c.MinRetryInterval > c.MaxRetryInterval {
		return fmt.Errorf("wfq: MinRetryInterval (%s) exceeds MaxRetryInterval (%s)", c.MinRetryInterval, c.MaxRetryInterval)
	}
	if c.MaxRetryInterval > c.MaxWait {
		return fmt.Errorf("wfq: MaxRetryInterval (%s) exceeds MaxWait (%s), so a waiter could be parked past its own deadline without a single retry",
			c.MaxRetryInterval, c.MaxWait)
	}
	return nil
}

// waiter is one queued request and the channel its result is delivered on.
type waiter struct {
	item Item

	// enqueuedAt is the arrival time, used to break ties in the ordering and to
	// compute the reported wait.
	enqueuedAt time.Time

	// virtualFinish is this waiter's position on the virtual clock, the cross-tenant
	// fairness ordering.
	virtualFinish int64

	// nextAttempt is when this waiter may next be offered to the admitter. It is what
	// makes the queue event-driven rather than polling.
	nextAttempt time.Time

	// attempts counts admission attempts, exposed so a test can assert the queue
	// does not busy-poll.
	attempts int

	result chan Result

	// index is the waiter's position in the heap, maintained by heap.Interface so
	// that removing a cancelled waiter is O(log n) rather than a scan. Without it, a
	// cancelled waiter would either be scanned for (O(n) per cancellation, which
	// matters when a load balancer drops a thousand connections at once) or left in
	// the heap as a tombstone to be skipped later — and tombstones accumulate,
	// making the queue's depth accounting drift from reality.
	index int

	// removed guards against a waiter being completed twice: once by the scheduler
	// admitting it and once by its own context cancelling concurrently.
	removed bool

	// inFlight is true while the scheduler has claimed this waiter out of the heap and
	// is offering it to the admitter.
	//
	// It exists so remove() can tell "not in the queue at all" from "in the queue but
	// currently mid-attempt". Without the distinction, a cancellation or timeout
	// arriving during an attempt found the waiter absent from the heap, concluded the
	// scheduler had already completed it, and blocked reading a result the scheduler
	// was never going to send — because the scheduler, finding the waiter not yet
	// completed, would simply requeue it. The caller hung until its own deadline and
	// reported a timeout instead of a cancellation.
	inFlight bool
}

// Result is delivered to a waiter.
type Result struct {
	Outcome Outcome

	// Waited is how long the request spent in the queue, for the client-facing
	// header and the latency metric.
	Waited time.Duration

	// Attempts is how many admission attempts were made. Reported so that a test —
	// and an operator — can verify the queue is not busy-polling.
	Attempts int

	// RetryAfter is the limiter's own advice at the time the waiter gave up.
	RetryAfter time.Duration

	// Result is the admitter's payload, set when admitted.
	Result any

	// Err carries an admitter failure.
	Err error
}

// pq is the priority queue of waiters.
//
// The heap is ordered by virtual finish time alone. Note that heap order is NOT the
// full service order: eligibility also depends on a waiter's next-attempt time, so the
// scheduler scans for the best READY waiter rather than taking the heap minimum. The
// heap still earns its place by making arbitrary-position removal (a cancelled waiter)
// O(log n) instead of a scan.
type pq []*waiter

func (q pq) Len() int { return len(q) }

// Less implements the two-level ordering described in the package doc.
//
// The virtual finish time encodes the cross-tenant share: it advances per tenant in
// proportion to tokens/weight, so one field is the whole comparison. Keeping it that
// way is deliberate — a Less that consulted several fields in sequence would be a
// policy nobody could reason about, and heap invariants require a total order, which
// ad-hoc multi-field tie-breaking makes easy to get subtly wrong.
func (q pq) Less(i, j int) bool {
	if q[i].virtualFinish != q[j].virtualFinish {
		return q[i].virtualFinish < q[j].virtualFinish
	}
	// Ties break by arrival, so the ordering is total and deterministic. Without a
	// tie-break, two waiters with equal virtual finish times would be ordered by
	// heap mechanics, making the queue's behaviour depend on insertion history in a
	// way no test could pin.
	return q[i].enqueuedAt.Before(q[j].enqueuedAt)
}

func (q pq) Swap(i, j int) {
	q[i], q[j] = q[j], q[i]
	q[i].index = i
	q[j].index = j
}

func (q *pq) Push(x any) {
	w := x.(*waiter)
	w.index = len(*q)
	*q = append(*q, w)
}

func (q *pq) Pop() any {
	old := *q
	n := len(old)
	w := old[n-1]
	old[n-1] = nil // release the reference so the waiter can be collected
	w.index = -1
	*q = old[:n-1]
	return w
}
