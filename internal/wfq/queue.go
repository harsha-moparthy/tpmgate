package wfq

import (
	"container/heap"
	"context"
	"errors"
	"sync"
	"time"
)

// Queue is the waiting room.
//
// One scheduler goroutine owns the heap and performs every admission attempt. That
// is a deliberate choice over letting each waiter retry on its own timer, for two
// reasons that are both about the property this package exists to provide:
//
//   - FAIRNESS REQUIRES A SINGLE DECIDER. If every waiter retried independently,
//     the effective order would be whichever timer fired first — which is arrival
//     order jittered by the scheduler, i.e. the FIFO behaviour with head-of-line
//     blocking that this package is built to avoid. Choosing an order requires
//     someone to be choosing.
//
//   - IT BOUNDS LOAD ON REDIS. N independent waiters produce N concurrent admission
//     attempts; one scheduler produces one at a time. A waiting room that hammers
//     Redis hardest exactly when it is most backlogged has turned a fairness
//     mechanism into a denial of service against its own dependency.
//
// The cost is that admission attempts are serialised, so the queue's throughput is
// one Redis round trip per attempt. That is the right trade here — the queue only
// engages when the tenant is already at their limit, so it is not on the hot path —
// and it is stated plainly rather than discovered.
type Queue struct {
	cfg      Config
	admitter Admitter

	mu sync.Mutex
	pq pq

	// inFlight counts waiters the scheduler has claimed out of the heap and is
	// currently offering to the admitter.
	//
	// It exists because len(pq) alone is NOT the queue's depth. next() removes the
	// chosen waiter from the heap before the admission attempt — deliberately, so a
	// waiter is never offered twice concurrently — and re-pushes it if admission
	// fails. During that window the waiter is still occupying the waiting room but is
	// not in the heap, so a depth computed from len(pq) under-counts it.
	//
	// Two consequences, both real:
	//
	//   - The MaxDepth bound could be exceeded by the number of in-flight waiters.
	//     Small, but MaxDepth is the MEMORY bound, and a bound that admits one more
	//     than it says is a bound that has to be documented rather than trusted.
	//   - Depth() would report a number that flickers below the true occupancy, so an
	//     operator watching saturation sees noise, and a test asserting "the queue is
	//     full" races the scheduler. That race is how this was found: a test that
	//     waited for depth to reach MaxDepth then expected the next arrival to be
	//     rejected failed intermittently, because the arrival landed in the window
	//     where a waiter was mid-attempt and there appeared to be room.
	//
	// Counting in-flight waiters separately makes depth mean occupancy, which is what
	// both the bound and the metric are supposed to measure.
	inFlight int

	// perTenant counts occupancy for the per-tenant bound. A map keyed by a
	// client-controlled string is a memory hazard, which is why entries are deleted
	// when they reach zero rather than left at zero: a tenant seen once must not
	// occupy a map slot forever.
	perTenant map[string]int

	// virtualNow is the scheduler's virtual clock, and lastFinish the per-tenant
	// finish times that implement the weighted share.
	virtualNow map[string]int64
	globalVT   int64

	// wake signals the scheduler that the heap changed. Buffered with capacity 1: a
	// signal that finds the buffer full is dropped, because the scheduler is either
	// running or about to run and will see the new state either way. An unbuffered
	// channel would make every enqueue block on the scheduler.
	wake chan struct{}

	closed   bool
	closedCh chan struct{}

	stats Stats
}

// Stats counts queue events, for the metrics surface.
type Stats struct {
	Enqueued        int64
	Admitted        int64
	TimedOut        int64
	Cancelled       int64
	RejectedFull    int64
	RejectedTenant  int64
	Infeasible      int64
	Errors          int64
	AdmitAttempts   int64
	PeakDepth       int
	TotalWaitMicros int64
}

// ErrClosed is returned by Wait after the queue is closed.
var ErrClosed = errors.New("wfq: queue is closed")

// New creates a Queue and starts its scheduler.
//
// The scheduler runs until Close. It is started here rather than lazily on first
// Wait so that a queue is either fully operational or not constructed — a lazily
// started scheduler has a window in which a waiter is enqueued and nothing is
// serving it.
func New(cfg Config, admitter Admitter) (*Queue, error) {
	cfg = cfg.withDefaults()
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	if admitter == nil {
		return nil, errors.New("wfq: nil admitter")
	}
	q := &Queue{
		cfg:        cfg,
		admitter:   admitter,
		perTenant:  make(map[string]int),
		virtualNow: make(map[string]int64),
		wake:       make(chan struct{}, 1),
		closedCh:   make(chan struct{}),
	}
	go q.run()
	return q, nil
}

// Depth returns the current total occupancy: waiters in the heap plus any the
// scheduler has claimed and is currently offering to the admitter. See the inFlight
// field for why the second term is not optional.
func (q *Queue) Depth() int {
	q.mu.Lock()
	defer q.mu.Unlock()
	return len(q.pq) + q.inFlight
}

// TenantDepth returns one tenant's occupancy.
func (q *Queue) TenantDepth(tenant string) int {
	q.mu.Lock()
	defer q.mu.Unlock()
	return q.perTenant[tenant]
}

// Stats returns a snapshot.
func (q *Queue) Stats() Stats {
	q.mu.Lock()
	defer q.mu.Unlock()
	return q.stats
}

// Close stops the scheduler and fails every remaining waiter.
//
// Draining rather than abandoning: a waiter left blocked on its channel is a
// goroutine leak in the caller, and during shutdown that is every in-flight request.
func (q *Queue) Close() {
	q.mu.Lock()
	if q.closed {
		q.mu.Unlock()
		return
	}
	q.closed = true
	remaining := q.pq
	q.pq = nil
	q.perTenant = make(map[string]int)
	close(q.closedCh)
	q.mu.Unlock()

	// The heap was detached under the lock above and the scheduler has been signalled to
	// stop, but an attempt already in flight may still touch its own waiter — so the
	// per-waiter mutation here is done under the lock rather than on the detached slice
	// alone.
	for _, w := range remaining {
		if w == nil {
			continue
		}
		q.mu.Lock()
		if w.removed {
			q.mu.Unlock()
			continue
		}
		w.removed = true
		attempts := w.attempts
		q.mu.Unlock()
		select {
		case w.result <- Result{Outcome: OutcomeCancelled, Attempts: attempts, Err: ErrClosed}:
		default:
		}
	}
	q.signal()
}

// Wait holds the request until it is admitted, its deadline passes, or the queue
// turns it away.
//
// It blocks the calling goroutine, which is the right shape for an HTTP handler: the
// handler's goroutine is already dedicated to this request, so parking it costs
// nothing extra, and the alternative (a callback) would force every caller to
// restructure around it.
func (q *Queue) Wait(ctx context.Context, item Item) Result {
	// An immediate attempt before enqueueing, for the common case where the caller
	// has not already tried. It also means a request that fits right now never pays
	// the scheduler's latency.
	//
	// This is NOT the "peek then admit" race the limiter warns about: Try performs a
	// real atomic admission, so a success here is a reservation actually taken.
	v, err := q.admitter.Try(ctx, item)
	q.countAttempt()
	switch {
	case err != nil && !v.Admitted:
		if ctx.Err() != nil {
			return Result{Outcome: OutcomeCancelled, Attempts: 1, Err: ctx.Err()}
		}
		q.bump(func(s *Stats) { s.Errors++ })
		return Result{Outcome: OutcomeError, Attempts: 1, Err: err}
	case v.Admitted:
		q.bump(func(s *Stats) { s.Admitted++ })
		return Result{Outcome: OutcomeAdmitted, Attempts: 1, Result: v.Result}
	case v.Infeasible:
		// Never enqueued. A request larger than the tenant's whole capacity would
		// wait until its deadline for a condition that cannot occur, occupying a slot
		// a satisfiable request could have used.
		q.bump(func(s *Stats) { s.Infeasible++ })
		return Result{Outcome: OutcomeInfeasible, Attempts: 1, RetryAfter: v.RetryAfter}
	}

	now := q.cfg.Clock.Now()
	// A local copy of the arrival time. It is written once, before the waiter is
	// published to the scheduler, but reading the field later would still be an
	// unguarded read of shared state — and the race detector is right to say so.
	enqueuedAt := now
	w := &waiter{
		item:        item,
		enqueuedAt:  now,
		nextAttempt: now.Add(q.clampRetry(v.RetryAfter)),
		attempts:    1,
		result:      make(chan Result, 1),
		index:       -1,
	}

	if res, ok := q.enqueue(w); !ok {
		return res
	}
	q.signal()

	// The wait itself. Three ways out: the scheduler delivers a result, the caller's
	// context ends, or the deadline passes.
	//
	// The deadline is enforced here rather than only in the scheduler because the
	// scheduler may be busy with another waiter's Redis round trip when this one's
	// time runs out, and a waiter whose deadline has passed must not keep waiting for
	// a scheduler slot.
	timer := time.NewTimer(q.cfg.MaxWait)
	defer timer.Stop()

	select {
	case res := <-w.result:
		return res
	case <-ctx.Done():
		if attempts, ok := q.remove(w); ok {
			q.bump(func(s *Stats) { s.Cancelled++ })
			return Result{
				Outcome:  OutcomeCancelled,
				Waited:   q.cfg.Clock.Now().Sub(enqueuedAt),
				Attempts: attempts,
				Err:      ctx.Err(),
			}
		}
		// The scheduler completed this waiter concurrently with the cancellation. Its
		// result is already in the buffered channel, and returning it rather than the
		// cancellation is what makes the accounting correct: if the scheduler admitted
		// the request, a reservation exists and the caller must be told so it gets
		// settled.
		return <-w.result
	case <-timer.C:
		if attempts, ok := q.remove(w); ok {
			q.bump(func(s *Stats) { s.TimedOut++ })
			waited := q.cfg.Clock.Now().Sub(enqueuedAt)
			q.bump(func(s *Stats) { s.TotalWaitMicros += waited.Microseconds() })
			return Result{
				Outcome:    OutcomeTimeout,
				Waited:     waited,
				Attempts:   attempts,
				RetryAfter: v.RetryAfter,
			}
		}
		return <-w.result
	}
}

// enqueue admits the waiter to the heap, or reports why it could not.
func (q *Queue) enqueue(w *waiter) (Result, bool) {
	q.mu.Lock()
	defer q.mu.Unlock()

	if q.closed {
		return Result{Outcome: OutcomeCancelled, Attempts: w.attempts, Err: ErrClosed}, false
	}
	// The bound counts in-flight waiters, not just heap members: a waiter mid-attempt
	// still occupies the room, and omitting it would let the queue hold MaxDepth plus
	// the in-flight count.
	if len(q.pq)+q.inFlight >= q.cfg.MaxDepth {
		q.stats.RejectedFull++
		return Result{Outcome: OutcomeQueueFull, Attempts: w.attempts}, false
	}
	if q.perTenant[w.item.Tenant] >= q.cfg.MaxDepthPerTenant {
		// The per-tenant bound doing its job. Reported separately from a global
		// rejection because an operator seeing a spike of these should look at one
		// tenant rather than at capacity.
		q.stats.RejectedTenant++
		return Result{Outcome: OutcomeTenantFull, Attempts: w.attempts}, false
	}

	w.virtualFinish = q.assignVirtualFinishLocked(w)
	heap.Push(&q.pq, w)
	q.perTenant[w.item.Tenant]++
	q.stats.Enqueued++
	if d := len(q.pq) + q.inFlight; d > q.stats.PeakDepth {
		q.stats.PeakDepth = d
	}
	return Result{}, true
}

// assignVirtualFinishLocked computes a waiter's position on the virtual clock.
//
// This is start-time fair queueing. A tenant's finish time advances by
// tokens/weight for each request, so a tenant consuming twice the tokens advances
// twice as fast and therefore yields service to tenants whose clocks are behind. The
// max with the global virtual time is what lets a newly-arriving tenant start level
// with the current front of the queue rather than inheriting a stale clock — without
// it, a tenant returning after an idle period would have an ancient finish time and
// would monopolise the queue until their clock caught up.
//
// No aging term is applied on top of this; see next() for the measurement that
// showed why one was removed.
func (q *Queue) assignVirtualFinishLocked(w *waiter) int64 {
	weight := w.item.EffectiveWeight()
	cost := w.item.Tokens
	if cost < 1 {
		cost = 1
	}
	// The virtual cost of this request to its tenant.
	vcost := cost / weight
	if vcost < 1 {
		vcost = 1
	}

	start := q.virtualNow[w.item.Tenant]
	if start < q.globalVT {
		start = q.globalVT
	}
	finish := start + vcost
	q.virtualNow[w.item.Tenant] = finish
	return finish
}

// remove takes a waiter out of the heap. It reports false when the scheduler had
// already claimed the waiter, in which case the caller must read the delivered
// result rather than inventing its own.
func (q *Queue) remove(w *waiter) (int, bool) {
	q.mu.Lock()
	defer q.mu.Unlock()
	if w.removed {
		return w.attempts, false
	}

	// The waiter is mid-attempt: claimed out of the heap by the scheduler, but still
	// occupying the room. It is not in the heap to remove, yet the caller is entitled
	// to abandon it — so mark it removed and release its occupancy here. The scheduler
	// sees the flag when its attempt returns and drops the waiter instead of requeueing
	// it.
	//
	// Getting this wrong is what made three tests fail: remove() reported false for an
	// in-flight waiter, the caller took that to mean "the scheduler already completed
	// me" and blocked on a channel nobody would write to, and the request hung to its
	// deadline and reported a timeout instead of a cancellation.
	if w.inFlight {
		w.removed = true
		w.inFlight = false
		if q.inFlight > 0 {
			q.inFlight--
		}
		q.releaseTenantLocked(w.item.Tenant)
		return w.attempts, true
	}

	if w.index < 0 || w.index >= len(q.pq) || q.pq[w.index] != w {
		return w.attempts, false
	}
	heap.Remove(&q.pq, w.index)
	w.removed = true
	q.releaseTenantLocked(w.item.Tenant)
	return w.attempts, true
}

// releaseInFlightLocked clears a waiter's in-flight marker and the queue's counter.
//
// It is idempotent, and every caller invokes it inside the critical section that also
// decides the waiter's fate — completing it, or pushing it back onto the heap. That
// pairing is the point: if the flag were cleared in its own critical section, the waiter
// would be momentarily absent from both the heap and the in-flight count, so Depth()
// would dip below true occupancy and MaxDepth would briefly admit one extra waiter.
func (q *Queue) releaseInFlightLocked(w *waiter) {
	if !w.inFlight {
		return
	}
	w.inFlight = false
	if q.inFlight > 0 {
		q.inFlight--
	}
}

// releaseTenantLocked decrements a tenant's occupancy, deleting the entry at zero.
//
// Deleting rather than leaving a zero is what keeps the map bounded by CONCURRENT
// tenants rather than by tenants ever seen. Tenant identifiers arrive in requests, so
// a map that retained every one is unbounded memory growth driven directly by
// request content.
func (q *Queue) releaseTenantLocked(tenant string) {
	n := q.perTenant[tenant] - 1
	if n <= 0 {
		delete(q.perTenant, tenant)
		return
	}
	q.perTenant[tenant] = n
}

// signal nudges the scheduler.
func (q *Queue) signal() {
	select {
	case q.wake <- struct{}{}:
	default:
		// Already signalled. The scheduler will observe the current state when it
		// runs, so a dropped signal cannot lose work.
	}
}

func (q *Queue) bump(f func(*Stats)) {
	q.mu.Lock()
	f(&q.stats)
	q.mu.Unlock()
}

func (q *Queue) countAttempt() {
	q.bump(func(s *Stats) { s.AdmitAttempts++ })
}

// clampRetry bounds the limiter's retry advice.
//
// A zero or missing RetryAfter would otherwise produce a tight retry loop from every
// waiter at once, and a stale or absurd value would park a waiter past its own
// deadline. Both bounds are the queue refusing to let its dependency's advice become
// its own failure mode.
func (q *Queue) clampRetry(d time.Duration) time.Duration {
	if d < q.cfg.MinRetryInterval {
		return q.cfg.MinRetryInterval
	}
	if d > q.cfg.MaxRetryInterval {
		return q.cfg.MaxRetryInterval
	}
	return d
}

// run is the scheduler loop.
//
// Each iteration picks the highest-priority waiter whose next-attempt time has
// arrived, tries to admit it, and either completes it or reschedules it. When no
// waiter is ready, it sleeps until the earliest next-attempt time — which is what
// makes the queue event-driven rather than polling.
func (q *Queue) run() {
	for {
		select {
		case <-q.closedCh:
			return
		default:
		}

		w, sleep := q.next()
		if w == nil {
			// Nothing ready. Wait for a change or for the earliest attempt time.
			if sleep <= 0 {
				sleep = q.cfg.MaxRetryInterval
			}
			t := time.NewTimer(sleep)
			select {
			case <-q.closedCh:
				t.Stop()
				return
			case <-q.wake:
				t.Stop()
			case <-t.C:
			}
			continue
		}
		q.attempt(w)
	}
}

// next returns the highest-priority ready waiter, or the duration until one becomes
// ready.
//
// "Ready" means its next-attempt time has arrived. Among ready waiters the one with
// the smallest virtual finish time wins, which is plain start-time fair queueing.
//
// WHY THERE IS NO AGING TERM HERE, having tried one. An earlier version added an
// exponentially-growing "age credit" subtracted from the virtual finish time, on the
// theory that a long-waiting request needs help to overtake a stream of small ones.
// Measured against a scarce bucket, that version admitted a weight-8 tenant and a
// weight-1 tenant in exactly equal numbers: the credit is denominated in tokens while
// virtual finish times are denominated in tokens/weight, so within a few aging
// intervals the credit exceeded the entire spread of finish times and the ordering
// collapsed to first-come-first-served. The weighting still existed in the code and
// had no observable effect — the worst kind of feature.
//
// It was also unnecessary, which is the more interesting half. The two properties
// aging was supposed to provide are already provided by simpler mechanisms:
//
//   - NO STARVATION comes from the virtual clock being monotone per tenant. A
//     waiter's finish time is fixed when it is enqueued, while every subsequent
//     request from that tenant is assigned a LARGER one. So a long-waiting request
//     does not merely keep its place, it becomes the tenant's minimum and stays there
//     — it gets first refusal on every token that frees up. New arrivals cannot
//     overtake it no matter how small they are.
//
//   - NO HEAD-OF-LINE BLOCKING comes from the per-waiter retry backoff. When the
//     minimum-finish-time waiter is offered and does not fit, its next-attempt time
//     moves out by the limiter's own RetryAfter, so it is not "ready" again for a
//     while and the scheduler moves on to the next candidate. A request that cannot be
//     admitted therefore yields the scheduler without losing its queue position.
//
// TestLargeRequestIsNotStarvedByContinuousSmallArrivals and
// TestSmallRequestsAreNotBlockedBehindAnUnadmittableLarge measure both, and
// TestWeightedShare measures the weighting the aging term used to erase.
//
// Selection is O(n) over the queue rather than O(log n) off the heap top, because the
// heap is ordered by finish time alone while eligibility also depends on
// next-attempt time — so the heap's minimum may not be ready. The scan is bounded by
// MaxDepth, which is why MaxDepth is required rather than optional.
func (q *Queue) next() (*waiter, time.Duration) {
	q.mu.Lock()
	defer q.mu.Unlock()

	if len(q.pq) == 0 {
		return nil, 0
	}
	now := q.cfg.Clock.Now()

	var (
		best     *waiter
		earliest time.Time
	)
	for _, cand := range q.pq {
		if cand == nil || cand.removed {
			continue
		}
		if cand.nextAttempt.After(now) {
			if earliest.IsZero() || cand.nextAttempt.Before(earliest) {
				earliest = cand.nextAttempt
			}
			continue
		}
		if best == nil || q.betterLocked(cand, best) {
			best = cand
		}
	}
	if best == nil {
		if earliest.IsZero() {
			return nil, 0
		}
		d := earliest.Sub(now)
		if d < 0 {
			d = 0
		}
		return nil, d
	}
	// Claim the waiter by removing it from the heap. If admission fails it is
	// re-pushed by attempt(). Removing first means a waiter is never offered to the
	// admitter twice concurrently, and the per-tenant count is held across the
	// attempt so the bound is not briefly under-counted.
	heap.Remove(&q.pq, best.index)
	best.index = -1
	// The waiter has left the heap but has not left the waiting room. See inFlight.
	q.inFlight++
	best.inFlight = true
	return best, 0
}

// betterLocked reports whether a should be served before b.
//
// Smaller virtual finish time wins; ties break by arrival so the ordering is total
// and deterministic. Without the tie-break, two waiters with equal finish times would
// be ordered by heap mechanics, making behaviour depend on insertion history in a way
// no test could pin.
func (q *Queue) betterLocked(a, b *waiter) bool {
	if a.virtualFinish != b.virtualFinish {
		return a.virtualFinish < b.virtualFinish
	}
	return a.enqueuedAt.Before(b.enqueuedAt)
}

// attempt tries to admit one waiter and completes or requeues it.
func (q *Queue) attempt(w *waiter) {
	// The admission attempt uses the queue's lifetime rather than the waiter's
	// context. The waiter's context may be cancelled a microsecond into the call, and
	// abandoning a half-issued admission would risk a reservation being taken whose
	// waiter never learns of it — a leaked hold. Bounding by MaxRetryInterval keeps a
	// stalled Redis from blocking the whole queue on one waiter.
	ctx, cancel := context.WithTimeout(context.Background(), q.cfg.MaxRetryInterval)
	v, err := q.admitter.Try(ctx, w.item)
	cancel()

	q.mu.Lock()
	w.attempts++
	q.stats.AdmitAttempts++
	now := q.cfg.Clock.Now()
	waited := now.Sub(w.enqueuedAt)
	closed := q.closed
	// Snapshot the attempt count under the lock. Every waiter field is guarded by
	// q.mu — the scheduler writes them here while a cancelling caller reads them in
	// remove() — so reading w.attempts later, outside the lock, is a data race even
	// though the value is only used for reporting.
	attempts := w.attempts
	// abandoned means the caller cancelled or timed out DURING the attempt, so remove()
	// has already released this waiter's occupancy and cleared its in-flight flag.
	abandoned := w.removed
	q.mu.Unlock()

	// NOTE: the in-flight flag is deliberately NOT cleared here.
	//
	// The obvious shape — clear it now, then re-lock later to requeue — leaves a window
	// between the two critical sections in which the waiter is in neither the heap nor
	// the in-flight count, so Depth() dips below true occupancy and the MaxDepth bound
	// briefly admits one extra waiter. That is the same class of bug as counting only
	// len(pq), just with a smaller window, and it is what made this function's own
	// regression test fail intermittently after the first fix.
	//
	// So occupancy is transferred atomically instead: every path below clears the flag
	// in the SAME critical section that either completes the waiter or pushes it back
	// onto the heap. releaseInFlightLocked is the single place that does it.

	if abandoned {
		// The caller is gone; remove() already cleared the flag and released the slot.
		// If the attempt nonetheless ADMITTED the request, a
		// reservation now exists that nobody will settle — so it is reported through
		// the result channel anyway, which is buffered and therefore never blocks. A
		// caller that has moved on ignores it; one that is reading gets the truth. The
		// alternative, dropping it silently, would leak the hold until the sweep.
		if v.Admitted {
			select {
			case w.result <- Result{Outcome: OutcomeAdmitted, Result: v.Result, Waited: waited, Attempts: attempts}:
			default:
			}
		}
		return
	}

	complete := func(res Result) {
		q.mu.Lock()
		if w.removed {
			q.releaseInFlightLocked(w)
			q.mu.Unlock()
			return
		}
		w.removed = true
		q.releaseInFlightLocked(w)
		q.releaseTenantLocked(w.item.Tenant)
		switch res.Outcome {
		case OutcomeAdmitted:
			q.stats.Admitted++
			q.stats.TotalWaitMicros += waited.Microseconds()
			// Charge the tenant's virtual clock for what they consumed. The
			// assignment at enqueue already advanced it, so nothing more is needed
			// here — but the global virtual time follows the admitted waiter, which
			// is what lets a newly-arriving tenant start level with the current front
			// rather than inheriting a stale clock.
			if w.virtualFinish > q.globalVT {
				q.globalVT = w.virtualFinish
			}
		case OutcomeInfeasible:
			q.stats.Infeasible++
		case OutcomeError:
			q.stats.Errors++
		}
		q.mu.Unlock()
		res.Waited = waited
		res.Attempts = attempts
		w.result <- res
	}

	switch {
	case v.Admitted:
		complete(Result{Outcome: OutcomeAdmitted, Result: v.Result})
		return
	case v.Infeasible:
		// The request became infeasible while waiting — the tenant's limit was
		// lowered, say. Waiting longer cannot help, so it leaves now rather than at
		// its deadline.
		complete(Result{Outcome: OutcomeInfeasible, RetryAfter: v.RetryAfter})
		return
	case err != nil:
		if errors.Is(err, context.DeadlineExceeded) || errors.Is(err, context.Canceled) {
			// A slow admitter is not a verdict. Reschedule rather than failing the
			// waiter, because failing it would convert a transient Redis stall into a
			// client-visible error for every queued request at once.
			break
		}
		complete(Result{Outcome: OutcomeError, Err: err})
		return
	}

	if closed {
		complete(Result{Outcome: OutcomeCancelled, Err: ErrClosed})
		return
	}
	if waited >= q.cfg.MaxWait {
		q.mu.Lock()
		q.stats.TimedOut++
		q.stats.TotalWaitMicros += waited.Microseconds()
		q.mu.Unlock()
		complete(Result{Outcome: OutcomeTimeout, RetryAfter: v.RetryAfter})
		return
	}

	// Requeue for another attempt. The in-flight flag is cleared in the same critical
	// section as the push, so the waiter's occupancy never lapses.
	q.mu.Lock()
	if w.removed || q.closed {
		q.releaseInFlightLocked(w)
		q.mu.Unlock()
		return
	}
	w.nextAttempt = now.Add(q.clampRetry(v.RetryAfter))
	heap.Push(&q.pq, w)
	q.releaseInFlightLocked(w)
	q.mu.Unlock()
	q.signal()
}
