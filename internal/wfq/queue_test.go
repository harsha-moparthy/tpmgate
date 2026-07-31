package wfq

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// These tests measure fairness rather than asserting that a fairness mechanism
// exists. A test that checked "the heap is ordered by virtual finish time" would pass
// on an implementation that never served the queue at all; the properties worth
// pinning are behavioural — who got served, how long the worst case waited, and what
// share each tenant received.
//
// The admitter is a deterministic in-process token bucket, not Redis. That is the
// point of the Admitter interface: these properties are about scheduling policy, and
// mixing in real network timing would make them flaky without making them more true.

// bucket is a simple token bucket standing in for the limiter.
//
// It is intentionally NOT a reimplementation of the Lua enforcement logic — it does
// not need to be, because what is under test here is the order in which requests are
// offered, not whether the offer is accounted correctly. Keeping it trivial means a
// failure in these tests points at the scheduler rather than at the fixture.
type bucket struct {
	mu       sync.Mutex
	avail    int64
	capacity int64

	// admitted records the order of admissions, which is what most of these tests
	// actually assert on.
	admitted []Item

	// attempts counts offers, so a test can verify the queue is not busy-polling.
	attempts atomic.Int64

	// failNext makes the next N attempts return an error, for the error paths.
	failNext int

	// refillPerAttempt adds tokens on each attempt, which simulates the passage of
	// time deterministically: real refill depends on wall-clock elapsed time, and
	// tying the fixture to attempts instead makes these tests independent of how fast
	// the machine runs them.
	refillPerAttempt int64
}

func newBucket(capacity int64) *bucket {
	return &bucket{avail: capacity, capacity: capacity}
}

func (b *bucket) Try(ctx context.Context, item Item) (Verdict, error) {
	b.attempts.Add(1)
	b.mu.Lock()
	defer b.mu.Unlock()

	if b.failNext > 0 {
		b.failNext--
		return Verdict{}, errors.New("bucket: injected failure")
	}
	if b.refillPerAttempt > 0 {
		b.avail += b.refillPerAttempt
		if b.avail > b.capacity {
			b.avail = b.capacity
		}
	}
	if item.Tokens > b.capacity {
		return Verdict{Infeasible: true}, nil
	}
	if b.avail >= item.Tokens {
		b.avail -= item.Tokens
		b.admitted = append(b.admitted, item)
		return Verdict{Admitted: true, Result: item.ID}, nil
	}
	return Verdict{RetryAfter: time.Millisecond}, nil
}

// release returns tokens, standing in for a request finishing.
func (b *bucket) release(n int64) {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.avail += n
	if b.avail > b.capacity {
		b.avail = b.capacity
	}
}

func (b *bucket) admittedIDs() []string {
	b.mu.Lock()
	defer b.mu.Unlock()
	out := make([]string, 0, len(b.admitted))
	for _, it := range b.admitted {
		out = append(out, it.ID)
	}
	return out
}

// testConfig is a fast configuration for tests. The intervals are short so the suite
// runs in milliseconds, but the RELATIONSHIPS between them match production: the retry
// cap well below the wait deadline, and the floor well below the cap.
func testConfig() Config {
	return Config{
		MaxDepth:          256,
		MaxDepthPerTenant: 64,
		MaxWait:           2 * time.Second,
		MinRetryInterval:  time.Millisecond,
		MaxRetryInterval:  20 * time.Millisecond,
	}
}

func mustQueue(t *testing.T, cfg Config, a Admitter) *Queue {
	t.Helper()
	q, err := New(cfg, a)
	if err != nil {
		t.Fatalf("new queue: %v", err)
	}
	t.Cleanup(q.Close)
	return q
}

// TestRequestThatFitsIsAdmittedImmediately is the baseline. If this failed, every
// other test's "was it admitted" assertion would be meaningless.
func TestRequestThatFitsIsAdmittedImmediately(t *testing.T) {
	b := newBucket(1000)
	q := mustQueue(t, testConfig(), b)

	res := q.Wait(context.Background(), Item{Tenant: "a", ID: "r1", Tokens: 100})
	if !res.Outcome.Admitted() {
		t.Fatalf("outcome = %s, want admitted", res.Outcome)
	}
	if res.Attempts != 1 {
		t.Errorf("attempts = %d, want 1: a request that fits must not be queued", res.Attempts)
	}
	if res.Waited > 50*time.Millisecond {
		t.Errorf("waited %s; a request that fits must not pay scheduler latency", res.Waited)
	}
	if res.Result != "r1" {
		t.Errorf("result = %v, want the admitter's payload", res.Result)
	}
}

// TestSmallRequestsAreNotBlockedBehindAnUnadmittableLarge is the head-of-line
// blocking property.
//
// A large request that cannot fit sits in the queue. Small requests that CAN fit
// arrive behind it. Under FIFO they would all wait for the large one; here they must
// pass it. This is the test that fails if the scheduler is changed to strict arrival
// order.
func TestSmallRequestsAreNotBlockedBehindAnUnadmittableLarge(t *testing.T) {
	// Capacity 1000, currently 200 available. The large request needs 900 — it cannot
	// fit and never will unless tokens are released. The small ones need 50 each.
	b := newBucket(1000)
	b.mu.Lock()
	b.avail = 200
	b.mu.Unlock()

	q := mustQueue(t, testConfig(), b)

	// The large request goes first and will be stuck.
	largeDone := make(chan Result, 1)
	go func() {
		largeDone <- q.Wait(context.Background(), Item{Tenant: "a", ID: "LARGE", Tokens: 900})
	}()

	// Wait until it is actually in the queue, rather than sleeping a guessed
	// duration: a fixed sleep is either slow or flaky.
	waitForDepth(t, q, 1)

	// Four small requests, each of which fits in the 200 available.
	var wg sync.WaitGroup
	results := make([]Result, 4)
	for i := 0; i < 4; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			results[i] = q.Wait(context.Background(), Item{
				Tenant: "a", ID: fmt.Sprintf("small-%d", i), Tokens: 50,
			})
		}(i)
	}
	wg.Wait()

	for i, r := range results {
		if !r.Outcome.Admitted() {
			t.Errorf("small-%d: outcome = %s, want admitted; small requests must not be blocked behind a large one that cannot fit",
				i, r.Outcome)
		}
	}

	// The large request is still waiting, which confirms the small ones genuinely
	// overtook it rather than the bucket having quietly had room for everything.
	if d := q.Depth(); d != 1 {
		t.Errorf("depth = %d, want 1 (the large request still waiting)", d)
	}

	// Release enough for the large request so the goroutine finishes rather than
	// leaking into the rest of the suite.
	b.release(900)
	select {
	case r := <-largeDone:
		if !r.Outcome.Admitted() {
			t.Errorf("the large request eventually got %s, want admitted once tokens were released", r.Outcome)
		}
	case <-time.After(3 * time.Second):
		t.Error("the large request never completed after tokens were released")
	}
}

// TestLargeRequestIsNotStarvedByContinuousSmallArrivals is the mirror-image property,
// and the one a naive "serve the smallest" scheduler fails.
//
// Small requests arrive continuously, always fitting in the trickle of refill. A
// scheduler that always served the smallest would never serve the large request. The
// virtual clock must let it through — a waiter's finish time is fixed at enqueue while
// every later request from that tenant gets a larger one, so the long-waiting request
// becomes its tenant's minimum and gets first refusal on freed tokens. This test bounds
// how long that takes rather than merely asserting it happens.
func TestLargeRequestIsNotStarvedByContinuousSmallArrivals(t *testing.T) {
	// A slow trickle of refill: each attempt adds 30 tokens. The large request needs
	// 600, the small ones 30 each — so at any instant a small request fits and the
	// large one usually does not.
	b := newBucket(600)
	b.mu.Lock()
	b.avail = 0
	b.refillPerAttempt = 30
	b.mu.Unlock()

	cfg := testConfig()
	cfg.MaxWait = 5 * time.Second
	q := mustQueue(t, cfg, b)

	largeStart := time.Now()
	largeDone := make(chan Result, 1)
	go func() {
		largeDone <- q.Wait(context.Background(), Item{Tenant: "a", ID: "LARGE", Tokens: 600})
	}()
	waitForDepth(t, q, 1)

	// Keep feeding small requests until the large one gets through, or the deadline.
	stop := make(chan struct{})
	var smallAdmitted atomic.Int64
	var wg sync.WaitGroup
	for i := 0; i < 4; i++ {
		wg.Add(1)
		go func(worker int) {
			defer wg.Done()
			for n := 0; ; n++ {
				select {
				case <-stop:
					return
				default:
				}
				r := q.Wait(context.Background(), Item{
					Tenant: "a", ID: fmt.Sprintf("small-%d-%d", worker, n), Tokens: 30,
				})
				if r.Outcome.Admitted() {
					smallAdmitted.Add(1)
				}
			}
		}(i)
	}

	var res Result
	select {
	case res = <-largeDone:
	case <-time.After(6 * time.Second):
		close(stop)
		wg.Wait()
		t.Fatalf("the large request was starved: %d small requests were admitted while it waited", smallAdmitted.Load())
	}
	elapsed := time.Since(largeStart)
	close(stop)
	wg.Wait()

	if !res.Outcome.Admitted() {
		t.Fatalf("the large request finished with %s after %s; it must not be starved by small arrivals (%d admitted meanwhile)",
			res.Outcome, elapsed, smallAdmitted.Load())
	}
	// The measured bound. This is reported rather than asserted tightly, because the
	// exact figure depends on the refill rate and the retry backoff — but it must be
	// bounded, and a regression that reintroduced starvation would blow through it.
	t.Logf("the large request waited %s while %d small requests were admitted", elapsed, smallAdmitted.Load())
	if elapsed > 4*time.Second {
		t.Errorf("the large request waited %s, which is not a useful bound", elapsed)
	}
	// And the small requests must genuinely have been flowing, otherwise this test
	// would pass trivially by nothing being admitted at all.
	if smallAdmitted.Load() < 5 {
		t.Errorf("only %d small requests were admitted; the test did not exercise contention", smallAdmitted.Load())
	}
}

// TestCrossTenantFairness measures the share each tenant receives when all are
// backlogged.
//
// The property is that one tenant flooding the queue cannot deny service to the
// others. The assertion is on the SHARE, within a stated band, because fair queueing
// gives proportional service rather than exact equality over a finite run.
func TestCrossTenantFairness(t *testing.T) {
	b := newBucket(500)
	b.mu.Lock()
	b.avail = 0
	b.refillPerAttempt = 25
	b.mu.Unlock()

	cfg := testConfig()
	cfg.MaxWait = 3 * time.Second
	cfg.MaxDepthPerTenant = 64
	q := mustQueue(t, cfg, b)

	tenants := []string{"a", "b", "c"}
	const perTenant = 40

	var wg sync.WaitGroup
	admitted := make(map[string]*atomic.Int64, len(tenants))
	for _, tn := range tenants {
		admitted[tn] = &atomic.Int64{}
	}
	for _, tn := range tenants {
		// Tenant "a" floods with far more concurrent requests than the others.
		concurrency := 4
		if tn == "a" {
			concurrency = 16
		}
		for w := 0; w < concurrency; w++ {
			wg.Add(1)
			go func(tn string, w int) {
				defer wg.Done()
				for i := 0; i < perTenant/concurrency+1; i++ {
					r := q.Wait(context.Background(), Item{
						Tenant: tn, ID: fmt.Sprintf("%s-%d-%d", tn, w, i), Tokens: 25,
					})
					if r.Outcome.Admitted() {
						admitted[tn].Add(1)
					}
				}
			}(tn, w)
		}
	}
	wg.Wait()

	total := int64(0)
	for _, tn := range tenants {
		total += admitted[tn].Load()
	}
	if total == 0 {
		t.Fatal("nothing was admitted; the test did not exercise the queue")
	}
	t.Logf("admitted: a=%d b=%d c=%d (total %d)",
		admitted["a"].Load(), admitted["b"].Load(), admitted["c"].Load(), total)

	// The flooding tenant must not have taken the lion's share. With equal weights,
	// each of three tenants should receive roughly a third; the band is generous
	// because the run is finite and the workers are not perfectly synchronised, but a
	// scheduler with no cross-tenant fairness would give "a" close to 16/24 = 67%.
	share := float64(admitted["a"].Load()) / float64(total)
	if share > 0.55 {
		t.Errorf("the flooding tenant received %.0f%% of admissions; cross-tenant fairness should hold it near a third",
			share*100)
	}
	// And the quiet tenants must each have received a meaningful share rather than
	// being starved.
	for _, tn := range []string{"b", "c"} {
		s := float64(admitted[tn].Load()) / float64(total)
		if s < 0.15 {
			t.Errorf("tenant %s received only %.0f%% of admissions; a flooding tenant must not deny service to others", tn, s*100)
		}
	}
}

// TestWeightedShare measures the share a heavier tenant receives when the SCHEDULER
// is the thing deciding.
//
// Getting this test right took three attempts and each failure was instructive, so the
// reasoning is recorded rather than just the final form.
//
// Attempt one used a bucket that refilled on every admission attempt. Given enough
// attempts every request eventually fitted, so both tenants were admitted 96 of 96
// times and the test reported exact parity — which it would also have reported for a
// scheduler with no weighting at all. When supply eventually meets demand, scheduling
// order affects latency but not counts.
//
// Attempt two made the budget scarce (20 admissions available, 120 offered) but left
// the bucket FULL at the start. The first twenty arrivals were admitted by Wait's
// immediate fast-path attempt, before the queue enqueued anything — so the counts
// measured which goroutines the Go runtime happened to schedule first, not the
// waiting room's policy. It reported 9 versus 11, indistinguishable from noise.
//
// This version starts the bucket EMPTY, so every request is enqueued and the fast path
// admits nobody; then all 120 are confirmed queued before any capacity is released.
// From that point the only thing choosing among them is the virtual clock. This is
// also the arrangement that exposed the aging-term units bug described in the package
// doc, which neither earlier version could have caught.
func TestWeightedShare(t *testing.T) {
	b := newBucket(400)
	// Empty at the start: nothing bypasses the queue via the fast path.
	b.mu.Lock()
	b.avail = 0
	b.mu.Unlock()

	cfg := testConfig()
	cfg.MaxWait = 2 * time.Second
	cfg.MaxDepth = 400
	cfg.MaxDepthPerTenant = 200
	q := mustQueue(t, cfg, b)

	const perTenant = 60
	var heavy, light atomic.Int64
	var wg sync.WaitGroup
	// Equal offered load from both tenants, so any difference in service is the weight
	// and nothing else.
	for i := 0; i < perTenant; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			if q.Wait(context.Background(), Item{
				Tenant: "heavy", ID: fmt.Sprintf("h-%d", i), Tokens: 20, Weight: 8,
			}).Outcome.Admitted() {
				heavy.Add(1)
			}
		}(i)
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			if q.Wait(context.Background(), Item{
				Tenant: "light", ID: fmt.Sprintf("l-%d", i), Tokens: 20, Weight: 1,
			}).Outcome.Admitted() {
				light.Add(1)
			}
		}(i)
	}

	// Every request must be queued before any capacity exists, or the fast path
	// decides the outcome instead of the scheduler.
	waitForDepth(t, q, 2*perTenant)

	// Exactly 20 admissions' worth of capacity for 120 waiting requests.
	b.release(400)
	wg.Wait()

	h, l := heavy.Load(), light.Load()
	total := h + l
	t.Logf("scheduler-decided: heavy(w=8)=%d light(w=1)=%d of ~20 available", h, l)

	if total == 0 {
		t.Fatal("nothing was admitted; the test did not exercise the scheduler")
	}
	// The contention must be real. If most of the offered load got in, the counts do
	// not measure policy.
	if total > 40 {
		t.Fatalf("%d of %d requests were admitted; the budget was not scarce enough for the counts to measure scheduling policy",
			total, 2*perTenant)
	}
	if h <= l {
		t.Errorf("the weight-8 tenant received %d admissions and the weight-1 tenant %d; under scarcity a higher weight must yield a larger share",
			h, l)
	}
}

// TestQueueFullRejectsImmediately asserts the global bound binds and does not block.
//
// An unbounded queue converts a rate-limit rejection into an out-of-memory kill,
// which is strictly worse: the rejection was recoverable and the kill takes every
// tenant down with it.
func TestQueueFullRejectsImmediately(t *testing.T) {
	b := newBucket(100)
	b.mu.Lock()
	b.avail = 0 // nothing is ever admitted, so the queue fills
	b.mu.Unlock()

	cfg := testConfig()
	cfg.MaxDepth = 4
	cfg.MaxDepthPerTenant = 4
	cfg.MaxWait = 2 * time.Second
	q := mustQueue(t, cfg, b)

	// Fill the queue.
	var wg sync.WaitGroup
	for i := 0; i < cfg.MaxDepth; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			q.Wait(context.Background(), Item{Tenant: "a", ID: fmt.Sprintf("fill-%d", i), Tokens: 50})
		}(i)
	}
	waitForDepth(t, q, cfg.MaxDepth)

	// The next arrival must be turned away promptly rather than waiting.
	start := time.Now()
	res := q.Wait(context.Background(), Item{Tenant: "b", ID: "overflow", Tokens: 50})
	elapsed := time.Since(start)

	if res.Outcome != OutcomeQueueFull {
		t.Errorf("outcome = %s, want %s", res.Outcome, OutcomeQueueFull)
	}
	if elapsed > 200*time.Millisecond {
		t.Errorf("a full queue took %s to reject; it must not block the caller", elapsed)
	}
	wg.Wait()
}

// TestDepthCountsWaitersMidAttempt is a REGRESSION TEST for a real bug, and the bug
// was found by an intermittent failure in TestQueueFullRejectsImmediately rather than by
// reading the code.
//
// The scheduler removes the chosen waiter from the heap BEFORE offering it to the
// admitter — deliberately, so a waiter is never offered twice concurrently — and
// re-pushes it if admission fails. Depth() was computed from len(pq) alone, so during
// that window the waiter was occupying the waiting room and not being counted. Two
// consequences: MaxDepth could be exceeded by the number of in-flight waiters, and
// Depth() flickered below true occupancy.
//
// The flicker is what made the sibling test fail about one run in five: it waited for
// depth to reach MaxDepth, then expected the next arrival to be rejected — and
// intermittently that arrival landed in the window where a waiter was mid-attempt and
// there appeared to be room, so it was enqueued and timed out instead of being
// rejected. An intermittent test failure that looks like a timing artifact was in fact
// reporting that the memory bound did not hold.
//
// This test asserts the invariant directly: with a slow admitter guaranteeing that a
// waiter is almost always mid-attempt, the queue must never hold more than MaxDepth and
// must reject the overflow.
func TestDepthCountsWaitersMidAttempt(t *testing.T) {
	const maxDepth = 4

	// A deliberately slow admitter that never admits. Every offer therefore spends real
	// time in flight, which is the window the bug lived in — with a fast admitter the
	// window is too narrow to hit reliably, which is exactly why the original failure
	// was intermittent.
	var offers atomic.Int64
	slow := AdmitterFunc(func(ctx context.Context, item Item) (Verdict, error) {
		offers.Add(1)
		select {
		case <-time.After(15 * time.Millisecond):
		case <-ctx.Done():
		}
		return Verdict{RetryAfter: time.Millisecond}, nil
	})

	cfg := testConfig()
	cfg.MaxDepth = maxDepth
	cfg.MaxDepthPerTenant = maxDepth
	cfg.MaxWait = 3 * time.Second
	q := mustQueue(t, cfg, slow)

	var wg sync.WaitGroup
	for i := 0; i < maxDepth; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			q.Wait(context.Background(), Item{Tenant: "a", ID: fmt.Sprintf("fill-%d", i), Tokens: 10})
		}(i)
	}

	// Wait for the room to be genuinely full before sampling.
	//
	// waitForDepth alone is not enough and the difference matters. Each Wait makes an
	// immediate fast-path attempt BEFORE enqueueing, so a goroutine can be inside the
	// admitter — 15ms here — while its waiter is not yet in the room at all. Depth
	// therefore climbs to maxDepth only once the last goroutine has finished that first
	// attempt, and sampling before then sees a legitimately lower number. Asserting on
	// it would be asserting that goroutine scheduling is instantaneous.
	//
	// This was the actual cause of this test failing after the occupancy fix was already
	// correct: the fix was right, the setup was racing it.
	waitForDepth(t, q, maxDepth)

	// Sample depth repeatedly while the scheduler churns through attempts. Occupancy
	// must hold steady at the bound: every waiter is in the room the whole time, whether
	// it happens to be sitting in the heap or being offered to the admitter.
	deadline := time.Now().Add(400 * time.Millisecond)
	for time.Now().Before(deadline) {
		if d := q.Depth(); d != maxDepth {
			t.Fatalf("depth = %d while %d waiters are queued and one is mid-attempt; occupancy must count in-flight waiters",
				d, maxDepth)
		}
		time.Sleep(2 * time.Millisecond)
	}

	// And the bound must actually bind against an overflow arrival, repeatedly, so the
	// check cannot pass by landing outside the in-flight window once.
	for i := 0; i < 12; i++ {
		res := q.Wait(context.Background(), Item{Tenant: "b", ID: fmt.Sprintf("overflow-%d", i), Tokens: 10})
		if res.Outcome != OutcomeQueueFull {
			t.Fatalf("overflow %d: outcome = %s, want %s; the queue accepted a %d+1st waiter",
				i, res.Outcome, OutcomeQueueFull, maxDepth)
		}
	}

	if offers.Load() == 0 {
		t.Error("the admitter was never offered a waiter; the test did not exercise the in-flight window")
	}
	wg.Wait()
}

// TestPerTenantBoundIsReportedSeparately asserts one tenant cannot fill the room, and
// that the outcome is distinguishable from a global overload.
//
// The distinction matters operationally: a spike of tenant-full means look at one
// tenant, a spike of queue-full means look at capacity.
func TestPerTenantBoundIsReportedSeparately(t *testing.T) {
	b := newBucket(100)
	b.mu.Lock()
	b.avail = 0
	b.mu.Unlock()

	cfg := testConfig()
	cfg.MaxDepth = 32
	cfg.MaxDepthPerTenant = 3
	cfg.MaxWait = 2 * time.Second
	q := mustQueue(t, cfg, b)

	var wg sync.WaitGroup
	for i := 0; i < cfg.MaxDepthPerTenant; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			q.Wait(context.Background(), Item{Tenant: "hog", ID: fmt.Sprintf("hog-%d", i), Tokens: 50})
		}(i)
	}
	waitForTenantDepth(t, q, "hog", cfg.MaxDepthPerTenant)

	res := q.Wait(context.Background(), Item{Tenant: "hog", ID: "hog-extra", Tokens: 50})
	if res.Outcome != OutcomeTenantFull {
		t.Errorf("outcome = %s, want %s: the per-tenant bound must be distinguishable from a global overload",
			res.Outcome, OutcomeTenantFull)
	}

	// A different tenant still gets in, which proves the bound is per-tenant rather
	// than global.
	other := make(chan Result, 1)
	go func() {
		other <- q.Wait(context.Background(), Item{Tenant: "other", ID: "other-1", Tokens: 50})
	}()
	waitForTenantDepth(t, q, "other", 1)
	if d := q.TenantDepth("other"); d != 1 {
		t.Errorf("a second tenant's depth = %d, want 1: one tenant's saturation must not exclude others", d)
	}
	wg.Wait()
	<-drainOrTimeout(t, other)
}

// TestTimeoutFiresAndReportsTheWait asserts a waiter that never fits gives up.
func TestTimeoutFiresAndReportsTheWait(t *testing.T) {
	b := newBucket(1000)
	b.mu.Lock()
	b.avail = 0
	b.mu.Unlock()

	cfg := testConfig()
	cfg.MaxWait = 120 * time.Millisecond
	q := mustQueue(t, cfg, b)

	start := time.Now()
	res := q.Wait(context.Background(), Item{Tenant: "a", ID: "doomed", Tokens: 500})
	elapsed := time.Since(start)

	if res.Outcome != OutcomeTimeout {
		t.Fatalf("outcome = %s, want %s", res.Outcome, OutcomeTimeout)
	}
	if elapsed < cfg.MaxWait {
		t.Errorf("gave up after %s, before the %s deadline", elapsed, cfg.MaxWait)
	}
	if elapsed > cfg.MaxWait+500*time.Millisecond {
		t.Errorf("gave up after %s, well past the %s deadline", elapsed, cfg.MaxWait)
	}
	if res.Waited <= 0 {
		t.Error("the result does not report how long the request waited")
	}
	// The depth must return to zero: a timed-out waiter left in the heap is a leak,
	// and it would make the depth accounting drift from reality.
	waitForDepth(t, q, 0)
}

// TestContextCancellationRemovesTheWaiterCleanly is the client-disconnect path.
//
// A cancelled waiter left in the queue occupies a slot that a live request could use,
// and in a limiter that means a disconnected client delays a connected one. The heap
// index bookkeeping exists so removal is O(log n) rather than a scan, and this test
// verifies removal actually happens.
func TestContextCancellationRemovesTheWaiterCleanly(t *testing.T) {
	b := newBucket(1000)
	b.mu.Lock()
	b.avail = 0
	b.mu.Unlock()
	q := mustQueue(t, testConfig(), b)

	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan Result, 1)
	go func() { done <- q.Wait(ctx, Item{Tenant: "a", ID: "gone", Tokens: 500}) }()
	waitForDepth(t, q, 1)

	cancel()
	select {
	case res := <-done:
		if res.Outcome != OutcomeCancelled {
			t.Errorf("outcome = %s, want %s", res.Outcome, OutcomeCancelled)
		}
		if !errors.Is(res.Err, context.Canceled) {
			t.Errorf("err = %v, want context.Canceled", res.Err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("a cancelled waiter did not return")
	}
	waitForDepth(t, q, 0)
	if d := q.TenantDepth("a"); d != 0 {
		t.Errorf("tenant depth = %d after cancellation, want 0", d)
	}
}

// TestManyCancellationsDoNotCorruptTheHeap stresses the removal path.
//
// Removing an arbitrary element from a heap is where index bookkeeping goes wrong, and
// the symptom of getting it wrong is not a crash but a queue that serves in the wrong
// order or loses waiters — which is exactly what the depth assertion here catches.
func TestManyCancellationsDoNotCorruptTheHeap(t *testing.T) {
	b := newBucket(1000)
	b.mu.Lock()
	b.avail = 0
	b.mu.Unlock()

	cfg := testConfig()
	cfg.MaxDepth = 256
	cfg.MaxDepthPerTenant = 256
	cfg.MaxWait = 5 * time.Second
	q := mustQueue(t, cfg, b)

	const n = 100
	cancels := make([]context.CancelFunc, n)
	done := make(chan Result, n)
	for i := 0; i < n; i++ {
		ctx, cancel := context.WithCancel(context.Background())
		cancels[i] = cancel
		go func(i int) {
			done <- q.Wait(ctx, Item{
				Tenant: fmt.Sprintf("t%d", i%7), ID: fmt.Sprintf("c-%d", i), Tokens: int64(50 + i),
			})
		}(i)
	}
	waitForDepth(t, q, n)

	// Cancel in a scrambled order, which is what exercises arbitrary-position removal
	// rather than the easy head or tail cases.
	for _, i := range []int{50, 3, 99, 17, 0, 76, 42} {
		cancels[i]()
	}
	for i := 0; i < n; i++ {
		cancels[i]()
	}

	for i := 0; i < n; i++ {
		select {
		case <-done:
		case <-time.After(5 * time.Second):
			t.Fatalf("only %d of %d waiters returned; the heap lost waiters", i, n)
		}
	}
	waitForDepth(t, q, 0)
}

// TestInfeasibleIsNeverEnqueued asserts a request that can never fit does not occupy
// the room until its deadline.
func TestInfeasibleIsNeverEnqueued(t *testing.T) {
	b := newBucket(100)
	q := mustQueue(t, testConfig(), b)

	start := time.Now()
	res := q.Wait(context.Background(), Item{Tenant: "a", ID: "too-big", Tokens: 5000})
	elapsed := time.Since(start)

	if res.Outcome != OutcomeInfeasible {
		t.Fatalf("outcome = %s, want %s", res.Outcome, OutcomeInfeasible)
	}
	if res.Attempts != 1 {
		t.Errorf("attempts = %d, want 1: an infeasible request must not be retried", res.Attempts)
	}
	if elapsed > 100*time.Millisecond {
		t.Errorf("an infeasible request took %s; it must be rejected at once rather than waiting for a condition that cannot occur", elapsed)
	}
	if d := q.Depth(); d != 0 {
		t.Errorf("depth = %d, want 0: an infeasible request must never be enqueued", d)
	}
}

// TestTheQueueDoesNotBusyPoll is a load-on-Redis property, not a performance nicety.
//
// A waiting room that retries in a tight loop hammers Redis hardest exactly when
// Redis is most backlogged, turning a fairness mechanism into a denial of service
// against its own dependency. The bound here is generous but a busy-poll would exceed
// it by orders of magnitude.
func TestTheQueueDoesNotBusyPoll(t *testing.T) {
	b := newBucket(1000)
	b.mu.Lock()
	b.avail = 0
	b.mu.Unlock()

	cfg := testConfig()
	cfg.MaxWait = 300 * time.Millisecond
	cfg.MinRetryInterval = 10 * time.Millisecond
	cfg.MaxRetryInterval = 50 * time.Millisecond
	q := mustQueue(t, cfg, b)

	res := q.Wait(context.Background(), Item{Tenant: "a", ID: "waiter", Tokens: 500})
	if res.Outcome != OutcomeTimeout {
		t.Fatalf("outcome = %s, want timeout", res.Outcome)
	}

	// With a 10ms floor over a 300ms wait, an event-driven queue makes at most ~30
	// attempts. A busy-polling one would make thousands.
	maxExpected := int64(cfg.MaxWait/cfg.MinRetryInterval) + 5
	if got := b.attempts.Load(); got > maxExpected {
		t.Errorf("the admitter was called %d times over a %s wait (floor %s, so at most ~%d); the queue is busy-polling",
			got, cfg.MaxWait, cfg.MinRetryInterval, maxExpected)
	}
	t.Logf("%d admission attempts over a %s wait", b.attempts.Load(), cfg.MaxWait)
}

// TestZeroRetryAfterIsFloored covers the specific busy-poll trigger: the limiter
// reports RetryAfter=0 when the shortfall rounds below a microsecond, and an unfloored
// queue would spin on it.
func TestZeroRetryAfterIsFloored(t *testing.T) {
	var attempts atomic.Int64
	a := AdmitterFunc(func(ctx context.Context, item Item) (Verdict, error) {
		attempts.Add(1)
		return Verdict{RetryAfter: 0}, nil
	})
	cfg := testConfig()
	cfg.MaxWait = 200 * time.Millisecond
	cfg.MinRetryInterval = 20 * time.Millisecond
	cfg.MaxRetryInterval = 50 * time.Millisecond
	q := mustQueue(t, cfg, a)

	res := q.Wait(context.Background(), Item{Tenant: "a", ID: "spin", Tokens: 10})
	if res.Outcome != OutcomeTimeout {
		t.Fatalf("outcome = %s, want timeout", res.Outcome)
	}
	maxExpected := int64(cfg.MaxWait/cfg.MinRetryInterval) + 5
	if got := attempts.Load(); got > maxExpected {
		t.Errorf("a RetryAfter of zero produced %d attempts in %s; it must be floored at %s (at most ~%d)",
			got, cfg.MaxWait, cfg.MinRetryInterval, maxExpected)
	}
}

// TestEveryRequestGetsExactlyOneOutcome is the accounting property under stress.
//
// A queue that loses a waiter hangs a request forever; one that delivers twice would
// double-settle a reservation. Both are silent, so this test counts.
func TestEveryRequestGetsExactlyOneOutcome(t *testing.T) {
	b := newBucket(2000)
	b.mu.Lock()
	b.avail = 500
	b.refillPerAttempt = 40
	b.mu.Unlock()

	cfg := testConfig()
	cfg.MaxDepth = 512
	cfg.MaxDepthPerTenant = 128
	cfg.MaxWait = 2 * time.Second
	q := mustQueue(t, cfg, b)

	const n = 300
	var wg sync.WaitGroup
	outcomes := make([]Outcome, n)
	for i := 0; i < n; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			// Mixed sizes and tenants, plus some cancellations, so every exit path is
			// exercised concurrently.
			ctx := context.Background()
			if i%11 == 0 {
				var cancel context.CancelFunc
				ctx, cancel = context.WithTimeout(ctx, 30*time.Millisecond)
				defer cancel()
			}
			size := int64(20 + (i%9)*90)
			res := q.Wait(ctx, Item{
				Tenant: fmt.Sprintf("t%d", i%5), ID: fmt.Sprintf("s-%d", i), Tokens: size,
			})
			outcomes[i] = res.Outcome
		}(i)
	}
	wg.Wait()

	counts := map[Outcome]int{}
	for i, o := range outcomes {
		if o == "" {
			t.Fatalf("request %d received no outcome; the queue lost a waiter", i)
		}
		counts[o]++
	}
	total := 0
	for _, c := range counts {
		total += c
	}
	if total != n {
		t.Errorf("accounted for %d outcomes, want %d", total, n)
	}
	t.Logf("outcomes: %v", counts)
	// The queue must return to empty. A residual depth means waiters were left behind.
	waitForDepth(t, q, 0)

	st := q.Stats()
	if st.Admitted == 0 {
		t.Error("nothing was admitted; the stress test did not exercise admission")
	}
}

// TestAdmitterErrorIsReportedNotSwallowed asserts a genuine failure surfaces.
func TestAdmitterErrorIsReportedNotSwallowed(t *testing.T) {
	want := errors.New("redis exploded")
	a := AdmitterFunc(func(ctx context.Context, item Item) (Verdict, error) {
		return Verdict{}, want
	})
	q := mustQueue(t, testConfig(), a)

	res := q.Wait(context.Background(), Item{Tenant: "a", ID: "r1", Tokens: 10})
	if res.Outcome != OutcomeError {
		t.Fatalf("outcome = %s, want %s", res.Outcome, OutcomeError)
	}
	if !errors.Is(res.Err, want) {
		t.Errorf("err = %v, want %v", res.Err, want)
	}
}

// TestCloseDrainsWaiters asserts shutdown does not leak the caller's goroutines.
//
// A waiter left blocked on its channel is a goroutine leak in the caller, and during
// shutdown that is every in-flight request at once.
func TestCloseDrainsWaiters(t *testing.T) {
	b := newBucket(1000)
	b.mu.Lock()
	b.avail = 0
	b.mu.Unlock()

	cfg := testConfig()
	cfg.MaxWait = 10 * time.Second
	q, err := New(cfg, b)
	if err != nil {
		t.Fatalf("new: %v", err)
	}

	const n = 8
	done := make(chan Result, n)
	for i := 0; i < n; i++ {
		go func(i int) {
			done <- q.Wait(context.Background(), Item{Tenant: "a", ID: fmt.Sprintf("d-%d", i), Tokens: 500})
		}(i)
	}
	waitForDepth(t, q, n)

	q.Close()
	for i := 0; i < n; i++ {
		select {
		case res := <-done:
			if res.Outcome != OutcomeCancelled {
				t.Errorf("waiter %d: outcome = %s, want cancelled on close", i, res.Outcome)
			}
		case <-time.After(2 * time.Second):
			t.Fatalf("only %d of %d waiters were released by Close; the rest are leaked goroutines", i, n)
		}
	}

	// A Wait after close must fail rather than block forever.
	res := q.Wait(context.Background(), Item{Tenant: "a", ID: "late", Tokens: 10})
	if res.Outcome.Admitted() {
		t.Error("a request was admitted after the queue was closed")
	}
}

// TestConfigValidationRejectsUnboundedShapes covers the config-level guards.
func TestConfigValidationRejectsUnboundedShapes(t *testing.T) {
	base := testConfig()

	perTenantTooBig := base
	perTenantTooBig.MaxDepthPerTenant = base.MaxDepth + 1
	if _, err := New(perTenantTooBig.withDefaults(), newBucket(10)); err == nil {
		t.Error("a per-tenant depth above the global depth was accepted; the per-tenant bound could never bind")
	}

	retryPastWait := base
	retryPastWait.MaxRetryInterval = base.MaxWait + time.Second
	if _, err := New(retryPastWait.withDefaults(), newBucket(10)); err == nil {
		t.Error("a retry interval exceeding the wait deadline was accepted; a waiter could be parked past its own deadline without one retry")
	}

	minAboveMax := base
	minAboveMax.MinRetryInterval = base.MaxRetryInterval + time.Second
	if _, err := New(minAboveMax.withDefaults(), newBucket(10)); err == nil {
		t.Error("a minimum retry interval above the maximum was accepted")
	}
}

// TestNilAdmitterIsRejected guards against a queue that would panic on first use.
func TestNilAdmitterIsRejected(t *testing.T) {
	if _, err := New(testConfig(), nil); err == nil {
		t.Error("a nil admitter was accepted; the queue would panic on first use")
	}
}

// --- helpers -------------------------------------------------------------

// waitForDepth polls until the queue reaches the expected depth.
//
// Polling rather than sleeping a fixed duration: a fixed sleep is either slower than
// necessary or flaky on a loaded machine, and these tests run under -race where
// everything is slower.
func waitForDepth(t *testing.T, q *Queue, want int) {
	t.Helper()
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		if q.Depth() == want {
			return
		}
		time.Sleep(time.Millisecond)
	}
	t.Fatalf("queue depth stayed at %d, never reached %d", q.Depth(), want)
}

func waitForTenantDepth(t *testing.T, q *Queue, tenant string, want int) {
	t.Helper()
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		if q.TenantDepth(tenant) == want {
			return
		}
		time.Sleep(time.Millisecond)
	}
	t.Fatalf("tenant %s depth stayed at %d, never reached %d", tenant, q.TenantDepth(tenant), want)
}

// drainOrTimeout returns a channel that yields once ch produces a value, so a test can
// clean up a background waiter without hanging if it never returns.
func drainOrTimeout(t *testing.T, ch <-chan Result) <-chan struct{} {
	t.Helper()
	out := make(chan struct{})
	go func() {
		defer close(out)
		select {
		case <-ch:
		case <-time.After(3 * time.Second):
			t.Log("a background waiter did not return within the cleanup window")
		}
	}()
	return out
}
