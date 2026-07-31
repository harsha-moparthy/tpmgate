package limiter

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/harsha-moparthy/tpmgate/internal/resp"
	"github.com/harsha-moparthy/tpmgate/internal/rscript"
)

// TestDecisionCodesMatchLua pins the Go constants against the Lua source.
//
// The decision codes are duplicated across a language boundary: admit.lua
// returns integers and this package interprets them. Nothing in the compiler or
// the test suite would notice if one side changed — the symptom would be an
// admit read as a reject, which is a total enforcement failure that still looks
// like a working limiter. So the Lua source is read and the numbers are asserted
// to be the ones this package expects.
func TestDecisionCodesMatchLua(t *testing.T) {
	src, err := luaSource("admit")
	if err != nil {
		t.Fatalf("read admit.lua: %v", err)
	}
	want := map[string]Decision{
		"ADMIT":        DecisionAdmit,
		"INSUFFICIENT": DecisionReject,
		"INFEASIBLE":   DecisionInfeasible,
		"DUPLICATE":    DecisionDuplicate,
	}
	for name, code := range want {
		// Match "local NAME = <n>" allowing the alignment padding the file uses.
		needle := "local " + name
		idx := strings.Index(src, needle)
		if idx < 0 {
			t.Fatalf("admit.lua does not define %s", name)
		}
		rest := src[idx+len(needle):]
		eq := strings.Index(rest, "=")
		if eq < 0 {
			t.Fatalf("admit.lua: %s has no assignment", name)
		}
		line := rest[eq+1:]
		if nl := strings.IndexByte(line, '\n'); nl >= 0 {
			line = line[:nl]
		}
		if cm := strings.Index(line, "--"); cm >= 0 {
			line = line[:cm]
		}
		var got int
		if _, err := fmt.Sscanf(strings.TrimSpace(line), "%d", &got); err != nil {
			t.Fatalf("admit.lua: %s value %q unparseable: %v", name, line, err)
		}
		if Decision(got) != code {
			t.Errorf("decision %s: admit.lua says %d, Go says %d", name, got, int(code))
		}
	}
}

// luaSource reads an embedded script through the loader's own accessor, so the
// test reads exactly the bytes that ship in the binary rather than a file that
// might differ from them.
func luaSource(name string) (string, error) {
	l, err := rscript.NewLoader(nil)
	if err != nil {
		return "", err
	}
	s, ok := l.Script(name)
	if !ok {
		return "", fmt.Errorf("no script %q", name)
	}
	return s.Source, nil
}

// TestAdmitBasicDecisions walks the four outcomes against a real server.
func TestAdmitBasicDecisions(t *testing.T) {
	f := newFixture(t)

	// A fresh tenant starts with a full bucket: they have consumed nothing, and
	// starting empty would reject every new tenant's first request.
	if got := f.admit("alice", 400); got.Decision != DecisionAdmit {
		t.Fatalf("first request: got %s, want admit", got.Decision)
	}
	if got := f.admit("alice", 400); got.Decision != DecisionAdmit {
		t.Fatalf("second request: got %s, want admit", got.Decision)
	}
	// 800 of 1000 reserved; 400 more does not fit.
	rej := f.admit("alice", 400)
	if rej.Decision != DecisionReject {
		t.Fatalf("third request: got %s, want reject", rej.Decision)
	}
	if rej.RetryAfter <= 0 {
		t.Errorf("a rejection must carry a positive RetryAfter so the client does not have to guess; got %s", rej.RetryAfter)
	}
	// 200 does fit, which proves the rejection was about size and not a latch.
	if got := f.admit("alice", 200); got.Decision != DecisionAdmit {
		t.Fatalf("small request into remaining headroom: got %s, want admit", got.Decision)
	}
}

// TestInfeasibleIsNotReject asserts the distinction that prevents a hang.
//
// A request larger than the tenant's whole capacity can never be satisfied. If
// it were reported as an ordinary rejection, the waiting room would accept it and
// it would sit there until its deadline, occupying a slot a satisfiable request
// could have used. The two outcomes must be distinguishable at the API.
func TestInfeasibleIsNotReject(t *testing.T) {
	f := newFixture(t)
	res := f.admit("bob", f.Limit.Capacity()+1)
	if res.Decision != DecisionInfeasible {
		t.Fatalf("request larger than capacity: got %s, want infeasible", res.Decision)
	}
	if res.Decision.Retryable() {
		t.Error("an infeasible request must not report itself retryable: waiting cannot make it fit")
	}
	if res.RetryAfter != 0 {
		t.Errorf("an infeasible request must not suggest a retry delay, got %s", res.RetryAfter)
	}
	// Exactly at capacity must be feasible: the boundary belongs to the tenant.
	if got := f.admit("bob", f.Limit.Capacity()); got.Decision != DecisionAdmit {
		t.Errorf("a request exactly at capacity: got %s, want admit", got.Decision)
	}
}

// TestDuplicateRequestIDDoesNotDoubleReserve is the retry-safety property.
//
// Clients retry, and an agent retrying a request whose response it never saw is
// routine. If a repeated request id took a second reservation, the first would be
// orphaned and its tokens leaked until the sweep — so a client retrying three
// times would hold triple the capacity.
func TestDuplicateRequestIDDoesNotDoubleReserve(t *testing.T) {
	f := newFixture(t)

	first := f.admitID("carol", "req-1", 300)
	if first.Decision != DecisionAdmit {
		t.Fatalf("first: got %s, want admit", first.Decision)
	}
	before := f.inspect("carol")

	for i := 0; i < 5; i++ {
		dup := f.admitID("carol", "req-1", 300)
		if dup.Decision != DecisionDuplicate {
			t.Fatalf("retry %d: got %s, want duplicate", i, dup.Decision)
		}
	}

	after := f.inspect("carol")
	if after.ReservedTokens != before.ReservedTokens {
		t.Errorf("five retries changed reserved tokens from %d to %d; a duplicate must not take a second hold",
			before.ReservedTokens, after.ReservedTokens)
	}
	if after.Outstanding != 1 {
		t.Errorf("outstanding reservations = %d, want 1: the retries must not have created new holds", after.Outstanding)
	}
}

// TestNoConcurrentOverAdmission is the project's guaranteed property.
//
// Many goroutines admit simultaneously against a bucket that fits only a few of
// them. The invariant asserted is the one in the package doc:
//
//	available + reserved <= capacity
//
// with no slack. This is the test that would fail if the read-modify-write were
// split across a network round trip instead of living in one atomic script, and
// it is deliberately run with far more concurrency than headroom so that a racy
// implementation cannot pass by luck.
func TestNoConcurrentOverAdmission(t *testing.T) {
	f := newFixture(t)
	const (
		workers = 200
		est     = 100 // capacity 1000 => exactly 10 can fit
	)
	var (
		wg       sync.WaitGroup
		mu       sync.Mutex
		admitted int
		rejected int
	)
	for i := 0; i < workers; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
			defer cancel()
			res, err := f.Lim.Admit(ctx, f.Limit, Request{
				Tenant:          "swarm",
				ID:              fmt.Sprintf("c-%d", i),
				EstimatedTokens: est,
			})
			if err != nil {
				t.Errorf("admit %d: %v", i, err)
				return
			}
			mu.Lock()
			defer mu.Unlock()
			if res.Decision == DecisionAdmit {
				admitted++
			} else {
				rejected++
			}
		}(i)
	}
	wg.Wait()

	wantAdmitted := int(f.Limit.Capacity() / est)
	if admitted != wantAdmitted {
		t.Errorf("admitted %d of %d concurrent requests, want exactly %d: more means the bucket was over-admitted, fewer means capacity was lost",
			admitted, workers, wantAdmitted)
	}
	if admitted+rejected != workers {
		t.Errorf("accounted for %d decisions, want %d", admitted+rejected, workers)
	}

	st := f.inspect("swarm")
	if st.ReservedTokens != int64(admitted)*est {
		t.Errorf("reserved %d tokens but admitted %d requests of %d tokens (= %d)",
			st.ReservedTokens, admitted, est, int64(admitted)*est)
	}
	// The burst consumed the whole bucket, and only microseconds of refill have
	// elapsed, so headroom must be essentially zero. Asserting "small" rather than
	// "exactly zero" is deliberate: refill is continuous and real time passed
	// during the test, so demanding exactly zero would be asserting that the clock
	// stood still.
	if st.AvailableTokens > est {
		t.Errorf("available = %d immediately after the bucket was drained; a full request (%d tokens) still fits, so the burst did not consume the capacity it claimed",
			st.AvailableTokens, est)
	}
}

// TestRefillContinuesDuringLongReservations pins behaviour that looks like a bug
// and is not.
//
// A tenant holding a reservation for a long stream keeps earning tokens while it
// runs. That means `available + reserved` can exceed capacity, which reads like a
// leak — and the tempting "fix" is to freeze refill until every reservation
// settles. That fix would penalise exactly the long-running requests this limiter
// exists to handle: a tenant with one 60-second stream in flight would earn
// nothing for a minute, so their sustained throughput would collapse to one
// request per stream duration regardless of their configured rate.
//
// This test exists so that reasoning is recorded as an executable assertion rather
// than a comment someone can talk themselves out of.
func TestRefillContinuesDuringLongReservations(t *testing.T) {
	f := newFixture(t)

	// Reserve the entire capacity and leave the reservation outstanding, as a
	// long-running stream would.
	if got := f.admitID("uma", "long-stream", f.Limit.Capacity()); got.Decision != DecisionAdmit {
		t.Fatalf("setup admit: got %s", got.Decision)
	}
	if st := f.inspect("uma"); st.AvailableTokens != 0 {
		t.Fatalf("available = %d immediately after reserving the full capacity, want 0", st.AvailableTokens)
	}

	// A full window elapses while the stream is still running.
	f.backdateBucket("uma", time.Minute)

	st := f.inspect("uma")
	if st.AvailableTokens != f.Limit.Capacity() {
		t.Errorf("available = %d after a full window elapsed with a reservation outstanding, want the capacity %d: refill must not stall on outstanding reservations",
			st.AvailableTokens, f.Limit.Capacity())
	}
	if st.ReservedTokens != f.Limit.Capacity() {
		t.Errorf("reserved = %d, want %d: the reservation must still be held", st.ReservedTokens, f.Limit.Capacity())
	}
	// The tenant's next request is correctly admitted against the newly-earned
	// window, which is the point of the whole arrangement.
	if got := f.admit("uma", 100); got.Decision != DecisionAdmit {
		t.Errorf("a tenant that earned a fresh window while streaming got %s, want admit", got.Decision)
	}

	// And settling the long stream still charges it correctly against the bucket
	// rather than the refund being lost.
	s := f.settle("uma", "long-stream", f.Limit.Capacity(), true)
	if !s.Settled {
		t.Fatal("the long stream's reservation did not settle")
	}
	if s.HeldTokens != f.Limit.Capacity() || s.ActualTokens != f.Limit.Capacity() {
		t.Errorf("settlement held=%d actual=%d, want %d/%d", s.HeldTokens, s.ActualTokens, f.Limit.Capacity(), f.Limit.Capacity())
	}
}

// TestSettleIsIdempotent is the property the accounting's safety rests on.
//
// A stream can end more than once from the limiter's point of view: the handler
// settles on completion, a disconnect path settles on cleanup, and a retried
// settlement arrives after a network timeout. If the second settlement credited
// the refund again, a caller could inflate a tenant's bucket by retrying — which
// would mean the limiter has no bound at all.
func TestSettleIsIdempotent(t *testing.T) {
	f := newFixture(t)

	f.admitID("dave", "r1", 500)
	first := f.settle("dave", "r1", 100, true)
	if !first.Settled {
		t.Fatalf("first settle did not apply: %+v", first)
	}
	// The no-mutation half of the property is asserted on the *stored* bucket,
	// not on Inspect: the projected value refills with wall time, so ten
	// round trips would legitimately move it by a token or so. See storedBucket.
	availFirst, resvFirst := f.storedBucket("dave")

	for i := 0; i < 10; i++ {
		again := f.settle("dave", "r1", 100, true)
		if again.Settled {
			t.Fatalf("settle %d applied a second time; the refund would be credited twice", i)
		}
		if again.Reason != "unknown" {
			t.Errorf("repeat settle %d: reason %q, want \"unknown\"", i, again.Reason)
		}
	}

	availRepeats, resvRepeats := f.storedBucket("dave")
	if availRepeats != availFirst {
		t.Errorf("ten repeat settlements moved the stored bucket from %d to %d; settlement must be idempotent",
			availFirst, availRepeats)
	}
	if resvRepeats != resvFirst {
		t.Errorf("ten repeat settlements moved stored reservations from %d to %d", resvFirst, resvRepeats)
	}
	afterRepeats := f.inspect("dave")
	if afterRepeats.Counters.SettleUnknown != 10 {
		t.Errorf("settle_unknown counter = %d, want 10: repeat settlements must be counted, not silently ignored",
			afterRepeats.Counters.SettleUnknown)
	}
}

// TestSettleUnknownIDCreditsNothing closes the mint-capacity hole.
//
// If settling an id that holds no reservation credited tokens, a client could
// call settle in a loop with random ids and refill its own bucket. The script
// must credit only against a reservation that exists.
func TestSettleUnknownIDCreditsNothing(t *testing.T) {
	f := newFixture(t)
	f.admitID("eve", "real", 400)
	// Compared on the stored bucket, not Inspect: twenty round trips of refill
	// projection would move the projected value on their own. See storedBucket.
	availBefore, resvBefore := f.storedBucket("eve")

	for i := 0; i < 20; i++ {
		s := f.settle("eve", fmt.Sprintf("fabricated-%d", i), 10_000, true)
		if s.Settled {
			t.Fatalf("settling a fabricated id %d reported Settled; that would mint capacity", i)
		}
	}
	availAfter, resvAfter := f.storedBucket("eve")
	if availAfter != availBefore {
		t.Errorf("stored available moved from %d to %d by settling ids that never existed",
			availBefore, availAfter)
	}
	if resvAfter != resvBefore {
		t.Errorf("stored reservations moved from %d to %d", resvBefore, resvAfter)
	}
}

// TestOverEstimateIsRefunded covers the ordinary true-up direction.
func TestOverEstimateIsRefunded(t *testing.T) {
	f := newFixture(t)
	f.admitID("frank", "r1", 800)
	mid := f.inspect("frank")
	if mid.AvailableTokens != 200 {
		t.Fatalf("after reserving 800 of 1000, available = %d, want 200", mid.AvailableTokens)
	}

	s := f.settle("frank", "r1", 300, true)
	if !s.Settled {
		t.Fatal("settle did not apply")
	}
	if s.HeldTokens != 800 || s.ActualTokens != 300 {
		t.Errorf("settlement reported held=%d actual=%d, want 800/300", s.HeldTokens, s.ActualTokens)
	}
	if s.EstimatorError() != -500 {
		t.Errorf("estimator error = %d, want -500 (estimate was 500 too high)", s.EstimatorError())
	}
	after := f.inspect("frank")
	if after.AvailableTokens != 700 {
		t.Errorf("available = %d after refunding 500 of an 800 hold against 300 actual, want 700", after.AvailableTokens)
	}
	if after.ReservedTokens != 0 {
		t.Errorf("reserved = %d after the only reservation settled, want 0", after.ReservedTokens)
	}
	if after.Counters.TokensOver != 500 {
		t.Errorf("tok_over = %d, want 500", after.Counters.TokensOver)
	}
}

// TestUnderEstimateChargesTheShortfallAndCanGoNegative is the bound, not a
// guarantee — and this test exists to pin the *direction* of the design choice.
//
// When a completion runs longer than estimated, the tokens were already
// generated by the time anyone knew. The limiter cannot un-spend them, so the
// only honest options are to charge the shortfall (driving the bucket negative,
// so the tenant admits nothing until refill clears the debt) or to forgive it.
// Forgiving would let a tenant whose completions consistently exceed the estimate
// exceed their limit forever, so the debt is deliberate. A future change that
// "fixed" the negative balance by clamping at zero would silently remove the
// enforcement, and this test is what would catch it.
func TestUnderEstimateChargesTheShortfallAndCanGoNegative(t *testing.T) {
	f := newFixture(t)

	// Two requests are admitted cheaply — 100 tokens estimated each, so together
	// they reserve only a fifth of the capacity and the limiter has no reason to
	// reject either. Each then consumes 800 tokens: 1600 against a capacity of
	// 1000. That is the over-admission the package doc names as bounded rather
	// than prevented, and it happens because the tokens were generated before
	// anyone could know the estimate was low.
	f.admitID("grace", "r1", 100)
	f.admitID("grace", "r2", 100)

	s1 := f.settle("grace", "r1", 800, true)
	if !s1.Settled {
		t.Fatal("first settle did not apply")
	}
	if s1.EstimatorError() != 700 {
		t.Errorf("estimator error = %d, want +700 (the estimate was 700 too low)", s1.EstimatorError())
	}
	// After the first settlement: 1000 capacity, 100 still held by r2, 800 spent.
	if got := f.inspect("grace").AvailableTokens; got != 100 {
		t.Errorf("available after the first under-estimated settlement = %d, want 100", got)
	}

	s2 := f.settle("grace", "r2", 800, true)
	if !s2.Settled {
		t.Fatal("second settle did not apply")
	}

	st := f.inspect("grace")
	// 1600 tokens consumed against a 1000 capacity leaves the tenant 600 in debt.
	if st.AvailableTokens >= 0 {
		t.Errorf("available = %d; an under-estimate must leave the tenant in debt rather than forgiving the excess, or a tenant whose completions consistently run long would exceed their limit forever",
			st.AvailableTokens)
	}
	if want := int64(-600); st.AvailableTokens != want {
		t.Errorf("available = %d, want %d (1000 capacity minus 1600 consumed)", st.AvailableTokens, want)
	}
	if st.Counters.TokensUnder != 1400 {
		t.Errorf("tok_under = %d, want 1400 (700 per request)", st.Counters.TokensUnder)
	}
	// The debt must actually deny admission — otherwise it is bookkeeping with no
	// enforcement behind it, and the "bound" would be a description of nothing.
	if got := f.admit("grace", 1); got.Decision != DecisionReject {
		t.Errorf("a tenant in debt got %s for a 1-token request, want reject", got.Decision)
	}

	// And the debt must clear by refill rather than persisting: the overshoot is
	// one window's worth, not a permanent penalty.
	f.backdateBucket("grace", 2*time.Minute)
	if got := f.inspect("grace").AvailableTokens; got != f.Limit.Capacity() {
		t.Errorf("available = %d after two windows of refill, want the capacity %d: the debt must clear",
			got, f.Limit.Capacity())
	}
}

// TestDebtIsFlooredAtCapacity documents the one forgiveness term in the design.
//
// A single pathological request could otherwise put a tenant so deep into debt
// that they are effectively banned for hours. The floor at -capacity bounds that,
// and it IS a real forgiveness term — a tenant who consumes many times their
// capacity in one request does not pay all of it back. It is named here rather
// than hidden, because a reader auditing the enforcement needs to know the one
// place tokens are written off.
func TestDebtIsFlooredAtCapacity(t *testing.T) {
	f := newFixture(t)
	f.admitID("victor", "r1", 10)

	// Consume a hundred times the capacity in one request.
	if s := f.settle("victor", "r1", 100*f.Limit.Capacity(), true); !s.Settled {
		t.Fatal("settle did not apply")
	}
	st := f.inspect("victor")
	if st.AvailableTokens != -f.Limit.Capacity() {
		t.Errorf("available = %d, want exactly -%d: debt is floored at one capacity so a single request cannot ban a tenant indefinitely",
			st.AvailableTokens, f.Limit.Capacity())
	}
	// The full overage is still recorded, so the forgiveness is visible in the
	// counters even though it is not charged to the bucket.
	if want := 100*f.Limit.Capacity() - 10; st.Counters.TokensUnder != want {
		t.Errorf("tok_under = %d, want %d: the true estimator error must be recorded even where the debt is floored",
			st.Counters.TokensUnder, want)
	}
}

// TestNonBillableSettlementRefundsEverything covers the failure path.
//
// A request that failed before the provider generated anything cost the tenant
// nothing. Charging for it would bill a tenant for the infrastructure's own
// failure.
func TestNonBillableSettlementRefundsEverything(t *testing.T) {
	f := newFixture(t)
	f.admitID("henry", "r1", 600)
	s := f.settle("henry", "r1", 0, false)
	if !s.Settled {
		t.Fatal("settle did not apply")
	}
	st := f.inspect("henry")
	if st.AvailableTokens != f.Limit.Capacity() {
		t.Errorf("available = %d after a non-billable settlement, want the full capacity %d",
			st.AvailableTokens, f.Limit.Capacity())
	}
	if st.ReservedTokens != 0 {
		t.Errorf("reserved = %d, want 0", st.ReservedTokens)
	}
}

// TestNegativeActualIsRefused closes a second mint-capacity hole.
//
// A caller reporting a negative token count — a bug, or a hostile client trying
// to inflate its bucket — must be refused rather than clamped. Clamping would
// convert the bad input into a plausible-looking zero-cost settlement, hiding the
// bug and granting the refund.
func TestNegativeActualIsRefused(t *testing.T) {
	f := newFixture(t)
	f.admitID("iris", "r1", 500)
	// Stored bucket, not Inspect: the projection refills with wall time and this
	// assertion is about the refusal writing nothing. See storedBucket.
	availBefore, _ := f.storedBucket("iris")

	s := f.settle("iris", "r1", -1_000_000, true)
	if s.Settled {
		t.Fatal("a negative actual token count was accepted; it must be refused")
	}
	if s.Reason != "negative" {
		t.Errorf("reason = %q, want \"negative\"", s.Reason)
	}
	availAfter, _ := f.storedBucket("iris")
	if availAfter != availBefore {
		t.Errorf("stored available moved from %d to %d on a refused settlement", availBefore, availAfter)
	}
	after := f.inspect("iris")
	// The reservation must survive so the sweep can reclaim it honestly.
	if after.Outstanding != 1 {
		t.Errorf("outstanding = %d after a refused settlement, want 1: the hold must remain for the sweep", after.Outstanding)
	}
}

// TestRefillIsExactOverAWindow checks the token-bucket arithmetic.
//
// The bucket is drained, then its timestamp is rewound to simulate elapsed time
// rather than sleeping — a suite that slept through a fraction of a 60-second
// window would take minutes and still exercise only a sliver of the refill range.
func TestRefillIsExactOverAWindow(t *testing.T) {
	f := newFixture(t)
	// Drain the bucket completely and settle at the full estimate so nothing is
	// refunded: available should be exactly zero.
	f.admitID("jack", "r1", 1000)
	f.settle("jack", "r1", 1000, true)
	if st := f.inspect("jack"); st.AvailableTokens != 0 {
		t.Fatalf("available = %d after spending the full capacity, want 0", st.AvailableTokens)
	}

	// Half a window of elapsed time refills half the rate.
	f.backdateBucket("jack", 30*time.Second)
	st := f.inspect("jack")
	if st.AvailableTokens != 500 {
		t.Errorf("after half a window, available = %d, want 500", st.AvailableTokens)
	}

	// A full window refills to capacity and no further: the bucket saturates.
	f.backdateBucket("jack", 10*time.Minute)
	st = f.inspect("jack")
	if st.AvailableTokens != f.Limit.Capacity() {
		t.Errorf("after ten windows, available = %d, want the capacity %d (the bucket must saturate, not accumulate)",
			st.AvailableTokens, f.Limit.Capacity())
	}
}

// TestClockGoingBackwardsDoesNotRemoveTokens covers the NTP-correction clamp.
//
// If the server's clock steps backwards, elapsed time goes negative. Without a
// clamp, the refill term would subtract tokens a tenant had already earned. The
// clamp makes a backward step cost some refill instead of corrupting the bucket,
// which is the conservative direction.
func TestClockGoingBackwardsDoesNotRemoveTokens(t *testing.T) {
	f := newFixture(t)
	f.admitID("kate", "r1", 500)
	f.settle("kate", "r1", 500, true)
	before := f.inspect("kate")

	// Push the bucket's timestamp into the future, which is what a backwards
	// clock step looks like from the bucket's point of view.
	f.backdateBucket("kate", -10*time.Minute)

	after := f.inspect("kate")
	if after.AvailableTokens < before.AvailableTokens {
		t.Errorf("available fell from %d to %d when the clock appeared to move backwards; tokens already earned must not be removed",
			before.AvailableTokens, after.AvailableTokens)
	}
	// And admission must still work rather than being wedged.
	if got := f.admit("kate", 100); got.Decision != DecisionAdmit {
		t.Errorf("after an apparent backwards clock step, a small request got %s, want admit", got.Decision)
	}
}

// TestIdleTenantRefillStaysExactAcrossLongGaps guards the second refill clamp.
//
// An idle tenant's elapsed time can be days. Without clamping, limit × elapsed
// exceeds 2^53 and Lua's double arithmetic stops being exact — silently. The
// clamp bounds the intermediate product by capacity, which validation has already
// proven fits. The observable consequence of getting this wrong is a bucket that
// is off by a few tokens, or wildly wrong, after a long idle period.
func TestIdleTenantRefillStaysExactAcrossLongGaps(t *testing.T) {
	f := newFixture(t)
	f.admitID("liam", "r1", 1000)
	f.settle("liam", "r1", 1000, true)

	for _, gap := range []time.Duration{
		time.Hour,
		24 * time.Hour,
		30 * 24 * time.Hour,
		365 * 24 * time.Hour,
	} {
		f.backdateBucket("liam", gap)
		st := f.inspect("liam")
		if st.AvailableTokens != f.Limit.Capacity() {
			t.Errorf("after an idle gap of %s, available = %d, want exactly the capacity %d",
				gap, st.AvailableTokens, f.Limit.Capacity())
		}
	}
}

// TestTenantsAreIsolated asserts that one tenant's spend cannot deny another.
func TestTenantsAreIsolated(t *testing.T) {
	f := newFixture(t)
	// Exhaust one tenant entirely.
	f.admitID("noisy", "r1", 1000)
	if got := f.admit("noisy", 1); got.Decision != DecisionReject {
		t.Fatalf("the exhausted tenant got %s, want reject", got.Decision)
	}
	// A different tenant is unaffected.
	if got := f.admit("quiet", 1000); got.Decision != DecisionAdmit {
		t.Errorf("an unrelated tenant got %s while another was exhausted, want admit", got.Decision)
	}
}

// TestSweepReclaimsAbandonedReservations covers the crashed-node recovery path.
//
// A reservation whose holder died is never settled. Without reclamation its
// tokens are withdrawn from the tenant's capacity permanently — a leak that ends
// with a tenant limited to nothing and no error explaining why.
func TestSweepReclaimsAbandonedReservations(t *testing.T) {
	f := newFixture(t)
	for i := 0; i < 5; i++ {
		if got := f.admitID("mia", fmt.Sprintf("abandoned-%d", i), 200); got.Decision != DecisionAdmit {
			t.Fatalf("setup admit %d: got %s", i, got.Decision)
		}
	}
	st := f.inspect("mia")
	if st.Outstanding != 5 || st.AvailableTokens != 0 {
		t.Fatalf("setup: outstanding=%d available=%d, want 5 and 0", st.Outstanding, st.AvailableTokens)
	}

	// Simulate the holders dying: the reservations pass their hold TTL unsettled.
	f.expireReservations("mia")
	if st := f.inspect("mia"); st.Expired != 5 {
		t.Fatalf("expected 5 expired reservations, got %d", st.Expired)
	}

	ctx, cancel := f.ctx()
	defer cancel()
	sw, err := f.Lim.SweepAll(ctx, f.Limit, "mia", 2, 16)
	if err != nil {
		t.Fatalf("sweep: %v", err)
	}
	if sw.Swept != 5 {
		t.Errorf("swept %d reservations, want 5", sw.Swept)
	}
	if sw.ReclaimedTokens != 1000 {
		t.Errorf("reclaimed %d tokens, want 1000", sw.ReclaimedTokens)
	}
	after := f.inspect("mia")
	if after.Outstanding != 0 {
		t.Errorf("outstanding = %d after the sweep, want 0", after.Outstanding)
	}
	if after.AvailableTokens != f.Limit.Capacity() {
		t.Errorf("available = %d after reclaiming every abandoned hold, want the full capacity %d",
			after.AvailableTokens, f.Limit.Capacity())
	}
}

// TestLazySweepIsBoundedPerAdmission asserts the bound that keeps one tenant's
// crashed node from stalling every other tenant's decision.
//
// Redis runs scripts on one thread and does not preempt them, so an unbounded
// inline sweep would block the whole keyspace for as long as the backlog takes.
func TestLazySweepIsBoundedPerAdmission(t *testing.T) {
	const sweepMax = 3
	f := newFixture(t, func(c *Config) { c.LazySweepMax = sweepMax })

	const n = 10
	for i := 0; i < n; i++ {
		f.admitID("nora", fmt.Sprintf("stale-%d", i), 100)
	}
	f.expireReservations("nora")

	res := f.admit("nora", 1)
	if res.Swept > sweepMax {
		t.Errorf("one admission swept %d reservations, want at most the configured %d", res.Swept, sweepMax)
	}
	if res.Swept == 0 {
		t.Error("the admission swept nothing; the lazy sweep must make progress so the system self-heals without a background job")
	}
	if st := f.inspect("nora"); st.Expired == 0 {
		t.Error("the lazy sweep cleared the entire backlog in one call, so it is not bounded")
	}
}

// TestSweepDoesNotTouchLiveReservations is the mirror-image safety check.
//
// A sweep that reclaimed a reservation whose request is still generating would
// make the sweep itself a source of over-admission: the tokens that request goes
// on to use are charged against a hold that no longer exists.
func TestSweepDoesNotTouchLiveReservations(t *testing.T) {
	f := newFixture(t)
	f.admitID("owen", "live-1", 300)
	f.admitID("owen", "live-2", 300)

	ctx, cancel := f.ctx()
	defer cancel()
	sw, err := f.Lim.Sweep(ctx, f.Limit, "owen", 100)
	if err != nil {
		t.Fatalf("sweep: %v", err)
	}
	if sw.Swept != 0 {
		t.Errorf("the sweep reclaimed %d live reservations, want 0", sw.Swept)
	}
	st := f.inspect("owen")
	if st.Outstanding != 2 {
		t.Errorf("outstanding = %d after sweeping live reservations, want 2", st.Outstanding)
	}
	if st.ReservedTokens != 600 {
		t.Errorf("reserved = %d, want 600", st.ReservedTokens)
	}
}

// TestSettleAfterSweepDoesNotDoubleCredit is the interaction that would
// otherwise be a silent over-admission.
//
// If a reservation is swept as abandoned and then its (slow) request finally
// settles, crediting the refund a second time would inflate the bucket by the
// held amount. The settlement must find nothing to settle.
func TestSettleAfterSweepDoesNotDoubleCredit(t *testing.T) {
	f := newFixture(t)
	f.admitID("pete", "slow", 400)
	f.expireReservations("pete")

	ctx, cancel := f.ctx()
	defer cancel()
	if _, err := f.Lim.SweepAll(ctx, f.Limit, "pete", 10, 8); err != nil {
		t.Fatalf("sweep: %v", err)
	}
	// Stored bucket, not Inspect: the projected value refills with wall time
	// between the two reads, and the property here is that the late settlement
	// writes nothing. See storedBucket.
	availSweep, _ := f.storedBucket("pete")

	s := f.settle("pete", "slow", 100, true)
	if s.Settled {
		t.Fatal("settling a swept reservation reported Settled; the refund would be credited twice")
	}
	availSettle, _ := f.storedBucket("pete")
	if availSettle != availSweep {
		t.Errorf("stored available moved from %d to %d when a swept reservation settled",
			availSweep, availSettle)
	}
}

// TestFailClosedRejectsWhenRedisIsDown checks the policy is actually applied,
// and that the error type distinguishes "you are over your limit" from "the
// limiter is broken" — which map to different HTTP statuses and different client
// behaviour.
func TestFailClosedRejectsWhenRedisIsDown(t *testing.T) {
	f := newFixture(t, func(c *Config) { c.OnRedisError = PolicyFailClosed })
	f.Redis.Kill(t)

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	res, err := f.Lim.Admit(ctx, f.Limit, Request{Tenant: "x", ID: "r1", EstimatedTokens: 10})
	if res.Decision != DecisionReject {
		t.Errorf("with Redis down and fail-closed, decision = %s, want reject", res.Decision)
	}
	var unavail *UnavailableError
	if !errors.As(err, &unavail) {
		t.Errorf("error = %v, want an *UnavailableError so the caller can answer 503 rather than 429", err)
	}
}

// TestFailOpenAdmitsButSaysSo is the other half of the policy.
//
// The result must both admit the request and mark it unenforced. Collapsing those
// into a plain admit would make a fail-open admission indistinguishable in logs
// and metrics from an enforced one, which is how an operator ends up believing a
// limit held through an outage it did not.
func TestFailOpenAdmitsButSaysSo(t *testing.T) {
	f := newFixture(t, func(c *Config) { c.OnRedisError = PolicyFailOpen })
	f.Redis.Kill(t)

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	res, err := f.Lim.Admit(ctx, f.Limit, Request{Tenant: "x", ID: "r1", EstimatedTokens: 10})
	if !res.Decision.Admitted() {
		t.Errorf("with Redis down and fail-open, decision = %s, want admit", res.Decision)
	}
	if !res.FailedOpen {
		t.Error("the result must record that the limit was not enforced for this request")
	}
	var unenf *UnenforcedError
	if !errors.As(err, &unenf) {
		t.Errorf("error = %v, want an *UnenforcedError alongside the admitting result", err)
	}
}

// TestScriptsRecoverFromScriptFlush covers the NOSCRIPT path.
//
// A Redis restart or a SCRIPT FLUSH empties the server's script cache. Without
// recovery, every subsequent EVALSHA fails and the limiter is down until every
// gateway node is redeployed — so this is the difference between a blip and an
// incident.
func TestScriptsRecoverFromScriptFlush(t *testing.T) {
	f := newFixture(t)
	if got := f.admit("quinn", 100); got.Decision != DecisionAdmit {
		t.Fatalf("before flush: got %s", got.Decision)
	}

	f.raw(resp.String("SCRIPT"), resp.String("FLUSH"))

	// The next call must reload transparently rather than failing.
	if got := f.admit("quinn", 100); got.Decision != DecisionAdmit {
		t.Errorf("after SCRIPT FLUSH: got %s, want admit via transparent reload", got.Decision)
	}
}

// TestInspectDoesNotMutate is the observability-honesty property.
//
// Inspect applies refill to what it returns but must not write it back. If it
// persisted the refill it would also advance the bucket's timestamp, making a
// monitoring scrape indistinguishable from traffic — the observability system
// would become a participant in the thing it observes.
func TestInspectDoesNotMutate(t *testing.T) {
	f := newFixture(t)
	f.admitID("rita", "r1", 400)
	f.settle("rita", "r1", 400, true)

	k := f.keys("rita")
	read := func() (string, string) {
		v := f.raw(resp.String("HMGET"), resp.String(k.Bucket), resp.String("avail"), resp.String("ts"))
		return string(v.Elems[0].Str), string(v.Elems[1].Str)
	}
	availBefore, tsBefore := read()

	for i := 0; i < 5; i++ {
		f.inspect("rita")
	}
	availAfter, tsAfter := read()
	if availBefore != availAfter || tsBefore != tsAfter {
		t.Errorf("five Inspect calls changed the stored bucket from (avail=%s ts=%s) to (avail=%s ts=%s); inspection must be read-only",
			availBefore, tsBefore, availAfter, tsAfter)
	}
}

// TestInspectMatchesAdmitRefill pins the duplicated refill arithmetic.
//
// admit.lua and inspect.lua each implement the refill, because Redis Lua has no
// include mechanism. That duplication is a real hazard: if the clamping rules
// drift apart, the monitor disagrees with the enforcer, which is the worst kind
// of observability bug because it makes the enforcer look broken. This test
// compares them directly at several bucket levels.
func TestInspectMatchesAdmitRefill(t *testing.T) {
	f := newFixture(t)
	f.admitID("sam", "r1", 1000)
	f.settle("sam", "r1", 1000, true)

	for _, gap := range []time.Duration{
		0,
		time.Second,
		15 * time.Second,
		30 * time.Second,
		59 * time.Second,
		time.Minute,
		2 * time.Minute,
	} {
		f.backdateBucket("sam", gap)

		st := f.inspect("sam")

		// Peek runs admit.lua in dry-run mode, so it reports the enforcer's own
		// view of available headroom without taking a reservation.
		ctx, cancel := f.ctx()
		pk, err := f.Lim.Peek(ctx, f.Limit, Request{Tenant: "sam", ID: "peek", EstimatedTokens: 0})
		cancel()
		if err != nil {
			t.Fatalf("peek at gap %s: %v", gap, err)
		}

		// The two calls happen microseconds apart, so a tiny refill difference is
		// expected and is not drift. The tolerance is one token, which at 1000
		// tokens per minute is 60ms of refill — far more than the gap between two
		// loopback round trips, and far less than any real clamping disagreement.
		diff := st.AvailableTokens - pk.AvailableTokens
		if diff < -1 || diff > 1 {
			t.Errorf("at gap %s: inspect says %d available, admit says %d (difference %d); the duplicated refill logic has drifted",
				gap, st.AvailableTokens, pk.AvailableTokens, diff)
		}
		// Undo the backdate for the next iteration.
		f.backdateBucket("sam", -gap)
	}
}

// TestPeekDoesNotReserve asserts the dry-run path takes nothing.
func TestPeekDoesNotReserve(t *testing.T) {
	f := newFixture(t)
	f.admitID("tara", "r1", 100)
	before := f.inspect("tara")

	ctx, cancel := f.ctx()
	defer cancel()
	for i := 0; i < 10; i++ {
		if _, err := f.Lim.Peek(ctx, f.Limit, Request{Tenant: "tara", ID: fmt.Sprintf("p-%d", i), EstimatedTokens: 500}); err != nil {
			t.Fatalf("peek %d: %v", i, err)
		}
	}
	after := f.inspect("tara")
	if after.ReservedTokens != before.ReservedTokens || after.Outstanding != before.Outstanding {
		t.Errorf("ten peeks changed reserved from %d to %d and outstanding from %d to %d; Peek must not reserve",
			before.ReservedTokens, after.ReservedTokens, before.Outstanding, after.Outstanding)
	}
}

// TestFreshTenantStartsFull documents the cold-start choice.
func TestFreshTenantStartsFull(t *testing.T) {
	f := newFixture(t)
	st := f.inspect("never-seen")
	if st.Exists {
		t.Error("a tenant with no traffic should not have a bucket in Redis")
	}
	if st.AvailableTokens != f.Limit.Capacity() {
		t.Errorf("a never-seen tenant reports %d available, want the full capacity %d: they have consumed nothing",
			st.AvailableTokens, f.Limit.Capacity())
	}
}

// TestConcurrentSettleAndAdmitKeepsTheInvariant runs both halves of the protocol
// against each other under -race.
//
// This is the test most likely to catch an ordering mistake in the scripts: while
// some goroutines are taking reservations, others are settling them at varying
// actual costs, and the invariant available + reserved <= capacity must hold at
// the end regardless of interleaving.
func TestConcurrentSettleAndAdmitKeepsTheInvariant(t *testing.T) {
	f := newFixture(t)
	const rounds = 60

	var wg sync.WaitGroup
	for i := 0; i < rounds; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			id := fmt.Sprintf("mix-%d", i)
			ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
			defer cancel()

			res, err := f.Lim.Admit(ctx, f.Limit, Request{
				Tenant:          "mixed",
				ID:              id,
				EstimatedTokens: 50,
			})
			if err != nil {
				t.Errorf("admit %d: %v", i, err)
				return
			}
			if !res.Decision.Admitted() {
				return
			}
			// Settle at an actual that is sometimes under and sometimes over the
			// estimate, so both true-up directions run concurrently.
			actual := int64(10 + (i%7)*15)
			if _, err := f.Lim.Settle(ctx, f.Limit, "mixed", id, actual, true); err != nil {
				t.Errorf("settle %d: %v", i, err)
			}
		}(i)
	}
	wg.Wait()

	st := f.inspect("mixed")
	if st.Outstanding != 0 {
		t.Errorf("outstanding = %d after every admitted request settled, want 0", st.Outstanding)
	}
	if st.ReservedTokens != 0 {
		t.Errorf("reserved = %d after every admitted request settled, want 0", st.ReservedTokens)
	}
	// The real check on the mixed run: the bucket must reflect exactly the tokens
	// actually consumed. Every admitted request settled, so headroom is capacity
	// minus true usage (plus whatever refill elapsed during the run, which is why
	// this is a lower bound rather than an equality).
	//
	// Asserting on the counters rather than on `available + reserved <= capacity`
	// matters: with reserved back to zero, that sum is trivially satisfied, so it
	// would be an assertion that cannot fail and therefore proves nothing.
	spent := st.Counters.TokensActual
	if spent == 0 {
		t.Fatal("no actual tokens were recorded; the mixed run did not settle anything")
	}
	minExpected := f.Limit.Capacity() - spent
	if st.AvailableTokens < minExpected {
		t.Errorf("available = %d but at least %d expected (capacity %d minus %d actually consumed); the bucket was charged more than the true usage",
			st.AvailableTokens, minExpected, f.Limit.Capacity(), spent)
	}
	// And the settlement count must match the admissions, so no request's
	// accounting was silently dropped under concurrency.
	if st.Counters.Settle != st.Counters.Admit {
		t.Errorf("%d admissions produced %d settlements; every admitted request must settle exactly once",
			st.Counters.Admit, st.Counters.Settle)
	}
}
