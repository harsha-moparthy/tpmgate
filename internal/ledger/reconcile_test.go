package ledger

import (
	"errors"
	"path/filepath"
	"strings"
	"sync"
	"testing"
)

// The window and origin used throughout these tests. A real minute, so the
// arithmetic runs over the range production uses.
const (
	testWindow = int64(60_000_000)
	testOrigin = int64(1_700_000_000_000_000)
)

// builder assembles a matched ledger/provider pair, so each test can state only
// the deviation it cares about rather than restating a whole run.
type builder struct {
	events   []Event
	provider []ProviderRecord
	limit    int64
	seq      int
}

func newBuilder(limit int64) *builder {
	return &builder{limit: limit}
}

// request adds a matched admit + settlement + provider row: one honest request.
func (b *builder) request(tenant string, offsetMicros, estimate, prompt, completion int64) string {
	b.seq++
	id := tenant + "-" + itoa(b.seq)
	at := testOrigin + offsetMicros
	b.events = append(b.events, Event{
		Kind: KindDecision, Tenant: tenant, RequestID: id, UnixMicros: at,
		Decision: "admit", EstimatedTokens: estimate, PromptTokens: prompt,
		LimitTokens: b.limit, WindowMicros: testWindow,
	})
	b.events = append(b.events, Event{
		Kind: KindSettlement, Tenant: tenant, RequestID: id, UnixMicros: at + 1_000_000,
		ActualPromptTokens: prompt, ActualCompletionTokens: completion,
		Billable: true, UsageSource: SourceMeasured, Settled: true,
		LimitTokens: b.limit, WindowMicros: testWindow,
	})
	b.provider = append(b.provider, ProviderRecord{
		Tenant: tenant, RequestID: id, UnixMicros: at + 500_000,
		PromptTokens: prompt, CompletionTokens: completion,
	})
	return id
}

// reject adds a rejected decision, which has no settlement and no provider row.
func (b *builder) reject(tenant string, offsetMicros, estimate int64) {
	b.seq++
	b.events = append(b.events, Event{
		Kind: KindDecision, Tenant: tenant, RequestID: tenant + "-r" + itoa(b.seq),
		UnixMicros: testOrigin + offsetMicros, Decision: "reject",
		EstimatedTokens: estimate, LimitTokens: b.limit, WindowMicros: testWindow,
	})
}

func (b *builder) run(t *testing.T) Report {
	t.Helper()
	rep, err := Reconcile(b.events, b.provider, testWindow, testOrigin)
	if err != nil {
		t.Fatalf("reconcile: %v", err)
	}
	return rep
}

func itoa(n int) string {
	if n == 0 {
		return "0"
	}
	var b [20]byte
	i := len(b)
	for n > 0 {
		i--
		b[i] = byte('0' + n%10)
		n /= 10
	}
	return string(b[i:])
}

// TestCleanRunReconcilesExactly is the baseline: an honest run must certify.
//
// If this test could not pass, every other assertion about detected drift would
// be meaningless — a reconciler that never certifies anything trivially "catches"
// every bug.
func TestCleanRunReconcilesExactly(t *testing.T) {
	b := newBuilder(10_000)
	for i := int64(0); i < 20; i++ {
		b.request("alice", i*1_000_000, 500, 100, 300)
	}
	rep := b.run(t)

	if !rep.Exact() {
		t.Errorf("a clean run did not reconcile exactly: %+v", rep)
	}
	if rep.Matched != 20 {
		t.Errorf("matched %d rows, want 20", rep.Matched)
	}
	if rep.TokenMismatches != 0 || rep.SplitMismatches != 0 {
		t.Errorf("mismatches on a clean run: token=%d split=%d", rep.TokenMismatches, rep.SplitMismatches)
	}
	if rep.MissingLedgerRows != 0 || rep.MissingProviderRows != 0 {
		t.Errorf("orphans on a clean run: missing_ledger=%d missing_provider=%d",
			rep.MissingLedgerRows, rep.MissingProviderRows)
	}
	if rep.UnsettledAdmissions != 0 {
		t.Errorf("unsettled admissions on a clean run: %d", rep.UnsettledAdmissions)
	}
}

// TestReconciliationHasNoTolerance is the project's central honesty commitment.
//
// A single token of disagreement must be a mismatch. Every reconciliation that
// quietly passes in production does so because someone added an epsilon to stop a
// nightly page, and after that it tests nothing. This test injects the smallest
// possible drift — one token on one row out of a thousand — and asserts it is
// caught.
func TestReconciliationHasNoTolerance(t *testing.T) {
	b := newBuilder(1_000_000)
	for i := int64(0); i < 1000; i++ {
		b.request("bob", i*10_000, 500, 100, 300)
	}
	// Drift the provider's count for exactly one request by exactly one token.
	b.provider[500].CompletionTokens++

	rep := b.run(t)
	if rep.Exact() {
		t.Error("a one-token disagreement in 1000 rows was certified as exact; the reconciliation has a tolerance it must not have")
	}
	if rep.TokenMismatches != 1 {
		t.Errorf("token mismatches = %d, want exactly 1", rep.TokenMismatches)
	}
	if rep.Matched != 999 {
		t.Errorf("matched = %d, want 999", rep.Matched)
	}
	if len(rep.Mismatches) != 1 {
		t.Fatalf("mismatch list has %d entries, want 1", len(rep.Mismatches))
	}
	if rep.Mismatches[0].Reason != ReasonTokenMismatch {
		t.Errorf("mismatch reason = %q, want %q", rep.Mismatches[0].Reason, ReasonTokenMismatch)
	}
}

// TestSplitMismatchIsCaughtEvenWhenTotalsAgree covers a real failure mode that a
// totals-only comparison would pass.
//
// One side counting a reasoning or cached-token field the other folds in
// differently produces exactly this: agreeing totals, disagreeing split. Both
// sides are wrong in compensating directions, which is the hardest kind of
// accounting bug to notice.
func TestSplitMismatchIsCaughtEvenWhenTotalsAgree(t *testing.T) {
	b := newBuilder(10_000)
	b.request("carol", 0, 500, 100, 300)
	// Move 50 tokens from completion to prompt on the provider side. The total is
	// unchanged at 400.
	b.provider[0].PromptTokens += 50
	b.provider[0].CompletionTokens -= 50

	rep := b.run(t)
	if rep.SplitMismatches != 1 {
		t.Errorf("split mismatches = %d, want 1: the totals agreed, so only a split-aware comparison catches this", rep.SplitMismatches)
	}
	if rep.TokenMismatches != 0 {
		t.Errorf("token mismatches = %d, want 0: the totals did agree", rep.TokenMismatches)
	}
	if rep.Exact() {
		t.Error("a split mismatch was certified exact")
	}
}

// TestMissingLedgerRowIsTheSeriousDirection asserts the orphan check that matters
// most: tokens generated and charged against nobody's limit.
func TestMissingLedgerRowIsTheSeriousDirection(t *testing.T) {
	b := newBuilder(10_000)
	b.request("dave", 0, 500, 100, 300)
	// The provider served a request the limiter never recorded.
	b.provider = append(b.provider, ProviderRecord{
		Tenant: "dave", RequestID: "unaccounted-1", UnixMicros: testOrigin,
		PromptTokens: 900, CompletionTokens: 4000,
	})

	rep := b.run(t)
	if rep.MissingLedgerRows != 1 {
		t.Errorf("missing ledger rows = %d, want 1", rep.MissingLedgerRows)
	}
	if rep.Exact() {
		t.Error("a run with unaccounted provider usage was certified exact")
	}
	found := false
	for _, m := range rep.Mismatches {
		if m.RequestID == "unaccounted-1" && m.Reason == ReasonMissingLedger {
			found = true
		}
	}
	if !found {
		t.Error("the unaccounted request does not appear in the mismatch list")
	}
}

// TestMissingProviderRowMeansChargingForNothing covers the other orphan
// direction: the limiter recorded billable usage the provider never served.
func TestMissingProviderRowMeansChargingForNothing(t *testing.T) {
	b := newBuilder(10_000)
	b.request("eve", 0, 500, 100, 300)
	// Drop the provider's record while keeping the limiter's billable settlement.
	b.provider = nil

	rep := b.run(t)
	if rep.MissingProviderRows != 1 {
		t.Errorf("missing provider rows = %d, want 1", rep.MissingProviderRows)
	}
	if rep.Exact() {
		t.Error("a run charging for a request the provider never served was certified exact")
	}
}

// TestNonBillableSettlementNeedsNoProviderRow asserts the case that must NOT be
// reported as an orphan.
//
// A request that failed before generation cost the tenant nothing and correctly
// has no provider row. If the reconciler flagged these, every real run would show
// spurious mismatches and the signal would be lost in the noise.
func TestNonBillableSettlementNeedsNoProviderRow(t *testing.T) {
	events := []Event{
		{Kind: KindDecision, Tenant: "frank", RequestID: "f1", UnixMicros: testOrigin,
			Decision: "admit", EstimatedTokens: 500, LimitTokens: 10_000, WindowMicros: testWindow},
		{Kind: KindSettlement, Tenant: "frank", RequestID: "f1", UnixMicros: testOrigin + 1000,
			Billable: false, UsageSource: SourceNone, Settled: true,
			LimitTokens: 10_000, WindowMicros: testWindow},
	}
	rep, err := Reconcile(events, nil, testWindow, testOrigin)
	if err != nil {
		t.Fatalf("reconcile: %v", err)
	}
	if rep.NonBillable != 1 {
		t.Errorf("non-billable = %d, want 1", rep.NonBillable)
	}
	if rep.MissingProviderRows != 0 {
		t.Errorf("missing provider rows = %d, want 0: a non-billable request correctly has no provider row", rep.MissingProviderRows)
	}
	if !rep.Exact() {
		t.Errorf("a run whose only request was non-billable did not reconcile exactly: %+v", rep)
	}
}

// TestEstimatedRowsAreNeverCertifiedExact is the estimate-versus-measurement
// distinction.
//
// A settlement built from an estimate — a request cancelled after generation
// began, where no usage was reported — is not a measurement even when its number
// happens to be right. Folding these into Matched would certify a guess.
func TestEstimatedRowsAreNeverCertifiedExact(t *testing.T) {
	b := newBuilder(10_000)
	b.request("grace", 0, 500, 100, 300)
	// Mark the settlement as estimated while leaving its numbers in perfect
	// agreement with the provider.
	for i := range b.events {
		if b.events[i].Kind == KindSettlement {
			b.events[i].UsageSource = SourceEstimated
		}
	}

	rep := b.run(t)
	if rep.MatchedFromEstimate != 1 {
		t.Errorf("matched-from-estimate = %d, want 1", rep.MatchedFromEstimate)
	}
	if rep.Matched != 0 {
		t.Errorf("matched = %d, want 0: an estimated row must not count as an exact match", rep.Matched)
	}
	if rep.Exact() {
		t.Error("a run containing an estimated row was certified exact; an estimator that guesses correctly has not turned a guess into a measurement")
	}
	// But the weaker claim must still hold and be reportable, so a run with
	// estimated rows does not collapse to a bare "false" that says nothing about
	// the rows that did agree.
	if !rep.ExactAmongSettled() {
		t.Error("ExactAmongSettled should be true: every compared row agreed")
	}
}

// TestUnsettledAdmissionIsNotExact asserts that a leak fails certification even
// when every compared number agrees.
//
// An admission that never settled is capacity held until the sweep. It is not a
// numeric disagreement, so a reconciler that only compared numbers would call the
// run clean — while the tenant's capacity was quietly withdrawn.
func TestUnsettledAdmissionIsNotExact(t *testing.T) {
	b := newBuilder(10_000)
	b.request("henry", 0, 500, 100, 300)
	// Add an admission with no settlement.
	b.events = append(b.events, Event{
		Kind: KindDecision, Tenant: "henry", RequestID: "leaked-1", UnixMicros: testOrigin,
		Decision: "admit", EstimatedTokens: 700, LimitTokens: 10_000, WindowMicros: testWindow,
	})

	rep := b.run(t)
	if rep.UnsettledAdmissions != 1 {
		t.Errorf("unsettled admissions = %d, want 1", rep.UnsettledAdmissions)
	}
	if rep.Exact() {
		t.Error("a run with an unsettled admission was certified exact; that is a capacity leak the report must not hide")
	}
	if !rep.ExactAmongSettled() {
		t.Error("ExactAmongSettled should be true: the leak is not a numeric disagreement")
	}
}

// TestDuplicateSettlementIsCaught asserts double-counting is detected.
func TestDuplicateSettlementIsCaught(t *testing.T) {
	b := newBuilder(10_000)
	id := b.request("iris", 0, 500, 100, 300)
	// A second settlement row for the same request would double its usage.
	b.events = append(b.events, Event{
		Kind: KindSettlement, Tenant: "iris", RequestID: id, UnixMicros: testOrigin + 2_000_000,
		ActualPromptTokens: 100, ActualCompletionTokens: 300,
		Billable: true, UsageSource: SourceMeasured, Settled: true,
		LimitTokens: 10_000, WindowMicros: testWindow,
	})

	rep := b.run(t)
	if rep.DuplicateLedgerRows != 1 {
		t.Errorf("duplicate ledger rows = %d, want 1", rep.DuplicateLedgerRows)
	}
	if rep.Exact() {
		t.Error("a duplicated settlement was certified exact")
	}
}

// TestUsageIsAttributedToTheAdmissionWindow pins a subtle accounting choice.
//
// A request admitted at 59.9s into a window and settled at 60.1s consumed the
// capacity the FIRST window granted. Attributing its usage to the settlement's
// window would make the first look under-utilised and the second over — both
// ratios wrong, with the error growing with request duration.
func TestUsageIsAttributedToTheAdmissionWindow(t *testing.T) {
	// Admitted 0.1s before the window boundary, settled 0.1s after it.
	admitAt := testWindow - 100_000
	events := []Event{
		{Kind: KindDecision, Tenant: "jack", RequestID: "j1", UnixMicros: testOrigin + admitAt,
			Decision: "admit", EstimatedTokens: 400, LimitTokens: 1000, WindowMicros: testWindow},
		{Kind: KindSettlement, Tenant: "jack", RequestID: "j1", UnixMicros: testOrigin + testWindow + 100_000,
			ActualPromptTokens: 100, ActualCompletionTokens: 300,
			Billable: true, UsageSource: SourceMeasured, Settled: true,
			LimitTokens: 1000, WindowMicros: testWindow},
	}
	prov := []ProviderRecord{{Tenant: "jack", RequestID: "j1", PromptTokens: 100, CompletionTokens: 300}}

	rep, err := Reconcile(events, prov, testWindow, testOrigin)
	if err != nil {
		t.Fatalf("reconcile: %v", err)
	}
	var w0 *TenantWindow
	for i := range rep.Windows {
		if rep.Windows[i].WindowIndex == 0 {
			w0 = &rep.Windows[i]
		}
	}
	if w0 == nil {
		t.Fatal("window 0 is missing from the report")
	}
	if w0.ActualTokens != 400 {
		t.Errorf("window 0 actual tokens = %d, want 400: usage belongs to the window that authorised it, not the window it finished in", w0.ActualTokens)
	}
}

// TestOverAdmissionRatioIsComputedFromActualUsage is the accuracy metric itself.
//
// The question is not whether the bucket arithmetic worked, it is whether the
// tokens a tenant actually consumed stayed within the limit. Those differ exactly
// because admission spends an estimate and the truth arrives later, which is the
// whole subtlety this project exists to handle.
func TestOverAdmissionRatioIsComputedFromActualUsage(t *testing.T) {
	// Limit 1000. Four requests each estimated at 200 (so the limiter admits all
	// four: 800 of 1000 reserved), each actually consuming 400. Real consumption
	// is 1600 — a 1.6x over-admission caused entirely by under-estimation.
	b := newBuilder(1000)
	for i := int64(0); i < 4; i++ {
		b.request("kate", i*1_000_000, 200, 100, 300)
	}
	rep := b.run(t)

	if len(rep.Windows) != 1 {
		t.Fatalf("windows = %d, want 1", len(rep.Windows))
	}
	w := rep.Windows[0]
	if w.ActualTokens != 1600 {
		t.Fatalf("actual tokens = %d, want 1600", w.ActualTokens)
	}
	if w.EstimatedTokens != 800 {
		t.Errorf("estimated tokens = %d, want 800", w.EstimatedTokens)
	}
	if got := w.OverAdmissionRatio(); got != 1.6 {
		t.Errorf("over-admission ratio = %v, want 1.6", got)
	}
	if w.ExcessTokens() != 600 {
		t.Errorf("excess tokens = %d, want 600", w.ExcessTokens())
	}
	if rep.Accuracy.MaxOverAdmissionRatio != 1.6 {
		t.Errorf("accuracy max ratio = %v, want 1.6", rep.Accuracy.MaxOverAdmissionRatio)
	}
	if rep.Accuracy.WorstTenant != "kate" {
		t.Errorf("worst tenant = %q, want \"kate\"", rep.Accuracy.WorstTenant)
	}
	if rep.Accuracy.WindowsOverLimit != 1 {
		t.Errorf("windows over limit = %d, want 1", rep.Accuracy.WindowsOverLimit)
	}
}

// TestAccuracyTakesTheMaximumNotTheMean asserts the summary cannot hide a breach.
//
// A mean over many quiet windows dilutes the one window that exceeded the limit,
// and the breach is precisely what a capacity plan has to survive.
func TestAccuracyTakesTheMaximumNotTheMean(t *testing.T) {
	b := newBuilder(1000)
	// Nineteen quiet windows: one small request each, well under the limit.
	for i := int64(0); i < 19; i++ {
		b.request("liam", i*testWindow, 100, 20, 30)
	}
	// One window that badly exceeds it.
	for i := 0; i < 5; i++ {
		b.request("liam", 19*testWindow+int64(i)*1000, 100, 100, 400)
	}
	rep := b.run(t)

	if rep.Accuracy.MaxOverAdmissionRatio < 2.4 {
		t.Errorf("max ratio = %v, want at least 2.4: the summary must report the worst window, not an average that dilutes it",
			rep.Accuracy.MaxOverAdmissionRatio)
	}
	if rep.Accuracy.WorstWindowIndex != 19 {
		t.Errorf("worst window index = %d, want 19", rep.Accuracy.WorstWindowIndex)
	}
	// Utilisation must be reported too: a limiter can post a perfect maximum ratio
	// by admitting almost nothing, so accuracy without utilisation is not a claim.
	if rep.Accuracy.AggregateUtilisation <= 0 {
		t.Error("aggregate utilisation was not computed")
	}
}

// TestFailedOpenWindowsAreExcludedAndCounted asserts the exclusion is visible.
//
// A window in which Redis was down and the limiter admitted everything measures
// the outage, not the limiter. Excluding it silently would be the flattering
// choice; excluding it with a count is the honest one.
func TestFailedOpenWindowsAreExcludedAndCounted(t *testing.T) {
	b := newBuilder(1000)
	b.request("mia", 0, 200, 100, 300)
	// A second window where the limiter failed open and admitted far too much.
	b.seq++
	id := "mia-open"
	at := testOrigin + testWindow
	b.events = append(b.events,
		Event{Kind: KindDecision, Tenant: "mia", RequestID: id, UnixMicros: at,
			Decision: "admit", EstimatedTokens: 50, FailedOpen: true,
			LimitTokens: 1000, WindowMicros: testWindow},
		Event{Kind: KindSettlement, Tenant: "mia", RequestID: id, UnixMicros: at + 1000,
			ActualPromptTokens: 500, ActualCompletionTokens: 9500,
			Billable: true, UsageSource: SourceMeasured, Settled: true,
			LimitTokens: 1000, WindowMicros: testWindow},
	)
	b.provider = append(b.provider, ProviderRecord{
		Tenant: "mia", RequestID: id, PromptTokens: 500, CompletionTokens: 9500,
	})

	rep := b.run(t)
	if rep.Accuracy.WindowsExcluded != 1 {
		t.Errorf("windows excluded = %d, want 1", rep.Accuracy.WindowsExcluded)
	}
	if rep.Accuracy.WindowsMeasured != 1 {
		t.Errorf("windows measured = %d, want 1", rep.Accuracy.WindowsMeasured)
	}
	// The 10x overshoot in the failed-open window must not appear in the accuracy
	// number, because enforcement was off.
	if rep.Accuracy.MaxOverAdmissionRatio > 1.0 {
		t.Errorf("max ratio = %v; the failed-open window must not contribute to the enforcement claim",
			rep.Accuracy.MaxOverAdmissionRatio)
	}
}

// TestRejectedRequestsAreCounted asserts rejections appear in the window rows, so
// a reader can see the limiter was actually working rather than admitting all.
func TestRejectedRequestsAreCounted(t *testing.T) {
	b := newBuilder(1000)
	b.request("nora", 0, 400, 100, 200)
	b.reject("nora", 1000, 900)
	b.reject("nora", 2000, 900)

	rep := b.run(t)
	if len(rep.Windows) != 1 {
		t.Fatalf("windows = %d, want 1", len(rep.Windows))
	}
	if rep.Windows[0].RejectedRequests != 2 {
		t.Errorf("rejected = %d, want 2", rep.Windows[0].RejectedRequests)
	}
	if rep.Windows[0].AdmittedRequests != 1 {
		t.Errorf("admitted = %d, want 1", rep.Windows[0].AdmittedRequests)
	}
}

// TestEmptyLedgerIsAnErrorNotAVacuousPass closes the harness-failure hole.
//
// A reconciliation over zero rows agrees perfectly with everything. Reporting that
// as success is how a broken benchmark looks like a correct limiter — which is
// exactly the failure this project is most concerned to avoid.
func TestEmptyLedgerIsAnErrorNotAVacuousPass(t *testing.T) {
	_, err := Reconcile(nil, nil, testWindow, testOrigin)
	if !errors.Is(err, ErrEmptyLedger) {
		t.Errorf("reconciling an empty ledger returned %v, want ErrEmptyLedger: zero rows must not certify as a clean run", err)
	}
}

// TestMismatchListIsBoundedAndSaysSo asserts a catastrophic run produces a
// readable report that does not understate the damage.
func TestMismatchListIsBoundedAndSaysSo(t *testing.T) {
	b := newBuilder(10_000_000)
	const n = maxReportedMismatches + 50
	for i := int64(0); i < n; i++ {
		b.request("owen", i*1000, 500, 100, 300)
	}
	// Break every single row.
	for i := range b.provider {
		b.provider[i].CompletionTokens += 7
	}
	rep := b.run(t)

	if int64(len(rep.Mismatches)) > maxReportedMismatches {
		t.Errorf("mismatch list has %d entries, want at most %d", len(rep.Mismatches), maxReportedMismatches)
	}
	if !rep.MismatchesTruncated {
		t.Error("the mismatch list was truncated but the report does not say so; a truncated list presented as complete understates the damage")
	}
	if rep.MismatchesTotalCount != n {
		t.Errorf("total mismatch count = %d, want %d: the full count must be reported even when the list is capped",
			rep.MismatchesTotalCount, n)
	}
}

// TestReportIsDeterministic asserts two reconciliations of the same data produce
// identical, diffable output. A report whose row order shifts between runs cannot
// be diffed, and diffing runs is how a regression in these numbers is noticed.
func TestReportIsDeterministic(t *testing.T) {
	b := newBuilder(10_000)
	for _, tenant := range []string{"zed", "amy", "mid"} {
		for i := int64(0); i < 5; i++ {
			b.request(tenant, i*1_000_000, 500, 100, 300)
		}
	}
	first := b.run(t)
	second := b.run(t)

	if len(first.Windows) != len(second.Windows) {
		t.Fatalf("window counts differ: %d vs %d", len(first.Windows), len(second.Windows))
	}
	for i := range first.Windows {
		if first.Windows[i] != second.Windows[i] {
			t.Errorf("window %d differs between identical reconciliations:\n%+v\n%+v", i, first.Windows[i], second.Windows[i])
		}
	}
	// And the ordering must be sorted, not merely stable.
	for i := 1; i < len(first.Windows); i++ {
		a, b := first.Windows[i-1], first.Windows[i]
		if a.Tenant > b.Tenant || (a.Tenant == b.Tenant && a.WindowIndex > b.WindowIndex) {
			t.Errorf("windows are not sorted at index %d: %+v then %+v", i, a, b)
		}
	}
}

// TestWriterAndReaderRoundTrip covers the log format itself.
func TestWriterAndReaderRoundTrip(t *testing.T) {
	path := filepath.Join(t.TempDir(), "ledger.jsonl")
	w, err := NewWriter(path)
	if err != nil {
		t.Fatalf("new writer: %v", err)
	}
	want := []Event{
		{Kind: KindDecision, Tenant: "a", RequestID: "1", UnixMicros: 5, Decision: "admit",
			EstimatedTokens: 10, PromptTokens: 4, LimitTokens: 100, WindowMicros: testWindow},
		{Kind: KindSettlement, Tenant: "a", RequestID: "1", UnixMicros: 9,
			ActualPromptTokens: 4, ActualCompletionTokens: 3, Billable: true,
			UsageSource: SourceMeasured, Settled: true},
	}
	for _, e := range want {
		if err := w.Append(e); err != nil {
			t.Fatalf("append: %v", err)
		}
	}
	if w.Count() != 2 {
		t.Errorf("count = %d, want 2", w.Count())
	}
	if err := w.Close(); err != nil {
		t.Fatalf("close: %v", err)
	}

	got, err := Read(path)
	if err != nil {
		t.Fatalf("read: %v", err)
	}
	if len(got) != len(want) {
		t.Fatalf("read %d events, want %d", len(got), len(want))
	}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("event %d round-tripped as\n%+v\nwant\n%+v", i, got[i], want[i])
		}
	}
}

// TestMalformedLineIsAnErrorNotASkippedRow asserts a corrupt log fails loudly.
//
// Skipping the bad line would make a partially-corrupt log reconcile against a
// subset of itself and report success — precisely the kind of quiet pass this
// package exists to prevent.
func TestMalformedLineIsAnErrorNotASkippedRow(t *testing.T) {
	in := strings.NewReader(`{"kind":"decision","tenant":"a","request_id":"1"}` + "\n" +
		`{this is not json}` + "\n")
	if _, err := ReadFrom(in); err == nil {
		t.Error("a malformed ledger line was silently skipped; it must be an error")
	}
}

// TestUnknownKindIsRejected guards against a row shape the reconciler would
// otherwise ignore entirely, silently dropping it from the accounting.
func TestUnknownKindIsRejected(t *testing.T) {
	in := strings.NewReader(`{"kind":"something-else","tenant":"a","request_id":"1"}` + "\n")
	if _, err := ReadFrom(in); err == nil {
		t.Error("a row with an unknown kind was accepted; it would be dropped from the accounting silently")
	}
}

// TestConcurrentAppendProducesValidJSONL is the write-path race.
//
// json.Encoder writes an object and its newline in more than one call to the
// underlying writer, so concurrent appends without a lock interleave bytes and
// produce lines that are not valid JSON. That failure is silent at write time and
// only surfaces when the reconciliation cannot parse the log — after the run it
// was measuring is over.
func TestConcurrentAppendProducesValidJSONL(t *testing.T) {
	path := filepath.Join(t.TempDir(), "concurrent.jsonl")
	w, err := NewWriter(path)
	if err != nil {
		t.Fatalf("new writer: %v", err)
	}
	const (
		writers  = 16
		perWrite = 100
	)
	var wg sync.WaitGroup
	for i := 0; i < writers; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			for j := 0; j < perWrite; j++ {
				e := Event{
					Kind: KindSettlement, Tenant: "t" + itoa(i), RequestID: itoa(i*perWrite + j),
					ActualPromptTokens: int64(j), ActualCompletionTokens: int64(i),
					Billable: true, UsageSource: SourceMeasured, Settled: true,
				}
				if err := w.Append(e); err != nil {
					t.Errorf("append: %v", err)
					return
				}
			}
		}(i)
	}
	wg.Wait()
	if err := w.Close(); err != nil {
		t.Fatalf("close: %v", err)
	}

	got, err := Read(path)
	if err != nil {
		t.Fatalf("the concurrently-written log did not parse: %v", err)
	}
	if len(got) != writers*perWrite {
		t.Errorf("read %d rows, want %d: rows were lost or interleaved", len(got), writers*perWrite)
	}
}
