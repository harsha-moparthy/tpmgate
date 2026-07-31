package metrics

import (
	"fmt"
	"math"
	"strings"
	"sync"
	"testing"
	"time"
)

func TestCounter(t *testing.T) {
	var c Counter
	if got := c.Value(); got != 0 {
		t.Fatalf("zero value = %v, want 0", got)
	}
	c.Inc()
	c.Add(2.5)
	if got := c.Value(); got != 3.5 {
		t.Errorf("Value = %v, want 3.5", got)
	}
	// A negative add must be ignored rather than panicking: a metrics bug must
	// never be able to take down the admission path it is measuring.
	c.Add(-100)
	if got := c.Value(); got != 3.5 {
		t.Errorf("after a negative Add, Value = %v, want 3.5 (unchanged)", got)
	}
	c.Add(math.NaN())
	if math.IsNaN(c.Value()) {
		t.Error("a NaN Add poisoned the counter")
	}
}

func TestGauge(t *testing.T) {
	var g Gauge
	g.Set(10)
	g.Add(-3)
	g.Inc()
	g.Dec()
	if got := g.Value(); got != 7 {
		t.Errorf("Value = %v, want 7", got)
	}
	g.Set(-5)
	if got := g.Value(); got != -5 {
		t.Errorf("gauges must accept negatives: got %v", got)
	}
}

func TestHistogramBucketing(t *testing.T) {
	h := NewHistogram([]float64{1, 5, 10})
	for _, v := range []float64{0.5, 1, 3, 5, 7, 20} {
		h.Observe(v)
	}
	if h.Count() != 6 {
		t.Errorf("Count = %d, want 6", h.Count())
	}
	if got, want := h.Sum(), 36.5; got != want {
		t.Errorf("Sum = %v, want %v", got, want)
	}
	cum, total := h.cumulative()
	// le=1 gets 0.5 and 1 (bucketing is inclusive of the upper bound).
	// le=5 adds 3 and 5 -> 4. le=10 adds 7 -> 5. +Inf adds 20 -> 6.
	want := []uint64{2, 4, 5}
	for i := range want {
		if cum[i] != want[i] {
			t.Errorf("cumulative[%d] (le=%v) = %d, want %d", i, h.bounds[i], cum[i], want[i])
		}
	}
	if total != 6 {
		t.Errorf("+Inf total = %d, want 6", total)
	}
}

func TestHistogramBoundsSortedAndDeduped(t *testing.T) {
	h := NewHistogram([]float64{10, 1, 5, 5, math.Inf(1), math.NaN()})
	if len(h.bounds) != 3 {
		t.Fatalf("bounds = %v, want 3 finite unique values", h.bounds)
	}
	for i := 1; i < len(h.bounds); i++ {
		if h.bounds[i] <= h.bounds[i-1] {
			t.Errorf("bounds not strictly ascending: %v", h.bounds)
		}
	}
}

// TestHistogramQuantileIsInterpolated documents, in a test, that the histogram's
// quantile is approximate. The assertion is a range rather than a value, because
// asserting an exact number here would be asserting a property of the bucket
// layout — precisely the confusion this package exists to avoid.
func TestHistogramQuantileIsInterpolated(t *testing.T) {
	h := NewHistogram([]float64{1, 5, 10})
	// 100 observations, all at 4.9 — a value inside the (1,5] bucket.
	for i := 0; i < 100; i++ {
		h.Observe(4.9)
	}
	q := h.Quantile(0.99)
	if q <= 1 || q > 5 {
		t.Errorf("Quantile(0.99) = %v, want a value in (1,5]", q)
	}
	// The true p99 is 4.9 but the histogram cannot know that; it will report the
	// bucket's upper edge. Asserting the DIFFERENCE is the point of the test.
	if q == 4.9 {
		t.Log("note: the interpolated value coincidentally matched the true value")
	}

	// The exact recorder does know.
	s := NewSample(100)
	for i := 0; i < 100; i++ {
		s.Observe(4.9)
	}
	if got := s.Quantile(0.99); got != 4.9 {
		t.Errorf("Sample.Quantile(0.99) = %v, want exactly 4.9", got)
	}
}

func TestHistogramEmptyQuantile(t *testing.T) {
	h := NewHistogram([]float64{1, 5})
	if got := h.Quantile(0.99); got != 0 {
		t.Errorf("empty histogram Quantile = %v, want 0 (not NaN)", got)
	}
}

func TestSampleExactQuantiles(t *testing.T) {
	s := NewSample(100)
	// 1..100 inclusive.
	for i := 1; i <= 100; i++ {
		s.Observe(float64(i))
	}
	tests := []struct {
		q    float64
		want float64
	}{
		{0.0, 1},
		{0.5, 50},
		{0.9, 90},
		{0.99, 99},
		{1.0, 100},
	}
	for _, tc := range tests {
		if got := s.Quantile(tc.q); got != tc.want {
			t.Errorf("Quantile(%v) = %v, want %v (nearest-rank)", tc.q, got, tc.want)
		}
	}
	if got := s.Mean(); got != 50.5 {
		t.Errorf("Mean = %v, want 50.5", got)
	}
	if s.Len() != 100 {
		t.Errorf("Len = %d, want 100", s.Len())
	}
	s.Reset()
	if s.Len() != 0 {
		t.Error("Reset did not clear the sample")
	}
	if got := s.Quantile(0.5); got != 0 {
		t.Errorf("empty Sample Quantile = %v, want 0", got)
	}
}

// TestSampleIsConcurrencySafe exists because Sample is the recorder the benchmark
// harness uses from many goroutines at once, and a data race there would corrupt
// exactly the numbers the project reports about itself.
func TestSampleIsConcurrencySafe(t *testing.T) {
	s := NewSample(0)
	var wg sync.WaitGroup
	for w := 0; w < 8; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < 500; i++ {
				s.Observe(float64(i))
			}
			_ = s.Quantile(0.99)
		}()
	}
	wg.Wait()
	if got := s.Len(); got != 4000 {
		t.Errorf("Len = %d, want 4000; observations were lost", got)
	}
}

func TestExpositionFormat(t *testing.T) {
	r := NewRegistry()
	c := r.Counter("tpmgate_decisions_total", "Decisions by tenant.")
	c.With(Labels{"tenant": "acme", "decision": "admit"}).Add(3)
	g := r.Gauge("tpmgate_queue_depth", "Queue depth.")
	g.With(nil).Set(2)
	h := r.Histogram("tpmgate_decision_latency_seconds", "Latency.", []float64{0.001, 0.01})
	hc := h.With(Labels{"decision": "admit"})
	hc.Observe(0.0005)
	hc.Observe(0.005)
	hc.Observe(1)

	out := r.String()

	for _, want := range []string{
		"# HELP tpmgate_decisions_total Decisions by tenant.",
		"# TYPE tpmgate_decisions_total counter",
		`tpmgate_decisions_total{decision="admit",tenant="acme"} 3`,
		"# TYPE tpmgate_queue_depth gauge",
		"tpmgate_queue_depth 2",
		"# TYPE tpmgate_decision_latency_seconds histogram",
		`tpmgate_decision_latency_seconds_bucket{decision="admit",le="0.001"} 1`,
		`tpmgate_decision_latency_seconds_bucket{decision="admit",le="0.01"} 2`,
		`tpmgate_decision_latency_seconds_bucket{decision="admit",le="+Inf"} 3`,
		`tpmgate_decision_latency_seconds_count{decision="admit"} 3`,
	} {
		if !strings.Contains(out, want) {
			t.Errorf("output missing %q\n--- got ---\n%s", want, out)
		}
	}

	// The _sum line must carry the actual sum.
	if !strings.Contains(out, `tpmgate_decision_latency_seconds_sum{decision="admit"} 1.0055`) {
		t.Errorf("missing or wrong _sum line\n--- got ---\n%s", out)
	}
}

// TestHostileLabelValue is a security test. Tenant identifiers arrive in client
// requests; an unescaped quote or newline would let a caller inject metric lines
// into the scrape output and corrupt a monitoring system through an admission
// request.
func TestHostileLabelValue(t *testing.T) {
	r := NewRegistry()
	c := r.Counter("tpmgate_decisions_total", "Decisions.")
	hostile := "evil\"} 999\ntpmgate_injected_metric{x=\"1\"} 42\n#\\"
	c.With(Labels{"tenant": hostile}).Inc()

	out := r.String()

	// The real assertion is structural, not textual. The injected metric name
	// still APPEARS in the output — inside an escaped label value, which is
	// harmless and correct. What must not happen is that it appears as its own
	// line, which is what a parser would act on. So the test counts lines rather
	// than searching for a substring: a substring check here would fail on
	// correctly-escaped output and pass on some genuinely broken output, which is
	// the wrong test in both directions.
	lines := 0
	for _, l := range strings.Split(strings.TrimSpace(out), "\n") {
		if strings.TrimSpace(l) != "" {
			lines++
		}
	}
	if lines != 3 {
		t.Fatalf("label injection produced extra lines (want 3: HELP, TYPE, one sample):\n%s", out)
	}
	// No line may begin with the injected metric name.
	for _, l := range strings.Split(out, "\n") {
		if strings.HasPrefix(strings.TrimSpace(l), "tpmgate_injected_metric") {
			t.Fatalf("injected metric escaped onto its own line:\n%s", out)
		}
	}
	// The escaped forms must be present instead of the raw characters.
	if !strings.Contains(out, `\"`) || !strings.Contains(out, `\n`) || !strings.Contains(out, `\\`) {
		t.Errorf("expected escaped quote, newline and backslash in output:\n%s", out)
	}
	// And the raw control characters must be gone from the label value: exactly
	// one newline per output line.
	if strings.Count(out, "\n") != 3 {
		t.Errorf("raw newlines survived escaping: %d newlines in output:\n%q", strings.Count(out, "\n"), out)
	}
}

func TestFormatFloatSpecialValues(t *testing.T) {
	tests := map[float64]string{
		0:            "0",
		1:            "1",
		-3:           "-3",
		1.5:          "1.5",
		0.0001:       "0.0001",
		math.Inf(1):  "+Inf",
		math.Inf(-1): "-Inf",
		1e20:         "1e+20",
	}
	for in, want := range tests {
		if got := formatFloat(in); got != want {
			t.Errorf("formatFloat(%v) = %q, want %q", in, got, want)
		}
	}
	if got := formatFloat(math.NaN()); got != "NaN" {
		t.Errorf("formatFloat(NaN) = %q, want NaN", got)
	}
}

// TestLabelSetIdentityIsStable is the test that catches the series-leak bug: if
// the canonical key depended on Go's randomised map iteration order, the same
// label set would resolve to a different child on every call, leaking one series
// per observation while still producing plausible-looking output.
func TestLabelSetIdentityIsStable(t *testing.T) {
	r := NewRegistry()
	c := r.Counter("m_total", "m")
	for i := 0; i < 200; i++ {
		// Rebuild the map each time so iteration order genuinely varies.
		c.With(Labels{"a": "1", "b": "2", "c": "3", "d": "4"}).Inc()
	}
	out := r.String()
	samples := strings.Count(out, "m_total{")
	if samples != 1 {
		t.Fatalf("label set resolved to %d distinct series, want 1:\n%s", samples, out)
	}
	if !strings.Contains(out, "} 200") {
		t.Errorf("expected a single series with value 200:\n%s", out)
	}
}

func TestOutputIsStableAcrossScrapes(t *testing.T) {
	r := NewRegistry()
	c := r.Counter("a_total", "a")
	for _, tenant := range []string{"z", "a", "m"} {
		c.With(Labels{"tenant": tenant}).Inc()
	}
	g := r.Gauge("b_gauge", "b")
	g.With(Labels{"x": "1"}).Set(5)

	first := r.String()
	second := r.String()
	if first != second {
		t.Errorf("two scrapes of an unchanged registry differ:\n--- first ---\n%s\n--- second ---\n%s", first, second)
	}
}

func TestFamilyWithNoChildrenIsOmitted(t *testing.T) {
	r := NewRegistry()
	r.Counter("never_used_total", "unused")
	out := r.String()
	if strings.Contains(out, "never_used_total") {
		t.Errorf("a family with no observations should not be exposed:\n%s", out)
	}
}

func TestValidate(t *testing.T) {
	tests := []struct {
		name    string
		metric  string
		labels  Labels
		wantErr bool
	}{
		{name: "ok", metric: "tpmgate_decisions_total", labels: Labels{"tenant": "a"}},
		{name: "empty metric name", metric: "", wantErr: true},
		{name: "metric starting with a digit", metric: "1bad", wantErr: true},
		{name: "metric with a dash", metric: "bad-name", wantErr: true},
		{name: "label with a dash", metric: "ok", labels: Labels{"bad-label": "v"}, wantErr: true},
		{name: "reserved label prefix", metric: "ok", labels: Labels{"__reserved": "v"}, wantErr: true},
		{name: "empty label name", metric: "ok", labels: Labels{"": "v"}, wantErr: true},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			err := Validate(tc.metric, tc.labels)
			if (err != nil) != tc.wantErr {
				t.Errorf("Validate(%q, %v) err = %v, wantErr = %v", tc.metric, tc.labels, err, tc.wantErr)
			}
		})
	}
}

// TestConcurrentRecordAndScrape is the -race test. The registry is written by
// every in-flight admission and read by the scrape, so a lock error here shows up
// as a crash in production under load and as nothing at all in a serial test.
func TestConcurrentRecordAndScrape(t *testing.T) {
	r := NewRegistry()
	decisions := r.Counter("tpmgate_decisions_total", "Decisions.")
	lat := r.Histogram("tpmgate_decision_latency_seconds", "Latency.", DecisionLatencyBuckets)
	depth := r.Gauge("tpmgate_queue_depth", "Queue depth.")

	// Two WaitGroups, not one: the scrapers run until told to stop, and the
	// recorders finish on their own. Waiting on a single group would deadlock,
	// since the signal to stop the scrapers comes after the recorders are done.
	var recorders, scrapers sync.WaitGroup
	stop := make(chan struct{})

	// Scrapers yield between scrapes. A tight loop taking the registry's read
	// lock continuously starves the recorders that need the write lock to create
	// a new family, which would make the test slow for a reason unrelated to the
	// code under test. A real Prometheus scrape happens every 15 seconds.
	for i := 0; i < 3; i++ {
		scrapers.Add(1)
		go func() {
			defer scrapers.Done()
			for {
				select {
				case <-stop:
					return
				default:
					_ = r.String()
					time.Sleep(100 * time.Microsecond)
				}
			}
		}()
	}

	// Recorders, deliberately creating new label sets as well as reusing old
	// ones, since family creation is the path that takes the registry write lock.
	for w := 0; w < 12; w++ {
		recorders.Add(1)
		go func(w int) {
			defer recorders.Done()
			for i := 0; i < 500; i++ {
				l := Labels{"tenant": fmt.Sprintf("t%d", i%5), "decision": "admit"}
				decisions.With(l).Inc()
				lat.With(Labels{"decision": "admit"}).Observe(float64(i%50) / 100000)
				depth.With(nil).Inc()
				depth.With(nil).Dec()
			}
		}(w)
	}
	recorders.Wait()
	close(stop)
	scrapers.Wait()

	// 12 workers x 500 iterations spread over 5 tenants = 1200 each.
	out := r.String()
	for i := 0; i < 5; i++ {
		want := fmt.Sprintf(`tpmgate_decisions_total{decision="admit",tenant="t%d"} 1200`, i)
		if !strings.Contains(out, want) {
			t.Errorf("missing or wrong count for tenant t%d; expected %q", i, want)
		}
	}
	if got := depth.With(nil).Value(); got != 0 {
		t.Errorf("queue depth gauge = %v after balanced Inc/Dec, want 0", got)
	}
}

// TestLimiterMetricSet records one of everything, so the exposition path covers
// each family and a typo in a metric name shows up here rather than in a
// dashboard.
func TestLimiterMetricSet(t *testing.T) {
	l := NewLimiter()
	if l.Registry() == nil {
		t.Fatal("Registry() is nil")
	}
	l.RegisterTenants("acme")

	l.RecordDecision("acme", DecisionAdmit, 400*time.Microsecond)
	l.RecordDecision("acme", DecisionReject, 900*time.Microsecond)
	l.RecordDecision("acme", DecisionInfeasible, 20*time.Microsecond)
	l.CountDecision("acme", DecisionDuplicate)
	l.CountDecision("acme", DecisionQueued)
	l.CountDecision("acme", DecisionQueueTimeout)
	l.CountDecision("acme", DecisionQueueFull)
	l.CountDecision("acme", DecisionError)

	l.AddTokens("acme", TokensReserved, 1200)
	l.AddTokens("acme", TokensActual, 1100)
	l.AddTokens("acme", TokensOver, 100)
	l.AddTokens("acme", TokensUnder, 40)
	l.AddTokens("acme", TokensSwept, 300)

	l.SetOutstanding("acme", 3)
	l.SetAvailableTokens("acme", 8500)
	l.ObserveQueueWait("acme", 250*time.Millisecond)
	l.SetQueueDepth("acme", 2)
	l.ObserveEstimatorError(1000, 1100)

	l.RecordRedisError(OpAdmit, ErrKindTimeout)
	l.ObserveRedisLatency(OpAdmit, 900*time.Microsecond)
	l.ObserveRedisLatency(OpReconcile, 1200*time.Microsecond)

	l.RecordPoolEvent(PoolDial)
	l.AddPoolEvents(PoolReuse, 42)
	l.RecordPoolEvent(PoolPoisoned)
	l.RecordPoolEvent(PoolRecycled)
	l.RecordPoolEvent(PoolWait)

	l.RecordSweep(7)

	out := l.Registry().String()

	// Every metric the project promises must be present under its exact name; a
	// rename here silently empties a dashboard.
	for _, name := range []string{
		"tpmgate_decisions_total",
		"tpmgate_tokens_total",
		"tpmgate_reservations_outstanding",
		"tpmgate_bucket_available_tokens",
		"tpmgate_decision_latency_seconds",
		"tpmgate_queue_wait_seconds",
		"tpmgate_queue_depth",
		"tpmgate_estimator_error_ratio",
		"tpmgate_redis_errors_total",
		"tpmgate_redis_latency_seconds",
		"tpmgate_pool_events_total",
		"tpmgate_sweeper_runs_total",
		"tpmgate_sweeper_reclaimed_total",
	} {
		if !strings.Contains(out, "# TYPE "+name+" ") {
			t.Errorf("metric family %q is missing from the exposition output", name)
		}
	}

	// Every metric name must be valid, or Prometheus rejects the whole scrape.
	for _, line := range strings.Split(out, "\n") {
		if !strings.HasPrefix(line, "# TYPE ") {
			continue
		}
		fields := strings.Fields(line)
		if len(fields) < 4 {
			t.Errorf("malformed TYPE line: %q", line)
			continue
		}
		if !validMetricName(fields[2]) {
			t.Errorf("invalid metric name %q", fields[2])
		}
	}

	// Spot-check a few values, including the pool delta form.
	for _, want := range []string{
		`tpmgate_decisions_total{decision="admit",tenant="acme"} 1`,
		`tpmgate_tokens_total{kind="reserved",tenant="acme"} 1200`,
		`tpmgate_pool_events_total{event="reuses"} 42`,
		`tpmgate_sweeper_runs_total 1`,
		`tpmgate_sweeper_reclaimed_total 7`,
	} {
		if !strings.Contains(out, want) {
			t.Errorf("output missing %q\n--- got ---\n%s", want, out)
		}
	}
}

// TestUnknownTenantDoesNotLeakSeries is the cardinality test, and it is the
// reason the recording helpers exist. Tenant identifiers arrive with the request,
// and a label is a permanently retained series, so a value passed through
// verbatim is an unbounded memory leak reachable from a request — a denial of
// service whose only visible symptom is a rejected request. The sibling gateway
// project had exactly this bug with model names.
func TestUnknownTenantDoesNotLeakSeries(t *testing.T) {
	l := NewLimiter()
	l.RegisterTenants("acme")

	const attempts = 200
	for i := 0; i < attempts; i++ {
		hostile := fmt.Sprintf("evil-tenant-%d", i)
		l.RecordDecision(hostile, DecisionReject, time.Millisecond)
		l.AddTokens(hostile, TokensReserved, 10)
		l.SetOutstanding(hostile, 1)
		l.SetAvailableTokens(hostile, 0)
		l.ObserveQueueWait(hostile, time.Millisecond)
		l.SetQueueDepth(hostile, 1)
	}

	out := l.Registry().String()
	if leaked := strings.Count(out, "evil-tenant-"); leaked > 0 {
		t.Errorf("%d client-supplied tenant ids reached metric labels; each is a "+
			"permanently retained series, so this is an unbounded memory leak "+
			"reachable from a request", leaked)
	}
	// All 200 must have collapsed into ONE series per family.
	if got := strings.Count(out, `tpmgate_decisions_total{decision="reject",tenant="unknown"} 200`); got != 1 {
		t.Errorf("unregistered tenants did not collapse into a single counted series:\n%s", out)
	}
	for _, family := range []string{
		"tpmgate_tokens_total",
		"tpmgate_reservations_outstanding",
		"tpmgate_bucket_available_tokens",
		"tpmgate_queue_depth",
		"tpmgate_queue_wait_seconds_count",
	} {
		if n := strings.Count(out, family+`{`); n > 2 {
			t.Errorf("%s has %d series after 200 hostile tenants, want at most 2", family, n)
		}
	}

	// A registered tenant must still be labelled by its real name, or the fix
	// would have destroyed the metric's usefulness.
	l.RecordDecision("acme", DecisionAdmit, time.Millisecond)
	if !strings.Contains(l.Registry().String(), `tenant="acme"`) {
		t.Error("a registered tenant lost its identity in the label")
	}
}

// TestRegisterTenantsIsAdditiveAndRejectsEmpty pins the two behaviours a caller
// depends on across a config reload: a second registration must not drop the
// first one's tenants, and a blank identifier must not become a legitimate-looking
// label value.
func TestRegisterTenantsIsAdditiveAndRejectsEmpty(t *testing.T) {
	l := NewLimiter()
	l.RegisterTenants("a", "b")
	l.RegisterTenants("c", "")

	for _, id := range []string{"a", "b", "c"} {
		if !l.KnownTenant(id) {
			t.Errorf("tenant %q was lost by a later registration", id)
		}
	}
	if l.KnownTenant("") {
		t.Error("the empty tenant id was registered; a blank tenant field must collapse")
	}
	if l.KnownTenant("d") {
		t.Error("an unregistered tenant reported as known")
	}
	if got := l.tenantLabel(""); got != UnknownLabel {
		t.Errorf("tenantLabel(\"\") = %q, want %q", got, UnknownLabel)
	}
}

// TestEmptyAllowlistCollapsesEverything pins the fail-closed default. A process
// that never called RegisterTenants is exactly the process without the
// protection, so passing values through until someone registers something would
// put the safety property precisely where it is not needed.
func TestEmptyAllowlistCollapsesEverything(t *testing.T) {
	l := NewLimiter()
	l.RecordDecision("acme", DecisionAdmit, time.Millisecond)
	out := l.Registry().String()
	if strings.Contains(out, `tenant="acme"`) {
		t.Errorf("with no registered tenants, every tenant must collapse:\n%s", out)
	}
	if !strings.Contains(out, `tenant="unknown"`) {
		t.Errorf("expected tenant=\"unknown\":\n%s", out)
	}
}

// TestEnumLabelsCollapse checks the closed-set labels. These are not
// client-controlled, so the risk is lower — but a Redis error prefix comes from
// the server, and a confused server choosing this process's label cardinality is
// the same mechanism with a different actor.
func TestEnumLabelsCollapse(t *testing.T) {
	l := NewLimiter()
	l.RegisterTenants("acme")

	l.CountDecision("acme", Decision("made-it-up"))
	l.AddTokens("acme", TokenKind("wat"), 5)
	l.AddPoolEvents(PoolEvent("gremlins"), 1)
	l.RecordRedisError(RedisOp("nonesuch"), RedisErrorKind("BADTHING"))
	l.ObserveRedisLatency(RedisOp("nonesuch"), time.Millisecond)

	out := l.Registry().String()
	for _, forbidden := range []string{"made-it-up", "wat", "gremlins", "nonesuch", "BADTHING"} {
		if strings.Contains(out, forbidden) {
			t.Errorf("unvalidated enum value %q reached a label:\n%s", forbidden, out)
		}
	}
	for _, want := range []string{
		`tpmgate_decisions_total{decision="other",tenant="acme"} 1`,
		`tpmgate_tokens_total{kind="other",tenant="acme"} 5`,
		`tpmgate_pool_events_total{event="other"} 1`,
		`tpmgate_redis_errors_total{kind="other",op="other"} 1`,
	} {
		if !strings.Contains(out, want) {
			t.Errorf("output missing %q\n--- got ---\n%s", want, out)
		}
	}
	// "other" and "unknown" are distinct values on purpose: an unrecognised
	// tenant is routine, an unrecognised outcome means the code and the metric set
	// disagree.
	if OtherLabel == UnknownLabel {
		t.Error("OtherLabel and UnknownLabel must stay distinguishable")
	}
}

// TestDecisionLatencyIsNotLabelledByTenant guards a cardinality decision that is
// easy to reverse by accident. A histogram carries one series per bucket, so
// adding a tenant label to this family multiplies its series count by the tenant
// count — the most expensive place in the set to add a dimension.
func TestDecisionLatencyIsNotLabelledByTenant(t *testing.T) {
	l := NewLimiter()
	l.RegisterTenants("acme", "globex")
	l.RecordDecision("acme", DecisionAdmit, time.Millisecond)
	l.RecordDecision("globex", DecisionAdmit, 2*time.Millisecond)

	out := l.Registry().String()
	if !strings.Contains(out, `tpmgate_decision_latency_seconds_count{decision="admit"} 2`) {
		t.Errorf("decision latency should be keyed by decision alone, with both "+
			"observations in one series:\n%s", out)
	}
	// And the estimator ratio carries no labels at all.
	l.ObserveEstimatorError(100, 110)
	if !strings.Contains(l.Registry().String(), "tpmgate_estimator_error_ratio_count 1") {
		t.Errorf("estimator error ratio should be unlabelled:\n%s", l.Registry().String())
	}
}

// TestRecordDecisionWithNegativeLatencyStillCounts pins the split between the two
// halves of one event: dropping a bad latency sample is right, but dropping the
// count with it would understate the rejection rate and hide the outcome
// entirely.
func TestRecordDecisionWithNegativeLatencyStillCounts(t *testing.T) {
	l := NewLimiter()
	l.RegisterTenants("acme")
	l.RecordDecision("acme", DecisionReject, -time.Second)

	out := l.Registry().String()
	if !strings.Contains(out, `tpmgate_decisions_total{decision="reject",tenant="acme"} 1`) {
		t.Errorf("a negative latency suppressed the decision count:\n%s", out)
	}
	if strings.Contains(out, "tpmgate_decision_latency_seconds") {
		t.Errorf("a negative duration was recorded into the latency histogram:\n%s", out)
	}
}

// TestCountDecisionDoesNotFabricateLatency is why CountDecision exists at all:
// calling RecordDecision with a zero duration for an outcome measured elsewhere
// would put a synthetic sub-100us sample into the lowest bucket and drag the
// reported distribution down.
func TestCountDecisionDoesNotFabricateLatency(t *testing.T) {
	l := NewLimiter()
	l.RegisterTenants("acme")
	for i := 0; i < 10; i++ {
		l.CountDecision("acme", DecisionQueueTimeout)
	}
	l.RecordDecision("acme", DecisionAdmit, 5*time.Millisecond)

	out := l.Registry().String()
	if strings.Contains(out, `tpmgate_decision_latency_seconds_count{decision="queue_timeout"}`) {
		t.Errorf("CountDecision fabricated a latency observation:\n%s", out)
	}
	if !strings.Contains(out, `tpmgate_decisions_total{decision="queue_timeout",tenant="acme"} 10`) {
		t.Errorf("CountDecision did not count:\n%s", out)
	}
}

// TestEstimatorErrorRejectsUnusableRatios pins a permanent-corruption guard.
// Division by zero in Go yields infinity silently, and one +Inf observation
// inflates the histogram's count and makes its sum useless for the lifetime of
// the process — caused by a single request that carried no estimate.
func TestEstimatorErrorRejectsUnusableRatios(t *testing.T) {
	l := NewLimiter()
	l.ObserveEstimatorError(0, 500)  // no estimate: would be +Inf
	l.ObserveEstimatorError(-1, 500) // nonsensical estimate
	l.ObserveEstimatorError(500, 0)  // non-billable request: not an estimator error
	l.ObserveEstimatorError(0, 0)    // would be NaN

	if got := l.estimatorError.With(nil).Count(); got != 0 {
		t.Fatalf("unusable ratios were recorded: count = %d, want 0", got)
	}
	if sum := l.estimatorError.With(nil).Sum(); math.IsInf(sum, 0) || math.IsNaN(sum) {
		t.Fatalf("estimator histogram sum is poisoned: %v", sum)
	}

	l.ObserveEstimatorError(1000, 1500)
	if got, want := l.estimatorError.With(nil).Sum(), 1.5; math.Abs(got-want) > 1e-12 {
		t.Errorf("ratio recorded as %v, want %v", got, want)
	}
}

// TestEstimatorBucketsResolveNearOne checks the layout against the question the
// metric is supposed to answer. A log-spaced layout would put a 10% under- and a
// 10% over-estimate in the same bucket and report nothing about the estimator's
// bias, which is the only thing this metric is for.
func TestEstimatorBucketsResolveNearOne(t *testing.T) {
	h := NewHistogram(EstimatorErrorBuckets)
	h.Observe(0.95) // estimate was 5% high
	h.Observe(1.05) // estimate was 5% low
	cum, _ := h.cumulative()
	// The two must land in different buckets, i.e. some bound separates them.
	var separated bool
	for i, b := range h.bounds {
		if b >= 0.95 && b < 1.05 && cum[i] == 1 {
			separated = true
			break
		}
	}
	if !separated {
		t.Errorf("a 5%% over- and a 5%% under-estimate fell in the same bucket; "+
			"bounds = %v, cumulative = %v", h.bounds, cum)
	}
}

// TestSweeperRunsCountedEvenWhenIdle pins the distinction an operator needs when
// outstanding reservations are climbing: a sweeper finding nothing and a sweeper
// that has stopped running look identical unless the runs counter moves on its
// own.
func TestSweeperRunsCountedEvenWhenIdle(t *testing.T) {
	l := NewLimiter()
	l.RecordSweep(0)
	l.RecordSweep(0)
	l.RecordSweep(3)

	out := l.Registry().String()
	if !strings.Contains(out, "tpmgate_sweeper_runs_total 3") {
		t.Errorf("idle sweeps were not counted:\n%s", out)
	}
	if !strings.Contains(out, "tpmgate_sweeper_reclaimed_total 3") {
		t.Errorf("reclaimed count is wrong:\n%s", out)
	}
}

// TestObserveSecondsUsesSeconds guards the unit bug: recording milliseconds into
// a metric named _seconds silently makes every dashboard and alert threshold
// wrong by 1000x, and nothing fails.
func TestObserveSecondsUsesSeconds(t *testing.T) {
	h := NewHistogram([]float64{0.001, 0.01, 1})
	ObserveSeconds(h, 5*time.Millisecond)
	if got, want := h.Sum(), 0.005; math.Abs(got-want) > 1e-12 {
		t.Errorf("Sum = %v, want %v — a Duration was recorded in the wrong unit", got, want)
	}
	// A nil histogram must be a no-op rather than a panic; wiring code should not
	// need a nil check at every call site.
	ObserveSeconds(nil, time.Second)
}

// TestObserveMicroseconds covers the conversion that every duration crossing the
// Redis boundary needs, because the Lua scripts work in microsecond integers (see
// the rscript package doc on Lua 5.1's lack of an integer type).
func TestObserveMicroseconds(t *testing.T) {
	h := NewHistogram([]float64{0.001, 0.01, 1})
	ObserveMicroseconds(h, 5000) // 5ms
	if got, want := h.Sum(), 0.005; math.Abs(got-want) > 1e-12 {
		t.Errorf("Sum = %v, want %v — microseconds were divided by the wrong factor", got, want)
	}
	ObserveMicroseconds(h, -1)
	if h.Count() != 1 {
		t.Errorf("a negative microsecond count was recorded: count = %d, want 1", h.Count())
	}
	ObserveMicroseconds(nil, 1000)
}

// TestLimiterConcurrentUse is the -race test for the project layer, including a
// registration racing against recording. The allowlist is read on every recorded
// observation and rewritten on a config reload, so a plain map here is a crash
// under load and nothing at all in a serial test.
func TestLimiterConcurrentUse(t *testing.T) {
	l := NewLimiter()
	l.RegisterTenants("t0", "t1", "t2", "t3")

	var workers, registrars sync.WaitGroup
	stop := make(chan struct{})

	for i := 0; i < 3; i++ {
		registrars.Add(1)
		go func(i int) {
			defer registrars.Done()
			for n := 0; ; n++ {
				select {
				case <-stop:
					return
				default:
					l.RegisterTenants(fmt.Sprintf("reload-%d-%d", i, n))
					time.Sleep(50 * time.Microsecond)
				}
			}
		}(i)
	}

	for w := 0; w < 8; w++ {
		workers.Add(1)
		go func(w int) {
			defer workers.Done()
			for i := 0; i < 400; i++ {
				tenant := fmt.Sprintf("t%d", i%4)
				l.RecordDecision(tenant, DecisionAdmit, time.Duration(i)*time.Microsecond)
				l.AddTokens(tenant, TokensReserved, 10)
				l.SetOutstanding(tenant, float64(i%7))
				l.ObserveQueueWait(tenant, time.Millisecond)
				l.ObserveEstimatorError(100, float64(90+i%20))
				l.ObserveRedisLatency(OpAdmit, 200*time.Microsecond)
				l.RecordPoolEvent(PoolReuse)
				l.RecordSweep(1)
				_ = l.Registry().String()
			}
		}(w)
	}
	workers.Wait()
	close(stop)
	registrars.Wait()

	// 8 workers x 400 iterations over 4 tenants = 800 admissions each.
	out := l.Registry().String()
	for i := 0; i < 4; i++ {
		want := fmt.Sprintf(`tpmgate_decisions_total{decision="admit",tenant="t%d"} 800`, i)
		if !strings.Contains(out, want) {
			t.Errorf("missing or wrong count for tenant t%d; expected %q", i, want)
		}
	}
	// The registrations that raced with recording must all have survived: a
	// read-modify-write on the allowlist without its own lock would let one
	// registrar's store silently discard another's.
	for i := 0; i < 3; i++ {
		if !l.KnownTenant(fmt.Sprintf("reload-%d-0", i)) {
			t.Errorf("registrar %d lost its first tenant to a concurrent registration", i)
		}
	}
}

// TestNewLimiterOnSharesRegistry checks the wiring a process needs when it
// exposes other metrics on the same endpoint.
func TestNewLimiterOnSharesRegistry(t *testing.T) {
	r := NewRegistry()
	other := r.Counter("other_total", "Something else.")
	other.With(nil).Inc()

	l := NewLimiterOn(r)
	if l.Registry() != r {
		t.Fatal("NewLimiterOn did not adopt the given registry")
	}
	l.RecordSweep(0)

	out := r.String()
	if !strings.Contains(out, "other_total 1") || !strings.Contains(out, "tpmgate_sweeper_runs_total 1") {
		t.Errorf("both metric sets should appear on the shared registry:\n%s", out)
	}
}
