package priors

import (
	"encoding/json"
	"fmt"
	"math/rand"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/harsha-moparthy/tpmgate/internal/clock"
	"github.com/harsha-moparthy/tpmgate/internal/tokens"
)

// decodeReq builds a request through the real JSON decoder, which is the only way to
// construct array-form content: tokens.Content keeps its flattened text and non-text
// flag private precisely so they cannot be set independently of the raw JSON they
// describe.
func decodeReq(dst *tokens.ChatRequest, body string) error {
	return json.Unmarshal([]byte(body), dst)
}

// testEpoch is a fixed wall time so that every staleness assertion is arithmetic on a
// variable rather than a sleep. A realistic MaxAge is an hour; a suite that verified it
// by sleeping would either take an hour or verify it over a window that is not the real
// one.
var testEpoch = time.Date(2026, 7, 30, 12, 0, 0, 0, time.UTC)

// testConfig is DefaultConfig with the manual clock installed, so that every test
// exercises the shipped tuning rather than a bespoke one that might pass where the
// default would not.
func testConfig(clk clock.Clock) Config {
	cfg := DefaultConfig()
	cfg.Clock = clk
	return cfg
}

func newTestTable(t *testing.T, mutate func(*Config)) (*Table, *clock.Manual) {
	t.Helper()
	clk := clock.NewManual(testEpoch)
	cfg := testConfig(clk)
	if mutate != nil {
		mutate(&cfg)
	}
	tb, err := New(cfg)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	return tb, clk
}

// --- Config validation -----------------------------------------------------

func TestConfigValidate(t *testing.T) {
	tests := []struct {
		name    string
		mutate  func(*Config)
		wantErr string
	}{
		{"default is valid", nil, ""},
		{"zero window", func(c *Config) { c.Window = 0 }, "Window must be >= 1"},
		{"quantile zero", func(c *Config) { c.QuantilePercent = 0 }, "QuantilePercent must be in 1..100"},
		{"quantile over 100", func(c *Config) { c.QuantilePercent = 101 }, "QuantilePercent must be in 1..100"},
		// A SafetyPercent below 100 would scale the quantile DOWN, inverting the whole
		// point of the package. It is rejected at startup rather than producing a
		// silently anti-conservative reserve in production.
		{"safety below 100", func(c *Config) { c.SafetyPercent = 90 }, "SafetyPercent must be >= 100"},
		{"min samples zero", func(c *Config) { c.MinSamples = 0 }, "MinSamples must be >= 1"},
		// MinSamples above Window means no prior could EVER be trusted, so every request
		// forever would run on the cold-start default. A limiter silently doing that is
		// a limiter whose priors do nothing.
		{"min samples above window", func(c *Config) { c.MinSamples = c.Window + 1 }, "exceeds Window"},
		{"negative max age", func(c *Config) { c.MaxAge = -time.Second }, "MaxAge must be >= 0"},
		{"zero max age is allowed", func(c *Config) { c.MaxAge = 0 }, ""},
		{"zero cold reserve", func(c *Config) { c.ColdReserve = 0 }, "ColdReserve must be > 0"},
		{"cold reserve over max", func(c *Config) { c.ColdReserve = MaxReserve + 1 }, "exceeds MaxReserve"},
		{"zero floor", func(c *Config) { c.Floor = 0 }, "Floor must be >= 1"},
		{"ceiling below floor", func(c *Config) { c.Ceiling = c.Floor - 1 }, "must be >= Floor"},
		{"ceiling over max", func(c *Config) { c.Ceiling = MaxReserve + 1 }, "exceeds MaxReserve"},
		{"zero max keys", func(c *Config) { c.MaxKeys = 0 }, "MaxKeys must be >= 1"},
		// The headroom requirement: a 16-sample window at p95 puts the reserve at the
		// top index, so one bad provider report would move it.
		{"window too small for quantile", func(c *Config) { c.Window, c.MinSamples = 16, 8 }, "above the quantile"},
		// QuantilePercent 100 deliberately opts out of the headroom requirement: a
		// windowed maximum has no headroom by definition, and the field's doc names the
		// cost.
		{"quantile 100 opts out of headroom", func(c *Config) { c.QuantilePercent = 100 }, ""},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			cfg := DefaultConfig()
			if tc.mutate != nil {
				tc.mutate(&cfg)
			}
			err := cfg.Validate()
			if tc.wantErr == "" {
				if err != nil {
					t.Fatalf("Validate() = %v, want nil", err)
				}
				return
			}
			if err == nil {
				t.Fatalf("Validate() = nil, want an error mentioning %q", tc.wantErr)
			}
			if !strings.Contains(err.Error(), tc.wantErr) {
				t.Fatalf("Validate() = %q, want it to mention %q", err, tc.wantErr)
			}
			// New and NewPrior must both refuse it, so a misconfiguration cannot reach
			// the first request.
			if _, e := New(cfg); e == nil {
				t.Error("New accepted a configuration Validate rejected")
			}
			if _, e := NewPrior("t", "m", cfg); e == nil {
				t.Error("NewPrior accepted a configuration Validate rejected")
			}
		})
	}
}

func TestDefaultConfigLeavesOutlierHeadroom(t *testing.T) {
	cfg := DefaultConfig()
	idx := quantileIndex(cfg.Window, cfg.QuantilePercent)
	headroom := cfg.Window - 1 - idx
	t.Logf("MEASURED: default Window=%d at p%d reserves index %d, leaving %d samples above it",
		cfg.Window, cfg.QuantilePercent, idx, headroom)
	if headroom < minWindowHeadroom {
		t.Fatalf("the default configuration leaves only %d samples above the quantile; "+
			"%d bad provider reports would move the reserve", headroom, headroom+1)
	}
}

func TestWithDefaultsInstallsRealClock(t *testing.T) {
	// Only Clock is optional. Everything else defaulted silently is how an unbounded
	// map or an untrusted-forever prior gets shipped, so the rest must be explicit —
	// which Validate enforces and TestConfigValidate covers.
	cfg := DefaultConfig()
	cfg.Clock = nil
	tb, err := New(cfg)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	if tb.Config().Clock == nil {
		t.Fatal("Clock is nil after New; every Observe would panic on the first request")
	}
	if _, ok := tb.Config().Clock.(clock.Real); !ok {
		t.Fatalf("Clock defaulted to %T, want clock.Real", tb.Config().Clock)
	}
}

// --- quantileIndex ---------------------------------------------------------

func TestQuantileIndex(t *testing.T) {
	tests := []struct {
		n, percent, want int
	}{
		// Nearest-rank: index = ceil(n*p/100) - 1.
		{1, 95, 0},
		{10, 100, 9},
		{10, 50, 4},
		{10, 95, 9},
		{20, 95, 18},
		{100, 95, 94},
		{128, 95, 121},
		{128, 50, 63},
		{128, 100, 127},
		// ceil(128 * 1 / 100) - 1 = 1, not 0: nearest rank rounds the rank up, so even
		// p1 over a large window selects the second-smallest sample rather than the
		// smallest.
		{128, 1, 1},
		// Degenerate inputs must not index out of range: an out-of-range index would
		// panic on the stream-end path, which runs in a goroutine holding a reservation.
		{0, 95, 0},
		{-1, 95, 0},
		{5, 200, 4},
		{5, 0, 0},
	}
	for _, tc := range tests {
		t.Run(fmt.Sprintf("n=%d/p=%d", tc.n, tc.percent), func(t *testing.T) {
			if got := quantileIndex(tc.n, tc.percent); got != tc.want {
				t.Fatalf("quantileIndex(%d, %d) = %d, want %d", tc.n, tc.percent, got, tc.want)
			}
		})
	}
}

// TestQuantileIndexNeverOutOfRange fuzzes the bounds, because the consequence of an
// off-by-one here is a panic in Observe rather than a wrong number, and Observe runs on
// the path that releases a reservation.
func TestQuantileIndexNeverOutOfRange(t *testing.T) {
	for n := 1; n <= 512; n++ {
		for p := 1; p <= 100; p++ {
			idx := quantileIndex(n, p)
			if idx < 0 || idx >= n {
				t.Fatalf("quantileIndex(%d, %d) = %d, out of range [0,%d)", n, p, idx, n)
			}
		}
	}
}

// --- Cold start ------------------------------------------------------------

// TestColdStartIsConservativeAndSaysSo is the property that makes an online prior safe
// to deploy. A tenant with no history must get the documented default, flagged as a
// guess — never the tiny sample it happens to hold, which is the failure mode where the
// first three one-word answers of the morning teach the limiter to reserve 12 tokens
// right before a 4000-token completion.
func TestColdStartIsConservativeAndSaysSo(t *testing.T) {
	tb, _ := newTestTable(t, nil)
	cfg := tb.Config()

	r := tb.Reserve("brand-new-tenant", "gpt-4o", 0)
	if r.Tokens != cfg.ColdReserve {
		t.Errorf("cold reserve = %d, want the configured default %d", r.Tokens, cfg.ColdReserve)
	}
	if r.Basis != BasisCold {
		t.Errorf("Basis = %s, want %s", r.Basis, BasisCold)
	}
	if r.Basis.Trusted() {
		t.Error("a cold basis reports Trusted(); a policy default is not evidence")
	}
	if r.Bounded {
		t.Error("Bounded = true on a cold reserve; nothing bounds an uncapped completion")
	}
	if r.Samples != 0 || r.Quantile != 0 {
		t.Errorf("cold reserve reports Samples=%d Quantile=%d, want 0 and 0", r.Samples, r.Quantile)
	}
	est := r.Estimate()
	if !est.Unknown {
		t.Error("cold Estimate() is not flagged Unknown; a policy default would be reported to " +
			"an operator as a measurement")
	}
	if est.TokenCount != cfg.ColdReserve {
		t.Errorf("cold Estimate().TokenCount = %d, want %d", est.TokenCount, cfg.ColdReserve)
	}
	if !strings.Contains(est.UnknownReason, "cold-start default") {
		t.Errorf("UnknownReason = %q, want it to name the cold-start default", est.UnknownReason)
	}

	// Looking a cold key up must not create it: the admission path is reachable before
	// a client has paid for anything, so allocating there is a memory-growth primitive.
	if tb.Len() != 0 {
		t.Errorf("Reserve created %d table entries; the admission path must never allocate", tb.Len())
	}
	if tb.Lookup("brand-new-tenant", "gpt-4o") != nil {
		t.Error("Lookup returned a prior for a key that was never observed")
	}
}

// TestBelowMinSamplesStaysCold covers the boundary: MinSamples-1 observations is still
// cold, MinSamples is not. Getting this off by one would mean the reserve starts
// trusting a sample one observation too early, which is the exact window the guard
// exists for.
func TestBelowMinSamplesStaysCold(t *testing.T) {
	tb, _ := newTestTable(t, nil)
	cfg := tb.Config()

	for i := 1; i < cfg.MinSamples; i++ {
		tb.Observe("acme", "gpt-4o", 40)
		r := tb.Reserve("acme", "gpt-4o", 0)
		if r.Basis != BasisCold {
			t.Fatalf("after %d observation(s) Basis = %s, want %s (MinSamples is %d)",
				i, r.Basis, BasisCold, cfg.MinSamples)
		}
		if r.Tokens != cfg.ColdReserve {
			t.Fatalf("after %d observation(s) reserve = %d, want the cold default %d; the "+
				"prior is being trusted before it has evidence", i, r.Tokens, cfg.ColdReserve)
		}
		if r.Samples != i {
			t.Fatalf("Samples = %d after %d observations", r.Samples, i)
		}
	}
	tb.Observe("acme", "gpt-4o", 40)
	if r := tb.Reserve("acme", "gpt-4o", 0); r.Basis != BasisPrior {
		t.Fatalf("at MinSamples=%d Basis = %s, want %s", cfg.MinSamples, r.Basis, BasisPrior)
	}
}

// TestNilPriorIsUsable pins the contract that makes Lookup's nil return safe. Lookup
// deliberately returns nil rather than creating an entry, so every method has to
// tolerate it; a nil-panic here would be a crash on the admission path.
func TestNilPriorIsUsable(t *testing.T) {
	var p *Prior
	if p.Tenant() != "" || p.Model() != "" {
		t.Error("nil prior reported a tenant or model")
	}
	p.Observe(100)      // must not panic
	p.ObserveUsage(nil) // must not panic
	p.ObserveUsage(&tokens.Usage{CompletionTokens: 100})
	r := p.Reserve(0)
	if r.Basis != BasisCold {
		t.Errorf("nil prior Reserve Basis = %s, want %s", r.Basis, BasisCold)
	}
	if r.Tokens != DefaultConfig().ColdReserve {
		t.Errorf("nil prior reserve = %d, want the package default %d", r.Tokens, DefaultConfig().ColdReserve)
	}
	if got := p.Snapshot(); got.Samples != 0 || got.Tenant != "" {
		t.Errorf("nil prior Snapshot = %+v, want the zero value", got)
	}
	// A nil prior must still honour a cap, or a caller holding one would over-reserve.
	if r := p.Reserve(50); r.Tokens != 50 || !r.Bounded {
		t.Errorf("nil prior with a 50-token cap = %+v, want 50 tokens and Bounded", r)
	}
}

// --- Convergence to a conservative value -----------------------------------

// synthDist is a right-skewed synthetic completion-length distribution shaped like real
// chat traffic: a dense short mode with a long tail. Nothing about the numbers is
// measured from a real provider; the point is the SHAPE, because it is the shape that
// makes the mean the wrong statistic.
func synthDist(rng *rand.Rand) int {
	switch n := rng.Intn(100); {
	case n < 70:
		return 40 + rng.Intn(120) // short answers: 40-159
	case n < 95:
		return 200 + rng.Intn(600) // medium: 200-799
	default:
		return 1500 + rng.Intn(3000) // the tail: 1500-4499
	}
}

// TestPriorConvergesToAConservativeValue is the central claim of this package: after
// enough observations, the reserve sits above the great majority of completions, and
// specifically above the mean by a wide margin.
//
// It asserts the property with an explicit coverage measurement rather than by checking
// the reserve against a hardcoded number, because a hardcoded number would pass for the
// wrong reason as soon as the distribution or the seed changed.
func TestPriorConvergesToAConservativeValue(t *testing.T) {
	clk := clock.NewManual(testEpoch)
	cfg := testConfig(clk)
	// The floor and ceiling must not be what binds, or this test would be measuring the
	// clamps instead of the quantile.
	cfg.Floor, cfg.Ceiling = 1, MaxReserve
	p, err := NewPrior("acme", "gpt-4o", cfg)
	if err != nil {
		t.Fatalf("NewPrior: %v", err)
	}

	rng := rand.New(rand.NewSource(20260730))
	var sum, n int
	for i := 0; i < 5000; i++ {
		v := synthDist(rng)
		p.Observe(v)
		sum += v
		n++
	}
	mean := sum / n
	r := p.Reserve(0)

	// Measure the coverage the converged reserve actually achieves on fresh draws from
	// the same distribution.
	covered, total := 0, 20000
	for i := 0; i < total; i++ {
		if synthDist(rng) <= r.Tokens {
			covered++
		}
	}
	coverage := 100 * float64(covered) / float64(total)
	t.Logf("MEASURED: mean completion %d, windowed p%d %d, reserve %d, coverage %.2f%% of fresh draws",
		mean, cfg.QuantilePercent, r.Quantile, r.Tokens, coverage)

	if r.Basis != BasisPrior {
		t.Fatalf("Basis = %s after 5000 observations, want %s", r.Basis, BasisPrior)
	}
	// The whole reason this package tracks a quantile rather than a mean.
	if r.Tokens <= mean {
		t.Errorf("reserve %d is at or below the mean completion %d; a mean reserve "+
			"under-reserves nearly half of all requests", r.Tokens, mean)
	}
	if r.Tokens < 2*mean {
		t.Errorf("reserve %d is less than twice the mean %d on a distribution whose p95 is "+
			"far above its mean; the quantile is not tracking the tail", r.Tokens, mean)
	}
	// The bound this package actually claims: a p95-derived reserve covers ~95% of
	// requests, not all of them. The lower bound catches a reserve that stopped
	// tracking the tail; the upper bound catches a reserve so inflated it has stopped
	// being a p95 and become a maximum, which would cost throughput for nothing.
	if coverage < 93 {
		t.Errorf("reserve covers only %.2f%% of fresh completions; a p%d reserve scaled by "+
			"%d%% should cover at least 93%%", coverage, cfg.QuantilePercent, cfg.SafetyPercent)
	}
	if coverage > 99.5 {
		t.Errorf("reserve covers %.2f%% of completions, which is a maximum rather than a p%d; "+
			"it is over-reserving and costing throughput", coverage, cfg.QuantilePercent)
	}
}

// TestSafetyPercentMakesTheReserveMoreConservative pins the direction of the scaling
// knob. A SafetyPercent that reduced the reserve, or that was silently ignored, would
// invert the one property the package doc claims.
func TestSafetyPercentMakesTheReserveMoreConservative(t *testing.T) {
	build := func(safety int) Reserve {
		clk := clock.NewManual(testEpoch)
		cfg := testConfig(clk)
		cfg.SafetyPercent = safety
		cfg.Floor, cfg.Ceiling = 1, MaxReserve
		p, err := NewPrior("acme", "gpt-4o", cfg)
		if err != nil {
			t.Fatalf("NewPrior: %v", err)
		}
		rng := rand.New(rand.NewSource(7))
		for i := 0; i < 1000; i++ {
			p.Observe(synthDist(rng))
		}
		return p.Reserve(0)
	}
	at100, at150 := build(100), build(150)
	t.Logf("MEASURED: same window, SafetyPercent 100 -> %d tokens, 150 -> %d tokens",
		at100.Tokens, at150.Tokens)
	if at150.Tokens <= at100.Tokens {
		t.Fatalf("SafetyPercent 150 reserved %d, not more than SafetyPercent 100's %d", at150.Tokens, at100.Tokens)
	}
	// And the raw quantile must be unaffected: SafetyPercent scales the reserve, not the
	// statistic, so an operator reading Quantile sees the observation and not the policy.
	if at100.Quantile != at150.Quantile {
		t.Errorf("SafetyPercent changed the reported Quantile (%d vs %d); it must scale the "+
			"reserve only, so Quantile stays explicable as an observed value",
			at100.Quantile, at150.Quantile)
	}
}

// TestWindowedQuantileIsExactOverTheWindow pins the honest framing of the statistic:
// this is not an approximate quantile of all history, it is an EXACT quantile of the
// last Window observations. The test computes the answer independently by sorting and
// requires a byte-for-byte match, which is a property a P²-style estimator could not
// pass and which is the reason the design note in the package doc claims exactness.
func TestWindowedQuantileIsExactOverTheWindow(t *testing.T) {
	clk := clock.NewManual(testEpoch)
	cfg := testConfig(clk)
	cfg.Window, cfg.MinSamples = 64, 4
	cfg.Floor, cfg.Ceiling, cfg.SafetyPercent = 1, MaxReserve, 100
	p, err := NewPrior("acme", "gpt-4o", cfg)
	if err != nil {
		t.Fatalf("NewPrior: %v", err)
	}

	rng := rand.New(rand.NewSource(99))
	var all []int
	// Run past the window so that eviction is exercised: the assertion is over the last
	// Window values, not over everything ever observed.
	for i := 0; i < 300; i++ {
		v := synthDist(rng)
		p.Observe(v)
		all = append(all, v)

		lo := len(all) - cfg.Window
		if lo < 0 {
			lo = 0
		}
		win := append([]int(nil), all[lo:]...)
		sort.Ints(win)
		want := win[quantileIndex(len(win), cfg.QuantilePercent)]

		// Read through Snapshot rather than Reserve: Reserve reports Quantile only once
		// the prior is trusted, and the exactness claim is about the statistic itself
		// including while it is still too small to act on.
		if got := p.Snapshot(); got.Quantile != want {
			t.Fatalf("after %d observations the windowed p%d = %d, want the exact %d over "+
				"the last %d values", i+1, cfg.QuantilePercent, got.Quantile, want, len(win))
		}
		if i+1 >= cfg.MinSamples {
			if got := p.Reserve(0); got.Quantile != want {
				t.Fatalf("after %d observations Reserve reports Quantile %d, want %d",
					i+1, got.Quantile, want)
			}
		}
	}
	st := p.Snapshot()
	if st.Samples != cfg.Window {
		t.Errorf("Samples = %d after 300 observations, want the window size %d", st.Samples, cfg.Window)
	}
	if st.Observed != 300 {
		t.Errorf("Observed = %d, want 300; the lifetime count must keep rising after the "+
			"window fills, or an operator cannot tell a windowed key from a warming one", st.Observed)
	}
}

// --- Adaptation ------------------------------------------------------------

// TestAdaptsUpwardQuicklyAfterAWorkloadShift is the safety-critical half of adaptation.
// A tenant that switches from short answers to long ones must stop being under-reserved
// within a handful of requests, not within a window.
func TestAdaptsUpwardQuicklyAfterAWorkloadShift(t *testing.T) {
	clk := clock.NewManual(testEpoch)
	cfg := testConfig(clk)
	cfg.Floor, cfg.Ceiling = 1, MaxReserve
	p, err := NewPrior("acme", "gpt-4o", cfg)
	if err != nil {
		t.Fatalf("NewPrior: %v", err)
	}

	// Phase 1: a summarizer. Every completion is ~50 tokens.
	for i := 0; i < cfg.Window; i++ {
		p.Observe(50)
	}
	before := p.Reserve(0)
	if before.Tokens > 100 {
		t.Fatalf("after 128 observations of 50 tokens the reserve is %d; it should be near 50", before.Tokens)
	}

	// Phase 2: the tenant redeploys as a code generator. Completions are now 3000.
	// Count how many observations it takes before the reserve covers the new workload.
	took := -1
	for i := 1; i <= cfg.Window; i++ {
		p.Observe(3000)
		if p.Reserve(0).Tokens >= 3000 {
			took = i
			break
		}
	}
	after := p.Reserve(0)
	t.Logf("MEASURED: reserve was %d for a 50-token workload; after the shift to 3000-token "+
		"completions it reached 3000 in %d observations (now %d)", before.Tokens, took, after.Tokens)

	if took < 0 {
		t.Fatalf("the reserve never reached 3000 within a full window; the prior cannot adapt " +
			"upward and would under-reserve this tenant indefinitely")
	}
	// The headroom above the quantile index is what sets this: at Window=128 and p95 the
	// reserve reads index 121, so 7 new large values suffice. Allowing a little slack
	// for SafetyPercent, but this must be a handful of requests and not a window.
	if took > 12 {
		t.Errorf("upward adaptation took %d observations; the safety-critical direction must "+
			"be fast (headroom above the p%d index is %d samples)",
			took, cfg.QuantilePercent, cfg.Window-1-quantileIndex(cfg.Window, cfg.QuantilePercent))
	}
}

// TestAdaptsDownwardEventually is the other half, and the asymmetry is deliberate rather
// than a defect: being slow to STOP over-reserving costs throughput, while being slow to
// START over-reserving costs accounting integrity. This test pins that the downward
// direction does eventually happen — a prior stuck high forever would throttle a tenant
// permanently — and measures how long it takes so the asymmetry is documented by a
// number rather than by a claim.
func TestAdaptsDownwardEventually(t *testing.T) {
	clk := clock.NewManual(testEpoch)
	cfg := testConfig(clk)
	cfg.Floor, cfg.Ceiling = 1, MaxReserve
	p, err := NewPrior("acme", "gpt-4o", cfg)
	if err != nil {
		t.Fatalf("NewPrior: %v", err)
	}

	for i := 0; i < cfg.Window; i++ {
		p.Observe(3000)
	}
	before := p.Reserve(0).Tokens

	took := -1
	for i := 1; i <= 4*cfg.Window; i++ {
		p.Observe(50)
		if p.Reserve(0).Tokens <= 100 {
			took = i
			break
		}
	}
	t.Logf("MEASURED: reserve was %d for a 3000-token workload; after the shift to 50-token "+
		"completions it fell below 100 in %d observations (now %d) — upward adaptation took "+
		"~7, so the asymmetry is roughly %dx", before, took, p.Reserve(0).Tokens, took/7)

	if took < 0 {
		t.Fatal("the reserve never fell after four windows of short completions; a prior that " +
			"cannot forget would throttle this tenant forever")
	}
	// The count-based window is what bounds this. It must be within roughly one window,
	// since that is when the last large observation is evicted.
	if took > cfg.Window+2 {
		t.Errorf("downward adaptation took %d observations, more than the window %d plus slack; "+
			"the window is not evicting", took, cfg.Window)
	}
	// And the asymmetry must be real, not incidental: downward must be materially slower
	// than upward, which is what makes the design choice defensible.
	if took < 20 {
		t.Errorf("downward adaptation took only %d observations, comparable to upward; the "+
			"asymmetry the package doc claims is not present", took)
	}
}

// TestQuantileIsRobustToPoisonedObservations is the outlier-rejection property that the
// Window-vs-QuantilePercent headroom requirement exists to provide. A misbehaving
// provider reporting a handful of absurd completion lengths must not be able to move the
// reserve — with a high-water-mark design, a single one would move it permanently and
// reject every subsequent request from that tenant.
func TestQuantileIsRobustToPoisonedObservations(t *testing.T) {
	clk := clock.NewManual(testEpoch)
	cfg := testConfig(clk)
	cfg.Floor, cfg.Ceiling = 1, MaxReserve
	p, err := NewPrior("acme", "gpt-4o", cfg)
	if err != nil {
		t.Fatalf("NewPrior: %v", err)
	}
	for i := 0; i < cfg.Window; i++ {
		p.Observe(100)
	}
	clean := p.Reserve(0).Tokens

	headroom := cfg.Window - 1 - quantileIndex(cfg.Window, cfg.QuantilePercent)
	for i := 0; i < headroom; i++ {
		p.Observe(1 << 30) // an absurd report, clamped to MaxReserve on the way in
	}
	poisoned := p.Reserve(0).Tokens
	t.Logf("MEASURED: reserve %d before, %d after %d poisoned observations (headroom is %d)",
		clean, poisoned, headroom, headroom)
	if poisoned != clean {
		t.Errorf("%d poisoned observations moved the reserve from %d to %d; the %d samples of "+
			"headroom above the p%d index should absorb them",
			headroom, clean, poisoned, headroom, cfg.QuantilePercent)
	}

	// One more than the headroom does move it, which is honest rather than a failure:
	// the guarantee is bounded outlier rejection, not immunity. Asserted so the boundary
	// is documented by a test rather than by a comment.
	p.Observe(1 << 30)
	if moved := p.Reserve(0).Tokens; moved == clean {
		t.Errorf("headroom+1 = %d poisoned observations did not move the reserve; the "+
			"robustness claim is bounded at %d and the test should reflect the real boundary",
			headroom+1, headroom)
	} else {
		t.Logf("MEASURED: headroom+1 poisoned observations moved the reserve to %d, as the "+
			"bounded claim predicts", moved)
	}
}

// --- Observation hygiene ---------------------------------------------------

// TestIgnoresNonPositiveObservations covers the case that would sabotage the prior
// exactly when a provider is unhealthy. A failed or cancelled request produced no
// evidence about completion length, and folding zeros in would drag the reserve toward
// zero right as the retry storm arrives.
func TestIgnoresNonPositiveObservations(t *testing.T) {
	tb, _ := newTestTable(t, nil)
	for i := 0; i < 40; i++ {
		tb.Observe("acme", "gpt-4o", 500)
	}
	before := tb.Reserve("acme", "gpt-4o", 0)

	for i := 0; i < 500; i++ {
		tb.Observe("acme", "gpt-4o", 0)
		tb.Observe("acme", "gpt-4o", -100)
	}
	after := tb.Reserve("acme", "gpt-4o", 0)
	if before != after {
		t.Fatalf("500 zero and negative observations changed the reserve from %+v to %+v", before, after)
	}
	if st := tb.Snapshot(); len(st) != 1 || st[0].Observed != 40 {
		t.Fatalf("non-positive observations were recorded: Observed = %v", st)
	}
	// And they must not create an entry either, or a client could grow the table with
	// failed requests.
	tb.Observe("other-tenant", "gpt-4o", 0)
	if tb.Len() != 1 {
		t.Errorf("a zero observation created a table entry; Len = %d", tb.Len())
	}
}

// TestClampsHostileObservation covers the other end. A provider reporting 10^9
// completion tokens — a bug, not a measurement — must not become a reservation that
// rejects every subsequent request from the tenant. That would be a self-inflicted
// outage caused by a field this process does not control.
func TestClampsHostileObservation(t *testing.T) {
	tb, _ := newTestTable(t, nil)
	for i := 0; i < tb.Config().Window; i++ {
		tb.Observe("acme", "gpt-4o", 1<<40)
	}
	r := tb.Reserve("acme", "gpt-4o", 0)
	if r.Tokens > tb.Config().Ceiling {
		t.Errorf("reserve = %d, above the configured ceiling %d", r.Tokens, tb.Config().Ceiling)
	}
	if r.Tokens > MaxReserve {
		t.Errorf("reserve = %d, above MaxReserve %d", r.Tokens, MaxReserve)
	}
	if st := tb.Snapshot(); st[0].Max > MaxReserve {
		t.Errorf("window retained %d, above the MaxReserve clamp %d", st[0].Max, MaxReserve)
	}
}

// TestObserveUsageUsesCompletionTokensNotVisibleText pins the reasoning-token contract.
// A prior fed the visible text length instead of CompletionTokens would under-reserve a
// thinking model by more than an order of magnitude, and CompletionTokens already
// includes the hidden reasoning tokens (see tokens.Usage) — so adding ReasoningTokens
// again would double-count.
func TestObserveUsageUsesCompletionTokensNotVisibleText(t *testing.T) {
	tb, _ := newTestTable(t, nil)
	u := &tokens.Usage{
		PromptTokens:            100,
		CompletionTokens:        4000, // 3900 of which are hidden reasoning
		TotalTokens:             4100,
		CompletionTokensDetails: &tokens.CompletionTokensDetails{ReasoningTokens: 3900},
	}
	if u.ReasoningTokens() != 3900 {
		t.Fatalf("fixture is wrong: ReasoningTokens = %d", u.ReasoningTokens())
	}
	for i := 0; i < tb.Config().MinSamples; i++ {
		tb.ObserveUsage("acme", "o3", u)
	}
	st := tb.Snapshot()
	if len(st) != 1 {
		t.Fatalf("expected one prior, got %d", len(st))
	}
	if st[0].Quantile != 4000 {
		t.Fatalf("recorded quantile = %d, want the full 4000 CompletionTokens (not the 100 "+
			"visible tokens, and not 4000+3900 double-counted)", st[0].Quantile)
	}

	// A nil usage record must be a no-op rather than a panic or a zero observation.
	tb.ObserveUsage("acme", "o3", nil)
	if got := tb.Snapshot()[0].Observed; got != int64(tb.Config().MinSamples) {
		t.Errorf("a nil usage record was recorded: Observed = %d", got)
	}
}

// --- Staleness -------------------------------------------------------------

// TestStalePriorFallsBackToTheColdDefault covers the mechanism that windowing cannot
// provide. A count-based window forgets only when new observations arrive, so a tenant
// that goes quiet for a week keeps its old window intact; trusting it on the tenant's
// return is trusting a memory of a workload that may no longer exist.
func TestStalePriorFallsBackToTheColdDefault(t *testing.T) {
	tb, clk := newTestTable(t, nil)
	cfg := tb.Config()
	for i := 0; i < cfg.Window; i++ {
		tb.Observe("acme", "gpt-4o", 3000)
	}
	fresh := tb.Reserve("acme", "gpt-4o", 0)
	if fresh.Basis != BasisPrior {
		t.Fatalf("Basis = %s before any time passed, want %s", fresh.Basis, BasisPrior)
	}

	// Just inside MaxAge: still trusted. The boundary is asserted on both sides because
	// an off-by-one here silently halves or doubles how long a prior is believed.
	clk.Advance(cfg.MaxAge)
	if r := tb.Reserve("acme", "gpt-4o", 0); r.Basis != BasisPrior {
		t.Errorf("at exactly MaxAge Basis = %s, want %s (the check is strictly greater-than)",
			r.Basis, BasisPrior)
	}
	clk.Advance(time.Nanosecond)
	stale := tb.Reserve("acme", "gpt-4o", 0)
	if stale.Basis != BasisStale {
		t.Fatalf("past MaxAge Basis = %s, want %s", stale.Basis, BasisStale)
	}
	if stale.Tokens != cfg.ColdReserve {
		t.Errorf("stale reserve = %d, want the cold default %d", stale.Tokens, cfg.ColdReserve)
	}
	if stale.Basis.Trusted() {
		t.Error("a stale basis reports Trusted()")
	}
	est := stale.Estimate()
	if !est.Unknown || !strings.Contains(est.UnknownReason, "older than") {
		t.Errorf("stale Estimate() = %+v, want Unknown with a reason naming the age", est)
	}
	// Stale is distinguishable from cold, because the remedies differ: cold means the
	// traffic is new, stale means it stopped and came back.
	if stale.Basis == BasisCold {
		t.Error("a stale prior is reported as cold; an operator cannot tell the two apart")
	}
	// Samples must still be reported, so an operator can see the prior exists and is
	// merely distrusted rather than absent.
	if stale.Samples != cfg.Window {
		t.Errorf("stale reserve reports Samples = %d, want %d", stale.Samples, cfg.Window)
	}

	// One fresh observation revives it: the window is intact, only its age was the
	// problem.
	tb.Observe("acme", "gpt-4o", 3000)
	if r := tb.Reserve("acme", "gpt-4o", 0); r.Basis != BasisPrior {
		t.Errorf("after a fresh observation Basis = %s, want %s", r.Basis, BasisPrior)
	}
}

func TestZeroMaxAgeDisablesStaleness(t *testing.T) {
	tb, clk := newTestTable(t, func(c *Config) { c.MaxAge = 0 })
	for i := 0; i < tb.Config().Window; i++ {
		tb.Observe("acme", "gpt-4o", 3000)
	}
	clk.Advance(365 * 24 * time.Hour)
	if r := tb.Reserve("acme", "gpt-4o", 0); r.Basis != BasisPrior {
		t.Fatalf("with MaxAge=0, Basis after a year = %s, want %s", r.Basis, BasisPrior)
	}
}

// --- max_tokens interaction ------------------------------------------------

// TestMaxTokensIsAHardBoundWhenItBinds is the only guarantee this package makes. When
// the client's cap is at or below what the prior would have reserved, the reservation is
// a true upper bound on the completion, because the provider enforces the cap.
func TestMaxTokensIsAHardBoundWhenItBinds(t *testing.T) {
	tb, _ := newTestTable(t, nil)
	for i := 0; i < tb.Config().Window; i++ {
		tb.Observe("acme", "gpt-4o", 3000)
	}
	uncapped := tb.Reserve("acme", "gpt-4o", 0)
	if uncapped.Bounded {
		t.Fatal("an uncapped reserve claims Bounded; nothing bounds an uncapped completion")
	}

	tests := []struct {
		name        string
		maxTokens   int
		wantTokens  int
		wantBounded bool
		wantBasis   Basis
	}{
		{
			// The cap binds: min(prior, cap) is the cap, and it is a hard bound.
			name:      "cap below the prior binds and bounds",
			maxTokens: uncapped.Tokens / 2, wantTokens: uncapped.Tokens / 2,
			wantBounded: true, wantBasis: BasisCap,
		},
		{
			// The cap does not bind, so the reserve is still the prior's prediction and
			// must NOT claim to be a bound.
			name: "cap above the prior does not bound", maxTokens: uncapped.Tokens * 10,
			wantTokens: uncapped.Tokens, wantBounded: false, wantBasis: BasisPrior,
		},
		{
			// Exactly equal: the cap is met, so the reserve is a bound.
			name: "cap equal to the prior bounds", maxTokens: uncapped.Tokens,
			wantTokens: uncapped.Tokens, wantBounded: true, wantBasis: BasisCap,
		},
		{
			// A tiny cap must beat the Floor. Applying Floor after the cap would reserve
			// 64 for a client that asked for 10 and break the one guarantee.
			name: "a cap below the floor still binds", maxTokens: 10,
			wantTokens: 10, wantBounded: true, wantBasis: BasisCap,
		},
		{
			name: "a one-token cap is honoured", maxTokens: 1,
			wantTokens: 1, wantBounded: true, wantBasis: BasisCap,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			r := tb.Reserve("acme", "gpt-4o", tc.maxTokens)
			if r.Tokens != tc.wantTokens {
				t.Errorf("Tokens = %d, want %d", r.Tokens, tc.wantTokens)
			}
			if r.Bounded != tc.wantBounded {
				t.Errorf("Bounded = %v, want %v", r.Bounded, tc.wantBounded)
			}
			if r.Basis != tc.wantBasis {
				t.Errorf("Basis = %s, want %s", r.Basis, tc.wantBasis)
			}
			if r.MaxTokens != tc.maxTokens {
				t.Errorf("MaxTokens = %d, want the supplied cap %d", r.MaxTokens, tc.maxTokens)
			}
			if r.Bounded && r.Tokens > tc.maxTokens {
				t.Errorf("claims Bounded but reserved %d above the cap %d", r.Tokens, tc.maxTokens)
			}
			if r.Bounded && r.Estimate().Unknown {
				t.Error("a hard-bounded reserve is flagged Unknown; a provider-enforced ceiling " +
					"is the least uncertain number this package produces")
			}
		})
	}
}

// TestFloorIsAppliedBeforeTheCap asserts the order of operations directly. This is the
// one ordering in the package whose reversal would break a stated guarantee rather than
// merely change a number.
func TestFloorIsAppliedBeforeTheCap(t *testing.T) {
	tb, _ := newTestTable(t, func(c *Config) { c.Floor = 500 })
	// A tenant whose completions are all one word: the raw quantile is far below Floor.
	for i := 0; i < tb.Config().Window; i++ {
		tb.Observe("acme", "gpt-4o", 5)
	}
	uncapped := tb.Reserve("acme", "gpt-4o", 0)
	if uncapped.Tokens != 500 {
		t.Fatalf("uncapped reserve = %d, want the Floor 500 (raw quantile was %d)",
			uncapped.Tokens, uncapped.Quantile)
	}
	// With a 10-token cap, the cap must win over the 500-token floor.
	capped := tb.Reserve("acme", "gpt-4o", 10)
	if capped.Tokens != 10 {
		t.Fatalf("with max_tokens=10 the reserve is %d; the Floor was applied after the cap, "+
			"which over-reserves a client that asked for less and breaks the upper-bound claim",
			capped.Tokens)
	}
	if !capped.Bounded {
		t.Error("Bounded = false with a binding 10-token cap")
	}
}

// TestAbsurdMaxTokensDoesNotClaimToBeABound is the case where honesty inverts the
// guarantee. A client sending max_tokens=2^31-1 gets a reserve clamped to MaxReserve,
// which is BELOW the cap — so the cap bounds nothing this package returned, and Bounded
// must be false. Claiming otherwise would be the one lie this package exists not to tell.
func TestAbsurdMaxTokensDoesNotClaimToBeABound(t *testing.T) {
	tb, _ := newTestTable(t, nil)
	for i := 0; i < tb.Config().Window; i++ {
		tb.Observe("acme", "gpt-4o", 3000)
	}
	for _, cap := range []int{MaxReserve + 1, 1 << 30, 1<<31 - 1} {
		r := tb.Reserve("acme", "gpt-4o", cap)
		if r.Tokens > MaxReserve {
			t.Errorf("max_tokens=%d produced a reserve of %d, above MaxReserve %d", cap, r.Tokens, MaxReserve)
		}
		// The prior is what binds here (3000-ish), well under MaxReserve, so the cap is
		// not a bound.
		if r.Bounded {
			t.Errorf("max_tokens=%d claims Bounded while the reserve is %d, below the cap; "+
				"the cap bounds nothing that was returned", cap, r.Tokens)
		}
	}

	// The same holds for a cold prior with an absurd cap: ColdReserve binds, so the cap
	// still is not a bound.
	r := tb.Reserve("new-tenant", "gpt-4o", 1<<31-1)
	if r.Bounded {
		t.Errorf("a cold reserve with an absurd cap claims Bounded: %+v", r)
	}
	if r.Tokens != tb.Config().ColdReserve {
		t.Errorf("cold reserve with an absurd cap = %d, want the cold default %d", r.Tokens, tb.Config().ColdReserve)
	}
}

// TestApplyCapInvariantExhaustive is the one place the package's single guarantee is
// checked exhaustively rather than on examples. The invariant is:
//
//	Bounded  =>  maxTokens > 0  AND  Tokens <= maxTokens  AND  Basis == BasisCap
//
// plus the two clamps that make a reserve usable at all (never below 1, since a
// zero-or-negative reserve fits in every bucket and is therefore an admission bypass;
// never above MaxReserve, since a huge reserve is a self-inflicted outage).
//
// It is exhaustive over the boundary values because every one of the inputs is
// attacker-influenced, and a single combination where Bounded is set while Tokens exceeds
// the cap would make the package doc's GUARANTEED paragraph false.
func TestApplyCapInvariantExhaustive(t *testing.T) {
	bases := []int{0, 1, 63, 64, 1024, 8192, MaxReserve - 1, MaxReserve, MaxReserve + 1, 1 << 30}
	caps := []int{-1 << 30, -1, 0, 1, 10, 63, 64, 1023, 1024, 8192,
		MaxReserve - 1, MaxReserve, MaxReserve + 1, 1 << 30, 1<<31 - 1}
	for _, base := range bases {
		for _, maxTokens := range caps {
			r := applyCap(Reserve{Tokens: base, Basis: BasisPrior}, maxTokens)
			switch {
			case r.Tokens < 1:
				t.Fatalf("base=%d cap=%d -> Tokens=%d, which fits in every bucket", base, maxTokens, r.Tokens)
			case r.Tokens > MaxReserve:
				t.Fatalf("base=%d cap=%d -> Tokens=%d, above MaxReserve %d", base, maxTokens, r.Tokens, MaxReserve)
			case r.Bounded && maxTokens <= 0:
				t.Fatalf("base=%d cap=%d -> Bounded with no cap supplied", base, maxTokens)
			case r.Bounded && r.Tokens > maxTokens:
				t.Fatalf("base=%d cap=%d -> Bounded but reserved %d above the cap", base, maxTokens, r.Tokens)
			case r.Bounded != (r.Basis == BasisCap):
				t.Fatalf("base=%d cap=%d -> Bounded=%v but Basis=%s; the flag and the label "+
					"must not disagree, or a metric and a log line would tell different stories",
					base, maxTokens, r.Bounded, r.Basis)
			}
		}
	}
}

// TestNegativeAndZeroMaxTokens covers the two values a client can send that are not caps.
// Zero means unset (never "reserve zero tokens", which would fit in any bucket), and a
// negative is nonsense that must not become a zero-or-negative reserve.
func TestNegativeAndZeroMaxTokens(t *testing.T) {
	tb, _ := newTestTable(t, nil)
	for i := 0; i < tb.Config().Window; i++ {
		tb.Observe("acme", "gpt-4o", 600)
	}
	uncapped := tb.Reserve("acme", "gpt-4o", 0)
	for _, cap := range []int{0, -1, -1 << 30} {
		r := tb.Reserve("acme", "gpt-4o", cap)
		if r.Tokens != uncapped.Tokens {
			t.Errorf("max_tokens=%d changed the reserve to %d, want the uncapped %d",
				cap, r.Tokens, uncapped.Tokens)
		}
		if r.Tokens < 1 {
			t.Errorf("max_tokens=%d produced a reserve of %d, which fits in every bucket", cap, r.Tokens)
		}
		if r.Bounded {
			t.Errorf("max_tokens=%d claims Bounded", cap)
		}
	}
}

// TestReserveForReadsBothMaxTokensSpellings covers the wire-compatibility case:
// max_completion_tokens is the current spelling, max_tokens is deprecated but still sent,
// and a limiter honouring only one of them would ignore the cap half the time.
func TestReserveForReadsBothMaxTokensSpellings(t *testing.T) {
	tb, _ := newTestTable(t, nil)
	for i := 0; i < tb.Config().Window; i++ {
		tb.Observe("acme", "gpt-4o", 4000)
	}
	n := 200
	for _, tc := range []struct {
		name string
		req  *tokens.ChatRequest
		want int
	}{
		{"max_tokens", &tokens.ChatRequest{MaxTokens: &n}, 200},
		{"max_completion_tokens", &tokens.ChatRequest{MaxCompletionTok: &n}, 200},
		{"neither", &tokens.ChatRequest{}, tb.Reserve("acme", "gpt-4o", 0).Tokens},
		{"nil request", nil, tb.Reserve("acme", "gpt-4o", 0).Tokens},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := tb.ReserveFor("acme", "gpt-4o", tc.req).Tokens; got != tc.want {
				t.Fatalf("ReserveFor = %d, want %d", got, tc.want)
			}
		})
	}
	// An explicit max_tokens:0 must read as unset rather than as a free request: a client
	// can send it, so the distinction is load-bearing rather than pedantic.
	zero := 0
	if got := tb.ReserveFor("acme", "gpt-4o", &tokens.ChatRequest{MaxTokens: &zero}); got.Bounded {
		t.Errorf("max_tokens:0 was treated as a zero-token hard bound: %+v", got)
	}
}

// TestEstimateRequestKeepsTheTwoSidesSeparate pins the reason both halves are reported
// rather than pre-summed: they fail differently, and an operator looking at a rejection
// needs to know which half was responsible.
func TestEstimateRequestKeepsTheTwoSidesSeparate(t *testing.T) {
	tb, _ := newTestTable(t, nil)
	req := &tokens.ChatRequest{
		Model: "gpt-4o",
		Messages: []tokens.Message{
			{Role: tokens.RoleUser, Content: tokens.NewTextContent("Summarise the incident report.")},
		},
	}

	// Cold: the completion side is Unknown, the prompt side is not.
	cold := tb.EstimateRequest("acme", "gpt-4o", req)
	if cold.Prompt.Unknown {
		t.Errorf("prompt side flagged Unknown on a text-only request: %s", cold.Prompt.UnknownReason)
	}
	if !cold.Completion.Unknown {
		t.Error("completion side not flagged Unknown for a tenant with no history")
	}
	if !cold.Total().Unknown {
		t.Error("Total() is not Unknown while one side is; the caveat must propagate")
	}
	if cold.Total().TokenCount != cold.Prompt.TokenCount+cold.Completion.TokenCount {
		t.Errorf("Total().TokenCount = %d, want %d+%d", cold.Total().TokenCount,
			cold.Prompt.TokenCount, cold.Completion.TokenCount)
	}

	// Warm: the completion side is evidence, so neither side is flagged.
	for i := 0; i < tb.Config().Window; i++ {
		tb.Observe("acme", "gpt-4o", 300)
	}
	warm := tb.EstimateRequest("acme", "gpt-4o", req)
	if warm.Completion.Unknown {
		t.Errorf("completion side still Unknown after a full window: %s", warm.Completion.UnknownReason)
	}
	if warm.Total().Unknown {
		t.Error("Total() flagged Unknown while both sides are trusted")
	}
	if warm.Prompt.TokenCount != cold.Prompt.TokenCount {
		t.Errorf("the prompt estimate changed (%d -> %d) when the prior warmed up; the two "+
			"sides must be independent", cold.Prompt.TokenCount, warm.Prompt.TokenCount)
	}

	// An image on the prompt side must flag the prompt half specifically, so that the
	// two failure modes stay distinguishable in a log line.
	var imgReq tokens.ChatRequest
	if err := decodeReq(&imgReq, `{"model":"gpt-4o","messages":[{"role":"user","content":[`+
		`{"type":"text","text":"what is this"},`+
		`{"type":"image_url","image_url":{"url":"https://example.com/x.png"}}]}]}`); err != nil {
		t.Fatalf("fixture: %v", err)
	}
	mixed := tb.EstimateRequest("acme", "gpt-4o", &imgReq)
	if !mixed.Prompt.Unknown {
		t.Error("an image part did not flag the prompt side")
	}
	if mixed.Completion.Unknown {
		t.Error("the completion side is flagged for a warm prior; the two halves are entangled")
	}
	if !strings.Contains(mixed.Total().UnknownReason, "non-text") {
		t.Errorf("Total().UnknownReason = %q, want the prompt-side reason", mixed.Total().UnknownReason)
	}
}

// TestModelIsPartOfTheKey covers the aliasing and mixture case. A summarizer's 60-token
// history must not be reserved against a code-generation model; keying only on tenant
// would pool distributions that have nothing to do with each other.
func TestModelIsPartOfTheKey(t *testing.T) {
	tb, _ := newTestTable(t, nil)
	for i := 0; i < tb.Config().Window; i++ {
		tb.Observe("acme", "summarizer", 60)
		tb.Observe("acme", "codegen", 4000)
	}
	small := tb.Reserve("acme", "summarizer", 0)
	large := tb.Reserve("acme", "codegen", 0)
	if small.Tokens >= large.Tokens {
		t.Fatalf("summarizer reserved %d and codegen %d; the model is not part of the key",
			small.Tokens, large.Tokens)
	}
	// A third model on the same tenant is cold, not borrowed from either.
	third := tb.Reserve("acme", "brand-new-model", 0)
	if third.Basis != BasisCold {
		t.Errorf("an unobserved model on a known tenant has Basis %s, want %s", third.Basis, BasisCold)
	}
	// And the same model on a different tenant is cold too.
	if r := tb.Reserve("other", "codegen", 0); r.Basis != BasisCold {
		t.Errorf("a known model on an unknown tenant has Basis %s, want %s", r.Basis, BasisCold)
	}
	if tb.Len() != 2 {
		t.Errorf("Len = %d, want 2 tracked (tenant, model) pairs", tb.Len())
	}
}

// --- Bounded memory and eviction -------------------------------------------

// TestTableIsBoundedUnderManyTenants is the memory-exhaustion guard. Tenant and model
// both arrive from the request, so an unbounded map here would be a remote memory-growth
// primitive; the table must stop growing at MaxKeys no matter how many distinct keys
// arrive.
func TestTableIsBoundedUnderManyTenants(t *testing.T) {
	const maxKeys = 32
	tb, _ := newTestTable(t, func(c *Config) { c.MaxKeys = maxKeys })

	for i := 0; i < 10*maxKeys; i++ {
		tb.Observe(fmt.Sprintf("tenant-%d", i), "gpt-4o", 100+i)
		if got := tb.Len(); got > maxKeys {
			t.Fatalf("after %d distinct tenants Len = %d, above MaxKeys %d", i+1, got, maxKeys)
		}
	}
	if got := tb.Len(); got != maxKeys {
		t.Errorf("Len = %d, want the table saturated at %d", got, maxKeys)
	}
	if ev := tb.Evicted(); ev != int64(10*maxKeys-maxKeys) {
		t.Errorf("Evicted = %d, want %d; saturation must be countable or a fleet serving "+
			"everything on the cold default is invisible", ev, 10*maxKeys-maxKeys)
	}
	// The model half of the key is equally attacker-controlled, so the same bound must
	// hold when only the model varies.
	tb2, _ := newTestTable(t, func(c *Config) { c.MaxKeys = maxKeys })
	for i := 0; i < 10*maxKeys; i++ {
		tb2.Observe("acme", fmt.Sprintf("model-%d", i), 100)
	}
	if got := tb2.Len(); got != maxKeys {
		t.Errorf("with a varying model, Len = %d, want %d", got, maxKeys)
	}
	if len(tb2.Snapshot()) != maxKeys {
		t.Errorf("Snapshot returned %d stats but Len is %d", len(tb2.Snapshot()), maxKeys)
	}
}

// TestEvictionIsLeastRecentlyObserved pins WHICH entry is dropped. Evicting the wrong
// one would degrade an active tenant to the cold default while retaining a dead key, so
// the ordering is asserted rather than assumed.
func TestEvictionIsLeastRecentlyObserved(t *testing.T) {
	const maxKeys = 3
	tb, _ := newTestTable(t, func(c *Config) { c.MaxKeys = maxKeys; c.MinSamples = 1 })

	tb.Observe("a", "m", 100)
	tb.Observe("b", "m", 200)
	tb.Observe("c", "m", 300)

	// Touch "a" so that "b" becomes the least recently observed.
	tb.Observe("a", "m", 100)

	tb.Observe("d", "m", 400)
	if tb.Lookup("b", "m") != nil {
		t.Error("the least-recently-observed entry (b) survived eviction")
	}
	for _, tenant := range []string{"a", "c", "d"} {
		if tb.Lookup(tenant, "m") == nil {
			t.Errorf("tenant %q was evicted; it was more recently observed than b", tenant)
		}
	}

	// Recency is driven by Observe, not by Reserve. That is deliberate: updating it on
	// the admission path would take the table's write lock on every request to maintain
	// an ordering that is only read when the table is full.
	tb.Reserve("c", "m", 0) // reads only
	tb.Observe("e", "m", 500)
	if tb.Lookup("c", "m") != nil {
		t.Error("Reserve refreshed LRU recency; the admission path must not take the table " +
			"write lock, and the doc on Table says it does not")
	}
}

// TestEvictionDegradesToTheConservativeDefault is the property that makes eviction
// acceptable at all. An evicted tenant must fall back to the cold-start default — losing
// throughput — and must never inherit a wrong reserve from whatever replaced it.
func TestEvictionDegradesToTheConservativeDefault(t *testing.T) {
	tb, _ := newTestTable(t, func(c *Config) { c.MaxKeys = 4 })
	cfg := tb.Config()

	for i := 0; i < cfg.Window; i++ {
		tb.Observe("victim", "gpt-4o", 3000)
	}
	warm := tb.Reserve("victim", "gpt-4o", 0)
	if warm.Basis != BasisPrior {
		t.Fatalf("the victim's prior did not warm up: %+v", warm)
	}

	// Churn the table past MaxKeys with other keys.
	for i := 0; i < 20; i++ {
		tb.Observe(fmt.Sprintf("churn-%d", i), "gpt-4o", 50)
	}
	after := tb.Reserve("victim", "gpt-4o", 0)
	if after.Basis != BasisCold {
		t.Fatalf("after eviction the victim's Basis = %s, want %s", after.Basis, BasisCold)
	}
	if after.Tokens != cfg.ColdReserve {
		t.Errorf("after eviction the reserve = %d, want the cold default %d; an evicted tenant "+
			"must not inherit anything from the key that replaced it", after.Tokens, cfg.ColdReserve)
	}
	// The 50-token churn priors must not have leaked into the victim's reserve, which
	// would be the dangerous direction: a 50-token reserve for a 3000-token workload.
	if after.Tokens < 3000 && after.Tokens != cfg.ColdReserve {
		t.Errorf("the victim inherited a reserve of %d from the churn traffic", after.Tokens)
	}
	if tb.Evicted() == 0 {
		t.Error("Evicted() = 0 after the victim was evicted")
	}
}

func TestMaxKeysOfOne(t *testing.T) {
	// A degenerate but legal configuration. It must not deadlock or panic, and it must
	// hold exactly one key.
	tb, _ := newTestTable(t, func(c *Config) { c.MaxKeys = 1 })
	tb.Observe("a", "m", 100)
	tb.Observe("b", "m", 200)
	if tb.Len() != 1 {
		t.Fatalf("Len = %d with MaxKeys=1", tb.Len())
	}
	if tb.Lookup("a", "m") != nil {
		t.Error("with MaxKeys=1, the first key survived")
	}
	if tb.Lookup("b", "m") == nil {
		t.Error("with MaxKeys=1, the newest key is missing")
	}
}

// --- Concurrency -----------------------------------------------------------

// TestConcurrentUse is the -race test. Every in-flight request touches this table twice
// (a Reserve on admission and an Observe on settlement), so a data race here is a race
// on the hottest shared structure the limiter has.
//
// It deliberately mixes every mutating and reading path — Reserve, Observe, ObserveUsage,
// Lookup, Snapshot, Len, Evicted — against a table small enough that eviction runs
// concurrently with observation, which is the interleaving where an LRU implementation
// corrupts its list.
func TestConcurrentUse(t *testing.T) {
	// Window=64 rather than 32 because Validate requires headroom above the p95 index,
	// and a 32-sample window at p95 leaves only one sample above it.
	tb, _ := newTestTable(t, func(c *Config) { c.MaxKeys = 16; c.Window = 64; c.MinSamples = 4 })

	const goroutines = 24
	const iterations = 300
	var wg sync.WaitGroup
	var reserves atomic.Int64

	for g := 0; g < goroutines; g++ {
		wg.Add(1)
		go func(g int) {
			defer wg.Done()
			rng := rand.New(rand.NewSource(int64(g)))
			for i := 0; i < iterations; i++ {
				// Deliberately more distinct keys than MaxKeys, so eviction runs
				// concurrently with everything else.
				tenant := fmt.Sprintf("tenant-%d", rng.Intn(40))
				model := fmt.Sprintf("model-%d", rng.Intn(3))

				r := tb.Reserve(tenant, model, rng.Intn(2000))
				if r.Tokens < 1 || r.Tokens > MaxReserve {
					t.Errorf("concurrent Reserve produced %d tokens, out of range [1,%d]", r.Tokens, MaxReserve)
					return
				}
				if r.Bounded && r.MaxTokens > 0 && r.Tokens > r.MaxTokens {
					t.Errorf("concurrent Reserve claims Bounded but reserved %d above the cap %d",
						r.Tokens, r.MaxTokens)
					return
				}
				reserves.Add(1)

				switch i % 4 {
				case 0:
					tb.Observe(tenant, model, synthDist(rng))
				case 1:
					tb.ObserveUsage(tenant, model, &tokens.Usage{CompletionTokens: synthDist(rng)})
				case 2:
					_ = tb.Lookup(tenant, model)
					_ = tb.Len()
					_ = tb.Evicted()
				case 3:
					for _, st := range tb.Snapshot() {
						if st.Samples < 0 || st.Reserve.Tokens < 1 {
							t.Errorf("Snapshot returned an inconsistent stat: %+v", st)
							return
						}
					}
				}
			}
		}(g)
	}
	wg.Wait()

	if got := reserves.Load(); got != goroutines*iterations {
		t.Errorf("completed %d reserves, want %d", got, goroutines*iterations)
	}
	if tb.Len() > tb.Config().MaxKeys {
		t.Errorf("Len = %d after concurrent churn, above MaxKeys %d", tb.Len(), tb.Config().MaxKeys)
	}
}

// TestConcurrentObserveOnOneKeyKeepsTheWindowConsistent narrows the race to the single
// hottest case: one tenant's prior under contention from every one of its in-flight
// requests. The assertion is that the window never holds a value that was not observed,
// which is what a torn ring-buffer write would produce.
func TestConcurrentObserveOnOneKeyKeepsTheWindowConsistent(t *testing.T) {
	clk := clock.NewManual(testEpoch)
	cfg := testConfig(clk)
	cfg.Window, cfg.MinSamples = 64, 4
	cfg.Floor, cfg.Ceiling, cfg.SafetyPercent = 1, MaxReserve, 100
	p, err := NewPrior("acme", "gpt-4o", cfg)
	if err != nil {
		t.Fatalf("NewPrior: %v", err)
	}

	// Only two distinct values are ever observed, so any other value in the window is a
	// torn write.
	const lo, hi = 100, 5000
	var wg sync.WaitGroup
	for g := 0; g < 16; g++ {
		wg.Add(1)
		go func(g int) {
			defer wg.Done()
			v := lo
			if g%2 == 0 {
				v = hi
			}
			for i := 0; i < 500; i++ {
				p.Observe(v)
				r := p.Reserve(0)
				if r.Quantile != 0 && r.Quantile != lo && r.Quantile != hi {
					t.Errorf("window holds %d, which was never observed (only %d and %d were)",
						r.Quantile, lo, hi)
					return
				}
				_ = p.Snapshot()
			}
		}(g)
	}
	wg.Wait()

	st := p.Snapshot()
	if st.Observed != 16*500 {
		t.Errorf("Observed = %d, want %d; observations were lost under contention", st.Observed, 16*500)
	}
	if st.Samples != cfg.Window {
		t.Errorf("Samples = %d, want the full window %d", st.Samples, cfg.Window)
	}
	// Which of the two values the final window holds is genuinely non-deterministic —
	// the last 64 observations may all have come from one half of the goroutines — so the
	// assertion is that both extremes are values that were actually observed, which is
	// what a torn write would violate. Asserting Min==100 exactly would be a flaky test
	// dressed up as a strict one.
	for name, v := range map[string]int{"Min": st.Min, "Max": st.Max} {
		if v != lo && v != hi {
			t.Errorf("window %s = %d, which was never observed (only %d and %d were)", name, v, lo, hi)
		}
	}
	if st.Min > st.Max {
		t.Errorf("window extremes are inverted: Min %d > Max %d", st.Min, st.Max)
	}
}

// --- Observability ---------------------------------------------------------

func TestBasisString(t *testing.T) {
	// These are metric label values, so they must be stable identifiers rather than
	// prose, and every enumerated value must have one — a label reading "basis(4)" in a
	// dashboard is a dashboard nobody trusts.
	for b, want := range map[Basis]string{
		BasisCold: "cold", BasisStale: "stale", BasisPrior: "prior", BasisCap: "cap",
	} {
		if got := b.String(); got != want {
			t.Errorf("Basis(%d).String() = %q, want %q", int(b), got, want)
		}
	}
	if got := Basis(99).String(); !strings.Contains(got, "99") {
		t.Errorf("an unknown Basis renders as %q, which hides the value", got)
	}
	// The zero value must be the conservative one, so a Reserve that was never populated
	// does not read as trusted evidence.
	var zero Basis
	if zero != BasisCold {
		t.Errorf("the zero Basis is %s, want %s", zero, BasisCold)
	}
	if zero.Trusted() {
		t.Error("the zero Basis reports Trusted()")
	}
}

func TestReserveString(t *testing.T) {
	pred := Reserve{Tokens: 900, Basis: BasisPrior, Samples: 128}
	got := pred.String()
	for _, want := range []string{"900", "predicted", "prior", "128"} {
		if !strings.Contains(got, want) {
			t.Errorf("String() = %q, want it to contain %q", got, want)
		}
	}
	bound := Reserve{Tokens: 256, Bounded: true, Basis: BasisCap, MaxTokens: 256}
	if got := bound.String(); !strings.Contains(got, "hard bound") {
		t.Errorf("String() = %q, want a bounded reserve to say so", got)
	}
}

// TestSnapshotExplainsTheReserve covers the operator-facing question "why is this reserve
// what it is". The raw quantile, the window extremes, and the sample counts all have to
// be visible, or the only answer available is a shrug.
func TestSnapshotExplainsTheReserve(t *testing.T) {
	tb, clk := newTestTable(t, func(c *Config) { c.Window = 16; c.MinSamples = 4; c.QuantilePercent = 75 })
	for i := 1; i <= 16; i++ {
		tb.Observe("acme", "gpt-4o", 100*i)
	}
	clk.Advance(time.Minute)

	stats := tb.Snapshot()
	if len(stats) != 1 {
		t.Fatalf("Snapshot returned %d stats, want 1", len(stats))
	}
	st := stats[0]
	if st.Tenant != "acme" || st.Model != "gpt-4o" {
		t.Errorf("Snapshot key = (%q, %q)", st.Tenant, st.Model)
	}
	if st.Samples != 16 || st.Observed != 16 {
		t.Errorf("Samples = %d, Observed = %d, want 16 and 16", st.Samples, st.Observed)
	}
	if st.Min != 100 || st.Max != 1600 {
		t.Errorf("window extremes = (%d, %d), want (100, 1600)", st.Min, st.Max)
	}
	// p75 of 1..16 hundreds by nearest rank: index ceil(16*0.75)-1 = 11 -> 1200.
	if st.Quantile != 1200 {
		t.Errorf("Quantile = %d, want 1200", st.Quantile)
	}
	if !st.LastObserved.Equal(testEpoch) {
		t.Errorf("LastObserved = %v, want the observation time %v", st.LastObserved, testEpoch)
	}
	// Snapshot's Reserve is the UNCAPPED reserve, since a cap is a property of a request
	// rather than of the prior.
	if want := tb.Reserve("acme", "gpt-4o", 0); st.Reserve != want {
		t.Errorf("Snapshot Reserve = %+v, want the uncapped %+v", st.Reserve, want)
	}
	if st.Reserve.MaxTokens != 0 {
		t.Errorf("Snapshot Reserve reports MaxTokens = %d; the prior has no cap of its own", st.Reserve.MaxTokens)
	}
	// The gap between Quantile and Max is the tail this package deliberately does not
	// reserve for, and it must be visible.
	if st.Max <= st.Quantile {
		t.Error("Max is not above Quantile on a spread window; the untracked tail is invisible")
	}
}

func TestPriorTenantAndModelAreReported(t *testing.T) {
	tb, _ := newTestTable(t, nil)
	tb.Observe("acme", "gpt-4o", 100)
	p := tb.Lookup("acme", "gpt-4o")
	if p == nil {
		t.Fatal("Lookup returned nil for an observed key")
	}
	if p.Tenant() != "acme" || p.Model() != "gpt-4o" {
		t.Errorf("prior reports (%q, %q), want (acme, gpt-4o)", p.Tenant(), p.Model())
	}
}

// --- Allocation and cost ---------------------------------------------------

// TestReserveDoesNotAllocateOnTheAdmissionPath pins the hot-path cost. Reserve runs once
// per request ahead of a network round trip whose latency budget this package is a line
// item in, so an allocation here is an allocation per request.
//
// The cold path is measured too, and separately, because that is the one where a Sprintf
// would be easiest to add by accident and hardest to notice — a cold prior is the state
// of every tenant during a cold start, i.e. precisely when the process is least able to
// afford it.
func TestReserveDoesNotAllocateOnTheAdmissionPath(t *testing.T) {
	tb, _ := newTestTable(t, nil)
	for i := 0; i < tb.Config().Window; i++ {
		tb.Observe("acme", "gpt-4o", 800)
	}

	for _, tc := range []struct {
		name           string
		tenant, model  string
		maxTokens      int
		wantEstUnknown bool
	}{
		{"warm prior", "acme", "gpt-4o", 0, false},
		{"warm prior with a cap", "acme", "gpt-4o", 256, false},
		{"cold prior", "nobody", "gpt-4o", 0, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			tenant, model, cap := tc.tenant, tc.model, tc.maxTokens
			if got := tb.Reserve(tenant, model, cap).Estimate().Unknown; got != tc.wantEstUnknown {
				t.Fatalf("Estimate().Unknown = %v, want %v", got, tc.wantEstUnknown)
			}
			if allocs := testing.AllocsPerRun(100, func() {
				r := tb.Reserve(tenant, model, cap)
				_ = r.Estimate()
			}); allocs != 0 {
				t.Errorf("Reserve+Estimate allocates %.1f times per call; this runs once per "+
					"admission decision", allocs)
			}
		})
	}
}

// TestObserveDoesNotAllocateOnTheSteadyStatePath checks the settlement path too. It is
// off the latency-critical path, but it runs as often as Reserve does, so an allocation
// per observation is still a per-request allocation — and the ring and sort buffer are
// retained precisely to avoid it.
func TestObserveDoesNotAllocateOnTheSteadyStatePath(t *testing.T) {
	tb, _ := newTestTable(t, nil)
	// Warm the key so that the measured runs take the existing-entry path rather than
	// the one that legitimately allocates a Prior.
	for i := 0; i < tb.Config().Window; i++ {
		tb.Observe("acme", "gpt-4o", 800)
	}
	if allocs := testing.AllocsPerRun(200, func() {
		tb.Observe("acme", "gpt-4o", 800)
	}); allocs != 0 {
		t.Errorf("Observe allocates %.1f times per call on an existing key; the ring and sort "+
			"buffer are retained specifically to avoid this", allocs)
	}
}

func BenchmarkReserve(b *testing.B) {
	tb, err := New(testConfig(clock.NewManual(testEpoch)))
	if err != nil {
		b.Fatal(err)
	}
	for i := 0; i < tb.Config().Window; i++ {
		tb.Observe("acme", "gpt-4o", 800)
	}
	b.ReportAllocs()
	for b.Loop() {
		_ = tb.Reserve("acme", "gpt-4o", 4096)
	}
}

// BenchmarkObserve measures the O(Window log Window) sort the package doc claims is small
// enough not to warrant an insertion-maintained sorted window.
func BenchmarkObserve(b *testing.B) {
	tb, err := New(testConfig(clock.NewManual(testEpoch)))
	if err != nil {
		b.Fatal(err)
	}
	for i := 0; i < tb.Config().Window; i++ {
		tb.Observe("acme", "gpt-4o", 800)
	}
	b.ReportAllocs()
	i := 0
	for b.Loop() {
		i++
		tb.Observe("acme", "gpt-4o", 100+i%2000)
	}
}

// BenchmarkReserveContended measures the admission path under the contention it actually
// sees: many goroutines, one table.
func BenchmarkReserveContended(b *testing.B) {
	tb, err := New(testConfig(clock.NewManual(testEpoch)))
	if err != nil {
		b.Fatal(err)
	}
	for i := 0; i < tb.Config().Window; i++ {
		tb.Observe("acme", "gpt-4o", 800)
	}
	b.ReportAllocs()
	b.RunParallel(func(pb *testing.PB) {
		for pb.Next() {
			_ = tb.Reserve("acme", "gpt-4o", 0)
		}
	})
}
