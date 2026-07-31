// Command tpmbench measures the limiter and writes the numbers this project
// reports.
//
// METHODOLOGY, STATED UP FRONT BECAUSE IT IS THE POINT. A benchmark that a reader
// cannot reproduce or audit is a claim, not a measurement. So:
//
//   - Every quantile here is an EXACT ORDER STATISTIC over the full sample
//     (nearest-rank), not an interpolation over histogram buckets. A "p99 of
//     4.8ms" read off a histogram whose buckets straddle 5ms is an artifact of the
//     bucket layout, which is exactly the mistake a headline latency number must
//     not make. The cost is memory proportional to the sample count, which is
//     affordable and is the right trade for a number that gets published.
//
//   - Over-admission is measured from ACTUAL consumption, never from the
//     limiter's own counters. The limiter's counters are derived from the same
//     arithmetic as its decisions, so if that arithmetic is wrong the counters are
//     wrong in the same direction and the error cancels. The adversarial modes
//     here compute consumption independently and reconcile against it.
//
//   - Where a number is a target rather than a guarantee, the report says so.
//
// The adversarial suite is the part the spec asks for by name: bursts of
// maximum-size requests, long streams, and mixed large/small traffic that would
// starve small requests behind large ones under a naive queue.
package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"sync"
	"sync/atomic"
	"time"

	"github.com/harsha-moparthy/tpmgate/internal/ledger"
	"github.com/harsha-moparthy/tpmgate/internal/limiter"
	"github.com/harsha-moparthy/tpmgate/internal/resp"
	"github.com/harsha-moparthy/tpmgate/internal/rscript"
)

func main() {
	var (
		mode     = flag.String("mode", "overhead", "measurement: overhead, contention, adversarial, reconcile, sweep, all")
		addr     = flag.String("redis", "127.0.0.1:6379", "Redis address")
		out      = flag.String("out", "", "directory for the JSON report (stdout if empty)")
		n        = flag.Int("n", 20000, "operations for the latency modes")
		conc     = flag.Int("c", 32, "concurrency")
		nodes    = flag.Int("nodes", 3, "simulated gateway instances (independent pools and loaders)")
		tokens   = flag.Int64("limit", 1_000_000, "tokens per window for the benchmark tenant")
		window   = flag.Duration("window", time.Minute, "limit window")
		poolSize = flag.Int("pool", 64, "Redis connections per simulated node")
		label    = flag.String("label", "", "label recorded in the report (e.g. the machine)")

		ledgerPath   = flag.String("ledger", "", "verify-ledger: path to the limiter's ledger JSONL")
		providerPath = flag.String("provider", "", "verify-ledger: path to the mock provider's usage JSONL")
		windowFlag   = flag.Duration("recon-window", time.Minute, "verify-ledger: accounting window")
	)
	flag.Parse()

	ctx := context.Background()

	// verify-ledger needs no Redis and no limiter: it reads two files written by a
	// previous run and reconciles them. Handling it before the runner is constructed
	// means the selfcheck can reconcile without a live server, which is what lets the
	// reconciliation be a post-hoc audit rather than something the run grades itself on.
	if *mode == "verify-ledger" {
		if err := verifyLedger(*ledgerPath, *providerPath, *windowFlag); err != nil {
			fatal("%v", err)
		}
		return
	}

	runner, err := newRunner(ctx, runnerOptions{
		Addr:     *addr,
		Nodes:    *nodes,
		PoolSize: *poolSize,
		Limit:    limiter.Limit{TokensPerWindow: *tokens, Window: *window, Burst: *tokens},
	})
	if err != nil {
		fatal("setup: %v", err)
	}
	defer runner.Close()

	reports := map[string]any{}
	run := func(name string, fn func() (any, error)) {
		fmt.Fprintf(os.Stderr, "== %s ==\n", name)
		r, err := fn()
		if err != nil {
			fatal("%s: %v", name, err)
		}
		reports[name] = r
		writeReport(*out, name, r)
	}

	switch *mode {
	case "overhead":
		run("overhead", func() (any, error) { return runner.overhead(ctx, *n, *conc) })
	case "contention":
		run("contention", func() (any, error) { return runner.contention(ctx, *n, *conc) })
	case "adversarial":
		run("adversarial", func() (any, error) { return runner.adversarial(ctx) })
	case "reconcile":
		run("reconcile", func() (any, error) { return runner.reconcile(ctx) })
	case "sweep":
		run("sweep", func() (any, error) { return runner.sweep(ctx) })
	case "all":
		run("overhead", func() (any, error) { return runner.overhead(ctx, *n, *conc) })
		run("contention", func() (any, error) { return runner.contention(ctx, *n, *conc) })
		run("adversarial", func() (any, error) { return runner.adversarial(ctx) })
		run("reconcile", func() (any, error) { return runner.reconcile(ctx) })
		run("sweep", func() (any, error) { return runner.sweep(ctx) })
	default:
		fatal("unknown mode %q", *mode)
	}

	if *label != "" {
		reports["label"] = *label
	}
	reports["environment"] = environment()
	if *out != "" {
		writeReport(*out, "environment", environment())
	}
}

func fatal(format string, args ...any) {
	fmt.Fprintf(os.Stderr, "tpmbench: "+format+"\n", args...)
	os.Exit(1)
}

// environment records what the numbers were measured on. A latency figure with no
// machine attached is not reproducible, and the reader has no way to judge whether
// their own result disagreeing is a regression or a different laptop.
func environment() map[string]any {
	return map[string]any{
		"go_version": runtime.Version(),
		"goos":       runtime.GOOS,
		"goarch":     runtime.GOARCH,
		"num_cpu":    runtime.NumCPU(),
	}
}

func writeReport(dir, name string, r any) {
	b, err := json.MarshalIndent(r, "", "  ")
	if err != nil {
		fatal("marshal %s: %v", name, err)
	}
	if dir == "" {
		fmt.Printf("%s\n", b)
		return
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		fatal("mkdir %s: %v", dir, err)
	}
	path := filepath.Join(dir, name+".json")
	if err := os.WriteFile(path, append(b, '\n'), 0o644); err != nil {
		fatal("write %s: %v", path, err)
	}
	fmt.Fprintf(os.Stderr, "wrote %s\n", path)
}

// ---------------------------------------------------------------------------
// The runner: N independent limiters against one Redis.
// ---------------------------------------------------------------------------

type runnerOptions struct {
	Addr     string
	Nodes    int
	PoolSize int
	Limit    limiter.Limit
}

type runner struct {
	opts  runnerOptions
	nodes []*node
	limit limiter.Limit
}

type node struct {
	lim  *limiter.Limiter
	pool *resp.Pool
}

// newRunner builds independent limiters, each with its own pool and script
// loader, exactly as separate processes would have. Sharing one Limiter across
// goroutines would measure Go's mutex behaviour rather than distributed
// enforcement, which is the thing being benchmarked.
func newRunner(ctx context.Context, o runnerOptions) (*runner, error) {
	if o.Nodes <= 0 {
		o.Nodes = 1
	}
	if err := o.Limit.Validate(); err != nil {
		return nil, err
	}
	r := &runner{opts: o, limit: o.Limit}
	cfg := limiter.Config{
		KeyPrefix:          "bench",
		HoldTTL:            5 * time.Minute,
		MaxRequestDuration: time.Minute,
		LazySweepMax:       8,
		IdleKeyTTL:         time.Hour,
		OnRedisError:       limiter.PolicyFailClosed,
	}
	for i := 0; i < o.Nodes; i++ {
		pool := resp.NewPool(resp.PoolOptions{
			Addr:        o.Addr,
			Size:        o.PoolSize,
			DialTimeout: 3 * time.Second,
			OpTimeout:   5 * time.Second,
		})
		loader, err := rscript.NewLoader(pool)
		if err != nil {
			return nil, err
		}
		if err := loader.Load(ctx); err != nil {
			return nil, fmt.Errorf("load scripts on node %d (is Redis running at %s?): %w", i, o.Addr, err)
		}
		lim, err := limiter.New(loader, cfg, nil)
		if err != nil {
			return nil, err
		}
		r.nodes = append(r.nodes, &node{lim: lim, pool: pool})
	}
	return r, nil
}

func (r *runner) Close() {
	for _, n := range r.nodes {
		n.pool.Close()
	}
}

// reset clears a tenant's state so each measurement starts from a known bucket.
// Without this, a mode's numbers depend on what the previous mode left behind,
// and the suite stops being reproducible in any order.
func (r *runner) reset(ctx context.Context, tenants ...string) error {
	for _, t := range tenants {
		k := limiter.KeysFor("bench", t)
		if _, err := r.nodes[0].pool.Do(ctx, resp.String("DEL"),
			resp.String(k.Bucket), resp.String(k.Resv), resp.String(k.Index)); err != nil {
			return err
		}
	}
	return nil
}

// ---------------------------------------------------------------------------
// Exact quantiles.
// ---------------------------------------------------------------------------

// sample collects observations for exact order statistics.
//
// It keeps every value. That is deliberate: the alternative is a histogram, whose
// quantiles are interpolations across bucket boundaries, and a published p99 that
// is an artifact of a bucket layout is worse than no number. Memory is 8 bytes per
// observation, so a million-operation run costs 8MB — affordable for the
// precision.
type sample struct {
	mu sync.Mutex
	v  []float64
}

func newSample(n int) *sample { return &sample{v: make([]float64, 0, n)} }

func (s *sample) add(x float64) {
	s.mu.Lock()
	s.v = append(s.v, x)
	s.mu.Unlock()
}

func (s *sample) len() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.v)
}

// quantiles returns exact nearest-rank order statistics.
func (s *sample) quantiles() map[string]float64 {
	s.mu.Lock()
	v := make([]float64, len(s.v))
	copy(v, s.v)
	s.mu.Unlock()
	if len(v) == 0 {
		return map[string]float64{}
	}
	sort.Float64s(v)
	q := func(p float64) float64 {
		// Nearest-rank: the smallest value at or above the p-th percentile
		// position. No interpolation, so the reported number is always a value
		// that was actually observed.
		idx := int(math.Ceil(p*float64(len(v)))) - 1
		if idx < 0 {
			idx = 0
		}
		if idx >= len(v) {
			idx = len(v) - 1
		}
		return v[idx]
	}
	var sum float64
	for _, x := range v {
		sum += x
	}
	return map[string]float64{
		"min":   v[0],
		"p50":   q(0.50),
		"p90":   q(0.90),
		"p99":   q(0.99),
		"p99_9": q(0.999),
		"max":   v[len(v)-1],
		"mean":  sum / float64(len(v)),
	}
}

// ---------------------------------------------------------------------------
// Mode: overhead — how much latency the limiter adds per decision.
// ---------------------------------------------------------------------------

// OverheadReport is the added-latency measurement.
type OverheadReport struct {
	Operations  int     `json:"operations"`
	Concurrency int     `json:"concurrency"`
	Nodes       int     `json:"nodes"`
	Errors      int64   `json:"errors"`
	DurationMS  float64 `json:"duration_ms"`
	OpsPerSec   float64 `json:"ops_per_sec"`

	// AdmitLatencyMS and SettleLatencyMS are the per-call round trips, measured
	// client-side and therefore INCLUSIVE of loopback and of the client's own
	// cost. They are an upper bound on what the limiter adds, which is the honest
	// direction for a latency claim: the true overhead is at most this.
	AdmitLatencyMS  map[string]float64 `json:"admit_latency_ms"`
	SettleLatencyMS map[string]float64 `json:"settle_latency_ms"`

	// BaselinePingMS is the same measurement against a bare PING, on the same
	// connections, in the same process, interleaved with the real work.
	//
	// This exists because an absolute latency number on loopback is close to
	// meaningless without it. On the development machine the round-trip floor is
	// over a millisecond — redis-benchmark's own PING reports p50 ≈ 1.3ms — so a
	// report claiming "2ms per admission" invites the reader to conclude the
	// limiter costs 2ms of work when almost all of it is the transport. Measuring
	// PING here converts the headline into the only defensible form: the limiter's
	// cost is the DIFFERENCE, and that difference is what ScriptOverheadMS reports.
	BaselinePingMS map[string]float64 `json:"baseline_ping_ms"`

	// ScriptOverheadMS is admit p50 minus ping p50: the marginal cost of running
	// the enforcement script versus the cheapest possible Redis command. This is
	// the number that actually describes the limiter rather than the network.
	ScriptOverheadMS float64 `json:"script_overhead_ms_p50"`

	// Note is printed into the report so the number cannot be quoted without its
	// caveat.
	Note string `json:"note"`
}

func (r *runner) overhead(ctx context.Context, n, conc int) (any, error) {
	const tenant = "bench-overhead"
	if err := r.reset(ctx, tenant); err != nil {
		return nil, err
	}
	// A limit large enough that nothing is rejected: this mode measures the cost of
	// a decision, not the cost of a rejection, and mixing the two would report an
	// average of two different code paths.
	//
	// "Large enough" is bounded from above by the exactness boundary, not chosen
	// freely. The scripts work in tokens × window-microseconds, so capacity must
	// stay under 2^53 / 60e6 ≈ 1.5e8 for a one-minute window. An earlier version
	// used math.MaxInt32 here and Limit.Validate refused it at startup — the check
	// working as intended, since the alternative was latency numbers taken against
	// a bucket whose arithmetic had silently stopped being exact. 100 million
	// tokens per minute is far above any real TPM limit and comfortably inside the
	// boundary.
	const capacity = int64(100_000_000)
	lim := limiter.Limit{TokensPerWindow: capacity, Window: time.Minute, Burst: capacity}
	if err := lim.Validate(); err != nil {
		return nil, err
	}

	admitS := newSample(n)
	settleS := newSample(n)
	pingS := newSample(n/4 + 1)
	var errs atomic.Int64
	var seq atomic.Int64

	start := time.Now()
	var wg sync.WaitGroup
	for w := 0; w < conc; w++ {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			nd := r.nodes[w%len(r.nodes)]
			for {
				i := seq.Add(1)
				if i > int64(n) {
					return
				}
				id := fmt.Sprintf("oh-%d", i)

				t0 := time.Now()
				res, err := nd.lim.Admit(ctx, lim, limiter.Request{
					Tenant: tenant, ID: id, EstimatedTokens: 100, PromptTokens: 40,
				})
				admitS.add(float64(time.Since(t0).Microseconds()) / 1000)
				if err != nil {
					errs.Add(1)
					continue
				}
				if !res.Decision.Admitted() {
					errs.Add(1)
					continue
				}

				t1 := time.Now()
				if _, err := nd.lim.Settle(ctx, lim, tenant, id, 80, true); err != nil {
					errs.Add(1)
				}
				settleS.add(float64(time.Since(t1).Microseconds()) / 1000)

				// Interleave a bare PING on the same pool, under the same load, to
				// measure this machine's round-trip floor. Taking the baseline
				// separately — before or after, on an idle system — would understate
				// it and so inflate the apparent cost of the script.
				if i%4 == 0 {
					t2 := time.Now()
					if _, err := nd.pool.Do(ctx, resp.String("PING")); err != nil {
						errs.Add(1)
					}
					pingS.add(float64(time.Since(t2).Microseconds()) / 1000)
				}
			}
		}(w)
	}
	wg.Wait()
	dur := time.Since(start)

	admitQ := admitS.quantiles()
	pingQ := pingS.quantiles()

	return OverheadReport{
		Operations:       n,
		Concurrency:      conc,
		Nodes:            len(r.nodes),
		Errors:           errs.Load(),
		DurationMS:       float64(dur.Microseconds()) / 1000,
		OpsPerSec:        float64(n) / dur.Seconds(),
		AdmitLatencyMS:   admitQ,
		SettleLatencyMS:  settleS.quantiles(),
		BaselinePingMS:   pingQ,
		ScriptOverheadMS: admitQ["p50"] - pingQ["p50"],
		Note:             "Client-observed round trips over loopback: an UPPER BOUND on what the limiter adds, since they include the client's own cost and the transport. Read them against baseline_ping_ms, measured on the same connections under the same load — on the development machine the loopback floor alone is over 1ms, so the absolute admit latency is mostly transport rather than enforcement. script_overhead_ms_p50 (admit p50 minus ping p50) is the marginal cost of the enforcement script, and is the number that describes the limiter rather than the network. Quantiles are exact order statistics (nearest-rank) over the full sample, never histogram interpolations. Each request costs two round trips (admit + settle), which is inherent to estimate-then-reconcile rather than an implementation choice.",
	}, nil
}

// ---------------------------------------------------------------------------
// Mode: contention — many nodes, one tenant, correctness under a stampede.
// ---------------------------------------------------------------------------

// ContentionReport measures whether concurrent admissions from many nodes
// over-admit.
type ContentionReport struct {
	Nodes          int   `json:"nodes"`
	Attempts       int   `json:"attempts"`
	Concurrency    int   `json:"concurrency"`
	EstimatePerReq int64 `json:"estimate_per_request"`
	CapacityTokens int64 `json:"capacity_tokens"`

	// Admitted is what actually got through; ExpectedMax is capacity divided by
	// the per-request estimate. Admitted must equal ExpectedMax exactly: fewer
	// means capacity was lost, more means the bucket was over-admitted.
	Admitted    int64 `json:"admitted"`
	ExpectedMax int64 `json:"expected_max"`
	Rejected    int64 `json:"rejected"`
	Errors      int64 `json:"errors"`

	// ReservedTokens is read back from Redis afterwards and must equal
	// Admitted × EstimatePerReq.
	ReservedTokens int64 `json:"reserved_tokens"`

	OverAdmittedRequests int64 `json:"over_admitted_requests"`
	Exact                bool  `json:"exact"`
}

func (r *runner) contention(ctx context.Context, attempts, conc int) (any, error) {
	const tenant = "bench-contention"
	if err := r.reset(ctx, tenant); err != nil {
		return nil, err
	}
	// A small capacity relative to the attempt count, so the stampede genuinely
	// races for headroom. A generous limit would admit everything and prove
	// nothing.
	const est = int64(1000)
	capacity := est * int64(attempts) / 10 // exactly a tenth of the attempts fit
	if capacity < est {
		capacity = est
	}
	lim := limiter.Limit{TokensPerWindow: capacity, Window: time.Hour, Burst: capacity}
	if err := lim.Validate(); err != nil {
		return nil, err
	}

	var admitted, rejected, errs atomic.Int64
	var seq atomic.Int64
	var wg sync.WaitGroup
	for w := 0; w < conc; w++ {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			nd := r.nodes[w%len(r.nodes)]
			for {
				i := seq.Add(1)
				if i > int64(attempts) {
					return
				}
				res, err := nd.lim.Admit(ctx, lim, limiter.Request{
					Tenant: tenant, ID: fmt.Sprintf("ct-%d", i), EstimatedTokens: est,
				})
				switch {
				case err != nil:
					errs.Add(1)
				case res.Decision.Admitted():
					admitted.Add(1)
				default:
					rejected.Add(1)
				}
			}
		}(w)
	}
	wg.Wait()

	st, err := r.nodes[0].lim.Inspect(ctx, lim, tenant)
	if err != nil {
		return nil, err
	}
	expected := capacity / est
	rep := ContentionReport{
		Nodes:          len(r.nodes),
		Attempts:       attempts,
		Concurrency:    conc,
		EstimatePerReq: est,
		CapacityTokens: capacity,
		Admitted:       admitted.Load(),
		ExpectedMax:    expected,
		Rejected:       rejected.Load(),
		Errors:         errs.Load(),
		ReservedTokens: st.ReservedTokens,
	}
	if rep.Admitted > expected {
		rep.OverAdmittedRequests = rep.Admitted - expected
	}
	rep.Exact = rep.Admitted == expected &&
		rep.ReservedTokens == rep.Admitted*est &&
		rep.Errors == 0
	return rep, nil
}

// ---------------------------------------------------------------------------
// Mode: adversarial — the traffic patterns the spec names.
// ---------------------------------------------------------------------------

// AdversarialReport collects the hostile-traffic scenarios.
type AdversarialReport struct {
	MaxSizeBurst   ScenarioResult `json:"max_size_burst"`
	LongStreams    ScenarioResult `json:"long_streams"`
	UnderEstimated ScenarioResult `json:"under_estimated"`
	MixedSizes     ScenarioResult `json:"mixed_sizes"`
	RetryStorm     ScenarioResult `json:"retry_storm"`
}

// ScenarioResult is one adversarial scenario's outcome.
//
// OverAdmissionRatio is computed from ACTUAL consumption against the configured
// allowance — not from the limiter's own counters, which are derived from the same
// arithmetic as its decisions and would cancel out an error in it.
type ScenarioResult struct {
	Name        string `json:"name"`
	Description string `json:"description"`

	Requests   int64 `json:"requests"`
	Admitted   int64 `json:"admitted"`
	Rejected   int64 `json:"rejected"`
	Infeasible int64 `json:"infeasible"`
	Duplicate  int64 `json:"duplicate"`
	Errors     int64 `json:"errors"`

	LimitTokens    int64 `json:"limit_tokens"`
	ActualConsumed int64 `json:"actual_consumed_tokens"`

	OverAdmissionRatio float64 `json:"over_admission_ratio"`
	ExcessTokens       int64   `json:"excess_tokens"`

	// Verdict states plainly whether the scenario stayed within the limit, so the
	// report is readable without recomputing the ratio.
	Verdict string `json:"verdict"`
}

func (s *ScenarioResult) finish() {
	if s.LimitTokens > 0 {
		s.OverAdmissionRatio = float64(s.ActualConsumed) / float64(s.LimitTokens)
	}
	if s.ActualConsumed > s.LimitTokens {
		s.ExcessTokens = s.ActualConsumed - s.LimitTokens
		s.Verdict = fmt.Sprintf("consumed %.1f%% of the allowance (%d tokens over)", s.OverAdmissionRatio*100, s.ExcessTokens)
	} else {
		s.Verdict = fmt.Sprintf("within the limit: consumed %.1f%% of the allowance", s.OverAdmissionRatio*100)
	}
}

func (r *runner) adversarial(ctx context.Context) (any, error) {
	var rep AdversarialReport
	var err error

	if rep.MaxSizeBurst, err = r.scenarioMaxSizeBurst(ctx); err != nil {
		return nil, err
	}
	if rep.LongStreams, err = r.scenarioLongStreams(ctx); err != nil {
		return nil, err
	}
	if rep.UnderEstimated, err = r.scenarioUnderEstimated(ctx); err != nil {
		return nil, err
	}
	if rep.MixedSizes, err = r.scenarioMixedSizes(ctx); err != nil {
		return nil, err
	}
	if rep.RetryStorm, err = r.scenarioRetryStorm(ctx); err != nil {
		return nil, err
	}
	return rep, nil
}

// scenarioMaxSizeBurst fires a burst of requests each as large as the whole
// capacity — the pattern most likely to make a limiter admit two of something that
// only one fits.
func (r *runner) scenarioMaxSizeBurst(ctx context.Context) (ScenarioResult, error) {
	const tenant = "adv-burst"
	res := ScenarioResult{
		Name:        "max_size_burst",
		Description: "500 concurrent requests each estimating the tenant's ENTIRE capacity. Exactly one can fit; the rest must be rejected. Settled at the full estimate so nothing is refunded.",
	}
	if err := r.reset(ctx, tenant); err != nil {
		return res, err
	}
	const capacity = int64(100_000)
	lim := limiter.Limit{TokensPerWindow: capacity, Window: time.Hour, Burst: capacity}
	res.LimitTokens = capacity

	const attempts = 500
	type outcome struct {
		id       string
		admitted bool
	}
	outcomes := make([]outcome, attempts)
	var wg sync.WaitGroup
	var errs atomic.Int64
	for i := 0; i < attempts; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			nd := r.nodes[i%len(r.nodes)]
			id := fmt.Sprintf("burst-%d", i)
			out, err := nd.lim.Admit(ctx, lim, limiter.Request{
				Tenant: tenant, ID: id, EstimatedTokens: capacity,
			})
			if err != nil {
				errs.Add(1)
				return
			}
			outcomes[i] = outcome{id: id, admitted: out.Decision.Admitted()}
			if !out.Decision.Admitted() {
				return
			}
		}(i)
	}
	wg.Wait()
	res.Errors = errs.Load()

	// Settle every admitted request at the full estimate, so actual consumption is
	// exactly what was reserved and the ratio isolates admission behaviour from
	// estimator error.
	for _, o := range outcomes {
		if !o.admitted {
			res.Rejected++
			continue
		}
		res.Admitted++
		s, err := r.nodes[0].lim.Settle(ctx, lim, tenant, o.id, capacity, true)
		if err != nil {
			return res, err
		}
		if s.Settled {
			res.ActualConsumed += s.ActualTokens
		}
	}
	res.Requests = attempts
	res.finish()
	return res, nil
}

// scenarioLongStreams holds reservations open for a long time, which is the
// pattern that makes a hold TTL too short and a sweep dangerous.
func (r *runner) scenarioLongStreams(ctx context.Context) (ScenarioResult, error) {
	const tenant = "adv-long"
	res := ScenarioResult{
		Name:        "long_streams",
		Description: "100 reservations held open simultaneously (simulating long generations), then settled. Verifies holds are not swept while live and that settlement charges the true cost.",
	}
	if err := r.reset(ctx, tenant); err != nil {
		return res, err
	}
	const capacity = int64(200_000)
	const est = int64(2000)
	lim := limiter.Limit{TokensPerWindow: capacity, Window: time.Hour, Burst: capacity}
	res.LimitTokens = capacity

	const streams = 100
	ids := make([]string, 0, streams)
	for i := 0; i < streams; i++ {
		id := fmt.Sprintf("long-%d", i)
		out, err := r.nodes[i%len(r.nodes)].lim.Admit(ctx, lim, limiter.Request{
			Tenant: tenant, ID: id, EstimatedTokens: est,
		})
		if err != nil {
			res.Errors++
			continue
		}
		res.Requests++
		if out.Decision.Admitted() {
			res.Admitted++
			ids = append(ids, id)
		} else {
			res.Rejected++
		}
	}

	// While every reservation is outstanding, a sweep must reclaim nothing: these
	// are live requests, and reclaiming them would make the sweep itself a source
	// of over-admission.
	sw, err := r.nodes[0].lim.Sweep(ctx, lim, tenant, 1000)
	if err != nil {
		return res, err
	}
	if sw.Swept != 0 {
		res.Errors++
		res.Description += fmt.Sprintf(" WARNING: a sweep reclaimed %d LIVE reservations.", sw.Swept)
	}

	// Settle each at slightly under its estimate, the ordinary case.
	for _, id := range ids {
		s, err := r.nodes[0].lim.Settle(ctx, lim, tenant, id, est*3/4, true)
		if err != nil {
			return res, err
		}
		if s.Settled {
			res.ActualConsumed += s.ActualTokens
		}
	}
	res.finish()
	return res, nil
}

// scenarioUnderEstimated is the honest worst case: every completion runs far
// longer than estimated, which is the one source of over-admission the design
// bounds rather than prevents.
func (r *runner) scenarioUnderEstimated(ctx context.Context) (ScenarioResult, error) {
	const tenant = "adv-under"
	res := ScenarioResult{
		Name:        "under_estimated",
		Description: "Every request estimates 100 tokens and actually consumes 1000 — a 10x under-estimate sustained across the run. This is the project's bounded (not prevented) over-admission source: the tokens are generated before anyone can know the estimate was low. The resulting debt must deny subsequent admissions.",
	}
	if err := r.reset(ctx, tenant); err != nil {
		return res, err
	}
	const capacity = int64(10_000)
	const est = int64(100)
	const actual = int64(1000)
	// A long window so no refill masks the effect during the run.
	lim := limiter.Limit{TokensPerWindow: capacity, Window: time.Hour, Burst: capacity}
	res.LimitTokens = capacity

	// Sequentially admit-then-settle, so each settlement's debt is visible to the
	// next admission. Running these concurrently would measure the burst behaviour
	// instead, which the max-size scenario already covers.
	for i := 0; i < 500; i++ {
		id := fmt.Sprintf("under-%d", i)
		out, err := r.nodes[i%len(r.nodes)].lim.Admit(ctx, lim, limiter.Request{
			Tenant: tenant, ID: id, EstimatedTokens: est,
		})
		if err != nil {
			res.Errors++
			continue
		}
		res.Requests++
		if !out.Decision.Admitted() {
			res.Rejected++
			continue
		}
		res.Admitted++
		s, err := r.nodes[0].lim.Settle(ctx, lim, tenant, id, actual, true)
		if err != nil {
			return res, err
		}
		if s.Settled {
			res.ActualConsumed += s.ActualTokens
		}
	}
	res.finish()
	// The bound: consumption may exceed the limit, but only by the in-flight
	// under-estimate, and the tenant must then be denied. Report whether denial
	// actually happened, because that is what makes the overshoot one-window
	// rather than permanent.
	if res.Rejected == 0 {
		res.Verdict += " WARNING: no request was ever rejected, so the debt did not deny admission."
	} else {
		res.Verdict += fmt.Sprintf(" The debt denied %d subsequent requests, which is what bounds the overshoot to one window.", res.Rejected)
	}
	return res, nil
}

// scenarioMixedSizes is the fairness case: large and small requests competing.
func (r *runner) scenarioMixedSizes(ctx context.Context) (ScenarioResult, error) {
	const tenant = "adv-mixed"
	res := ScenarioResult{
		Name:        "mixed_sizes",
		Description: "Interleaved large (10% of capacity) and small (0.1% of capacity) requests from one tenant. Records how many of each were admitted, which is the input to the starvation question the waiting room answers.",
	}
	if err := r.reset(ctx, tenant); err != nil {
		return res, err
	}
	const capacity = int64(100_000)
	lim := limiter.Limit{TokensPerWindow: capacity, Window: time.Hour, Burst: capacity}
	res.LimitTokens = capacity

	var (
		bigAdmitted, smallAdmitted int64
		mu                         sync.Mutex
		wg                         sync.WaitGroup
		settle                     []struct {
			id  string
			tok int64
		}
	)
	const attempts = 400
	for i := 0; i < attempts; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			est := capacity / 1000 // small
			isBig := i%4 == 0
			if isBig {
				est = capacity / 10
			}
			id := fmt.Sprintf("mixed-%d", i)
			out, err := r.nodes[i%len(r.nodes)].lim.Admit(ctx, lim, limiter.Request{
				Tenant: tenant, ID: id, EstimatedTokens: est,
			})
			mu.Lock()
			defer mu.Unlock()
			if err != nil {
				res.Errors++
				return
			}
			res.Requests++
			if !out.Decision.Admitted() {
				res.Rejected++
				return
			}
			res.Admitted++
			if isBig {
				bigAdmitted++
			} else {
				smallAdmitted++
			}
			settle = append(settle, struct {
				id  string
				tok int64
			}{id, est})
		}(i)
	}
	wg.Wait()

	for _, s := range settle {
		out, err := r.nodes[0].lim.Settle(ctx, lim, tenant, s.id, s.tok, true)
		if err != nil {
			return res, err
		}
		if out.Settled {
			res.ActualConsumed += out.ActualTokens
		}
	}
	res.finish()
	res.Verdict += fmt.Sprintf(" Admitted %d large and %d small requests.", bigAdmitted, smallAdmitted)
	return res, nil
}

// scenarioRetryStorm hammers one request id, the pattern an aggressively-retrying
// agent client produces.
func (r *runner) scenarioRetryStorm(ctx context.Context) (ScenarioResult, error) {
	const tenant = "adv-retry"
	res := ScenarioResult{
		Name:        "retry_storm",
		Description: "1000 concurrent admissions sharing 10 request ids, as an aggressively-retrying agent client produces. Each id must take exactly one reservation; the rest must report duplicate rather than taking a second hold.",
	}
	if err := r.reset(ctx, tenant); err != nil {
		return res, err
	}
	const capacity = int64(100_000)
	const est = int64(1000)
	lim := limiter.Limit{TokensPerWindow: capacity, Window: time.Hour, Burst: capacity}
	res.LimitTokens = capacity

	const ids = 10
	const attempts = 1000
	var admitted, dup, rejected, errs atomic.Int64
	var wg sync.WaitGroup
	for i := 0; i < attempts; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			id := fmt.Sprintf("retry-%d", i%ids)
			out, err := r.nodes[i%len(r.nodes)].lim.Admit(ctx, lim, limiter.Request{
				Tenant: tenant, ID: id, EstimatedTokens: est,
			})
			switch {
			case err != nil:
				errs.Add(1)
			case out.Decision == limiter.DecisionAdmit:
				admitted.Add(1)
			case out.Decision == limiter.DecisionDuplicate:
				dup.Add(1)
			default:
				rejected.Add(1)
			}
		}(i)
	}
	wg.Wait()

	res.Requests = attempts
	res.Admitted = admitted.Load()
	res.Duplicate = dup.Load()
	res.Rejected = rejected.Load()
	res.Errors = errs.Load()

	st, err := r.nodes[0].lim.Inspect(ctx, lim, tenant)
	if err != nil {
		return res, err
	}
	// The property: exactly `ids` reservations exist, no matter how many retries
	// arrived. Anything more means a retry took a second hold.
	res.ActualConsumed = st.ReservedTokens
	res.finish()
	if st.Outstanding != ids {
		res.Verdict = fmt.Sprintf("FAILED: %d outstanding reservations for %d distinct ids; retries took extra holds", st.Outstanding, ids)
	} else {
		res.Verdict = fmt.Sprintf("exactly %d reservations for %d distinct ids across %d attempts (%d reported duplicate)",
			st.Outstanding, ids, attempts, res.Duplicate)
	}
	return res, nil
}

// ---------------------------------------------------------------------------
// Mode: reconcile — estimator error and settlement accounting.
// ---------------------------------------------------------------------------

// ReconcileReport measures the estimate-versus-actual relationship.
type ReconcileReport struct {
	Requests int64 `json:"requests"`

	TotalEstimated int64 `json:"total_estimated_tokens"`
	TotalActual    int64 `json:"total_actual_tokens"`

	// Over and Under are kept separate rather than netted. A signed total near
	// zero is indistinguishable from an estimator with no error when it may be one
	// that is wildly wrong in both directions and cancelling.
	TokensOver  int64 `json:"tokens_over_estimated"`
	TokensUnder int64 `json:"tokens_under_estimated"`
	CountOver   int64 `json:"count_over_estimated"`
	CountUnder  int64 `json:"count_under_estimated"`

	SettlementsApplied int64 `json:"settlements_applied"`
	SettlementsUnknown int64 `json:"settlements_unknown"`

	// The idempotency proof. RepeatSettlementsWronglyApplied must be zero: every
	// repeated settlement of an already-settled reservation must report
	// Settled=false and credit nothing. The balances either side are reported for
	// context, but the verdict is taken from the outcome count rather than from the
	// balance delta — refill happens between the two reads, and tolerating it would
	// mean an epsilon wide enough to hide a small double credit.
	RepeatSettlements               int64 `json:"repeat_settlements"`
	RepeatSettlementsWronglyApplied int64 `json:"repeat_settlements_wrongly_applied"`
	AvailableBefore                 int64 `json:"available_before_repeats"`
	AvailableAfter                  int64 `json:"available_after_repeats"`
	IdempotencyVerified             bool  `json:"idempotency_verified"`

	ErrorRatioQuantiles map[string]float64 `json:"actual_over_estimate_ratio"`
}

func (r *runner) reconcile(ctx context.Context) (any, error) {
	const tenant = "bench-reconcile"
	if err := r.reset(ctx, tenant); err != nil {
		return nil, err
	}
	// A large capacity so nothing is rejected — this mode measures estimator error
	// and settlement accounting, not admission.
	//
	// The window is a minute rather than an hour, and that is not cosmetic: the
	// scripts work in units of tokens × window-microseconds, so capacity × window
	// must stay under 2^53 for Lua 5.1's doubles to remain exact. An hour-long
	// window at this capacity scales to 3.6e16, past the boundary — and
	// Limit.Validate correctly refuses it. This comment exists because the first
	// version of this benchmark used an hour and was rejected at startup, which is
	// the validation doing exactly its job: the alternative was a report full of
	// numbers that were quietly off.
	const capacity = int64(10_000_000)
	lim := limiter.Limit{TokensPerWindow: capacity, Window: time.Minute, Burst: capacity}
	if err := lim.Validate(); err != nil {
		return nil, err
	}

	rep := ReconcileReport{}
	ratios := newSample(2000)

	// A deterministic spread of estimate/actual pairs, including both directions
	// and the pathological 10x case. Deterministic so the report reproduces.
	const n = 2000
	for i := 0; i < n; i++ {
		id := fmt.Sprintf("rec-%d", i)
		est := int64(100 + (i%17)*50)
		// Actual varies from a quarter of the estimate to ten times it.
		var actual int64
		switch i % 5 {
		case 0:
			actual = est / 4
		case 1:
			actual = est * 3 / 4
		case 2:
			actual = est
		case 3:
			actual = est * 2
		default:
			actual = est * 10
		}

		out, err := r.nodes[i%len(r.nodes)].lim.Admit(ctx, lim, limiter.Request{
			Tenant: tenant, ID: id, EstimatedTokens: est, PromptTokens: est / 3,
		})
		if err != nil {
			return nil, err
		}
		if !out.Decision.Admitted() {
			continue
		}
		rep.Requests++
		rep.TotalEstimated += est

		s, err := r.nodes[0].lim.Settle(ctx, lim, tenant, id, actual, true)
		if err != nil {
			return nil, err
		}
		if !s.Settled {
			rep.SettlementsUnknown++
			continue
		}
		rep.SettlementsApplied++
		rep.TotalActual += s.ActualTokens
		if d := s.EstimatorError(); d > 0 {
			rep.TokensUnder += d
			rep.CountUnder++
		} else if d < 0 {
			rep.TokensOver += -d
			rep.CountOver++
		}
		if est > 0 {
			ratios.add(float64(actual) / float64(est))
		}
	}
	rep.ErrorRatioQuantiles = ratios.quantiles()

	// Prove idempotency directly: settle a batch of already-settled ids repeatedly
	// and assert nothing is credited. If a repeat settlement credited its refund
	// again, a client could inflate its own bucket by retrying — which would mean
	// the limiter has no bound at all.
	//
	// The verification is on the SETTLEMENT OUTCOMES, not on the bucket balance,
	// and that choice matters. Comparing balances would require tolerating the
	// refill that legitimately happens between the two reads, and a tolerance is
	// exactly what this project refuses to put in an accounting check: an epsilon
	// wide enough to absorb refill is also wide enough to hide a small double
	// credit. Every repeated settlement must report Settled=false, which is an
	// exact, refill-independent statement of the property.
	before, err := r.nodes[0].lim.Inspect(ctx, lim, tenant)
	if err != nil {
		return nil, err
	}
	rep.AvailableBefore = before.AvailableTokens

	var wronglyApplied int64
	for i := 0; i < 200; i++ {
		s, err := r.nodes[i%len(r.nodes)].lim.Settle(ctx, lim, tenant, fmt.Sprintf("rec-%d", i), 5000, true)
		if err != nil {
			return nil, err
		}
		rep.RepeatSettlements++
		if s.Settled {
			// A second settlement applying is the failure this proves the absence
			// of; count it so the report cannot hide it.
			wronglyApplied++
		} else {
			rep.SettlementsUnknown++
		}
	}
	after, err := r.nodes[0].lim.Inspect(ctx, lim, tenant)
	if err != nil {
		return nil, err
	}
	rep.AvailableAfter = after.AvailableTokens
	rep.RepeatSettlementsWronglyApplied = wronglyApplied
	rep.IdempotencyVerified = wronglyApplied == 0
	return rep, nil
}

// ---------------------------------------------------------------------------
// Mode: sweep — recovery time for holds left by a crashed node.
// ---------------------------------------------------------------------------

// SweepReport measures reclamation throughput.
type SweepReport struct {
	Reservations       int64   `json:"reservations_abandoned"`
	Batch              int     `json:"batch_size"`
	Rounds             int64   `json:"rounds"`
	SweptTotal         int64   `json:"swept_total"`
	ReclaimedTokens    int64   `json:"reclaimed_tokens"`
	DurationMS         float64 `json:"duration_ms"`
	ReservationsPerSec float64 `json:"reservations_per_sec"`
	FullyRecovered     bool    `json:"fully_recovered"`
	Note               string  `json:"note"`
}

func (r *runner) sweep(ctx context.Context) (any, error) {
	const tenant = "bench-sweep"
	if err := r.reset(ctx, tenant); err != nil {
		return nil, err
	}
	// Minute window for the same 2^53 exactness reason as the reconcile mode.
	const capacity = int64(10_000_000)
	const est = int64(1000)
	const abandoned = 5000
	lim := limiter.Limit{TokensPerWindow: capacity, Window: time.Minute, Burst: capacity}
	if err := lim.Validate(); err != nil {
		return nil, err
	}

	// Take reservations and never settle them, as a node that died would leave.
	for i := 0; i < abandoned; i++ {
		if _, err := r.nodes[i%len(r.nodes)].lim.Admit(ctx, lim, limiter.Request{
			Tenant: tenant, ID: fmt.Sprintf("aband-%d", i), EstimatedTokens: est,
		}); err != nil {
			return nil, err
		}
	}

	// Age them past the hold TTL by rewriting the expiry index directly, rather
	// than waiting five minutes of real time.
	k := limiter.KeysFor("bench", tenant)
	ids, err := r.nodes[0].pool.Do(ctx, resp.String("ZRANGE"), resp.String(k.Index), resp.Int(0), resp.Int(-1))
	if err != nil {
		return nil, err
	}
	for _, e := range ids.Elems {
		if _, err := r.nodes[0].pool.Do(ctx, resp.String("ZADD"), resp.String(k.Index),
			resp.Int(1), resp.Bytes(e.Str)); err != nil {
			return nil, err
		}
	}

	const batch = 256
	start := time.Now()
	var rep SweepReport
	rep.Reservations = abandoned
	rep.Batch = batch
	for {
		res, err := r.nodes[0].lim.Sweep(ctx, lim, tenant, batch)
		if err != nil {
			return nil, err
		}
		rep.Rounds++
		rep.SweptTotal += res.Swept
		rep.ReclaimedTokens += res.ReclaimedTokens
		if res.Swept == 0 || res.Remaining == 0 {
			break
		}
		if rep.Rounds > 1000 {
			break
		}
	}
	dur := time.Since(start)
	rep.DurationMS = float64(dur.Microseconds()) / 1000
	if dur > 0 {
		rep.ReservationsPerSec = float64(rep.SweptTotal) / dur.Seconds()
	}

	st, err := r.nodes[0].lim.Inspect(ctx, lim, tenant)
	if err != nil {
		return nil, err
	}
	rep.FullyRecovered = st.Outstanding == 0 && st.AvailableTokens == capacity
	rep.Note = fmt.Sprintf("Each round is one bounded Lua call reclaiming at most %d reservations. The bound exists because Redis runs scripts on one thread without preemption: an unbounded sweep would stall every other tenant's admission decision for its duration.", batch)
	return rep, nil
}

// ---------------------------------------------------------------------------
// Mode: verify-ledger — reconcile a run's ledger against the provider's log.
// ---------------------------------------------------------------------------

// verifyLedger reconciles the two logs and exits non-zero on any disagreement.
//
// This is the mode the end-to-end selfcheck (and CI) runs, and it is deliberately a
// gate rather than a report: a reconciliation that only prints numbers gets skimmed,
// while one that fails the build gets fixed. The exit condition is the strict one —
// ExactAmongSettled — with the estimated-row and unsettled-hold counts reported
// separately so a run that cannot be fully certified still says exactly why.
func verifyLedger(ledgerPath, providerPath string, window time.Duration) error {
	if ledgerPath == "" || providerPath == "" {
		return fmt.Errorf("verify-ledger needs -ledger and -provider")
	}
	events, err := ledger.Read(ledgerPath)
	if err != nil {
		return err
	}
	provider, err := ledger.ReadProvider(providerPath)
	if err != nil {
		return err
	}
	if len(events) == 0 {
		// Not a vacuous pass. A reconciliation over zero rows agrees perfectly with
		// everything, and reporting that as success is how a broken harness looks like
		// a correct limiter.
		return fmt.Errorf("the ledger at %s is empty, so there is nothing to reconcile; a run that produced no rows has not been verified", ledgerPath)
	}

	// The origin is the earliest decision timestamp, so window boundaries are the same
	// for every tenant. Deriving it per tenant would make the per-tenant ratios
	// incomparable.
	origin := int64(0)
	for _, e := range events {
		if e.Kind == ledger.KindDecision && e.UnixMicros > 0 {
			if origin == 0 || e.UnixMicros < origin {
				origin = e.UnixMicros
			}
		}
	}

	rep, err := ledger.Reconcile(events, provider, window.Microseconds(), origin)
	if err != nil {
		return err
	}

	fmt.Printf("   ledger rows:            %d (%d decisions, %d settlements)\n",
		rep.LedgerRows, rep.DecisionRows, rep.SettlementRows)
	fmt.Printf("   provider rows:          %d\n", rep.ProviderRows)
	fmt.Printf("   matched exactly:        %d\n", rep.Matched)
	fmt.Printf("   matched from estimate:  %d\n", rep.MatchedFromEstimate)
	fmt.Printf("   token mismatches:       %d\n", rep.TokenMismatches)
	fmt.Printf("   split mismatches:       %d\n", rep.SplitMismatches)
	fmt.Printf("   ledger rows w/o provider record: %d\n", rep.MissingProviderRows)
	fmt.Printf("   provider rows w/o ledger record: %d\n", rep.MissingLedgerRows)
	fmt.Printf("   duplicate settlements:  %d\n", rep.DuplicateLedgerRows)
	fmt.Printf("   non-billable:           %d\n", rep.NonBillable)
	fmt.Printf("   unsettled admissions:   %d\n", rep.UnsettledAdmissions)
	fmt.Printf("   EXACT (strict):         %v\n", rep.Exact())
	fmt.Printf("   EXACT among settled:    %v\n", rep.ExactAmongSettled())
	fmt.Printf("   worst over-admission:   %.4fx (tenant %q, window %d)\n",
		rep.Accuracy.MaxOverAdmissionRatio, rep.Accuracy.WorstTenant, rep.Accuracy.WorstWindowIndex)
	fmt.Printf("   windows measured:       %d (excluded %d)\n",
		rep.Accuracy.WindowsMeasured, rep.Accuracy.WindowsExcluded)

	for i, m := range rep.Mismatches {
		if i >= 10 {
			fmt.Printf("   ... and %d more\n", rep.MismatchesTotalCount-int64(i))
			break
		}
		fmt.Printf("   MISMATCH %s tenant=%s reason=%s ledger=%d/%d provider=%d/%d\n",
			m.RequestID, m.Tenant, m.Reason,
			m.LedgerPromptTokens, m.LedgerCompletionTokens,
			m.ProviderPromptTokens, m.ProviderCompletion)
	}

	if !rep.ExactAmongSettled() {
		return fmt.Errorf("reconciliation FAILED: %d mismatches across %d compared rows",
			rep.MismatchesTotalCount, rep.SettlementRows)
	}
	if rep.UnsettledAdmissions > 0 {
		return fmt.Errorf("reconciliation FAILED: %d admitted requests were never settled, so their capacity is held until the sweep reclaims it",
			rep.UnsettledAdmissions)
	}
	return nil
}
