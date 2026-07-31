package server

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/harsha-moparthy/tpmgate/internal/config"
	"github.com/harsha-moparthy/tpmgate/internal/ledger"
	"github.com/harsha-moparthy/tpmgate/internal/limiter"
	"github.com/harsha-moparthy/tpmgate/internal/metrics"
)

// These tests drive the real HTTP handler against a real limiter over a real Redis,
// because the properties worth pinning here are about the INTERACTION between the
// handler's exit paths and the reservation protocol — which a mocked limiter would
// define away. The one thing stubbed is the upstream, so a test can decide exactly
// what a request "cost" and then assert what was settled.

// stubUpstream is a programmable upstream.
type stubUpstream struct {
	// usage is what Forward reports when it succeeds.
	usage Usage

	// err is returned instead, for the failure paths.
	err error

	// hang blocks Forward until the channel closes, so a test can observe the state
	// while a request is mid-flight.
	hang chan struct{}

	calls atomic.Int64
}

func (s *stubUpstream) Forward(ctx context.Context, w http.ResponseWriter, r *http.Request, body []byte) (Usage, error) {
	s.calls.Add(1)
	if s.hang != nil {
		select {
		case <-s.hang:
		case <-ctx.Done():
			// The client went away mid-flight. Report what had been generated so far,
			// which is what a real streaming upstream does — the tokens were really
			// produced and really cost money.
			return s.usage, ctx.Err()
		}
	}
	if s.err != nil {
		return s.usage, s.err
	}
	w.Header().Set("Content-Type", "application/json")
	_, _ = w.Write([]byte(`{"ok":true}`))
	return s.usage, nil
}

// fixture is a server wired to a real limiter.
type fixture struct {
	T       *testing.T
	Server  *Server
	Handler http.Handler
	Limiter *limiter.Limiter
	Limit   limiter.Limit
	Up      *stubUpstream
}

const testTierTokens = 1000

// newFixture builds a server over a real Redis, skipping if none is available.
func newFixture(t *testing.T, mutate ...func(*Options)) *fixture {
	t.Helper()
	_, limObj := newTestLimiter(t)

	cfgDoc := fmt.Sprintf(`{
	  "redis": {"addr": "127.0.0.1:6379", "op_timeout": "500ms"},
	  "limiter": {"on_redis_error": "fail_closed", "hold_ttl": "5m", "max_request_duration": "2m"},
	  "server": {"addr": "127.0.0.1:0"},
	  "tiers": [{"name": "t", "tokens_per_window": %d, "window": "60s", "max_completion_tokens": 200}],
	  "default_tier": "t"
	}`, testTierTokens)
	cfg, err := config.Parse([]byte(cfgDoc))
	if err != nil {
		t.Fatalf("parse config: %v", err)
	}

	up := &stubUpstream{usage: Usage{
		PromptTokens: 10, CompletionTokens: 20,
		Source: ledger.SourceMeasured, Billable: true,
	}}

	o := Options{
		Config:   cfg,
		Limiter:  limObj,
		Metrics:  metrics.NewLimiter(),
		Logger:   slog.New(slog.NewTextHandler(io.Discard, nil)),
		Upstream: up,
	}
	for _, m := range mutate {
		m(&o)
	}
	srv, err := New(o)
	if err != nil {
		t.Fatalf("new server: %v", err)
	}
	t.Cleanup(srv.Shutdown)

	f := &fixture{
		T:       t,
		Server:  srv,
		Handler: srv.Handler(),
		Limiter: limObj,
		Limit:   cfg.Tiers[0].Limit(),
	}
	// A mutator may have replaced the upstream; keep the fixture pointing at whatever
	// is actually wired in, so a test that swaps it does not silently configure a stub
	// the server is not using.
	if u, ok := o.Upstream.(*stubUpstream); ok {
		f.Up = u
	}
	return f
}

// post issues a chat request.
func (f *fixture) post(tenant, idemKey, body string) *httptest.ResponseRecorder {
	f.T.Helper()
	return f.postCtx(context.Background(), tenant, idemKey, body)
}

func (f *fixture) postCtx(ctx context.Context, tenant, idemKey, body string) *httptest.ResponseRecorder {
	f.T.Helper()
	req := httptest.NewRequestWithContext(ctx, http.MethodPost, "/v1/chat/completions", strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	if tenant != "" {
		req.Header.Set("X-Tenant", tenant)
	}
	if idemKey != "" {
		req.Header.Set("Idempotency-Key", idemKey)
	}
	rec := httptest.NewRecorder()
	f.Handler.ServeHTTP(rec, req)
	return rec
}

// chatBody builds a request body with a given max_tokens.
func chatBody(maxTokens int, content string) string {
	return fmt.Sprintf(`{"model":"gpt-4o-mini","messages":[{"role":"user","content":%q}],"max_tokens":%d}`,
		content, maxTokens)
}

// state reads a tenant's limiter state.
func (f *fixture) state(tenant string) limiter.State {
	f.T.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	st, err := f.Limiter.Inspect(ctx, f.Limit, tenant)
	if err != nil {
		f.T.Fatalf("inspect %s: %v", tenant, err)
	}
	return st
}

// errBody decodes an error envelope.
func errBody(t *testing.T, rec *httptest.ResponseRecorder) APIErrorBody {
	t.Helper()
	var e APIError
	if err := json.Unmarshal(rec.Body.Bytes(), &e); err != nil {
		t.Fatalf("response body is not an error envelope: %v\nbody: %s", err, rec.Body.String())
	}
	return e.Err
}

// TestAdmittedRequestIsSettledExactlyOnce is the core accounting property.
func TestAdmittedRequestIsSettledExactlyOnce(t *testing.T) {
	f := newFixture(t)

	rec := f.post("alice", "r1", chatBody(50, "hello"))
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200; body: %s", rec.Code, rec.Body.String())
	}

	st := f.state("alice")
	if st.Outstanding != 0 {
		t.Errorf("outstanding = %d after the request completed, want 0: the reservation was not settled", st.Outstanding)
	}
	if st.Counters.Settle != 1 {
		t.Errorf("settle count = %d, want exactly 1", st.Counters.Settle)
	}
	// The upstream reported 30 tokens; the bucket must reflect that rather than the
	// estimate.
	if st.Counters.TokensActual != 30 {
		t.Errorf("actual tokens = %d, want 30 (the upstream's reported usage)", st.Counters.TokensActual)
	}
}

// TestDuplicateIdempotencyKeyDoesNotReleaseTheOriginalHold is a REGRESSION TEST for a
// real bug found by smoke-testing the built binary.
//
// The handler originally had no case for DecisionDuplicate. A duplicate fell through
// into the rejection dispatch, whose default branch answered 500 — but worse, in the
// window where the original reservation had settled, the retry was admitted afresh and
// the handler attached a NEW settlement to it. Against a still-live original hold the
// consequence was the dangerous one: the duplicate's deferred settlement would release
// a reservation belonging to a request that was still generating tokens, so those
// tokens would be charged against a hold that no longer existed. That is
// over-admission, not merely a confusing status code.
//
// The fix answers 409 and returns before any reservation is created, so nothing is
// settled. This test asserts both halves: the status, and — the part that matters —
// that the live hold survives untouched.
func TestDuplicateIdempotencyKeyDoesNotReleaseTheOriginalHold(t *testing.T) {
	f := newFixture(t)
	f.Up.hang = make(chan struct{})

	// Start a request and leave it in flight, holding its reservation.
	firstDone := make(chan *httptest.ResponseRecorder, 1)
	go func() { firstDone <- f.post("bob", "same-key", chatBody(50, "hello")) }()

	// Wait for the reservation to exist rather than sleeping a guessed duration.
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		if f.state("bob").Outstanding == 1 {
			break
		}
		time.Sleep(5 * time.Millisecond)
	}
	before := f.state("bob")
	if before.Outstanding != 1 {
		t.Fatalf("setup: outstanding = %d, want 1 (a request should be in flight)", before.Outstanding)
	}

	// The duplicate arrives while the original is still running.
	dup := f.post("bob", "same-key", chatBody(50, "hello"))
	if dup.Code != http.StatusConflict {
		t.Errorf("duplicate status = %d, want 409: the client is not over its limit, its request is already in flight; body: %s",
			dup.Code, dup.Body.String())
	}
	body := errBody(t, dup)
	if body.Retryable {
		t.Error("the duplicate response says retryable=true; retrying cannot help while the original holds the reservation")
	}
	if body.Code != "duplicate_request_in_flight" {
		t.Errorf("code = %q, want \"duplicate_request_in_flight\"", body.Code)
	}

	// THE CRITICAL ASSERTION: the original's hold must be untouched.
	after := f.state("bob")
	if after.Outstanding != 1 {
		t.Errorf("outstanding = %d after the duplicate, want 1: the duplicate released a reservation belonging to a request that is still running",
			after.Outstanding)
	}
	if after.ReservedTokens != before.ReservedTokens {
		t.Errorf("reserved tokens moved from %d to %d; the duplicate must not touch the original's hold",
			before.ReservedTokens, after.ReservedTokens)
	}
	if after.Counters.Settle != before.Counters.Settle {
		t.Errorf("settle count moved from %d to %d; a duplicate must not settle anything",
			before.Counters.Settle, after.Counters.Settle)
	}

	// Let the original finish and confirm it settles normally.
	close(f.Up.hang)
	<-firstDone
	final := f.state("bob")
	if final.Outstanding != 0 {
		t.Errorf("outstanding = %d after the original finished, want 0", final.Outstanding)
	}
	if final.Counters.Settle != 1 {
		t.Errorf("settle count = %d, want exactly 1 across the original and its duplicate", final.Counters.Settle)
	}
}

// TestUpstreamFailureStillSettles covers the leak-on-error path.
//
// A settlement that only happens on the happy path is a capacity leak on every error,
// and because the sweep reclaims it minutes later the symptom is a tenant
// intermittently limited below their rate with nothing in the logs.
func TestUpstreamFailureStillSettles(t *testing.T) {
	f := newFixture(t)
	f.Up.err = errors.New("upstream exploded")
	f.Up.usage = Usage{PromptTokens: 5, CompletionTokens: 0, Source: ledger.SourceMeasured}

	f.post("carol", "r1", chatBody(50, "hello"))

	st := f.state("carol")
	if st.Outstanding != 0 {
		t.Errorf("outstanding = %d after an upstream failure, want 0: the hold leaked", st.Outstanding)
	}
	if st.Counters.Settle != 1 {
		t.Errorf("settle count = %d, want 1: every admitted request must settle on every exit path", st.Counters.Settle)
	}
}

// TestClientDisconnectSettlesTheTokensAlreadyGenerated closes a free-tokens hole.
//
// A client that hangs up mid-stream still owes for what was generated before it left.
// Releasing the whole hold would let a client generate tokens for free by
// disconnecting — which, for a paid API, is worth naming as a hole rather than treating
// as an edge case.
func TestClientDisconnectSettlesTheTokensAlreadyGenerated(t *testing.T) {
	f := newFixture(t)
	f.Up.hang = make(chan struct{})
	f.Up.usage = Usage{PromptTokens: 10, CompletionTokens: 40, Source: ledger.SourceMeasured, Billable: true}

	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() {
		defer close(done)
		f.postCtx(ctx, "dave", "r1", chatBody(100, "hello"))
	}()

	// Wait for the request to be in flight, then disconnect.
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		if f.state("dave").Outstanding == 1 {
			break
		}
		time.Sleep(5 * time.Millisecond)
	}
	cancel()
	<-done
	close(f.Up.hang)

	st := f.state("dave")
	if st.Outstanding != 0 {
		t.Errorf("outstanding = %d after a client disconnect, want 0: the hold leaked", st.Outstanding)
	}
	if st.Counters.TokensActual != 50 {
		t.Errorf("actual tokens = %d, want 50: the tokens generated before the client left were really generated and must be charged",
			st.Counters.TokensActual)
	}
}

// TestRejectionCarriesActionableNumbers asserts a 429 tells the client what to do.
//
// "Rate limit exceeded" with no numbers forces the caller to guess, and a guessing
// caller either retries too early — adding load to a system already at its limit — or
// too late, wasting capacity.
func TestRejectionCarriesActionableNumbers(t *testing.T) {
	f := newFixture(t)

	// Drain the tenant until a rejection appears.
	//
	// The loop is generous rather than tuned to an exact count, and deliberately so:
	// the number of requests that fit depends on the estimator, and a test that
	// hard-coded "the sixth request is rejected" would fail every time the estimator
	// was legitimately improved. What is being asserted is the SHAPE of a rejection,
	// not the arithmetic that produced it — the arithmetic is the limiter package's
	// business and is tested there.
	//
	// Each request reports usage far above its estimate, which drives the bucket into
	// debt quickly and makes a rejection certain rather than depending on refill
	// racing the loop.
	f.Up.usage = Usage{
		PromptTokens: 50, CompletionTokens: 400,
		Source: ledger.SourceMeasured, Billable: true,
	}
	var rejected *httptest.ResponseRecorder
	for i := 0; i < 60 && rejected == nil; i++ {
		rec := f.post("eve", fmt.Sprintf("r%d", i), chatBody(200, "hello world this is a longer prompt"))
		if rec.Code == http.StatusTooManyRequests {
			rejected = rec
		}
	}
	if rejected == nil {
		st := f.state("eve")
		t.Fatalf("no request was rejected after sixty attempts against a %d-token limit (available=%d admitted=%d)",
			testTierTokens, st.AvailableTokens, st.Counters.Admit)
	}

	body := errBody(t, rejected)
	if body.LimitTokens != testTierTokens {
		t.Errorf("limit_tokens = %d, want %d", body.LimitTokens, testTierTokens)
	}
	if body.RequestedTokens <= 0 {
		t.Error("the rejection does not say how many tokens were requested")
	}
	if body.RetryAfterMS <= 0 {
		t.Error("the rejection does not say how long to wait; the client is left to guess")
	}
	if !body.Retryable {
		t.Error("an ordinary rate-limit rejection must report retryable=true")
	}
	if got := rejected.Header().Get(HeaderRetryAfter); got == "" {
		t.Error("no Retry-After header on a 429")
	}
	if got := rejected.Header().Get(HeaderLimitTokens); got == "" {
		t.Error("no X-RateLimit-Limit-Tokens header")
	}
}

// TestInfeasibleIsA400NotA429 pins the status distinction that prevents an infinite
// retry loop.
func TestInfeasibleIsA400NotA429(t *testing.T) {
	f := newFixture(t)
	// A prompt larger than the tenant's entire capacity.
	huge := strings.Repeat("word ", 2000)
	rec := f.post("frank", "r1", chatBody(200, huge))

	if rec.Code != http.StatusBadRequest {
		t.Fatalf("status = %d, want 400: a request that can never fit is a property of the request, not of current load; body: %s",
			rec.Code, rec.Body.String())
	}
	body := errBody(t, rec)
	if body.Retryable {
		t.Error("an infeasible request must report retryable=false, or a client will retry forever against a request that cannot be satisfied")
	}
	if body.Code != "request_exceeds_capacity" {
		t.Errorf("code = %q, want \"request_exceeds_capacity\"", body.Code)
	}
	// And nothing was reserved.
	if st := f.state("frank"); st.Outstanding != 0 {
		t.Errorf("outstanding = %d after an infeasible request, want 0", st.Outstanding)
	}
}

// TestRateLimitHeadersAppearOnSuccessToo is why the header convention exists.
//
// A client that can see its remaining headroom on successful responses can pace itself
// and never hit a 429; one that only learns its position when rejected can only react
// after the fact.
func TestRateLimitHeadersAppearOnSuccessToo(t *testing.T) {
	f := newFixture(t)
	rec := f.post("grace", "r1", chatBody(50, "hello"))
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200", rec.Code)
	}
	for _, h := range []string{HeaderLimitTokens, HeaderRemainingTokens, HeaderDecision} {
		if rec.Header().Get(h) == "" {
			t.Errorf("successful response is missing the %s header", h)
		}
	}
}

// TestRemainingTokensIsNeverNegativeInTheHeader covers the debt case.
//
// A tenant in debt after an under-estimated settlement has a genuinely negative
// balance, but a negative "remaining" would break every client library that parses it
// as an unsigned count — and "you have less than nothing" is not something a client can
// act on differently from "you have nothing".
func TestRemainingTokensIsNeverNegativeInTheHeader(t *testing.T) {
	f := newFixture(t)
	// Report far more usage than was estimated, driving the bucket negative.
	f.Up.usage = Usage{
		PromptTokens: 100, CompletionTokens: 5000,
		Source: ledger.SourceMeasured, Billable: true,
	}
	f.post("henry", "r1", chatBody(50, "hello"))

	if st := f.state("henry"); st.AvailableTokens >= 0 {
		t.Fatalf("available = %d; the setup did not drive the tenant into debt", st.AvailableTokens)
	}
	rec := f.post("henry", "r2", chatBody(50, "hello"))
	got := rec.Header().Get(HeaderRemainingTokens)
	if strings.HasPrefix(got, "-") {
		t.Errorf("X-RateLimit-Remaining-Tokens = %q; a negative count would break clients parsing it as unsigned", got)
	}
}

// TestUnknownTenantIsRejectedNotGrantedADefault is the safe-by-default check.
func TestUnknownTenantIsRejectedNotGrantedADefault(t *testing.T) {
	// A config with no default tier: an unrecognised tenant must be refused rather
	// than silently granted capacity.
	cfgDoc := `{
	  "redis": {"addr": "127.0.0.1:6379", "op_timeout": "500ms"},
	  "limiter": {"on_redis_error": "fail_closed", "hold_ttl": "5m", "max_request_duration": "2m"},
	  "tiers": [{"name": "t", "tokens_per_window": 1000, "window": "60s"}],
	  "tenants": [{"id": "known", "tier": "t"}]
	}`
	cfg, err := config.Parse([]byte(cfgDoc))
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	_, limObj := newTestLimiter(t)
	srv, err := New(Options{
		Config: cfg, Limiter: limObj,
		Logger: slog.New(slog.NewTextHandler(io.Discard, nil)),
	})
	if err != nil {
		t.Fatalf("new server: %v", err)
	}
	t.Cleanup(srv.Shutdown)

	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(chatBody(50, "hi")))
	req.Header.Set("X-Tenant", "stranger")
	rec := httptest.NewRecorder()
	srv.Handler().ServeHTTP(rec, req)

	if rec.Code != http.StatusForbidden {
		t.Errorf("status = %d, want 403: an unprovisioned tenant must not be granted capacity", rec.Code)
	}
}

// TestMissingTenantIsUnauthorized covers the no-credential path.
func TestMissingTenantIsUnauthorized(t *testing.T) {
	f := newFixture(t)
	rec := f.post("", "r1", chatBody(50, "hi"))
	if rec.Code != http.StatusUnauthorized {
		t.Errorf("status = %d, want 401 with no tenant", rec.Code)
	}
}

// TestMalformedBodyIsA400 asserts a parse failure does not reserve anything.
func TestMalformedBodyIsA400(t *testing.T) {
	f := newFixture(t)
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{not json`))
	req.Header.Set("X-Tenant", "iris")
	rec := httptest.NewRecorder()
	f.Handler.ServeHTTP(rec, req)

	if rec.Code != http.StatusBadRequest {
		t.Fatalf("status = %d, want 400", rec.Code)
	}
	if st := f.state("iris"); st.Outstanding != 0 || st.Counters.Admit != 0 {
		t.Errorf("a malformed request reserved something: outstanding=%d admit=%d", st.Outstanding, st.Counters.Admit)
	}
}

// TestOversizedBodyIsRejected covers the unbounded-memory guard.
func TestOversizedBodyIsRejected(t *testing.T) {
	f := newFixture(t)
	big := strings.Repeat("a", maxRequestBody+1024)
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(big))
	req.Header.Set("X-Tenant", "jack")
	rec := httptest.NewRecorder()
	f.Handler.ServeHTTP(rec, req)

	if rec.Code != http.StatusRequestEntityTooLarge {
		t.Errorf("status = %d, want 413: an unbounded request body is memory reachable from a socket", rec.Code)
	}
}

// TestMetricsGateWhenTokenConfigured is the commercial-data protection.
//
// This endpoint carries per-tenant token volume and remaining headroom — one
// customer's commercial data. Prometheus endpoints are conventionally left open because
// they conventionally carry nothing sensitive; this one does.
func TestMetricsGateWhenTokenConfigured(t *testing.T) {
	f := newFixture(t, func(o *Options) { o.OperatorToken = "s3cret" })

	req := httptest.NewRequest(http.MethodGet, "/metrics", nil)
	rec := httptest.NewRecorder()
	f.Handler.ServeHTTP(rec, req)
	if rec.Code != http.StatusUnauthorized {
		t.Errorf("unauthenticated /metrics = %d, want 401 when a token is configured", rec.Code)
	}

	req = httptest.NewRequest(http.MethodGet, "/metrics", nil)
	req.Header.Set("Authorization", "Bearer s3cret")
	rec = httptest.NewRecorder()
	f.Handler.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Errorf("authenticated /metrics = %d, want 200", rec.Code)
	}
}

// TestMetricsOpenWhenNoTokenConfigured pins the documented default.
//
// Refusing to serve metrics without a token would silently break every existing scrape
// on upgrade, so the default stays open and the README says so plainly.
func TestMetricsOpenWhenNoTokenConfigured(t *testing.T) {
	f := newFixture(t)
	req := httptest.NewRequest(http.MethodGet, "/metrics", nil)
	rec := httptest.NewRecorder()
	f.Handler.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Errorf("/metrics = %d with no token configured, want 200 (the documented default)", rec.Code)
	}
}

// TestHealthDoesNotDependOnRedis is an availability property, not a shortcut.
//
// A health check that failed when Redis was down would make an orchestrator kill and
// restart every limiter node during a Redis outage — replacing a degraded-but-serving
// fleet with no fleet at all, at the worst possible moment.
func TestHealthDoesNotDependOnRedis(t *testing.T) {
	f := newFixture(t)
	req := httptest.NewRequest(http.MethodGet, "/healthz", nil)
	rec := httptest.NewRecorder()
	f.Handler.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Errorf("/healthz = %d, want 200", rec.Code)
	}
}

// TestConcurrentRequestsEachSettleOnce is the accounting property under load.
func TestConcurrentRequestsEachSettleOnce(t *testing.T) {
	f := newFixture(t)
	// Small usage so many requests fit and most are admitted.
	f.Up.usage = Usage{PromptTokens: 2, CompletionTokens: 3, Source: ledger.SourceMeasured, Billable: true}

	const n = 60
	var wg sync.WaitGroup
	var admitted atomic.Int64
	for i := 0; i < n; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			rec := f.post("kate", fmt.Sprintf("c-%d", i), chatBody(20, "hi"))
			if rec.Code == http.StatusOK {
				admitted.Add(1)
			}
		}(i)
	}
	wg.Wait()

	st := f.state("kate")
	if st.Outstanding != 0 {
		t.Errorf("outstanding = %d after all requests returned, want 0", st.Outstanding)
	}
	if st.Counters.Settle != st.Counters.Admit {
		t.Errorf("%d admissions produced %d settlements; each admitted request must settle exactly once",
			st.Counters.Admit, st.Counters.Settle)
	}
	if st.Counters.Admit != admitted.Load() {
		t.Errorf("the limiter recorded %d admissions but %d requests received 200",
			st.Counters.Admit, admitted.Load())
	}
}

// TestLedgerRecordsBothDecisionAndSettlement checks the reconciliation input.
func TestLedgerRecordsBothDecisionAndSettlement(t *testing.T) {
	path := t.TempDir() + "/ledger.jsonl"
	w, err := ledger.NewWriter(path)
	if err != nil {
		t.Fatalf("new ledger: %v", err)
	}
	f := newFixture(t, func(o *Options) { o.Ledger = w })

	f.post("liam", "r1", chatBody(50, "hello"))
	if err := w.Close(); err != nil {
		t.Fatalf("close ledger: %v", err)
	}

	events, err := ledger.Read(path)
	if err != nil {
		t.Fatalf("read ledger: %v", err)
	}
	var decisions, settlements int
	for _, e := range events {
		switch e.Kind {
		case ledger.KindDecision:
			decisions++
			if e.UnixMicros == 0 {
				t.Error("a decision row has no timestamp; window attribution would be wrong")
			}
		case ledger.KindSettlement:
			settlements++
			if e.ActualPromptTokens+e.ActualCompletionTokens != 30 {
				t.Errorf("settlement recorded %d tokens, want 30",
					e.ActualPromptTokens+e.ActualCompletionTokens)
			}
			if e.UsageSource != ledger.SourceMeasured {
				t.Errorf("usage source = %q, want %q", e.UsageSource, ledger.SourceMeasured)
			}
		}
	}
	if decisions != 1 || settlements != 1 {
		t.Errorf("ledger has %d decision and %d settlement rows, want 1 and 1", decisions, settlements)
	}
}
