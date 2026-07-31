package mockllm

// The HTTP surface. Two listeners on purpose: the OpenAI-compatible endpoint the
// limiter talks to, and an admin endpoint for fault control and log flushing.
//
// Separate rather than one mux with an /admin prefix, because the whole point of
// the Down fault is that the data plane stops answering. If the kill switch lived
// behind the same listener it would be unreachable exactly when it is needed to
// turn the fault back off.

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/harsha-moparthy/tpmgate/internal/clock"
	"github.com/harsha-moparthy/tpmgate/internal/ledger"
)

// Headers the mock reads.
const (
	// HeaderTenant attributes a request to a tenant in the usage log. Without
	// attribution the log is one undifferentiated pile and the per-tenant accuracy
	// numbers in internal/ledger cannot be computed at all.
	HeaderTenant = "X-Tenant"

	// HeaderRequestID is the join key between this log and the limiter's ledger.
	//
	// The mock generates one when the client omits it, and that generated id can
	// never match a ledger row — which surfaces in the reconciliation as
	// ReasonMissingLedger. That is the correct and honest outcome: a request the
	// limiter did not tag is a request it did not account for, and the report should
	// say so rather than the mock inventing a plausible join.
	HeaderRequestID = "X-Request-Id"
)

// maxRequestBody bounds the request body a mock will read.
//
// 8 MiB is far above any real chat request and small enough that a client that
// streams an endless body cannot exhaust the mock's memory. An unbounded ReadAll
// here would make the instrument the first thing to die under an adversarial load
// test, which would look like the limiter losing requests.
const maxRequestBody = 8 << 20

// Server is a running mock provider.
type Server struct {
	engine *Engine
	faults *FaultStore
	clk    clock.Clock
	log    *usageLog

	// requestSeq numbers auto-generated request ids. Guarded by its own mutex
	// rather than atomic, because it is only touched on the path where the client
	// did not send an id, which is not the measured path.
	seqMu      sync.Mutex
	requestSeq uint64

	mu       sync.Mutex
	ln       net.Listener
	adminLn  net.Listener
	httpSrv  *http.Server
	adminSrv *http.Server
}

// Options configures a Server beyond its Config.
type Options struct {
	// Clock overrides the time source. Only timestamps and latency measurement use
	// it; nothing in the generation path reads a clock, which is what makes the
	// responses deterministic.
	Clock clock.Clock

	// LogWriter overrides the usage-log destination. When set, Config.LogPath is
	// ignored. For tests that want the rows without touching a disk.
	LogWriter io.Writer
}

// NewServer builds a Server. It does not listen; call Start.
func NewServer(cfg *Config, opt Options) (*Server, error) {
	eng, err := NewEngine(cfg)
	if err != nil {
		return nil, err
	}
	s := &Server{
		engine: eng,
		faults: NewFaultStore(cfg.Faults),
		clk:    opt.Clock,
	}
	if s.clk == nil {
		s.clk = clock.Real{}
	}
	switch {
	case opt.LogWriter != nil:
		s.log = newUsageLogWriter(opt.LogWriter)
	case cfg.LogPath != "":
		l, err := newUsageLog(cfg.LogPath)
		if err != nil {
			return nil, err
		}
		s.log = l
	}
	return s, nil
}

// Engine returns the planning engine, so a caller can compute the expected
// response for a request without issuing it.
func (s *Server) Engine() *Engine { return s.engine }

// Faults returns the live fault store.
func (s *Server) Faults() *FaultStore { return s.faults }

// LoggedRows returns the number of usage rows written so far.
func (s *Server) LoggedRows() int64 { return s.log.rows() }

// FlushLog flushes and fsyncs the usage log. See usageLog.flush for why a
// reconciliation that skips this reads a truncated file and reports it as an
// accounting failure.
func (s *Server) FlushLog() error { return s.log.flush() }

// Handler returns the data-plane handler, exposed so tests can mount it on an
// httptest.Server instead of binding a port.
func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/v1/chat/completions", s.handleChat)
	mux.HandleFunc("/v1/models", s.handleModels)
	return mux
}

// AdminHandler returns the control-plane handler.
func (s *Server) AdminHandler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/admin/health", func(w http.ResponseWriter, r *http.Request) {
		// Health reflects the Down fault. A killed provider whose health check
		// still passes stays in rotation, and the outage experiment then measures
		// nothing.
		if s.faults.Load().Down {
			http.Error(w, "down", http.StatusServiceUnavailable)
			return
		}
		_, _ = io.WriteString(w, "ok\n")
	})
	mux.HandleFunc("/admin/fault", s.handleFault)
	mux.HandleFunc("/admin/flush", func(w http.ResponseWriter, r *http.Request) {
		if err := s.FlushLog(); err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{"rows": s.LoggedRows()})
	})
	mux.HandleFunc("/admin/config", func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, http.StatusOK, s.engine.Config())
	})
	return mux
}

// Start binds both listeners and serves in the background. It returns once the
// data-plane listener is accepting, so a caller can send traffic immediately
// without racing startup.
func (s *Server) Start() error {
	cfg := s.engine.Config()
	ln, err := net.Listen("tcp", cfg.Listen)
	if err != nil {
		return fmt.Errorf("mockllm: listen %q: %w", cfg.Listen, err)
	}
	s.mu.Lock()
	s.ln = ln
	s.httpSrv = &http.Server{Handler: s.Handler()}
	s.mu.Unlock()
	go func() { _ = s.httpSrv.Serve(ln) }()

	if cfg.AdminListen != "" {
		aln, err := net.Listen("tcp", cfg.AdminListen)
		if err != nil {
			_ = ln.Close()
			return fmt.Errorf("mockllm: admin listen %q: %w", cfg.AdminListen, err)
		}
		s.mu.Lock()
		s.adminLn = aln
		s.adminSrv = &http.Server{Handler: s.AdminHandler()}
		s.mu.Unlock()
		go func() { _ = s.adminSrv.Serve(aln) }()
	}
	return nil
}

// Addr returns the data-plane address, resolved when Listen was ":0".
func (s *Server) Addr() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.ln != nil {
		return s.ln.Addr().String()
	}
	return s.engine.Config().Listen
}

// AdminAddr returns the admin address.
func (s *Server) AdminAddr() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.adminLn != nil {
		return s.adminLn.Addr().String()
	}
	return s.engine.Config().AdminListen
}

// Shutdown stops both servers and closes the usage log.
//
// The log is closed AFTER the servers, and that order matters: closing it first
// would drop the usage rows of the requests still draining, which a reconciliation
// would read as provider work that nobody accounted for.
func (s *Server) Shutdown(ctx context.Context) error {
	s.mu.Lock()
	main, admin := s.httpSrv, s.adminSrv
	s.mu.Unlock()
	var err error
	if main != nil {
		err = main.Shutdown(ctx)
	}
	if admin != nil {
		_ = admin.Shutdown(ctx)
	}
	if cerr := s.log.close(); err == nil {
		err = cerr
	}
	return err
}

// Close closes the usage log without a listener, for a Server used only through
// Handler().
func (s *Server) Close() error { return s.log.close() }

// modelEntry is one row of /v1/models.
type modelEntry struct {
	ID     string `json:"id"`
	Object string `json:"object"`
}

func (s *Server) handleModels(w http.ResponseWriter, _ *http.Request) {
	cfg := s.engine.Config()
	list := make([]modelEntry, 0, len(cfg.Models))
	for name := range cfg.Models {
		list = append(list, modelEntry{ID: name, Object: "model"})
	}
	// Sorted, because Go randomises map iteration deliberately and an endpoint
	// whose output order changes between identical calls cannot be diffed.
	sort.Slice(list, func(i, j int) bool { return list[i].ID < list[j].ID })
	writeJSON(w, http.StatusOK, map[string]any{"object": "list", "data": list})
}

func (s *Server) handleFault(w http.ResponseWriter, r *http.Request) {
	switch r.Method {
	case http.MethodGet:
		writeJSON(w, http.StatusOK, s.faults.Load())
		return
	case http.MethodPost:
	default:
		http.Error(w, "GET or POST only", http.StatusMethodNotAllowed)
		return
	}
	// Query params for quick per-field toggling from a shell, a JSON body for a
	// wholesale replacement. Both exist because a benchmark script wants the first
	// and a reproducible experiment wants the second.
	if r.URL.RawQuery != "" {
		applied := 0
		for k, vs := range r.URL.Query() {
			if len(vs) == 0 {
				continue
			}
			if err := s.faults.Set(k, vs[0]); err != nil {
				http.Error(w, err.Error(), http.StatusBadRequest)
				return
			}
			applied++
		}
		writeJSON(w, http.StatusOK, map[string]any{"applied": applied, "faults": s.faults.Load()})
		return
	}
	var f Faults
	if err := json.NewDecoder(io.LimitReader(r.Body, 1<<20)).Decode(&f); err != nil {
		http.Error(w, "invalid fault body: "+err.Error(), http.StatusBadRequest)
		return
	}
	s.faults.Replace(f)
	writeJSON(w, http.StatusOK, map[string]any{"faults": s.faults.Load()})
}

// handleChat serves POST /v1/chat/completions.
func (s *Server) handleChat(w http.ResponseWriter, r *http.Request) {
	start := s.clk.Now()
	faults := s.faults.Load()

	if r.Method != http.MethodPost {
		writeErr(w, http.StatusMethodNotAllowed, "invalid_request_error", "POST only")
		return
	}

	// A dead provider resets the connection rather than replying. net/http has no
	// clean "reset", so hijacking and closing the raw conn is the faithful way to
	// produce the connection error a real outage gives. A 503 would be a different
	// fault: the limiter can read a status code, and a transport error is the case
	// where it cannot.
	if faults.Down {
		if hj, ok := w.(http.Hijacker); ok {
			if conn, _, err := hj.Hijack(); err == nil {
				_ = conn.Close()
				return
			}
		}
		writeErr(w, http.StatusServiceUnavailable, "upstream_error", "provider down")
		return
	}

	body, err := io.ReadAll(io.LimitReader(r.Body, maxRequestBody))
	if err != nil {
		writeErr(w, http.StatusBadRequest, "invalid_request_error", "cannot read body")
		return
	}
	var req ChatRequest
	if err := json.Unmarshal(body, &req); err != nil {
		writeErr(w, http.StatusBadRequest, "invalid_request_error", "invalid JSON: "+err.Error())
		return
	}

	plan, err := s.engine.Plan(&req)
	if err != nil {
		if errors.Is(err, ErrUnknownModel) {
			writeErr(w, http.StatusNotFound, "invalid_request_error", err.Error())
			return
		}
		writeErr(w, http.StatusInternalServerError, "server_error", err.Error())
		return
	}

	tenant := s.tenantOf(r)
	requestID := s.requestIDOf(r, plan)

	// Injected errors are selected from the request seed, so a run with an error
	// rate fails the same requests every time. An error costs the tenant nothing,
	// and NO usage row is written: a row with zero tokens would appear in the
	// reconciliation as a provider record the limiter has no settlement for, which
	// reads as an accounting bug rather than as a request that never ran.
	if status, fail := faults.fails(plan.Seed); fail {
		if faults.RetryAfterSeconds > 0 {
			w.Header().Set("Retry-After", fmt.Sprint(faults.RetryAfterSeconds))
		}
		msg := faults.StatusBody
		if msg == "" {
			msg = http.StatusText(status)
		}
		writeErr(w, status, "upstream_error", msg)
		return
	}

	// A provider that accepted the connection and then went away. Bounded by the
	// request context so a cancelled client does not leave the goroutine parked.
	if faults.HangMillis > 0 {
		if !sleepCtx(r.Context(), time.Duration(faults.HangMillis)*time.Millisecond) {
			return
		}
	}

	latency := time.Duration(faults.AddedLatencyMillis) * time.Millisecond
	if faults.TailLatencyMillis > 0 && unit(mix(plan.Seed, saltFault+1)) < faults.TailLatencyRate {
		latency += time.Duration(faults.TailLatencyMillis) * time.Millisecond
	}

	if req.Stream {
		s.serveStream(w, r, &req, plan, faults, tenant, requestID, latency, start)
		return
	}
	s.serveNonStream(w, r, &req, plan, tenant, requestID, latency, start)
}

// tenantOf identifies the tenant a request belongs to.
//
// The header wins over the bearer token because it is what the limiter in front of
// this mock actually sets; the token is a fallback for a client talking to the mock
// directly, where the only tenant-shaped string available is the fake API key. An
// unattributed request gets Config.DefaultTenant rather than the empty string:
// empty silently aggregates every unattributed request into one bucket, and a
// per-tenant accuracy number computed over that bucket looks fine and means
// nothing.
func (s *Server) tenantOf(r *http.Request) string {
	def := s.engine.Config().DefaultTenant
	if v := r.Header.Get(HeaderTenant); strings.TrimSpace(v) != "" {
		return clampTenant(v, def)
	}
	auth := r.Header.Get("Authorization")
	if lower := strings.ToLower(auth); strings.HasPrefix(lower, "bearer ") {
		tok := strings.TrimSpace(auth[len("bearer "):])
		// A key of the form "sk-<tenant>-<secret>" carries the tenant in its second
		// field, which is the convention the benchmark uses. Anything else is used
		// whole. Nothing here authenticates: a mock that validated keys would fail
		// requests for a reason unrelated to what is being measured.
		if strings.HasPrefix(tok, "sk-") {
			parts := strings.Split(tok, "-")
			if len(parts) >= 3 && parts[1] != "" {
				return clampTenant(parts[1], def)
			}
		}
		return clampTenant(tok, def)
	}
	return def
}

// requestIDOf returns the join key for this request's usage row.
func (s *Server) requestIDOf(r *http.Request, plan *Plan) string {
	if v := strings.TrimSpace(r.Header.Get(HeaderRequestID)); v != "" {
		if len(v) > maxTenantLen {
			v = v[:maxTenantLen]
		}
		return v
	}
	// No client id. A monotone counter is mixed in rather than using the seed
	// alone, because the seed is by design identical for identical requests and a
	// log with duplicate ids cannot be reconciled — internal/ledger reports
	// provider-side duplicates as a fault in the instrument, correctly.
	s.seqMu.Lock()
	s.requestSeq++
	seq := s.requestSeq
	s.seqMu.Unlock()
	return fmt.Sprintf("mock-%x-%d", plan.Seed, seq)
}

func (s *Server) serveNonStream(w http.ResponseWriter, r *http.Request, req *ChatRequest, plan *Plan, tenant, requestID string, latency time.Duration, start time.Time) {
	ttfb := time.Duration(s.modelOf(plan).TTFBMillis) * time.Millisecond
	// A non-streamed response is not free of the decode phase: the client waits
	// for every token. Charging TTFB plus inter-token time for the whole completion
	// is what makes a non-streaming request's duration comparable to a streaming
	// one's, and a limiter's hold TTL has to survive both.
	perTok := time.Duration(s.modelOf(plan).InterTokenMillis) * time.Millisecond * time.Duration(len(plan.Deltas))
	if !sleepCtx(r.Context(), latency+ttfb+perTok) {
		// Client gave up while waiting. The tokens were generated, so they are
		// logged as aborted — the provider had already spent them.
		s.logUsage(tenant, requestID, plan, plan.CompletionTokens, true, start)
		return
	}

	text := plan.Text()
	finish := plan.FinishReason
	resp := ChatResponse{
		ID:      "chatcmpl-" + requestID,
		Object:  ObjectChatCompletion,
		Created: start.Unix(),
		Model:   plan.Model,
		Choices: []Choice{{
			Index:        0,
			Message:      &Message{Role: "assistant", Content: NewTextContent(text)},
			FinishReason: &finish,
		}},
		Usage: plan.Usage(),
	}
	s.logUsage(tenant, requestID, plan, plan.CompletionTokens, false, start)
	writeJSON(w, http.StatusOK, resp)
}

func (s *Server) serveStream(w http.ResponseWriter, r *http.Request, req *ChatRequest, plan *Plan, faults Faults, tenant, requestID string, latency time.Duration, start time.Time) {
	enc, ok := newSSEWriter(w)
	if !ok {
		writeErr(w, http.StatusInternalServerError, "server_error", "streaming unsupported by this writer")
		return
	}
	mc := s.modelOf(plan)
	writeHeaders(w.Header())
	w.WriteHeader(http.StatusOK)

	id := "chatcmpl-" + requestID
	created := start.Unix()
	ctx := r.Context()

	if !sleepCtx(ctx, latency+time.Duration(mc.TTFBMillis)*time.Millisecond) {
		// The client left before the first token. Nothing was generated as far as
		// the wire is concerned, but the plan was already decided and a real
		// provider would have been prefilling — so the prompt was paid for. Logged
		// with zero completion tokens and aborted=true, which is the honest reading:
		// the prompt cost was incurred, the completion was not.
		s.logUsage(tenant, requestID, plan, 0, true, start)
		return
	}

	if faults.MalformedSSE {
		_ = enc.writeRaw("this is not a valid sse frame\n\n")
		s.logUsage(tenant, requestID, plan, 0, true, start)
		return
	}

	// The opening frame carries the role and no content, exactly as OpenAI's does.
	// A client that counted frames rather than content deltas would over-count the
	// completion by one because of it, which is why the abort accounting below
	// counts content frames explicitly rather than reading enc.frames.
	if err := enc.writeData(marshalChunk(id, plan.Model, created, &Delta{Role: "assistant"}, nil, nil)); err != nil {
		s.logUsage(tenant, requestID, plan, 0, true, start)
		return
	}

	// Hidden reasoning tokens are generated before the visible text and are never
	// streamed — which is exactly what makes them dangerous for a limiter that
	// reserves from what it can see. Their time cost is charged here so that a
	// reasoning model's TTFB-to-first-visible-token is realistically long.
	if plan.ReasoningTokens > 0 && mc.InterTokenMillis > 0 {
		if !sleepCtx(ctx, time.Duration(mc.InterTokenMillis)*time.Millisecond*time.Duration(plan.ReasoningTokens)) {
			// Aborted during thinking: the reasoning tokens were produced and are
			// billed, the visible ones were not.
			s.logUsage(tenant, requestID, plan, plan.ReasoningTokens, true, start)
			return
		}
	}

	emitted := 0
	for i, tok := range plan.Deltas {
		if faults.MidStreamAbortAfter > 0 && emitted >= faults.MidStreamAbortAfter {
			if faults.MidStreamStallMillis > 0 {
				// Stall instead of aborting: the connection stays open with no
				// further frames, so a client's read deadline is what ends it.
				sleepCtx(ctx, time.Duration(faults.MidStreamStallMillis)*time.Millisecond)
			}
			// Abort: return with no finish frame and no [DONE]. The tokens already
			// emitted really were produced and really cost the tenant, so they are
			// logged with aborted=true. Logging nothing here would make the
			// limiter's correct decision to charge for partial output look like an
			// over-charge in the reconciliation.
			s.logUsage(tenant, requestID, plan, plan.ReasoningTokens+emitted, true, start)
			return
		}
		if faults.MalformedJSON && i == len(plan.Deltas)/2 {
			_ = enc.writeData([]byte("{not valid json"))
		}
		content := tok
		if err := enc.writeData(marshalChunk(id, plan.Model, created, &Delta{Content: &content}, nil, nil)); err != nil {
			// The reader left. A provider stops spending when nobody is listening,
			// so the partial count is what is charged.
			s.logUsage(tenant, requestID, plan, plan.ReasoningTokens+emitted, true, start)
			return
		}
		emitted++
		if mc.InterTokenMillis > 0 {
			if !sleepCtx(ctx, time.Duration(mc.InterTokenMillis)*time.Millisecond) {
				s.logUsage(tenant, requestID, plan, plan.ReasoningTokens+emitted, true, start)
				return
			}
		}
	}

	// Terminal frame: empty delta plus finish_reason, which is the frame a client
	// keys "the model is done, and why" off.
	finish := plan.FinishReason
	if err := enc.writeData(marshalChunk(id, plan.Model, created, &Delta{}, &finish, nil)); err != nil {
		s.logUsage(tenant, requestID, plan, plan.ReasoningTokens+emitted, true, start)
		return
	}

	// The usage frame. Withheld unless asked for, matching OpenAI — see
	// Config.AlwaysStreamUsage for why the default is the inconvenient one.
	if (req.WantsUsage() || s.engine.Config().AlwaysStreamUsage) && !faults.OmitUsageFrame {
		_ = enc.writeData(marshalChunk(id, plan.Model, created, nil, nil, plan.Usage()))
	}
	_ = enc.writeDone()

	// The full count, logged after the stream completed cleanly. emitted equals
	// len(plan.Deltas) here, and the visible-plus-reasoning sum equals
	// plan.CompletionTokens; TestStreamedTokenCountMatchesUsage asserts the identity
	// rather than trusting it.
	s.logUsage(tenant, requestID, plan, plan.ReasoningTokens+emitted, false, start)
}

// logUsage writes the provider-side usage row.
//
// completionTokens is passed explicitly rather than read from the plan because the
// abort paths charge a partial count, and that is the whole reason the row has an
// aborted flag. The prompt count is always the full plan count: a provider that
// prefilled the prompt has spent it regardless of how the completion ended.
func (s *Server) logUsage(tenant, requestID string, plan *Plan, completionTokens int, aborted bool, start time.Time) {
	if completionTokens < 0 {
		completionTokens = 0
	}
	_ = s.log.append(ledger.ProviderRecord{
		Tenant:           tenant,
		RequestID:        requestID,
		UnixMicros:       start.UnixMicro(),
		PromptTokens:     int64(plan.PromptTokens),
		CompletionTokens: int64(completionTokens),
		Truncated:        plan.Truncated,
		Aborted:          aborted,
	})
}

func (s *Server) modelOf(plan *Plan) *ModelConfig {
	if mc, ok := s.engine.Config().Models[plan.Model]; ok {
		return mc
	}
	// Unreachable: Plan resolved the name against the same map. A zero config is
	// returned rather than panicking, because a mock that crashes takes the whole
	// benchmark with it.
	return &ModelConfig{}
}

// marshalChunk renders one streaming frame.
//
// Errors are dropped because the only way json.Marshal fails on these types is a
// NaN or an unsupported type, neither of which any field here can hold. Returning
// an error the caller could only log would add a branch to the hot path for a case
// that cannot occur.
func marshalChunk(id, model string, created int64, delta *Delta, finish *string, usage *Usage) []byte {
	chunk := ChatChunk{
		ID:      id,
		Object:  ObjectChatChunk,
		Created: created,
		Model:   model,
		Choices: []Choice{},
		Usage:   usage,
	}
	if delta != nil {
		chunk.Choices = append(chunk.Choices, Choice{Index: 0, Delta: delta, FinishReason: finish})
	}
	b, _ := json.Marshal(chunk)
	return b
}

// sleepCtx sleeps for d, returning false if ctx was cancelled first.
//
// Every artificial delay in this package goes through here. A bare time.Sleep
// would keep a goroutine parked for the full duration after the client hung up,
// and under a benchmark that abandons slow requests that is thousands of goroutines
// holding sleep timers — the mock's own memory growth would then be measured as
// the limiter leaking.
func sleepCtx(ctx context.Context, d time.Duration) bool {
	if d <= 0 {
		return ctx.Err() == nil
	}
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-t.C:
		return true
	case <-ctx.Done():
		return false
	}
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func writeErr(w http.ResponseWriter, status int, typ, msg string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(map[string]any{
		"error": map[string]any{"type": typ, "message": msg},
	})
}
