package server

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/harsha-moparthy/tpmgate/internal/config"
	"github.com/harsha-moparthy/tpmgate/internal/ledger"
	"github.com/harsha-moparthy/tpmgate/internal/limiter"
	"github.com/harsha-moparthy/tpmgate/internal/metrics"
	"github.com/harsha-moparthy/tpmgate/internal/priors"
	"github.com/harsha-moparthy/tpmgate/internal/tokens"
)

// maxRequestBody bounds what will be read from a client.
//
// Without a bound, a request body is unbounded memory reachable from an
// unauthenticated socket. 8 MiB comfortably exceeds any real chat request (a
// million-token prompt is a few megabytes of text) while keeping the worst case
// finite.
const maxRequestBody = 8 << 20

// Server is the HTTP surface.
type Server struct {
	cfg     *config.Config
	lim     *limiter.Limiter
	priors  *priors.Table
	metrics *metrics.Limiter
	ledger  *ledger.Writer
	log     *slog.Logger

	// queue is the optional waiting room. A nil queue means a request that does
	// not fit is rejected immediately, which is a supported configuration.
	queue Queue

	// upstream proxies admitted requests. Nil means decision-only mode: the server
	// answers with the verdict and makes no upstream call, which is how the limiter
	// is used as a sidecar and how it is tested in isolation.
	upstream Upstream

	// baseCtx outlives any single request. Settlement uses it rather than the
	// request context, because a client disconnect cancels the request context
	// exactly when settlement matters most.
	baseCtx    context.Context
	baseCancel context.CancelFunc

	operatorToken string

	// tenantKeys maps a bearer credential to a tenant id. Built once at
	// construction from the environment so no request path reads the environment.
	tenantKeys map[string]string

	inflight sync.WaitGroup
}

// Queue is the waiting room. It is an interface so the server does not depend on a
// concrete implementation, and so a nil queue is a valid configuration rather than a
// special case threaded through the handler.
type Queue interface {
	// Wait holds the request until it is admitted, its deadline passes, or the
	// queue rejects it outright. The returned Result is the admitting decision when
	// Admitted is true.
	Wait(ctx context.Context, req QueueRequest) (QueueOutcome, error)

	// Depth reports the current total depth, for metrics.
	Depth() int
}

// QueueRequest is what the waiting room needs to know.
type QueueRequest struct {
	Tenant    string
	RequestID string
	Tokens    int64
	Prompt    int64
	Weight    int64
	Limit     limiter.Limit
}

// QueueOutcome is the result of waiting.
type QueueOutcome struct {
	Admitted bool
	Result   limiter.Result
	Waited   time.Duration

	// Reason distinguishes the non-admitted outcomes, which map to different HTTP
	// statuses: a timeout after waiting is not the same as being turned away
	// because the room was full, and neither is the same as a request too large to
	// ever fit.
	Reason QueueReason
}

// QueueReason names why a queued request did not get in.
type QueueReason string

// Queue outcome reasons.
const (
	QueueAdmitted   QueueReason = "admitted"
	QueueTimeout    QueueReason = "timeout"
	QueueFull       QueueReason = "full"
	QueueCancelled  QueueReason = "cancelled"
	QueueInfeasible QueueReason = "infeasible"
	QueueError      QueueReason = "error"
)

// Upstream forwards an admitted request and reports what it cost.
//
// It returns the usage rather than writing it into a shared field, so that the
// handler's settlement path takes the true cost as a value and cannot accidentally
// settle against a stale one.
type Upstream interface {
	Forward(ctx context.Context, w http.ResponseWriter, r *http.Request, body []byte) (Usage, error)
}

// Options configures a Server.
type Options struct {
	Config   *config.Config
	Limiter  *limiter.Limiter
	Priors   *priors.Table
	Metrics  *metrics.Limiter
	Ledger   *ledger.Writer
	Logger   *slog.Logger
	Queue    Queue
	Upstream Upstream

	// OperatorToken guards /metrics and the admin surface. Empty leaves them open,
	// which is the documented default and is called out in the README: this
	// project's metrics carry per-tenant token volume and headroom, which is one
	// customer's commercial data, so a deployment exposing the port beyond its
	// monitoring network must set it.
	OperatorToken string

	// TenantKeys maps a bearer credential to a tenant id.
	TenantKeys map[string]string
}

// New creates a Server.
func New(o Options) (*Server, error) {
	if o.Config == nil {
		return nil, errors.New("server: no config")
	}
	if o.Limiter == nil {
		return nil, errors.New("server: no limiter")
	}
	if o.Logger == nil {
		o.Logger = slog.Default()
	}
	base, cancel := context.WithCancel(context.Background())
	return &Server{
		cfg:           o.Config,
		lim:           o.Limiter,
		priors:        o.Priors,
		metrics:       o.Metrics,
		ledger:        o.Ledger,
		log:           o.Logger,
		queue:         o.Queue,
		upstream:      o.Upstream,
		baseCtx:       base,
		baseCancel:    cancel,
		operatorToken: o.OperatorToken,
		tenantKeys:    o.TenantKeys,
	}, nil
}

// Handler returns the routed HTTP handler.
func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("POST /v1/chat/completions", s.handleChat)
	mux.HandleFunc("GET /healthz", s.handleHealth)
	mux.HandleFunc("GET /metrics", s.handleMetrics)
	mux.HandleFunc("GET /v1/limits/{tenant}", s.handleInspect)
	return mux
}

// Shutdown releases the server's background context, which unblocks any settlement
// still waiting on it.
func (s *Server) Shutdown() {
	// Wait for in-flight settlements before cancelling the base context, or a
	// shutdown would abort exactly the settlements that keep the accounting whole.
	s.inflight.Wait()
	s.baseCancel()
}

// handleHealth is deliberately shallow.
//
// It reports that this process is serving, not that Redis is reachable. A health
// check that fails when Redis is down would make an orchestrator kill and restart
// every limiter node during a Redis outage — replacing a degraded-but-serving fleet
// with no fleet at all, at the worst possible moment. Redis reachability belongs in
// metrics and alerting, which is where an operator can act on it without an
// automated system overreacting.
func (s *Server) handleHealth(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	_, _ = w.Write([]byte(`{"status":"ok"}` + "\n"))
}

// handleMetrics serves the Prometheus exposition, gated when a token is configured.
func (s *Server) handleMetrics(w http.ResponseWriter, r *http.Request) {
	if !s.authorizeOperator(w, r) {
		return
	}
	if s.metrics == nil {
		http.Error(w, "metrics are not enabled", http.StatusNotFound)
		return
	}
	s.metrics.Registry().ServeHTTP(w, r)
}

// handleInspect reports a tenant's current state, for operators.
func (s *Server) handleInspect(w http.ResponseWriter, r *http.Request) {
	if !s.authorizeOperator(w, r) {
		return
	}
	tenant := r.PathValue("tenant")
	if tenant == "" {
		writeError(w, http.StatusBadRequest, APIErrorBody{
			Message: "no tenant in path", Type: ErrTypeBadRequest,
		})
		return
	}
	tier, err := s.cfg.Tier(tenant)
	if err != nil {
		writeError(w, http.StatusNotFound, APIErrorBody{
			Message: err.Error(), Type: ErrTypeBadRequest, Code: "unknown_tenant",
		})
		return
	}
	st, err := s.lim.Inspect(r.Context(), tier.Limit(), tenant)
	if err != nil {
		writeError(w, http.StatusServiceUnavailable, APIErrorBody{
			Message: "could not read limiter state", Type: ErrTypeUnavailable,
		})
		return
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(map[string]any{
		"tenant":           tenant,
		"tier":             tier.Name,
		"limit_tokens":     tier.TokensPerWindow,
		"window":           tier.Window.Std().String(),
		"available_tokens": st.AvailableTokens,
		"reserved_tokens":  st.ReservedTokens,
		"capacity_tokens":  st.CapacityTokens,
		"outstanding":      st.Outstanding,
		"expired":          st.Expired,
		"counters":         st.Counters,
	})
}

// authorizeOperator gates the operator surface.
//
// When no token is configured the surface is open, which is the deliberate default:
// refusing to serve metrics without a token would silently break every existing
// scrape on upgrade. The README states plainly that a deployment exposing this port
// beyond its monitoring network must set one, because these metrics carry per-tenant
// commercial data.
func (s *Server) authorizeOperator(w http.ResponseWriter, r *http.Request) bool {
	if s.operatorToken == "" {
		return true
	}
	if bearer(r) != s.operatorToken {
		// No detail about why. An operator endpoint that distinguishes "wrong
		// token" from "no token" is an oracle for probing.
		writeError(w, http.StatusUnauthorized, APIErrorBody{
			Message: "operator credentials required", Type: ErrTypeAuth,
		})
		return false
	}
	return true
}

// bearer extracts a bearer token.
func bearer(r *http.Request) string {
	h := r.Header.Get("Authorization")
	const prefix = "Bearer "
	if len(h) > len(prefix) && strings.EqualFold(h[:len(prefix)], prefix) {
		return h[len(prefix):]
	}
	return ""
}

// identify resolves the tenant for a request.
//
// A configured key map is consulted first; failing that, the X-Tenant header is
// accepted only when no keys are configured at all. That asymmetry is deliberate: a
// deployment that has configured credentials must not be bypassable by setting a
// header, while a deployment running the limiter as an internal sidecar behind its
// own authentication should not be forced to invent credentials.
func (s *Server) identify(r *http.Request) (string, error) {
	if len(s.tenantKeys) > 0 {
		tok := bearer(r)
		if tok == "" {
			return "", errors.New("missing bearer credential")
		}
		tenant, ok := s.tenantKeys[tok]
		if !ok {
			return "", errors.New("unrecognised credential")
		}
		return tenant, nil
	}
	if t := r.Header.Get("X-Tenant"); t != "" {
		return t, nil
	}
	return "", errors.New("no tenant: set X-Tenant, or configure tenant credentials")
}

// handleChat is the request path.
//
// The shape of this function is dictated by one rule: every admitted request must
// be settled exactly once, on every exit path. The deferred settlement is
// established immediately after admission and before anything that can fail, so
// there is no sequence of returns that skips it.
func (s *Server) handleChat(w http.ResponseWriter, r *http.Request) {
	s.inflight.Add(1)
	defer s.inflight.Done()

	start := time.Now()

	tenant, err := s.identify(r)
	if err != nil {
		writeError(w, http.StatusUnauthorized, APIErrorBody{
			Message: err.Error(), Type: ErrTypeAuth,
		})
		return
	}

	tier, err := s.cfg.Tier(tenant)
	if err != nil {
		// An unknown tenant is a 403 rather than a 500: the request is
		// well-formed, the caller simply is not provisioned.
		writeError(w, http.StatusForbidden, APIErrorBody{
			Message: err.Error(), Type: ErrTypeAuth, Code: "tenant_not_provisioned",
		})
		return
	}
	lim := tier.Limit()

	body, err := io.ReadAll(http.MaxBytesReader(w, r.Body, maxRequestBody))
	if err != nil {
		writeError(w, http.StatusRequestEntityTooLarge, APIErrorBody{
			Message: fmt.Sprintf("request body exceeds the %d byte limit", maxRequestBody),
			Type:    ErrTypeBadRequest,
		})
		return
	}

	var chat tokens.ChatRequest
	if err := json.Unmarshal(body, &chat); err != nil {
		writeError(w, http.StatusBadRequest, APIErrorBody{
			Message: "request body is not valid JSON: " + err.Error(),
			Type:    ErrTypeBadRequest,
		})
		return
	}

	requestID := s.requestID(r)

	// --- the estimate -----------------------------------------------------
	//
	// Prompt tokens are derivable from the text; completion tokens are not, because
	// they do not exist yet. The completion side comes from the client's max_tokens
	// when it set one (a hard ceiling the provider cannot exceed, so pricing the
	// full cap can only over-reserve) and otherwise from a per-tenant prior.
	est := s.estimate(tenant, &chat, tier)
	promptTokens := int64(est.Prompt.TokenCount)
	completionTokens := int64(est.Completion.TokenCount)
	estimate := promptTokens + completionTokens

	req := limiter.Request{
		Tenant:          tenant,
		ID:              requestID,
		EstimatedTokens: estimate,
		PromptTokens:    promptTokens,
	}

	// --- admission --------------------------------------------------------
	res, admitErr := s.lim.Admit(r.Context(), lim, req)

	var unenforced *limiter.UnenforcedError
	var unavailable *limiter.UnavailableError
	switch {
	case admitErr == nil:
		// The ordinary path.
	case errors.As(admitErr, &unenforced):
		// Fail-open: the request proceeds, and the response says the limit was not
		// enforced for it. Collapsing this into a plain admit would make a fail-open
		// admission indistinguishable in logs and metrics from an enforced one.
		s.log.WarnContext(r.Context(), "admitted without enforcement",
			"tenant", tenant, "request_id", requestID, "error", admitErr)
	case errors.As(admitErr, &unavailable):
		s.observeDecision(tenant, metrics.DecisionError, time.Since(start))
		writeError(w, http.StatusServiceUnavailable, APIErrorBody{
			Message:   "the rate limiter is temporarily unavailable; this is not a rate-limit rejection",
			Type:      ErrTypeUnavailable,
			Code:      "limiter_unavailable",
			Retryable: true,
		})
		return
	case errors.Is(admitErr, context.Canceled), errors.Is(admitErr, context.DeadlineExceeded):
		// The client is gone. Nothing was reserved, so there is nothing to settle
		// and no response worth writing.
		return
	default:
		s.observeDecision(tenant, metrics.DecisionError, time.Since(start))
		s.log.ErrorContext(r.Context(), "admission failed",
			"tenant", tenant, "request_id", requestID, "error", admitErr)
		writeError(w, http.StatusInternalServerError, APIErrorBody{
			Message: "internal error", Type: ErrTypeInternal, Retryable: true,
		})
		return
	}

	writeRateLimitHeaders(w, lim, res)
	w.Header().Set(HeaderRequestID, requestID)
	w.Header().Set(HeaderEstimated, strconv.FormatInt(estimate, 10))

	var queueWait time.Duration

	// --- the waiting room -------------------------------------------------
	// A duplicate request id means an earlier attempt with this same idempotency key
	// already holds a reservation. It is handled before the rejection dispatch and is
	// NOT queued, for two separate reasons:
	//
	//   - Queueing it would be pointless. The queue retries admission, and every retry
	//     would come back DecisionDuplicate for as long as the original hold exists, so
	//     the request would occupy a slot until its deadline and then fail.
	//
	//   - It must not settle. The reservation belongs to the in-flight original, and
	//     this handler did not create it — so falling through to the admitted path
	//     would attach a settlement to someone else's hold and release it early, while
	//     the original request is still generating tokens against it. That is a real
	//     over-admission, not merely a confusing response.
	//
	// 409 rather than 429: the client is not over its limit, it sent a request that is
	// already in flight. The correct client behaviour is to wait for the original
	// response or poll for it, not to back off and retry — which is what a 429 would
	// tell it to do.
	if res.Decision == limiter.DecisionDuplicate {
		s.observeDecision(tenant, metrics.DecisionDuplicate, time.Since(start))
		s.recordRejection(tenant, requestID, res, lim, estimate, promptTokens)
		writeError(w, http.StatusConflict, APIErrorBody{
			Message: fmt.Sprintf(
				"a request with idempotency key %q is already in flight and holds a reservation; wait for its response rather than retrying. Use a fresh key for a genuinely different request.",
				requestID),
			Type:            ErrTypeBadRequest,
			Code:            "duplicate_request_in_flight",
			LimitTokens:     lim.TokensPerWindow,
			AvailableTokens: res.AvailableTokens,
			RequestedTokens: estimate,
			Retryable:       false,
		})
		return
	}

	if !res.Decision.Admitted() {
		// An infeasible request is never queued: it can never fit, so waiting would
		// occupy a slot until its deadline while a satisfiable request could have
		// used it.
		if res.Decision == limiter.DecisionInfeasible || s.queue == nil {
			s.observeDecision(tenant, metrics.Decision(res.Decision.String()), time.Since(start))
			s.recordRejection(tenant, requestID, res, lim, estimate, promptTokens)
			status, body := rejectionBody(res.Decision, lim, res, estimate)
			writeError(w, status, body)
			return
		}

		out, qerr := s.queue.Wait(r.Context(), QueueRequest{
			Tenant:    tenant,
			RequestID: requestID,
			Tokens:    estimate,
			Prompt:    promptTokens,
			Weight:    tier.EffectiveWeight(),
			Limit:     lim,
		})
		queueWait = out.Waited
		if out.Waited > 0 {
			w.Header().Set(HeaderQueueWait, strconv.FormatInt(out.Waited.Milliseconds(), 10))
		}
		if qerr != nil && !out.Admitted {
			if errors.Is(qerr, context.Canceled) {
				return
			}
			s.observeDecision(tenant, metrics.DecisionError, time.Since(start))
			writeError(w, http.StatusInternalServerError, APIErrorBody{
				Message: "internal error", Type: ErrTypeInternal, Retryable: true,
			})
			return
		}
		if !out.Admitted {
			s.observeQueueOutcome(tenant, out, time.Since(start))
			s.recordRejection(tenant, requestID, out.Result, lim, estimate, promptTokens)
			status, body := queueRejectionBody(out, lim, estimate)
			writeError(w, status, body)
			return
		}
		res = out.Result
		writeRateLimitHeaders(w, lim, res)
	}

	// --- admitted: settlement is now mandatory ----------------------------
	//
	// Everything from here to the end of the function must settle exactly once. The
	// deferred call below is the guarantee: it releases the whole hold if the real
	// settlement never happens, and it is a no-op if it did.
	rsv := newReservation(
		s.baseCtx, s.lim, lim, tenant, requestID,
		estimate, promptTokens, res, s.ledger,
		func(st limiter.Settlement, err error) {
			s.observeSettlement(tenant, estimate, st, err)
		},
	)
	defer rsv.Settle(nonBillable())

	s.recordAdmission(tenant, requestID, res, lim, estimate, promptTokens, queueWait)
	s.observeDecision(tenant, metrics.DecisionAdmit, time.Since(start))

	// --- decision-only mode -----------------------------------------------
	//
	// With no upstream configured the server reports the verdict and settles at the
	// estimate. That is honest about what it knows: there is no provider to report
	// true usage, so the settlement is explicitly marked as coming from an estimate
	// and the reconciliation will refuse to certify such a row as exact.
	if s.upstream == nil {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_ = json.NewEncoder(w).Encode(map[string]any{
			"decision":         "admit",
			"request_id":       requestID,
			"tenant":           tenant,
			"estimated_tokens": estimate,
			"available_tokens": res.AvailableTokens,
			"limit_tokens":     lim.TokensPerWindow,
			"note":             "decision-only mode: no upstream is configured, so this response reports the admission verdict rather than a completion",
		})
		rsv.Settle(Usage{
			PromptTokens:     promptTokens,
			CompletionTokens: completionTokens,
			Source:           ledger.SourceEstimated,
			Billable:         true,
		})
		return
	}

	// --- forward and settle against the truth -----------------------------
	//
	// The correlation identifiers travel in the context so the upstream can stamp them
	// onto the outbound request. They are the join key between this limiter's ledger and
	// the provider's usage log, and the request id may have been generated here rather
	// than supplied by the client.
	fwdCtx := withCorrelation(r.Context(), requestID, tenant)
	usage, ferr := s.upstream.Forward(fwdCtx, w, r, body)
	switch {
	case ferr == nil:
		rsv.Settle(usage)
	case isClientGone(ferr):
		// The client hung up. The tokens generated before it left were really
		// generated and really cost money, so the settlement is billable with the
		// partial count. Releasing the whole hold instead would let a client
		// generate tokens for free by disconnecting.
		usage.Source = ledger.SourceMeasured
		usage.Billable = usage.Total() > 0
		rsv.Settle(usage)
	default:
		// An upstream failure. Whatever was generated before it failed is still
		// chargeable; if nothing was, the whole hold is released.
		s.log.WarnContext(r.Context(), "upstream failed",
			"tenant", tenant, "request_id", requestID, "error", ferr)
		usage.Billable = usage.Total() > 0
		if usage.Source == "" {
			usage.Source = ledger.SourceMeasured
		}
		rsv.Settle(usage)
	}
}

// estimate produces the pre-flight token estimate, both halves separately.
//
// The two halves are kept separate rather than pre-summed because they fail
// differently and the ledger records both: when a settlement shows a large error,
// knowing which half was wrong is the difference between fixing the tokenizer
// approximation and fixing the completion prior.
//
// HOW max_tokens IS USED, stated precisely, because the intuitive reading is wrong.
// The client's max_tokens IS a hard ceiling the provider cannot exceed, so reserving
// the full cap would be a true upper bound. internal/priors does NOT do that: it
// reserves min(prior, max_tokens). A client that asks for 100,000 tokens but whose
// observed p95 completion is 400 reserves ~400, not 100,000.
//
// That is a deliberate trade and it is worth naming rather than glossing. Reserving
// the full cap would be strictly safer for the accounting, but it would also mean a
// tenant with a 10,000-token limit could hold only one in-flight request while asking
// for a 10,000-token ceiling they never use — so a client that sets a generous
// max_tokens "just in case", which is the common and reasonable habit, would be
// throttled to a fraction of its real capacity. Reserving the prior instead admits
// realistic concurrency and relies on settlement to charge the truth.
//
// The cost is that a request which genuinely runs to its cap is under-reserved, and
// the shortfall is taken out of the tenant's bucket at settlement — driving it into
// debt so subsequent requests are denied until refill clears it. This is exactly the
// bounded (not prevented) over-admission the limiter package documents, and it is
// measured under the adversarial suite rather than assumed small.
//
// internal/priors applies the cap; this function adds the tier ceiling for the
// uncapped case.
func (s *Server) estimate(tenant string, req *tokens.ChatRequest, tier config.Tier) tokens.EstimateRequest {
	if s.priors != nil {
		est := s.priors.EstimateRequest(tenant, req.Model, req)
		// The tier's ceiling applies only when the client set no cap of its own. With
		// a client cap present, priors has already bounded the reserve by it, and
		// applying the tier ceiling on top would lower the estimate further — making
		// the under-reservation worse in exactly the case where the client told us the
		// request could be large.
		if req.EffectiveMaxTokens() == 0 && tier.MaxCompletionTokens > 0 &&
			int64(est.Completion.TokenCount) > tier.MaxCompletionTokens {
			est.Completion.TokenCount = int(tier.MaxCompletionTokens)
		}
		return est
	}
	// No prior table configured. The completion estimate falls back to the client's
	// cap, then the tier ceiling, then a fixed default — in that order, because each
	// is a better-informed bound than the next.
	completion := req.EffectiveMaxTokens()
	if completion == 0 {
		if tier.MaxCompletionTokens > 0 {
			completion = int(tier.MaxCompletionTokens)
		} else {
			completion = fallbackCompletionTokens
		}
	}
	return tokens.EstimateRequest{
		Prompt:     tokens.EstimatePrompt(req, req.Model),
		Completion: tokens.Estimate{TokenCount: completion},
	}
}

// fallbackCompletionTokens is the completion estimate used when there is neither a
// client cap, a tier ceiling, nor a prior table.
//
// It is deliberately generous rather than tight. An estimate that is too low admits
// a request the limit cannot pay for and the error is invisible until the accounting
// is wrong; one that is too high only rejects a request that would have fit, which
// the tenant sees. This value is a last resort — any real deployment configures a
// tier ceiling — and it is named rather than inlined so it cannot be mistaken for a
// measured figure.
const fallbackCompletionTokens = 1024

// requestID resolves the idempotency key.
//
// A client-supplied key is honoured, because the client is the only party that knows
// which retries are the same logical request. Absent one, a fresh id is generated —
// which means retries from a client that does not send a key each take their own
// reservation. That is a real cost and it is the client's to avoid, so the header is
// documented rather than the server trying to infer sameness from the body.
func (s *Server) requestID(r *http.Request) string {
	for _, h := range []string{"Idempotency-Key", "X-Request-Id"} {
		if v := r.Header.Get(h); v != "" {
			// Bound the length: this string becomes a Redis hash field.
			if len(v) > 128 {
				v = v[:128]
			}
			return v
		}
	}
	return newID()
}

// queueRejectionBody maps a queue outcome to an HTTP response.
func queueRejectionBody(out QueueOutcome, lim limiter.Limit, requested int64) (int, APIErrorBody) {
	switch out.Reason {
	case QueueTimeout:
		return http.StatusTooManyRequests, APIErrorBody{
			Message: fmt.Sprintf(
				"waited %s in the admission queue without enough tokens becoming available",
				out.Waited.Round(time.Millisecond)),
			Type:            ErrTypeQueueTimeout,
			Code:            "queue_timeout",
			LimitTokens:     lim.TokensPerWindow,
			AvailableTokens: out.Result.AvailableTokens,
			RequestedTokens: requested,
			RetryAfterMS:    out.Result.RetryAfter.Milliseconds(),
			Retryable:       true,
		}
	case QueueFull:
		return http.StatusServiceUnavailable, APIErrorBody{
			Message:         "the admission queue is full; the limiter is saturated rather than this tenant being over their limit",
			Type:            ErrTypeQueueFull,
			Code:            "queue_full",
			LimitTokens:     lim.TokensPerWindow,
			RequestedTokens: requested,
			Retryable:       true,
		}
	case QueueInfeasible:
		return rejectionBody(limiter.DecisionInfeasible, lim, out.Result, requested)
	default:
		return rejectionBody(limiter.DecisionReject, lim, out.Result, requested)
	}
}

// --- observation helpers -------------------------------------------------
//
// These exist so the handler reads as the request path rather than as an
// instrumentation site, and so that a nil metrics or ledger is handled in one place
// instead of at every call.

func (s *Server) observeDecision(tenant string, d metrics.Decision, took time.Duration) {
	if s.metrics == nil {
		return
	}
	s.metrics.RecordDecision(tenant, d, took)
}

func (s *Server) observeQueueOutcome(tenant string, out QueueOutcome, took time.Duration) {
	if s.metrics == nil {
		return
	}
	var d metrics.Decision
	switch out.Reason {
	case QueueTimeout:
		d = metrics.DecisionQueueTimeout
	case QueueFull:
		d = metrics.DecisionQueueFull
	default:
		d = metrics.DecisionReject
	}
	s.observeDecision(tenant, d, took)
	s.metrics.ObserveQueueWait(tenant, out.Waited)
}

// observeSettlement records the true cost and the estimator's error on this request.
//
// The over- and under-estimate token counts are recorded as separate counters rather
// than one signed total. A signed total near zero is indistinguishable from an
// estimator with no error at all, when it may in fact be one that is wildly wrong in
// both directions and cancelling — and the priors are corrected from these numbers,
// so conflating them would make a bimodal workload look perfectly calibrated.
func (s *Server) observeSettlement(tenant string, estimate int64, st limiter.Settlement, err error) {
	if s.metrics == nil {
		return
	}
	if err != nil {
		s.metrics.RecordRedisError(metrics.OpReconcile, classifyRedisError(err))
		return
	}
	if !st.Settled {
		return
	}
	s.metrics.AddTokens(tenant, metrics.TokensActual, float64(st.ActualTokens))
	if d := st.EstimatorError(); d > 0 {
		s.metrics.AddTokens(tenant, metrics.TokensUnder, float64(d))
	} else if d < 0 {
		s.metrics.AddTokens(tenant, metrics.TokensOver, float64(-d))
	}
	s.metrics.ObserveEstimatorError(float64(estimate), float64(st.ActualTokens))
	s.metrics.SetAvailableTokens(tenant, float64(st.AvailableTokens))
}

func (s *Server) recordAdmission(tenant, id string, res limiter.Result, lim limiter.Limit, estimate, prompt int64, queueWait time.Duration) {
	if s.ledger == nil {
		return
	}
	_ = s.ledger.Append(ledger.Event{
		Kind:            ledger.KindDecision,
		Tenant:          tenant,
		RequestID:       id,
		UnixMicros:      res.ServerTimeMicros,
		Decision:        "admit",
		EstimatedTokens: estimate,
		PromptTokens:    prompt,
		FailedOpen:      res.FailedOpen,
		LimitTokens:     lim.TokensPerWindow,
		WindowMicros:    lim.Window.Microseconds(),
	})
}

func (s *Server) recordRejection(tenant, id string, res limiter.Result, lim limiter.Limit, estimate, prompt int64) {
	if s.ledger == nil {
		return
	}
	decision := res.Decision.String()
	if decision == "unknown" {
		decision = "reject"
	}
	_ = s.ledger.Append(ledger.Event{
		Kind:            ledger.KindDecision,
		Tenant:          tenant,
		RequestID:       id,
		UnixMicros:      res.ServerTimeMicros,
		Decision:        decision,
		EstimatedTokens: estimate,
		PromptTokens:    prompt,
		LimitTokens:     lim.TokensPerWindow,
		WindowMicros:    lim.Window.Microseconds(),
	})
}
