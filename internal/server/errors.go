// Package server is the HTTP surface: it turns a request into an admission
// decision, holds it in the waiting room if that helps, and settles the
// reservation when the response finishes.
//
// THE RULE THIS PACKAGE EXISTS TO ENFORCE. Every admitted request must be settled
// exactly once, on every exit path — success, upstream error, client disconnect,
// panic. A settlement that only happens on the happy path is a capacity leak on
// every error, and because the leaked hold is reclaimed silently by the sweep
// minutes later, the symptom is a tenant intermittently limited below their
// configured rate with nothing in the logs to explain it. So settlement lives in a
// deferred call established immediately after admission, and the deferred call is
// written so that running twice is harmless (the limiter's settle is idempotent by
// design, which is what makes that safe).
//
// WHY THE RESPONSE HEADERS ARE WHAT THEY ARE. A rejection carries the numbers a
// client needs to act on: the limit, what remains, and when enough will have
// refilled. "Rate limit exceeded" with no numbers forces the caller to guess, and
// a guessing caller either retries too early — adding load to a system already at
// its limit — or too late, wasting capacity. The header names follow the
// convention the AI APIs this project imitates have converged on
// (x-ratelimit-*), because a client library that already speaks to OpenAI or
// Anthropic should not need new code to read these.
package server

import (
	"encoding/json"
	"fmt"
	"net/http"
	"strconv"
	"time"

	"github.com/harsha-moparthy/tpmgate/internal/limiter"
)

// APIError is the error envelope.
//
// It mirrors OpenAI's error shape, because the clients calling this limiter are
// the clients that already call those APIs, and an error body they cannot parse is
// an error they will surface to a user as "unknown error". The `type` and `code`
// fields are the machine-actionable parts; `message` is for a human reading a log.
type APIError struct {
	Err APIErrorBody `json:"error"`
}

// APIErrorBody is the inner error object.
type APIErrorBody struct {
	Message string `json:"message"`
	Type    string `json:"type"`
	Code    string `json:"code,omitempty"`
	Param   string `json:"param,omitempty"`

	// The fields below are this limiter's addition to the conventional envelope,
	// and they exist because a rate-limit error without them is not actionable.
	// An agent client in particular cannot read prose: it needs to know how long
	// to wait as a number, and whether waiting will help at all.
	LimitTokens     int64 `json:"limit_tokens,omitempty"`
	AvailableTokens int64 `json:"available_tokens,omitempty"`
	RequestedTokens int64 `json:"requested_tokens,omitempty"`
	RetryAfterMS    int64 `json:"retry_after_ms,omitempty"`

	// Retryable states explicitly whether retrying can ever succeed. This is the
	// field that distinguishes "you are over your limit, wait" from "this request
	// is larger than your entire capacity and will never fit" — opposite
	// instructions that a naive limiter reports identically, leaving the client to
	// retry forever against a request that cannot be satisfied.
	Retryable bool `json:"retryable"`
}

// Error type constants. These are the closed set a client may switch on.
const (
	// ErrTypeRateLimit is the ordinary "no tokens right now" rejection: a 429 that
	// a retry after RetryAfterMS can satisfy.
	ErrTypeRateLimit = "rate_limit_error"

	// ErrTypeInfeasible is a request larger than the tenant's whole capacity. It
	// is a 400, not a 429, because it is a property of the request rather than of
	// current load — no amount of waiting changes it, and answering 429 would
	// invite an infinite retry loop.
	ErrTypeInfeasible = "invalid_request_error"

	// ErrTypeQueueTimeout means the request waited in the admission queue and its
	// time ran out. Distinct from a plain rate-limit rejection because the client
	// already paid the wait, which is information worth having when tuning a
	// timeout.
	ErrTypeQueueTimeout = "rate_limit_timeout_error"

	// ErrTypeQueueFull means the waiting room was at capacity. It is reported
	// separately from a rate-limit rejection because the remedy is different: the
	// tenant is not necessarily over their limit, the limiter is saturated.
	ErrTypeQueueFull = "overloaded_error"

	// ErrTypeUnavailable means the limiter could not reach Redis and the policy is
	// fail-closed. A 503, not a 429: the client is not over their limit, the
	// limiter is broken, and telling them otherwise sends them into a backoff loop
	// for a problem that is not theirs.
	ErrTypeUnavailable = "service_unavailable_error"

	// ErrTypeBadRequest covers a malformed request body or missing tenant.
	ErrTypeBadRequest = "invalid_request_error"

	// ErrTypeAuth is a missing or unrecognised credential.
	ErrTypeAuth = "authentication_error"

	// ErrTypeInternal is a bug. It deliberately carries no detail to the client:
	// an internal error message is a disclosure risk and is useless to the caller
	// anyway. The detail goes to the log.
	ErrTypeInternal = "api_error"
)

// Header names.
//
// The x-ratelimit-* family follows the de facto convention of the APIs this
// limiter fronts, so an existing client library reads them without changes. The
// tpmgate-specific headers are namespaced so they cannot collide with a header a
// proxy in front of this one might set.
const (
	HeaderLimitTokens     = "X-RateLimit-Limit-Tokens"
	HeaderRemainingTokens = "X-RateLimit-Remaining-Tokens"
	HeaderResetTokens     = "X-RateLimit-Reset-Tokens"
	HeaderRetryAfter      = "Retry-After"

	HeaderDecision   = "X-Tpmgate-Decision"
	HeaderRequestID  = "X-Tpmgate-Request-Id"
	HeaderEstimated  = "X-Tpmgate-Estimated-Tokens"
	HeaderActual     = "X-Tpmgate-Actual-Tokens"
	HeaderQueueWait  = "X-Tpmgate-Queue-Wait-Ms"
	HeaderUnenforced = "X-Tpmgate-Unenforced"
)

// writeRateLimitHeaders stamps the limit state onto a response.
//
// These go on every response, not only rejections. A client that can see its
// remaining headroom on successful responses can pace itself and never hit a 429;
// one that only learns its position when rejected can only react after the fact.
// That is the entire argument for the convention these headers follow.
func writeRateLimitHeaders(w http.ResponseWriter, lim limiter.Limit, res limiter.Result) {
	h := w.Header()
	h.Set(HeaderLimitTokens, strconv.FormatInt(lim.TokensPerWindow, 10))

	// A negative available balance is real — it means the tenant is in debt after
	// an under-estimated request settled — but it is reported to the client as 0.
	// A negative "remaining" would break every client library that parses this as
	// an unsigned count, and "you have less than nothing" is not information a
	// client can act on differently from "you have nothing".
	remaining := res.AvailableTokens
	if remaining < 0 {
		remaining = 0
	}
	h.Set(HeaderRemainingTokens, strconv.FormatInt(remaining, 10))

	if res.RetryAfter > 0 {
		h.Set(HeaderResetTokens, formatSeconds(res.RetryAfter))
	}
	h.Set(HeaderDecision, res.Decision.String())
	if res.FailedOpen {
		// The client is told the request was not enforced. This is unusual — most
		// limiters hide it — and it is deliberate: a caller building on this
		// limiter's guarantees deserves to know when the guarantee did not apply.
		h.Set(HeaderUnenforced, "1")
	}
}

// formatSeconds renders a duration as a decimal count of seconds, rounded up.
//
// Rounded up, always: a client that obeys a rounded-down value arrives before the
// tokens have refilled and is rejected again, which turns one rejection into two
// and looks to them like the limiter lying about its own retry advice.
func formatSeconds(d time.Duration) string {
	if d <= 0 {
		return "0"
	}
	secs := (d + time.Second - 1) / time.Second
	return strconv.FormatInt(int64(secs), 10)
}

// writeError sends an error envelope.
//
// The Retry-After header is set only for statuses where it is meaningful, and its
// value agrees with the body's retry_after_ms. Two different retry hints in one
// response is a bug a client discovers at the worst moment, so they are written
// from one value here rather than assembled independently by each call site.
func writeError(w http.ResponseWriter, status int, body APIErrorBody) {
	h := w.Header()
	h.Set("Content-Type", "application/json; charset=utf-8")
	// Nothing in an error envelope should be cached: a cached 429 would keep
	// rejecting a client whose headroom has since refilled.
	h.Set("Cache-Control", "no-store")
	if body.RetryAfterMS > 0 && (status == http.StatusTooManyRequests || status == http.StatusServiceUnavailable) {
		h.Set(HeaderRetryAfter, formatSeconds(time.Duration(body.RetryAfterMS)*time.Millisecond))
	}
	w.WriteHeader(status)
	// The encode error is deliberately ignored: the header and status are already
	// written, so there is nothing left to tell the client, and the only remaining
	// cause is a closed connection which is not this handler's problem to report.
	_ = json.NewEncoder(w).Encode(APIError{Err: body})
}

// rejectionBody builds the error body for a limiter decision.
//
// One function rather than a branch at each call site, so that the mapping from
// decision to HTTP status is defined in exactly one place. That mapping is a
// contract clients build retry logic on, and having it in two places is how a 429
// and a 400 get returned for the same condition depending on which path served it.
func rejectionBody(d limiter.Decision, lim limiter.Limit, res limiter.Result, requested int64) (int, APIErrorBody) {
	switch d {
	case limiter.DecisionInfeasible:
		return http.StatusBadRequest, APIErrorBody{
			Message: fmt.Sprintf(
				"request needs an estimated %d tokens, which exceeds this tenant's entire capacity of %d tokens; it can never be admitted and retrying will not help. Reduce the prompt size or set a smaller max_tokens.",
				requested, lim.Capacity()),
			Type:            ErrTypeInfeasible,
			Code:            "request_exceeds_capacity",
			LimitTokens:     lim.TokensPerWindow,
			AvailableTokens: res.AvailableTokens,
			RequestedTokens: requested,
			Retryable:       false,
		}
	case limiter.DecisionReject:
		return http.StatusTooManyRequests, APIErrorBody{
			Message: fmt.Sprintf(
				"token rate limit exceeded: %d tokens available, %d needed. Retry in %s.",
				maxInt64(res.AvailableTokens, 0), requested, res.RetryAfter.Round(time.Millisecond)),
			Type:            ErrTypeRateLimit,
			Code:            "tokens_exhausted",
			LimitTokens:     lim.TokensPerWindow,
			AvailableTokens: res.AvailableTokens,
			RequestedTokens: requested,
			RetryAfterMS:    res.RetryAfter.Milliseconds(),
			Retryable:       true,
		}
	default:
		// Any other decision reaching here is a bug in the caller's dispatch, not
		// a client error. It is reported as an internal error rather than being
		// silently coerced into a 429, because a decision this code does not
		// understand must not be presented to a client as a definite verdict.
		return http.StatusInternalServerError, APIErrorBody{
			Message:   "internal error",
			Type:      ErrTypeInternal,
			Code:      "unexpected_decision",
			Retryable: true,
		}
	}
}

func maxInt64(a, b int64) int64 {
	if a > b {
		return a
	}
	return b
}
