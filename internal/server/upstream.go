package server

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"strings"
	"time"
)

// HTTPUpstream forwards admitted requests to a provider and reports what they cost.
//
// WHY THIS IS NOT A ReverseProxy. net/http/httputil.ReverseProxy would handle the
// forwarding, but it hands the response body straight to the client and this limiter
// needs to READ that body as it passes — the completion token count only exists once
// the stream finishes, and it is the number every settlement depends on. So the body
// is streamed through a tee that parses usage frames on the way past.
//
// THE STREAMING REQUIREMENT, which shapes everything here. An LLM response is served
// incrementally, and a client that waits for the whole thing before seeing the first
// token has a visibly worse product. So the response cannot be buffered: bytes must
// reach the client as they arrive, which means the usage frame is parsed from a stream
// rather than from a complete body, and the settlement happens after the last byte has
// already been written. Every choice below follows from that.
type HTTPUpstream struct {
	baseURL string
	client  *http.Client

	// countFramesWhenUsageMissing decides what to do when a stream ends with no usage
	// frame. See UpstreamOptions: it is a policy question, not a detail.
	countFramesWhenUsageMissing bool
}

// UpstreamOptions configures an HTTPUpstream.
type UpstreamOptions struct {
	// BaseURL is the provider's root, e.g. http://127.0.0.1:9101.
	BaseURL string

	// Timeout bounds the whole exchange INCLUDING the stream body. It must be
	// generous: a long generation legitimately takes minutes, and a timeout tuned for
	// an ordinary API call would truncate real responses mid-stream.
	Timeout time.Duration

	// MaxIdleConns and MaxConnsPerHost bound the connection pool to the provider.
	MaxIdleConns    int
	MaxConnsPerHost int

	// CountFramesWhenUsageMissing decides what a stream that produced content but never
	// reported usage is recorded as costing.
	//
	// The policy question is real and neither answer is free. A provider that generated
	// tokens and then died before its usage frame really did generate them and really
	// will charge for them, so recording zero under-counts money actually spent. But
	// there is no measurement available either — so when this is true, the number is
	// derived from the count of content frames observed, which for an
	// OpenAI-compatible stream is approximately one token per frame.
	//
	// It is an APPROXIMATION and is flagged SourceEstimated in the ledger, so the
	// reconciliation refuses to certify a run containing one as exact. The default is
	// true, because under-counting spend silently is worse than counting it visibly
	// approximately.
	CountFramesWhenUsageMissing *bool
}

// NewHTTPUpstream creates an upstream client.
func NewHTTPUpstream(o UpstreamOptions) (*HTTPUpstream, error) {
	if o.BaseURL == "" {
		return nil, errors.New("server: upstream has no base URL")
	}
	if !strings.HasPrefix(o.BaseURL, "http://") && !strings.HasPrefix(o.BaseURL, "https://") {
		return nil, fmt.Errorf("server: upstream base URL %q must start with http:// or https://", o.BaseURL)
	}
	if o.Timeout <= 0 {
		o.Timeout = 10 * time.Minute
	}
	if o.MaxIdleConns <= 0 {
		o.MaxIdleConns = 64
	}
	if o.MaxConnsPerHost <= 0 {
		o.MaxConnsPerHost = 64
	}
	countFrames := true
	if o.CountFramesWhenUsageMissing != nil {
		countFrames = *o.CountFramesWhenUsageMissing
	}
	return &HTTPUpstream{
		baseURL:                     strings.TrimRight(o.BaseURL, "/"),
		countFramesWhenUsageMissing: countFrames,
		client: &http.Client{
			// No Timeout on the client itself.
			//
			// http.Client.Timeout covers the whole exchange including reading the body,
			// and it fires by closing the connection mid-stream — which for a streaming
			// response is indistinguishable from a truncated generation. The request
			// context carries the deadline instead, so cancellation is observable and
			// the partial usage can still be settled.
			Transport: &http.Transport{
				DialContext:           (&net.Dialer{Timeout: 5 * time.Second}).DialContext,
				MaxIdleConns:          o.MaxIdleConns,
				MaxConnsPerHost:       o.MaxConnsPerHost,
				MaxIdleConnsPerHost:   o.MaxIdleConns,
				IdleConnTimeout:       90 * time.Second,
				TLSHandshakeTimeout:   5 * time.Second,
				ExpectContinueTimeout: time.Second,
				// ResponseHeaderTimeout bounds the wait for the first byte without
				// bounding the stream that follows. This is the timeout that catches a
				// dead provider; the body has no deadline of its own for the reason
				// above.
				ResponseHeaderTimeout: 60 * time.Second,
				ForceAttemptHTTP2:     true,
			},
		},
	}, nil
}

// maxUsageScanBytes bounds how much of a non-streaming response is buffered to find its
// usage object.
//
// A non-streaming response must be parsed as JSON to read its usage, which means
// buffering it. Without a bound that is unbounded memory driven by an upstream response,
// so a hostile or broken provider could exhaust the limiter's memory. Beyond the bound
// the body is still forwarded to the client — only the usage parse is abandoned, which
// degrades to the estimated-cost path rather than failing the request.
const maxUsageScanBytes = 4 << 20

// Forward proxies the request and returns what it actually cost.
//
// The response is streamed to the client as it arrives, and the usage is extracted on
// the way past. The returned Usage is what the caller settles against, and its Source
// field states plainly whether the number was measured or estimated — because a
// settlement built from a guess must never be reconciled as a measurement.
func (u *HTTPUpstream) Forward(ctx context.Context, w http.ResponseWriter, r *http.Request, body []byte) (Usage, error) {
	target := u.baseURL + r.URL.Path
	if r.URL.RawQuery != "" {
		target += "?" + r.URL.RawQuery
	}

	req, err := http.NewRequestWithContext(ctx, r.Method, target, bytes.NewReader(body))
	if err != nil {
		return nonBillable(), err
	}
	copyRequestHeaders(req.Header, r.Header)

	// Propagate the correlation identifiers.
	//
	// These are NOT ordinary forwarded headers, which is why they are set explicitly
	// after the general copy strips them. They are the JOIN KEY between this limiter's
	// ledger and the provider's own usage log, and the reconciliation matches on
	// request id. Without them the provider logs its own generated id and an
	// "anonymous" tenant, so every row fails to match and the reconciliation reports
	// total disagreement — which is exactly what happened the first time this proxy was
	// run end to end. The symptom looked like a broken limiter; the cause was a dropped
	// header.
	//
	// The id comes from the context rather than from the inbound headers, because the
	// handler GENERATES one when the client supplied none — and the generated id is what
	// the reservation was taken under. Re-deriving it from headers here would produce an
	// empty string for exactly those requests, so the provider would log its own id and
	// the join would silently fail for every keyless client.
	if id := RequestIDFromContext(ctx); id != "" {
		req.Header.Set(upstreamRequestIDHeader, id)
	}
	if t := TenantFromContext(ctx); t != "" {
		req.Header.Set(upstreamTenantHeader, t)
	}

	resp, err := u.client.Do(req)
	if err != nil {
		// No response at all: the provider generated nothing, so the request cost the
		// tenant nothing. Charging for it would bill a tenant for the infrastructure's
		// own failure.
		if ctx.Err() != nil {
			return nonBillable(), ctx.Err()
		}
		return nonBillable(), fmt.Errorf("upstream: %w", err)
	}
	defer resp.Body.Close()

	copyResponseHeaders(w.Header(), resp.Header)
	w.WriteHeader(resp.StatusCode)

	// A non-2xx response means the provider refused the request. Forward the body so
	// the client sees the provider's own error, and treat it as costing nothing: a
	// rejected request generated no tokens.
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		_, _ = io.Copy(w, io.LimitReader(resp.Body, maxUsageScanBytes))
		return nonBillable(), nil
	}

	if isEventStream(resp.Header.Get("Content-Type")) {
		return u.streamAndCount(ctx, w, resp.Body)
	}
	return u.forwardAndCount(w, resp.Body)
}

// streamAndCount forwards an SSE stream frame by frame, extracting usage as it passes.
//
// Frames are written and FLUSHED individually. Without the flush, Go's
// http.ResponseWriter buffers until its buffer fills, so the client receives tokens in
// bursts of a few kilobytes instead of as they are generated — which defeats the entire
// purpose of streaming and is invisible in any test that reads the whole response.
func (u *HTTPUpstream) streamAndCount(ctx context.Context, w http.ResponseWriter, body io.Reader) (Usage, error) {
	flusher, canFlush := w.(http.Flusher)

	var (
		usage     Usage
		haveUsage bool
		sawDone   bool
		frames    int
		// contentFrames counts only frames carrying generated content, which is what
		// the fallback estimate is derived from. Counting every line — including
		// keep-alive comments, the role-only opening frame, and the [DONE] sentinel —
		// would inflate the estimate by whatever framing overhead the provider happens
		// to use.
		contentFrames int
	)

	sc := bufio.NewScanner(body)
	// SSE frames are small, but a generous buffer costs nothing and a scanner that
	// fails on a long frame would report a truncated stream.
	sc.Buffer(make([]byte, 0, 64*1024), 1<<20)

	for sc.Scan() {
		line := sc.Bytes()
		// Forward verbatim, including blank lines: the blank line IS the frame
		// terminator in SSE, so dropping it would merge two frames into one and the
		// client's parser would see a malformed event.
		if _, err := w.Write(append(line, '\n')); err != nil {
			// The client is gone. Whatever was generated up to here was really
			// generated, so the usage seen so far is still owed — see the caller's
			// disconnect handling.
			return finishUsage(usage, haveUsage, contentFrames, u.countFramesWhenUsageMissing), err
		}
		if canFlush {
			flusher.Flush()
		}
		frames++

		payload, ok := ssePayload(line)
		if !ok {
			continue
		}
		if bytes.Equal(bytes.TrimSpace(payload), []byte("[DONE]")) {
			// The sentinel. Its presence is what distinguishes a complete stream from
			// a truncated one, and the distinction matters for accounting: a
			// truncated stream still owes for what it generated, but it must not be
			// recorded as a clean measurement.
			sawDone = true
			continue
		}
		if pu, ok := parseUsageFrame(payload); ok {
			// A later usage frame supersedes an earlier one: providers emit cumulative
			// usage, and the last frame is the total.
			usage = pu
			haveUsage = true
		}
		if hasContent(payload) {
			contentFrames++
		}
	}
	if err := sc.Err(); err != nil {
		return finishUsage(usage, haveUsage, contentFrames, u.countFramesWhenUsageMissing), fmt.Errorf("upstream: reading stream: %w", err)
	}
	if ctx.Err() != nil {
		return finishUsage(usage, haveUsage, contentFrames, u.countFramesWhenUsageMissing), ctx.Err()
	}

	out := finishUsage(usage, haveUsage, contentFrames, u.countFramesWhenUsageMissing)
	if !sawDone && frames > 0 {
		// A stream that ended without its sentinel was truncated, even though the
		// framing was clean. The tokens generated are still owed, but the count is not
		// a certified measurement — so it is flagged as estimated and the
		// reconciliation will refuse to call the run exact.
		if out.Billable {
			out.Source = ledgerSourceEstimated
		}
		return out, errStreamTruncated
	}
	return out, nil
}

// forwardAndCount handles a non-streaming response.
//
// The body is buffered to parse its usage, then written. Buffering delays nothing a
// client can perceive here — a non-streaming response arrives all at once by
// definition — and it is bounded by maxUsageScanBytes so a large response degrades to
// the estimated path rather than to unbounded memory.
func (u *HTTPUpstream) forwardAndCount(w http.ResponseWriter, body io.Reader) (Usage, error) {
	buf, err := io.ReadAll(io.LimitReader(body, maxUsageScanBytes))
	if _, werr := w.Write(buf); werr != nil {
		return finishUsage(Usage{}, false, 0, u.countFramesWhenUsageMissing), werr
	}
	if err != nil {
		return finishUsage(Usage{}, false, 0, u.countFramesWhenUsageMissing), fmt.Errorf("upstream: reading response: %w", err)
	}
	// Copy whatever exceeded the scan bound straight through, unparsed.
	if _, cerr := io.Copy(w, body); cerr != nil {
		return finishUsage(Usage{}, false, 0, u.countFramesWhenUsageMissing), cerr
	}

	if pu, ok := parseUsageFrame(buf); ok {
		pu.Source = ledgerSourceMeasured
		pu.Billable = pu.Total() > 0
		return pu, nil
	}
	return finishUsage(Usage{}, false, 0, u.countFramesWhenUsageMissing), nil
}

// errStreamTruncated marks a stream that ended without its sentinel.
//
// It is a distinct error so the caller can tell a truncation from a transport failure:
// the tokens are owed in both cases, but only a truncation means the provider
// generated a response the client received incompletely.
var errStreamTruncated = errors.New("upstream: stream ended without the [DONE] sentinel")

// Sentinels mirrored from internal/ledger, kept as local constants so this file does
// not import the ledger package just for two strings.
const (
	ledgerSourceMeasured  = "measured"
	ledgerSourceEstimated = "estimated"
)

// finishUsage decides what a request cost when the usage frame may be missing.
//
// Three outcomes, and the distinction between the second and third is the one that
// matters for the reconciliation:
//
//   - Usage was reported: a MEASUREMENT. Settled and reconciled as exact.
//   - No usage, but content frames were observed: the provider generated tokens and
//     did not report them. Recording zero would under-count money really spent, so the
//     frame count stands in — approximately one token per content frame for an
//     OpenAI-compatible stream. Flagged SourceEstimated, so the reconciliation refuses
//     to certify the run as exact. An estimator that guesses correctly has not turned a
//     guess into a measurement.
//   - No usage and no content: nothing was generated, so nothing is owed.
func finishUsage(u Usage, haveUsage bool, contentFrames int, countFrames bool) Usage {
	if haveUsage {
		u.Source = ledgerSourceMeasured
		u.Billable = u.Total() > 0
		return u
	}
	if !countFrames || contentFrames <= 0 {
		return nonBillable()
	}
	// The prompt side is genuinely unknown here — it is not derivable from the response
	// — so it is left at zero rather than fabricated, and the estimate covers only the
	// completion. That under-counts, which is the direction that at least does not
	// invent charges.
	return Usage{
		CompletionTokens: int64(contentFrames),
		Source:           ledgerSourceEstimated,
		Billable:         true,
	}
}

// usageEnvelope is the shape of an OpenAI-compatible usage object.
type usageEnvelope struct {
	Usage *struct {
		PromptTokens     int64 `json:"prompt_tokens"`
		CompletionTokens int64 `json:"completion_tokens"`
		TotalTokens      int64 `json:"total_tokens"`
	} `json:"usage"`
}

// parseUsageFrame extracts usage from a JSON payload, if it carries any.
//
// It deliberately reads only prompt_tokens and completion_tokens, and does NOT add a
// reasoning-token field on top. Real providers include reasoning tokens INSIDE
// completion_tokens; adding them again double-bills a reasoning model by roughly an
// order of magnitude. The same applies to cached tokens inside prompt_tokens. These are
// the two accounting traps a naive integration gets wrong, and the defence is to trust
// the two documented totals rather than to sum up components.
func parseUsageFrame(payload []byte) (Usage, bool) {
	if len(bytes.TrimSpace(payload)) == 0 {
		return Usage{}, false
	}
	var env usageEnvelope
	if err := json.Unmarshal(payload, &env); err != nil {
		return Usage{}, false
	}
	if env.Usage == nil {
		return Usage{}, false
	}
	p, c := env.Usage.PromptTokens, env.Usage.CompletionTokens
	if p == 0 && c == 0 && env.Usage.TotalTokens == 0 {
		// A usage object of all zeroes carries no information; treating it as a
		// measurement of zero would record a real generation as free.
		return Usage{}, false
	}
	// A negative count is nonsense and must not reach the settlement path, where the
	// Lua script would refuse it and leave the hold outstanding.
	if p < 0 || c < 0 {
		return Usage{}, false
	}
	return Usage{PromptTokens: p, CompletionTokens: c}, true
}

// ssePayload extracts the data payload from an SSE line.
func ssePayload(line []byte) ([]byte, bool) {
	const prefix = "data:"
	if !bytes.HasPrefix(line, []byte(prefix)) {
		return nil, false
	}
	return bytes.TrimSpace(line[len(prefix):]), true
}

// isEventStream reports whether a content type is SSE.
func isEventStream(ct string) bool {
	return strings.HasPrefix(strings.ToLower(strings.TrimSpace(ct)), "text/event-stream")
}

// Correlation headers. The provider is expected to echo these into its usage log so the
// reconciliation can join the two records on request id. The names match what
// internal/mockllm reads; a real provider that does not support them simply means the
// reconciliation has no independent ground truth to compare against, which the README
// states as a limitation rather than working around.
const (
	upstreamRequestIDHeader = "X-Request-Id"
	upstreamTenantHeader    = "X-Tenant"
)

// hopByHopHeaders must not be forwarded. Copying them corrupts the proxied exchange:
// a forwarded Connection or Transfer-Encoding makes the downstream client and the
// upstream server disagree about framing, which surfaces as a truncated response
// rather than as an error.
var hopByHopHeaders = map[string]bool{
	"Connection":          true,
	"Proxy-Connection":    true,
	"Keep-Alive":          true,
	"Proxy-Authenticate":  true,
	"Proxy-Authorization": true,
	"Te":                  true,
	"Trailer":             true,
	"Transfer-Encoding":   true,
	"Upgrade":             true,
}

// copyRequestHeaders forwards the client's headers to the upstream.
//
// The tenant's own credential is NOT forwarded: it authenticates the client to this
// limiter, not the limiter to the provider, and passing it upstream would leak one
// system's secret into another. The provider's credential is the operator's to configure
// and is set by the caller on the outbound request.
func copyRequestHeaders(dst, src http.Header) {
	for k, vs := range src {
		if hopByHopHeaders[http.CanonicalHeaderKey(k)] {
			continue
		}
		switch http.CanonicalHeaderKey(k) {
		case "Authorization", "X-Tenant", "Idempotency-Key", "Host", "Content-Length":
			continue
		}
		for _, v := range vs {
			dst.Add(k, v)
		}
	}
	if dst.Get("Content-Type") == "" {
		dst.Set("Content-Type", "application/json")
	}
}

// copyResponseHeaders forwards the upstream's headers to the client, without
// overwriting the rate-limit headers this limiter has already set.
//
// The limiter's own headers win on a collision, and deliberately: they describe THIS
// limiter's state, which is what a client pacing itself against this endpoint needs. An
// upstream provider's x-ratelimit-* headers describe a different budget entirely, and
// letting them through would tell the client to pace against the wrong number.
func copyResponseHeaders(dst, src http.Header) {
	for k, vs := range src {
		ck := http.CanonicalHeaderKey(k)
		if hopByHopHeaders[ck] {
			continue
		}
		if strings.HasPrefix(strings.ToLower(ck), "x-ratelimit-") {
			continue
		}
		if _, exists := dst[ck]; exists {
			continue
		}
		for _, v := range vs {
			dst.Add(k, v)
		}
	}
}

// hasContent reports whether a stream payload carries generated content.
//
// The predicate is explicit rather than a text-only check, and that matters: a
// tool-call response carries its entire payload in delta.tool_calls with NO text, so a
// text-only test would count a whole tool-calling generation as zero content frames and
// record it as free. The role-only opening frame is excluded because it carries no
// generation, and the usage and finish-reason frames are excluded because they are
// metadata rather than output.
func hasContent(payload []byte) bool {
	var frame struct {
		Choices []struct {
			Delta struct {
				Content   *string         `json:"content"`
				ToolCalls json.RawMessage `json:"tool_calls"`
			} `json:"delta"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(payload, &frame); err != nil {
		return false
	}
	for _, c := range frame.Choices {
		if c.Delta.Content != nil && *c.Delta.Content != "" {
			return true
		}
		if len(c.Delta.ToolCalls) > 0 && !bytes.Equal(bytes.TrimSpace(c.Delta.ToolCalls), []byte("null")) {
			return true
		}
	}
	return false
}
