// Package mockllm is a programmable, deterministic, OpenAI-compatible mock LLM
// provider. It is the instrument every measurement in this project is taken
// with, which makes its correctness matter more than the limiter's: a bug in the
// limiter fails a test, a bug here produces a plausible number that a reader then
// believes.
//
// # The bug this package is designed around
//
// The sibling gateway project's mock ignored the client's max_tokens. Real
// providers cannot: max_tokens is a hard ceiling, and when it bites the provider
// stops and reports finish_reason "length". Because that mock generated its
// configured reply length regardless, a benchmark that sent max_tokens:32 got 48
// tokens back, the cost reconciliation showed the gateway's (correct, deliberately
// conservative) estimate under-counting, and an earlier README repeated that as a
// finding about the estimator. The instrument was wrong, not the estimator.
//
// That is the single most instructive failure mode available to a project like
// this one, because it does not look like a bug. It looks like a result. So
// honouring max_tokens is not a feature here, it is the first invariant: see
// Plan, where the client cap is applied to the TOTAL completion budget (including
// reasoning tokens, as every real provider does) before a single token is
// generated, and TestMaxTokensIsHonoured, which asserts it across the whole
// distribution rather than at one configured length.
//
// # Independent token accounting
//
// The counts this package reports share no arithmetic with the limiter's
// estimator. Two separate reasons, and they are different:
//
//   - On the completion side there is no estimation at all. The mock knows how
//     many tokens it produced because it produced them one at a time; the count is
//     len(Plan.Deltas) plus the reasoning budget, an exact integer, not a
//     measurement of text. This is also how a real provider counts.
//   - On the prompt side the mock does have to count given text, so it has its
//     own tokenizer (countText) with its own rules, in this file, which will
//     disagree with the limiter's estimator on real input. That disagreement is
//     the quantity the project reports. If the two shared a tokenizer the
//     reported estimator error would be zero by construction and would mean
//     nothing.
//
// The same argument is why this package declares its own request type rather than
// decoding into tokens.ChatRequest. That type deliberately models only the fields
// the limiter can count (see its file comment). A mock that shared it would be
// blind to exactly the fields the estimator is blind to, so the estimator's blind
// spots would never show up as error — the instrument would agree with the thing
// it is measuring about what is invisible.
//
// # Determinism, stated precisely
//
// Identical request bodies produce identical token counts and identical
// completion text, on every run, on every machine. Everything that decides those
// two things is derived by hashing the request; there is no global RNG and no
// wall clock anywhere in the generation path.
//
// What is NOT identical, on purpose: the response `id`, the `created` timestamp,
// and the usage log's `unix_micros`. A real provider gives a fresh id per call,
// and a benchmark needs distinct request ids to reconcile row-for-row. Pinning
// them would buy byte-identical HTTP responses — which nothing needs — at the
// cost of making two identical requests indistinguishable in the log, and a
// reconciliation cannot key on a column with collisions in it.
//
// # Completion length is unpredictable on purpose
//
// The premise of the whole project is that completion length is not knowable at
// admission time, so a mock that always returned 32 tokens would let a trivial
// constant estimator score perfectly. Length is therefore drawn from a
// configurable mixture of ranges (Config.Models[m].Lengths), and the default
// mixture has a deliberate heavy tail: ~3% of requests are an order of magnitude
// longer than the median. That tail is the adversarial case for any single-number
// prior, and it is in the default rather than behind a flag so that the honest
// case is the one a reader gets by running the thing.
package mockllm

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"hash/fnv"
	"sort"
	"strings"
	"unicode"
	"unicode/utf8"
)

// Finish reasons this package emits. The set is closed: a mock that could emit
// an unexpected reason would let a downstream bug in handling one hide until
// production.
const (
	// FinishStop means the model chose to end. The length drawn from the
	// distribution was reached without the client's cap intervening.
	FinishStop = "stop"

	// FinishLength means the client's max_tokens ceiling stopped generation.
	// Paired with ProviderRecord.Truncated in the usage log; see Plan.
	FinishLength = "length"
)

// Object type strings, matching OpenAI's.
const (
	ObjectChatCompletion = "chat.completion"
	ObjectChatChunk      = "chat.completion.chunk"
)

// ErrUnknownModel is returned by Plan for a model that is not configured.
//
// An unknown model is an error rather than a silent substitution of the default,
// which is what the sibling project's mock did. Substituting is friendlier and it
// is a trap: a typo in a benchmark script then measures a different model's
// latency and length distribution than the one the results claim, and nothing
// anywhere says so. Config.FallbackToDefaultModel exists for callers who want the
// old behaviour and have decided to accept that.
var ErrUnknownModel = errors.New("mockllm: unknown model")

// LengthBucket is one range of the completion-length mixture.
//
// Ranges with weights, rather than a mean and a standard deviation, because the
// shape that matters here is not Gaussian: real completion lengths are multimodal
// (a one-line answer, a paragraph, a long code block) with a tail that a normal
// distribution cannot express without also producing negative lengths. A mixture
// of uniform ranges says exactly what it does and is trivial to sample
// deterministically.
type LengthBucket struct {
	MinTokens int `json:"min_tokens"`
	MaxTokens int `json:"max_tokens"`

	// Weight is a relative weight; the weights across buckets need not sum to 1
	// and are normalised at validation time. Relative rather than absolute so a
	// reader can add a bucket without rebalancing every other number, which is
	// the edit that otherwise silently changes the whole distribution.
	Weight float64 `json:"weight"`
}

// ModelConfig is one mock model's behaviour.
type ModelConfig struct {
	// TTFBMillis is the delay before the first streamed frame, and
	// InterTokenMillis the delay between frames. Two knobs rather than one
	// because the two phases have different causes in a real model (prefill
	// versus decode) and the limiter cares about them differently: a long TTFB
	// holds a reservation open without producing tokens, which is the case where
	// an unsettled hold and a live request are hardest to tell apart.
	TTFBMillis       int `json:"ttfb_ms"`
	InterTokenMillis int `json:"inter_token_ms"`

	// Lengths is the completion-length mixture. Empty means DefaultLengths.
	Lengths []LengthBucket `json:"lengths"`

	// ReasoningFraction, in [0,1), is the share of the completion budget spent on
	// hidden reasoning tokens.
	//
	// The semantics here are the ones that trip everybody up, so they are stated
	// rather than implied: reasoning tokens are ALREADY INCLUDED in
	// completion_tokens (this is what every provider that emits them does), they
	// are reported separately only in completion_tokens_details, and they count
	// against max_tokens. A consumer that adds completion_tokens_details.reasoning
	// to completion_tokens double-charges a thinking model; one that feeds a
	// completion prior the visible delta count instead of completion_tokens
	// under-reserves it by whatever this fraction is. Both are real bugs and this
	// mock can produce both symptoms, which is why the knob exists.
	ReasoningFraction float64 `json:"reasoning_fraction"`

	// CachedPromptFraction, in [0,1], is the share of prompt tokens reported as
	// served from a prefix cache. Cached tokens are ALREADY INCLUDED in
	// prompt_tokens, same relationship as reasoning to completion. The limiter
	// does not price them differently — this project counts tokens, not dollars —
	// but a settlement path that subtracted them from the prompt count would
	// under-charge every cache hit, so the mock is able to expose that.
	CachedPromptFraction float64 `json:"cached_prompt_fraction"`

	// ImagePartTokens is charged per non-text content part.
	//
	// A stand-in, and knowingly so: the real cost of an image is a function of
	// its pixel dimensions and the model's tiling, neither of which is derivable
	// from a URL. It is here because a request carrying an image is precisely the
	// case where the limiter's estimator cannot know the prompt cost, and the mock
	// has to charge something for that gap to be measurable at all.
	ImagePartTokens int `json:"image_part_tokens"`
}

// DefaultLengths is the completion-length mixture used when a model configures
// none.
//
// The shape is chosen so that a single-number completion prior loses in a
// specific, measurable way: the median lands around 35 tokens while roughly 3% of
// requests exceed 768, so p99/median is about 50x. A prior tuned to the median
// under-reserves the tail by two orders of magnitude, and a prior tuned to the
// tail wastes 95% of a tenant's capacity. That trade is the thing this project is
// about, so the default distribution is the one that makes it visible rather than
// a comfortable one.
var DefaultLengths = []LengthBucket{
	{MinTokens: 8, MaxTokens: 64, Weight: 0.55},
	{MinTokens: 64, MaxTokens: 256, Weight: 0.30},
	{MinTokens: 256, MaxTokens: 768, Weight: 0.12},
	{MinTokens: 768, MaxTokens: 4096, Weight: 0.03},
}

// Config is the mock provider's configuration.
type Config struct {
	Listen      string `json:"listen"`
	AdminListen string `json:"admin_listen"`

	// LogPath is the JSONL usage log — the provider side of the reconciliation in
	// internal/ledger. Empty disables logging, which is fine for a smoke test and
	// useless for a measurement, so cmd/mockllm defaults it to a real path.
	LogPath string `json:"log_path"`

	DefaultModel string                  `json:"default_model"`
	Models       map[string]*ModelConfig `json:"models"`

	// FallbackToDefaultModel turns an unknown model name into the default model
	// instead of a 404. Off by default; see ErrUnknownModel.
	FallbackToDefaultModel bool `json:"fallback_to_default_model"`

	// AlwaysStreamUsage emits the usage frame on every stream, even when the
	// client did not send stream_options.include_usage.
	//
	// Off by default, because OpenAI's actual behaviour is to withhold it, and a
	// client that forgets the flag then has no measured usage to settle against
	// and must fall back to an estimate. That is a real and easy mistake for the
	// limiter to make, the reconciliation reports it as a non-exact run
	// (ledger.SourceEstimated), and a mock that papered over it would hide the one
	// class of accounting bug this project exists to catch.
	AlwaysStreamUsage bool `json:"always_stream_usage"`

	// DefaultTenant is used when a request carries no tenant header or bearer
	// token. Not empty string: an empty tenant in the usage log silently
	// aggregates every unattributed request into one bucket, and a per-tenant
	// accuracy number computed over that bucket is meaningless while looking fine.
	DefaultTenant string `json:"default_tenant"`

	Faults Faults `json:"faults"`
}

// maxTenantLen bounds a tenant identifier taken from a client header.
//
// The tenant string arrives from the network and lands in a log file, so an
// unbounded one is a disk-space problem rather than the unbounded-cardinality
// problem internal/metrics warns about. Cheap to bound either way, and a
// truncated tenant is visible in the log whereas a 4MB one is not.
const maxTenantLen = 128

// Validate applies defaults and rejects configurations that cannot be sampled.
//
// Called once at construction. Every check here is one that would otherwise
// surface as a wrong number rather than as a failure: a bucket with a zero weight
// is never drawn (so a reader who added it believes it is in the mixture), and a
// negative range would sample a negative length that the generator would silently
// clamp to zero.
func (c *Config) Validate() error {
	if len(c.Models) == 0 {
		return errors.New("mockllm: no models configured")
	}
	if c.DefaultModel == "" {
		return errors.New("mockllm: default_model is required")
	}
	if _, ok := c.Models[c.DefaultModel]; !ok {
		return fmt.Errorf("mockllm: default_model %q is not in the models map", c.DefaultModel)
	}
	if c.DefaultTenant == "" {
		c.DefaultTenant = "anonymous"
	}

	names := make([]string, 0, len(c.Models))
	for name := range c.Models {
		names = append(names, name)
	}
	// Sorted so that a config with two bad models always reports the same one
	// first. A validation error whose text depends on map iteration order cannot
	// be asserted in a test.
	sort.Strings(names)
	for _, name := range names {
		if err := c.Models[name].validate(name); err != nil {
			return err
		}
	}
	return nil
}

func (m *ModelConfig) validate(name string) error {
	if len(m.Lengths) == 0 {
		// Copied rather than aliased: two models sharing the package-level slice
		// would share any later mutation of it.
		m.Lengths = append([]LengthBucket(nil), DefaultLengths...)
	}
	total := 0.0
	for i, b := range m.Lengths {
		if b.MinTokens < 0 {
			return fmt.Errorf("mockllm: model %q bucket %d: min_tokens %d is negative", name, i, b.MinTokens)
		}
		if b.MaxTokens < b.MinTokens {
			return fmt.Errorf("mockllm: model %q bucket %d: max_tokens %d < min_tokens %d", name, i, b.MaxTokens, b.MinTokens)
		}
		if b.Weight <= 0 {
			return fmt.Errorf("mockllm: model %q bucket %d: weight %g must be positive (a zero-weight bucket is never sampled, which reads as configured-but-inert)", name, i, b.Weight)
		}
		total += b.Weight
	}
	if total <= 0 {
		return fmt.Errorf("mockllm: model %q: length weights sum to %g", name, total)
	}
	if m.ReasoningFraction < 0 || m.ReasoningFraction >= 1 {
		return fmt.Errorf("mockllm: model %q: reasoning_fraction %g must be in [0,1) (1.0 would mean a model that emits no visible text at all)", name, m.ReasoningFraction)
	}
	if m.CachedPromptFraction < 0 || m.CachedPromptFraction > 1 {
		return fmt.Errorf("mockllm: model %q: cached_prompt_fraction %g must be in [0,1]", name, m.CachedPromptFraction)
	}
	if m.ImagePartTokens < 0 {
		return fmt.Errorf("mockllm: model %q: image_part_tokens %d is negative", name, m.ImagePartTokens)
	}
	if m.ImagePartTokens == 0 {
		// OpenAI's low-detail image cost, which is the only published number that
		// is a constant rather than a function of dimensions.
		m.ImagePartTokens = 85
	}
	return nil
}

// DefaultConfig returns a runnable configuration with three models spanning the
// behaviours the benchmark needs: a fast short-answer model, a slow long-answer
// model, and a reasoning model whose hidden tokens dominate its bill.
//
// Three rather than one because a single-model benchmark cannot show the thing
// that makes this problem hard — that the same token limit means wildly different
// request throughput depending on which model a tenant calls.
func DefaultConfig() *Config {
	return &Config{
		Listen:        "127.0.0.1:9101",
		AdminListen:   "127.0.0.1:9191",
		LogPath:       "results/mockllm-usage.jsonl",
		DefaultModel:  "mock-chat",
		DefaultTenant: "anonymous",
		Models: map[string]*ModelConfig{
			// Short, cheap, fast. The bulk of a chat workload.
			"mock-chat": {
				TTFBMillis:       15,
				InterTokenMillis: 1,
				Lengths: []LengthBucket{
					{MinTokens: 8, MaxTokens: 48, Weight: 0.70},
					{MinTokens: 48, MaxTokens: 192, Weight: 0.25},
					{MinTokens: 192, MaxTokens: 1024, Weight: 0.05},
				},
				CachedPromptFraction: 0.25,
			},
			// Long and slow, with the default heavy tail. This is the model that
			// makes a completion prior earn its keep.
			"mock-long": {
				TTFBMillis:           60,
				InterTokenMillis:     3,
				Lengths:              append([]LengthBucket(nil), DefaultLengths...),
				CachedPromptFraction: 0.10,
			},
			// A thinking model: most of what it bills is never streamed. A limiter
			// that reserves from the visible delta count under-reserves this model
			// by roughly 3x, which is the failure ReasoningFraction exists to
			// reproduce.
			"mock-reason": {
				TTFBMillis:        400,
				InterTokenMillis:  2,
				ReasoningFraction: 0.65,
				Lengths: []LengthBucket{
					{MinTokens: 64, MaxTokens: 512, Weight: 0.60},
					{MinTokens: 512, MaxTokens: 2048, Weight: 0.35},
					{MinTokens: 2048, MaxTokens: 8192, Weight: 0.05},
				},
			},
		},
	}
}

// ---------------------------------------------------------------------------
// Wire types
// ---------------------------------------------------------------------------

// ChatRequest is this package's view of an OpenAI-compatible chat completion
// request.
//
// Deliberately NOT tokens.ChatRequest. That type models only the fields the
// limiter's estimator can count, on the stated grounds that anything wider would
// be dead weight. The mock has the opposite obligation: it is standing in for a
// provider that charges for everything in the body, so it must count fields the
// limiter chooses not to model. Sharing the type would make the instrument blind
// in exactly the places the thing being measured is blind, and the estimator's
// blind spots would then never appear as error.
//
// The concrete consequence is small but real: add a token-bearing field to
// tokens.ChatRequest and it must be added here too, or the mock under-counts.
// TestPromptCountsAreIndependentOfLimiterTypes does not exist and cannot — this
// is a coupling maintained by hand, and saying so is better than implying a
// mechanism.
type ChatRequest struct {
	Model    string    `json:"model"`
	Messages []Message `json:"messages"`

	// MaxTokens and MaxCompletionTok are both in the wild; OpenAI deprecated the
	// first in favour of the second without removing it. EffectiveMaxTokens
	// collapses them because generation needs exactly one ceiling. Both spellings
	// are tested, because honouring only one is bug #8 wearing a different hat.
	MaxTokens        *int `json:"max_tokens,omitempty"`
	MaxCompletionTok *int `json:"max_completion_tokens,omitempty"`

	Stream        bool           `json:"stream,omitempty"`
	StreamOptions *StreamOptions `json:"stream_options,omitempty"`

	// Seed lets a caller force two textually identical requests onto different
	// length draws, which is how a benchmark gets a spread of lengths out of one
	// prompt template.
	Seed *int64 `json:"seed,omitempty"`

	Tools          json.RawMessage `json:"tools,omitempty"`
	ToolChoice     json.RawMessage `json:"tool_choice,omitempty"`
	ResponseFormat json.RawMessage `json:"response_format,omitempty"`

	// MockCompletionTokens is a non-standard escape hatch that pins the completion
	// length exactly, bypassing the distribution.
	//
	// It exists for tests and for a deterministic ground-truth benchmark, and it is
	// named with a mock_ prefix so that finding it in a request body anywhere near
	// production code is unambiguous. It is still subject to max_tokens: a hint
	// that could override the client's own cap would reintroduce precisely the bug
	// this package is built around.
	MockCompletionTokens *int `json:"mock_completion_tokens,omitempty"`
}

// StreamOptions is OpenAI's stream_options object.
type StreamOptions struct {
	IncludeUsage bool `json:"include_usage,omitempty"`
}

// EffectiveMaxTokens returns the client's completion ceiling, honouring either
// spelling, or 0 when unset.
//
// Zero means unset, never "zero tokens allowed". A client can send max_tokens:0
// and treating that as a ceiling of zero would produce an empty completion where
// a real provider errors; treating unset as zero would produce an empty
// completion for every request that omits the field. The distinction is why this
// returns an int rather than a *int and documents the sentinel.
func (r *ChatRequest) EffectiveMaxTokens() int {
	if r == nil {
		return 0
	}
	if r.MaxCompletionTok != nil && *r.MaxCompletionTok > 0 {
		return *r.MaxCompletionTok
	}
	if r.MaxTokens != nil && *r.MaxTokens > 0 {
		return *r.MaxTokens
	}
	return 0
}

// WantsUsage reports whether the stream should carry a usage frame.
func (r *ChatRequest) WantsUsage() bool {
	return r != nil && r.StreamOptions != nil && r.StreamOptions.IncludeUsage
}

// Message is one chat message.
type Message struct {
	Role       string          `json:"role"`
	Content    Content         `json:"content,omitempty"`
	Name       string          `json:"name,omitempty"`
	ToolCalls  json.RawMessage `json:"tool_calls,omitempty"`
	ToolCallID string          `json:"tool_call_id,omitempty"`
}

// Content is a message body, which may arrive as a bare string or as an array of
// typed parts. Both forms are legal and both are common; a mock that rejected the
// array form would 400 requests a real provider accepts, and the limiter would
// then never be exercised on multimodal traffic.
type Content struct {
	raw json.RawMessage

	text string
	// nonTextParts counts parts that are not text (images, audio). Their cost is
	// not derivable from the body, so they are counted and charged a flat rate
	// rather than silently treated as free — free is the choice that makes a
	// multimodal prompt look cheap to both the mock and the estimator, hiding the
	// gap instead of measuring it.
	nonTextParts int
}

// NewTextContent builds string-form content, for callers constructing a request
// in code.
func NewTextContent(s string) Content {
	b, _ := json.Marshal(s)
	return Content{raw: b, text: s}
}

// UnmarshalJSON accepts a string, null, or an array of parts.
func (c *Content) UnmarshalJSON(b []byte) error {
	trimmed := bytes.TrimSpace(b)
	c.raw = append(c.raw[:0], trimmed...)
	c.text, c.nonTextParts = "", 0
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		// Present-but-null is legal for an assistant message carrying only
		// tool_calls. Not an error, not unknown: empty.
		return nil
	}
	switch trimmed[0] {
	case '"':
		var s string
		if err := json.Unmarshal(trimmed, &s); err != nil {
			return err
		}
		c.text = s
		return nil
	case '[':
		var parts []struct {
			Type string `json:"type"`
			Text string `json:"text,omitempty"`
		}
		if err := json.Unmarshal(trimmed, &parts); err != nil {
			return fmt.Errorf("mockllm: content array: %w", err)
		}
		var sb strings.Builder
		for _, p := range parts {
			switch {
			case p.Type == "text" || (p.Type == "" && p.Text != ""):
				if sb.Len() > 0 {
					sb.WriteByte('\n')
				}
				sb.WriteString(p.Text)
			case p.Type != "":
				c.nonTextParts++
			}
		}
		c.text = sb.String()
		return nil
	default:
		return fmt.Errorf("mockllm: content must be a string, null, or an array")
	}
}

// MarshalJSON re-emits content in the form it arrived in. Present so that
// json.Marshal of a ChatRequest built by decoding does not silently emit {} —
// the type has only unexported fields, and the default would lose the body.
func (c Content) MarshalJSON() ([]byte, error) {
	if len(c.raw) == 0 {
		return []byte("null"), nil
	}
	return c.raw, nil
}

// Text returns the flattened text.
func (c Content) Text() string { return c.text }

// NonTextParts returns the number of parts whose cost this package cannot derive.
func (c Content) NonTextParts() int { return c.nonTextParts }

// Usage is the token accounting the mock reports.
//
// The two "already included" relationships are the whole subtlety and they are
// asymmetric with intuition, so they are restated at the point of definition:
// CompletionTokens includes CompletionTokensDetails.ReasoningTokens, and
// PromptTokens includes PromptTokensDetails.CachedTokens. TotalTokens is
// PromptTokens + CompletionTokens and nothing else — adding the details fields to
// it would double-count both.
type Usage struct {
	PromptTokens     int `json:"prompt_tokens"`
	CompletionTokens int `json:"completion_tokens"`
	TotalTokens      int `json:"total_tokens"`

	PromptTokensDetails     *PromptTokensDetails     `json:"prompt_tokens_details,omitempty"`
	CompletionTokensDetails *CompletionTokensDetails `json:"completion_tokens_details,omitempty"`
}

// PromptTokensDetails breaks down the prompt count. CachedTokens is already
// inside Usage.PromptTokens.
type PromptTokensDetails struct {
	CachedTokens int `json:"cached_tokens,omitempty"`
}

// CompletionTokensDetails breaks down the completion count. ReasoningTokens is
// already inside Usage.CompletionTokens.
type CompletionTokensDetails struct {
	ReasoningTokens int `json:"reasoning_tokens,omitempty"`
}

// Delta is a streamed message fragment.
type Delta struct {
	Role    string  `json:"role,omitempty"`
	Content *string `json:"content,omitempty"`
}

// Choice is one completion choice, in either the streaming or non-streaming
// shape.
type Choice struct {
	Index        int      `json:"index"`
	Delta        *Delta   `json:"delta,omitempty"`
	Message      *Message `json:"message,omitempty"`
	FinishReason *string  `json:"finish_reason"`
}

// ChatResponse is the non-streaming response body.
type ChatResponse struct {
	ID      string   `json:"id"`
	Object  string   `json:"object"`
	Created int64    `json:"created"`
	Model   string   `json:"model"`
	Choices []Choice `json:"choices"`
	Usage   *Usage   `json:"usage"`
}

// ChatChunk is one streamed frame.
//
// Choices is emitted even when empty (the usage frame) because OpenAI emits
// "choices":[] there and a client that indexes choices[0] unconditionally needs
// to see the real shape rather than a convenient one.
type ChatChunk struct {
	ID      string   `json:"id"`
	Object  string   `json:"object"`
	Created int64    `json:"created"`
	Model   string   `json:"model"`
	Choices []Choice `json:"choices"`
	Usage   *Usage   `json:"usage,omitempty"`
}

// ---------------------------------------------------------------------------
// Engine
// ---------------------------------------------------------------------------

// Engine turns a request into a Plan. It holds no mutable state, so one Engine
// serves every concurrent request and there is nothing to lock.
//
// Split out from the HTTP server because the properties worth asserting —
// max_tokens is honoured, counts are deterministic, reasoning is inside
// completion — are properties of this computation and not of HTTP. A test that had
// to spin up a listener to check them would be slower and would fail for reasons
// unrelated to the claim.
type Engine struct {
	cfg *Config
}

// NewEngine validates cfg and returns an Engine over it. cfg is retained, not
// copied, and Validate mutates it to apply defaults.
func NewEngine(cfg *Config) (*Engine, error) {
	if cfg == nil {
		return nil, errors.New("mockllm: nil config")
	}
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	return &Engine{cfg: cfg}, nil
}

// Config returns the engine's configuration.
func (e *Engine) Config() *Config { return e.cfg }

// Plan is the complete, pre-computed decision about one response: how long it is,
// how it is split, and the exact text of every visible token.
//
// Everything is decided before the first byte is written, which is what makes the
// usage log trustworthy on the abort path. If the length were discovered while
// streaming, an abort at token k would have to reconstruct what k meant; here it
// is len(Deltas[:k]) and nothing has to be reconstructed.
type Plan struct {
	Model string

	// Seed is the value every deterministic choice was derived from. Recorded so
	// that a surprising response can be reproduced from the log rather than
	// guessed at.
	Seed uint64

	// PromptTokens is the mock's own count of the request, INCLUDING
	// CachedPromptTokens.
	PromptTokens       int
	CachedPromptTokens int

	// CompletionTokens is the total billed completion, equal to
	// len(Deltas) + ReasoningTokens. This is the number that must never exceed the
	// client's max_tokens.
	CompletionTokens int
	ReasoningTokens  int

	// Deltas is one entry per visible completion token, each already carrying its
	// leading space, so that strings.Join(Deltas, "") is exactly the reply text
	// and len(Deltas) is exactly the visible token count. Both identities are
	// asserted by tests; the second is what lets the streaming path count what it
	// emitted without re-tokenizing anything.
	Deltas []string

	// FinishReason is FinishStop or FinishLength.
	FinishReason string

	// Truncated is true only when the CLIENT's max_tokens stopped generation.
	//
	// Not set when the length simply came from the top of the distribution: the
	// distribution's maximum is the model finishing, which is finish_reason "stop".
	// ledger.ProviderRecord.Truncated documents the same narrow meaning, and
	// keeping them identical is what makes "the provider honoured the cap" a fact
	// the reconciliation can check rather than a claim in a README.
	Truncated bool
}

// Text returns the full visible reply.
func (p *Plan) Text() string { return strings.Join(p.Deltas, "") }

// Usage builds the OpenAI usage record for the plan.
func (p *Plan) Usage() *Usage {
	u := &Usage{
		PromptTokens:     p.PromptTokens,
		CompletionTokens: p.CompletionTokens,
		TotalTokens:      p.PromptTokens + p.CompletionTokens,
	}
	if p.CachedPromptTokens > 0 {
		u.PromptTokensDetails = &PromptTokensDetails{CachedTokens: p.CachedPromptTokens}
	}
	if p.ReasoningTokens > 0 {
		u.CompletionTokensDetails = &CompletionTokensDetails{ReasoningTokens: p.ReasoningTokens}
	}
	return u
}

// Plan computes the response for req.
//
// The order of operations is load-bearing and reads bottom-up from the invariant:
// the client's cap must bound the TOTAL completion, so the cap is applied to the
// drawn length before the split into reasoning and visible tokens, and the text is
// generated from the post-cap visible count. Applying the cap to the visible count
// instead would let a reasoning model exceed max_tokens by its whole reasoning
// budget — which is not hypothetical, it is how a provider that "honours
// max_tokens" still surprises a client that did not know reasoning counted.
func (e *Engine) Plan(req *ChatRequest) (*Plan, error) {
	model := req.Model
	mc, ok := e.cfg.Models[model]
	if !ok {
		if !e.cfg.FallbackToDefaultModel {
			return nil, fmt.Errorf("%w: %q", ErrUnknownModel, model)
		}
		model = e.cfg.DefaultModel
		mc = e.cfg.Models[model]
	}

	seed := requestSeed(req, model)

	promptTokens := e.countPrompt(req, mc)
	cached := int(float64(promptTokens) * mc.CachedPromptFraction)
	if cached > promptTokens {
		cached = promptTokens
	}

	// The drawn length, before any cap.
	target := drawLength(seed, mc.Lengths)
	if req.MockCompletionTokens != nil && *req.MockCompletionTokens >= 0 {
		target = *req.MockCompletionTokens
	}

	finish := FinishStop
	truncated := false
	if capTok := req.EffectiveMaxTokens(); capTok > 0 && capTok < target {
		target = capTok
		finish = FinishLength
		truncated = true
	}

	reasoning := 0
	if mc.ReasoningFraction > 0 {
		reasoning = int(float64(target) * mc.ReasoningFraction)
		if reasoning > target {
			reasoning = target
		}
	}
	visible := target - reasoning

	return &Plan{
		Model:              model,
		Seed:               seed,
		PromptTokens:       promptTokens,
		CachedPromptTokens: cached,
		CompletionTokens:   target,
		ReasoningTokens:    reasoning,
		Deltas:             generateDeltas(seed, visible),
		FinishReason:       finish,
		Truncated:          truncated,
	}, nil
}

// ResolveModel reports the model name a request will be served by, or an error
// for an unknown one. Used by the HTTP layer to answer /v1/models-style questions
// and to produce a 404 before any work is done.
func (e *Engine) ResolveModel(name string) (string, *ModelConfig, error) {
	if mc, ok := e.cfg.Models[name]; ok {
		return name, mc, nil
	}
	if e.cfg.FallbackToDefaultModel {
		return e.cfg.DefaultModel, e.cfg.Models[e.cfg.DefaultModel], nil
	}
	return "", nil, fmt.Errorf("%w: %q", ErrUnknownModel, name)
}

// ---------------------------------------------------------------------------
// Deterministic sampling
// ---------------------------------------------------------------------------

// Salts separate the independent random draws made from one request seed.
//
// Distinct salts rather than one sequential stream, because a sequential stream
// couples the draws: adding a draw at the front would shift every later one and
// silently change every recorded length in the project's results. With salts, a
// new draw is a new constant and nothing existing moves.
const (
	saltBucket uint64 = 0x243f6a8885a308d3
	saltLength uint64 = 0x13198a2e03707344
	saltText   uint64 = 0xa4093822299f31d0
	saltFault  uint64 = 0x082efa98ec4e6c89
)

// mix is splitmix64: one round of a well-tested finalizer that turns a seed and a
// salt into a well-distributed 64-bit value. Chosen over hashing because it is
// allocation-free and has no state, so it is safe to call from every concurrent
// request with no coordination.
func mix(seed, salt uint64) uint64 {
	x := seed + salt + 0x9e3779b97f4a7c15
	x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9
	x = (x ^ (x >> 27)) * 0x94d049bb133111eb
	return x ^ (x >> 31)
}

// unit maps a 64-bit value to [0,1) using its top 53 bits, which is the standard
// way to get a uniform double without the low-bit bias of a modulo.
func unit(v uint64) float64 { return float64(v>>11) / float64(1<<53) }

// requestSeed derives a stable seed from the request's semantic content.
//
// What is hashed is exactly what should change the answer: the model, every
// message's role and text, the tool schemas, the response format, the client's
// cap, and the client's own seed if it sent one. What is deliberately NOT hashed
// is the tenant and the request id. Two tenants sending the same prompt must get
// the same completion length, or a fairness experiment measures the mock's noise
// instead of the limiter's scheduling — and a per-request id in the hash would
// destroy determinism outright.
//
// The cap is included because it changes the response, and a seed that ignored it
// would give two different-length responses the same recorded seed, making the log
// misleading about reproducibility.
func requestSeed(req *ChatRequest, model string) uint64 {
	h := fnv.New64a()
	write := func(s string) {
		_, _ = h.Write([]byte(s))
		_, _ = h.Write([]byte{0})
	}
	write(model)
	for i := range req.Messages {
		m := &req.Messages[i]
		write(m.Role)
		write(m.Content.Text())
		write(m.Name)
		write(m.ToolCallID)
		_, _ = h.Write(m.ToolCalls)
	}
	_, _ = h.Write(req.Tools)
	_, _ = h.Write(req.ToolChoice)
	_, _ = h.Write(req.ResponseFormat)
	writeUint := func(v uint64) {
		var b [8]byte
		for i := 0; i < 8; i++ {
			b[i] = byte(v >> (8 * i))
		}
		_, _ = h.Write(b[:])
	}
	writeUint(uint64(req.EffectiveMaxTokens()))
	if req.Seed != nil {
		writeUint(uint64(*req.Seed))
	}
	return h.Sum64()
}

// drawLength samples the completion length from the mixture.
//
// Two independent draws: one picks the bucket, one picks a position inside it.
// Using one draw for both (say, mapping [0,1) across the concatenated ranges)
// would make the within-bucket position correlate with the bucket choice, so the
// tail bucket would only ever produce lengths near its low end and the
// adversarial case the tail exists for would never actually occur.
func drawLength(seed uint64, buckets []LengthBucket) int {
	total := 0.0
	for _, b := range buckets {
		total += b.Weight
	}
	u := unit(mix(seed, saltBucket)) * total
	chosen := buckets[len(buckets)-1]
	acc := 0.0
	for _, b := range buckets {
		acc += b.Weight
		if u < acc {
			chosen = b
			break
		}
	}
	span := chosen.MaxTokens - chosen.MinTokens + 1
	if span <= 1 {
		return chosen.MinTokens
	}
	n := chosen.MinTokens + int(unit(mix(seed, saltLength))*float64(span))
	if n > chosen.MaxTokens {
		// Only reachable if unit() ever returned exactly 1.0, which it cannot;
		// clamped anyway because a length one past the bucket maximum would break
		// the "never exceeds the configured maximum" property a test asserts, and
		// a defensive clamp is cheaper than a proof.
		n = chosen.MaxTokens
	}
	return n
}

// generateDeltas produces n visible completion tokens, each carrying its leading
// space except the first.
//
// The leading space belongs to the token, which is what real tokenizers do and
// what makes strings.Join(Deltas, "") the exact reply text. The alternative —
// emitting bare words and joining with spaces at the end — would make the streamed
// bytes and the non-streamed body differ, and a client that concatenated deltas
// would get text the non-streaming path never produces.
func generateDeltas(seed uint64, n int) []string {
	if n <= 0 {
		return nil
	}
	out := make([]string, 0, n)
	// xorshift64: deterministic, allocation-free, no global state. Seeded with a
	// forced-nonzero value because xorshift's zero state is absorbing and would
	// emit the same word forever.
	x := mix(seed, saltText) | 1
	for i := 0; i < n; i++ {
		x ^= x << 13
		x ^= x >> 7
		x ^= x << 17
		w := lexicon[x%uint64(len(lexicon))]
		if i == 0 {
			out = append(out, w)
		} else {
			out = append(out, " "+w)
		}
	}
	return out
}

// lexicon is the fixed word list the reply is drawn from.
//
// Every entry is at most 4 ASCII letters, and that constraint is load-bearing
// rather than cosmetic: countText charges one token per letter-run of up to 4
// runes and nothing for a single space, so each generated word is exactly one
// token under the mock's own counter. That gives three quantities that must agree
// and do:
//
//	len(Plan.Deltas) == number of streamed content frames == countText(Plan.Text())
//
// A longer word would cost two tokens on a re-count, so a reader who tokenized the
// reply text would get a different number from the reported completion_tokens and
// would be right to distrust the instrument. TestLexiconWordsAreOneTokenEach pins
// the constraint so a later edit that adds "gateway" fails loudly.
//
// The text is not prose and is not trying to be. It is reproducible filler whose
// only job is to tokenise to a count that is known before it is generated.
var lexicon = []string{
	"the", "and", "for", "not", "you", "all", "can", "has", "one", "our",
	"out", "day", "get", "new", "now", "old", "see", "two", "way", "who",
	"did", "its", "let", "put", "say", "she", "too", "use", "that", "with",
	"have", "this", "will", "your", "from", "they", "know", "want", "been",
	"good", "much", "some", "time", "very", "when", "come", "here", "just",
	"like", "long", "make", "many", "over", "such", "take", "than", "them",
	"well", "only", "into", "more", "most", "next", "code", "rate", "hold",
}

// ---------------------------------------------------------------------------
// Independent prompt token counting
// ---------------------------------------------------------------------------

// Framing overheads charged per message and per response.
//
// A chat request is not a bag of text: the provider wraps every message in role
// markers and delimiters and bills for them, which is why an estimator that
// counts only message content under-counts a long conversation of short turns by
// a large factor. The numbers are the ones OpenAI documented for the ChatML
// format, which makes them a defensible stand-in rather than an invention.
const (
	perMessageOverhead = 4
	replyPrimingTokens = 3
	perFieldOverhead   = 1
)

// countPrompt is the mock's own count of a request's prompt tokens.
//
// This is the one place the mock has to count text it did not generate, so it is
// the only place its arithmetic could coincide with the limiter's. It does not:
// the rules are in countText, they are this package's, and they will disagree with
// the limiter's estimator on real input. That disagreement is the estimator error
// the project reports. Sharing a tokenizer would drive the reported error to zero
// by construction, and a zero that is an artifact of shared code is worse than a
// large number that is real.
func (e *Engine) countPrompt(req *ChatRequest, mc *ModelConfig) int {
	n := replyPrimingTokens
	for i := range req.Messages {
		m := &req.Messages[i]
		n += perMessageOverhead
		n += countText(m.Role)
		n += countText(m.Content.Text())
		n += m.Content.NonTextParts() * mc.ImagePartTokens
		if m.Name != "" {
			n += perFieldOverhead + countText(m.Name)
		}
		if m.ToolCallID != "" {
			n += perFieldOverhead + countText(m.ToolCallID)
		}
		if len(m.ToolCalls) > 0 {
			n += countText(string(m.ToolCalls))
		}
	}
	// Tool schemas are billed as prompt tokens by every provider, and on agent
	// traffic they routinely outweigh the messages. Counted over the raw JSON,
	// which over-counts the whitespace a provider would strip — stated rather than
	// silently corrected, because the correction would need to know how each
	// provider canonicalises and none of them publish it.
	if len(req.Tools) > 0 {
		n += countText(string(req.Tools))
	}
	if len(req.ToolChoice) > 0 {
		n += countText(string(req.ToolChoice))
	}
	if len(req.ResponseFormat) > 0 {
		n += countText(string(req.ResponseFormat))
	}
	return n
}

// Chunk sizes for countText. Named constants so a test asserting a boundary
// cannot hardcode a number that drifts from the implementation.
const (
	// runesPerWordToken puts this counter at roughly 4 characters per token on
	// English prose, which is the middle of the band published BPE tokenizers
	// occupy. Calibration matters: a counter 30% denser than every real tokenizer
	// would make the estimator's measured error a property of the yardstick.
	runesPerWordToken = 4
	// runesPerDigitToken matches what cl100k_base and o200k_base do with digit
	// runs, which is the one numeric behaviour real tokenizers agree on.
	runesPerDigitToken = 3
	// runesPerPunctToken is 2 rather than 1 because real vocabularies contain the
	// punctuation clusters JSON and code are made of (`":"`, `},`, `=>`).
	// One-token-per-mark would over-count a tool schema by nearly a factor of two.
	runesPerPunctToken = 2
)

// ideographicFloor is the code point at or above which a rune costs one token by
// itself. U+2E80 starts the contiguous CJK/Kana/Hangul region; every alphabetic
// script whose words are letter-runs sits below it.
const ideographicFloor = 0x2E80

// countText counts prompt tokens in s.
//
// It is NOT a BPE tokenizer and it must not be mistaken for one: no vocabulary,
// no merge table, no training data. It will disagree with tiktoken on real text,
// sometimes by 20%. Nothing here bills anybody. What it is, and all it needs to
// be, is a deterministic function of the bytes it was given, so that the mock's
// reported prompt count is reproducible and the reconciliation has an exact
// ground truth.
//
// The rules, in full — that they fit in a comment is the point:
//
//  1. A run of letters, underscores and apostrophes costs
//     ceil(runes/runesPerWordToken).
//  2. A run of ASCII digits costs ceil(runes/runesPerDigitToken).
//  3. A rune at or above ideographicFloor costs 1 by itself.
//  4. A run of other ASCII punctuation and symbols costs
//     ceil(runes/runesPerPunctToken).
//  5. Any other non-ASCII rune (emoji, symbols, invalid bytes) costs 1.
//  6. A single whitespace character is free — it attaches to the token that
//     follows, as it does in every GPT-family tokenizer. A run of two or more
//     costs 1, because indentation is not free in any real tokenizer and source
//     code is a large share of what a gateway sees.
func countText(s string) int {
	n := 0
	i := 0
	for i < len(s) {
		r, size := utf8.DecodeRuneInString(s[i:])
		switch {
		case isSpace(r):
			j, count := i, 0
			for j < len(s) {
				rr, sz := utf8.DecodeRuneInString(s[j:])
				if !isSpace(rr) {
					break
				}
				count++
				j += sz
			}
			if count >= 2 {
				n++
			}
			i = j

		case r >= ideographicFloor && (unicode.IsLetter(r) || unicode.Is(unicode.Han, r)):
			n++
			i += size

		case isWordRune(r):
			j, count := i, 0
			for j < len(s) {
				rr, sz := utf8.DecodeRuneInString(s[j:])
				if !isWordRune(rr) || rr >= ideographicFloor {
					break
				}
				count++
				j += sz
			}
			n += ceilDiv(count, runesPerWordToken)
			i = j

		case r >= '0' && r <= '9':
			j, count := i, 0
			for j < len(s) && s[j] >= '0' && s[j] <= '9' {
				count++
				j++
			}
			n += ceilDiv(count, runesPerDigitToken)
			i = j

		case r < utf8.RuneSelf:
			j, count := i, 0
			for j < len(s) {
				rr, sz := utf8.DecodeRuneInString(s[j:])
				if rr >= utf8.RuneSelf || isSpace(rr) || isWordRune(rr) || (rr >= '0' && rr <= '9') {
					break
				}
				count++
				j += sz
			}
			n += ceilDiv(count, runesPerPunctToken)
			i = j

		default:
			// Emoji, non-ASCII symbols, and invalid bytes (DecodeRuneInString
			// returns RuneError with size 1 for those, which advances rather than
			// looping forever).
			n++
			i += size
		}
	}
	return n
}

// isWordRune reports whether r belongs to a word run. Digits are excluded so they
// form their own runs at their own density; an apostrophe is included so "don't"
// is one run, matching observed BPE behaviour on contractions.
func isWordRune(r rune) bool {
	return unicode.IsLetter(r) || r == '_' || r == '\''
}

func isSpace(r rune) bool {
	return r == ' ' || r == '\t' || r == '\n' || r == '\r' || r == '\v' || r == '\f'
}

func ceilDiv(a, b int) int {
	if a <= 0 {
		return 0
	}
	return (a + b - 1) / b
}

// clampTenant normalises a tenant identifier taken from a client header.
func clampTenant(s, def string) string {
	s = strings.TrimSpace(s)
	if s == "" {
		return def
	}
	if len(s) > maxTenantLen {
		s = s[:maxTenantLen]
	}
	return s
}
