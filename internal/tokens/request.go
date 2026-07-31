package tokens

// The request shape lives in this package rather than in a separate wire-vocabulary
// package, and that is a deliberate scoping decision worth stating.
//
// A gateway that proxies /v1/chat/completions needs a full OpenAI-compatible model
// of the request: it re-emits the body upstream, so every field it fails to model
// is a field it silently drops. This project is not that. It is a rate limiter, and
// the only reason it looks at a request body at all is to answer one question —
// how many tokens will this cost — so the only fields it needs are the ones that
// carry token cost:
//
//	messages     the text, plus the per-message framing the chat format imposes.
//	tools        schemas, which every provider bills as prompt tokens and which on
//	             agent traffic outweigh the messages.
//	tool_choice  and response_format, same reason, smaller.
//	max_tokens   the one hard bound on the completion side (see internal/priors).
//
// So the type is defined here, next to its only consumer, at exactly the width the
// estimator can actually count. The alternative — an internal/apiv1 package
// mirroring the full public schema — would be a second surface to keep in sync with
// a wire format this project makes no compatibility promise about, and every field
// in it beyond the list above would be dead weight that reads as a promise.
//
// The honest consequence: ChatRequest is NOT a faithful OpenAI request and must not
// be used to re-serialize one. It has no Extra map, so unmodelled fields are lost
// on marshal. A future component in this repo that proxies rather than measures
// needs its own type, and should not reach for this one.

import (
	"bytes"
	"encoding/json"
	"fmt"
)

// Role constants for chat messages. The set is closed in the OpenAI schema, and
// roleTokens depends on that closure to charge one token for the common roles.
const (
	RoleSystem    = "system"
	RoleUser      = "user"
	RoleAssistant = "assistant"
	RoleTool      = "tool"
)

// ChatRequest is the token-bearing subset of an OpenAI-compatible chat completion
// request. See the file comment for what it deliberately omits.
type ChatRequest struct {
	Model    string    `json:"model"`
	Messages []Message `json:"messages"`

	// MaxTokens and MaxCompletionTok are both in the wild: OpenAI deprecated
	// max_tokens in favour of max_completion_tokens but did not remove it, and
	// clients send both spellings. EffectiveMaxTokens collapses them, because the
	// admission path needs exactly one answer to "what is the hard ceiling".
	MaxTokens        *int `json:"max_tokens,omitempty"`
	MaxCompletionTok *int `json:"max_completion_tokens,omitempty"`

	// Stream matters to the limiter even though it costs no tokens: a streaming
	// request's completion length is not known until the stream ends, which is the
	// entire reason the reserve-then-reconcile design exists.
	Stream bool `json:"stream,omitempty"`

	Tools          json.RawMessage `json:"tools,omitempty"`
	ToolChoice     json.RawMessage `json:"tool_choice,omitempty"`
	ResponseFormat json.RawMessage `json:"response_format,omitempty"`
}

// EffectiveMaxTokens returns the completion ceiling the client asked for,
// honouring either spelling, or 0 when unset.
//
// Zero means "unset", never "zero tokens". A limiter that read an explicit
// max_tokens:0 as a zero-token reservation would admit that request for free, and
// a client can send it, so the distinction is load-bearing rather than pedantic.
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

// Message is a single chat message.
type Message struct {
	Role       string          `json:"role"`
	Content    Content         `json:"content,omitempty"`
	Name       string          `json:"name,omitempty"`
	ToolCalls  json.RawMessage `json:"tool_calls,omitempty"`
	ToolCallID string          `json:"tool_call_id,omitempty"`
}

// Content is a message body that may arrive either as a bare string or as an array
// of typed parts (text, image_url, input_audio, ...).
//
// Both forms are legal and both are common, so a limiter that rejected the array
// form would 400 requests the provider would have accepted. The fields are private
// because the flattened text and the non-text flag are computed once at decode time
// and must not be settable independently of the raw JSON they describe.
//
// Flattening at decode rather than on demand is a change from the obvious design,
// and the reason is the hot path: EstimatePrompt runs before every admission
// decision, and re-parsing array-form content there would allocate on every
// request that carries an image. Decoding already walked the parts, so the two
// facts the estimator needs are free at that point.
type Content struct {
	// raw is the exact JSON that arrived, or nil if the field was absent.
	raw json.RawMessage
	// text is the concatenated text of the text parts (or the whole string, for
	// the string form).
	text string
	// isString records which form arrived, so the estimator can skip the non-text
	// question entirely for the common case.
	isString bool
	// hasNonText records that at least one part was not text. Computed at decode
	// time; see the type comment.
	hasNonText bool
}

// NewTextContent builds string-form content, for callers constructing a request in
// code rather than decoding one.
func NewTextContent(s string) Content {
	b, _ := json.Marshal(s)
	return Content{raw: b, text: s, isString: true}
}

// UnmarshalJSON accepts a string, null, or an array of parts.
func (c *Content) UnmarshalJSON(b []byte) error {
	trimmed := bytes.TrimSpace(b)
	c.raw = append(c.raw[:0], trimmed...)
	c.text, c.isString, c.hasNonText = "", false, false
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		// A present-but-null content is legal for an assistant message that carries
		// only tool_calls. It is not an error and it is not unknown; it is empty.
		return nil
	}
	switch trimmed[0] {
	case '"':
		var s string
		if err := json.Unmarshal(trimmed, &s); err != nil {
			return err
		}
		c.text, c.isString = s, true
		return nil
	case '[':
		var parts []contentPart
		if err := json.Unmarshal(trimmed, &parts); err != nil {
			return fmt.Errorf("content array: %w", err)
		}
		var sb bytes.Buffer
		for _, p := range parts {
			switch {
			case p.Type == "text" || (p.Type == "" && p.Text != ""):
				if sb.Len() > 0 {
					sb.WriteByte('\n')
				}
				sb.WriteString(p.Text)
			case p.Type != "":
				// An image or audio part. Its token cost is model-specific and not
				// derivable from the URL or the base64 length, so the estimate over
				// this message becomes a floor rather than an estimate. Estimate
				// carries that distinction; nothing here pretends the part is free.
				c.hasNonText = true
			}
		}
		c.text = sb.String()
		return nil
	default:
		return fmt.Errorf("content must be a string, null, or an array; got %q", firstByte(trimmed))
	}
}

// MarshalJSON re-emits content in exactly the form it arrived in.
//
// Present despite this package never proxying a request, because without it
// json.Marshal would see only unexported fields and silently emit {} — a
// data-losing default that a future caller would discover from a provider 400
// rather than from a compile error.
func (c Content) MarshalJSON() ([]byte, error) {
	if len(c.raw) == 0 {
		return []byte("null"), nil
	}
	return c.raw, nil
}

// Text returns the flattened text of the content.
func (c Content) Text() string { return c.text }

// IsString reports whether the content arrived as a bare JSON string.
func (c Content) IsString() bool { return c.isString }

// Present reports whether the field was set to anything other than null.
func (c Content) Present() bool {
	return len(c.raw) > 0 && !bytes.Equal(c.raw, []byte("null"))
}

// HasNonTextParts reports whether array-form content carried parts this package
// cannot count (images, audio).
func (c Content) HasNonTextParts() bool { return c.hasNonText }

type contentPart struct {
	Type string `json:"type"`
	Text string `json:"text,omitempty"`
}

// Usage is the token accounting a provider reports, which is what the limiter
// reconciles its reservation against when a stream ends.
//
// CompletionTokens already includes any hidden reasoning tokens: every provider
// that emits them bills them as output and folds them into this field.
// ReasoningTokens is broken out for observability only, and a caller that added it
// to CompletionTokens would double-count a thinking model. The failure mode in the
// other direction is worse and is the reason this is written down: a completion
// prior fed the visible text length instead of CompletionTokens would under-reserve
// a reasoning model by an order of magnitude or more.
type Usage struct {
	PromptTokens            int                      `json:"prompt_tokens"`
	CompletionTokens        int                      `json:"completion_tokens"`
	TotalTokens             int                      `json:"total_tokens"`
	CompletionTokensDetails *CompletionTokensDetails `json:"completion_tokens_details,omitempty"`
}

// CompletionTokensDetails breaks the completion count down.
type CompletionTokensDetails struct {
	ReasoningTokens int `json:"reasoning_tokens,omitempty"`
}

// ReasoningTokens returns the hidden reasoning tokens already included in
// CompletionTokens, or 0 if the provider reported none.
func (u *Usage) ReasoningTokens() int {
	if u == nil || u.CompletionTokensDetails == nil {
		return 0
	}
	return u.CompletionTokensDetails.ReasoningTokens
}

func firstByte(b []byte) string {
	if len(b) == 0 {
		return ""
	}
	return string(b[:1])
}
