package tokens

import (
	"encoding/json"
	"testing"
)

// promptFixture is one realistic prompt shape used by the error-bound test.
//
// The shapes are chosen to cover the cases where a chars-per-token estimator is known
// to be worst, not just the case where it is best. A corpus of prose only would let the
// error bound pass while the estimator was 30% low on the agent traffic that actually
// consumes a tenant's tokens-per-minute allowance.
//
//	prose            — the case the ratio table is tuned for.
//	many-short-turns — framing overhead dominates; the case that punishes an estimator
//	                   that drops the per-message constants.
//	code             — dense punctuation and identifiers, fewer chars per token than
//	                   prose in every real tokenizer.
//	json-payload     — the pathological end of the same axis.
//	cjk              — where byte counting over-counts by ~3x and character counting
//	                   under-counts by ~4x.
//	tool-heavy       — schemas larger than the messages, which is ordinary agent shape.
type promptFixture struct {
	name string
	req  *ChatRequest
}

func msg(role, text string) Message {
	return Message{Role: role, Content: NewTextContent(text)}
}

const loremProse = `You are a meticulous technical editor. Rewrite the passage below so that it ` +
	`is clearer and shorter, but do not change any of the technical claims it makes. Preserve the ` +
	`author's voice. If a sentence contains a factual error, leave it in place and add a bracketed ` +
	`note after it rather than silently correcting it, because the author needs to see what you ` +
	`disagreed with. Return only the rewritten passage.`

const userProse = `The limiter sits in front of every model call the company makes, so its ` +
	`dependency tree is its attack surface and its tail latency is its reputation. We measured a ` +
	`p99 of about four milliseconds of added latency, excluding the time the provider itself spends ` +
	`generating, and we think that is the honest number to quote because an end-to-end figure ` +
	`against a mock provider would be dominated by the mock.`

const goCode = `func (r Ratio) Tokens(chars int) int {
	if chars <= 0 {
		return 0
	}
	if r <= 0 {
		r = DefaultRatio
	}
	n := (int64(chars)*100 + int64(r) - 1) / int64(r)
	if n < 1 {
		n = 1
	}
	return int(n)
}`

const jsonPayload = `{"id":"cmpl-7f3a91","object":"chat.completion","created":1735689600,` +
	`"model":"gpt-4o-mini-2024-07-18","choices":[{"index":0,"message":{"role":"assistant",` +
	`"content":"Done."},"finish_reason":"stop"}],"usage":{"prompt_tokens":142,` +
	`"completion_tokens":3,"total_tokens":145}}`

const cjkText = `レートリミッタは会社が行うすべてのモデル呼び出しの前に位置するため、依存関係ツリーが攻撃対象領域となり、テールレイテンシがその評判となります。`

const toolSchema = `[{"type":"function","function":{"name":"search_orders","description":` +
	`"Search a customer's order history by date range, status, and free-text query.",` +
	`"parameters":{"type":"object","properties":{"customer_id":{"type":"string",` +
	`"description":"Opaque customer identifier."},"from":{"type":"string","format":"date"},` +
	`"to":{"type":"string","format":"date"},"status":{"type":"string","enum":["placed",` +
	`"shipped","delivered","cancelled","refunded"]},"query":{"type":"string"},` +
	`"limit":{"type":"integer","minimum":1,"maximum":100}},"required":["customer_id"]}}}]`

func promptFixtures() []promptFixture {
	return []promptFixture{
		{
			name: "prose-system-plus-user",
			req: &ChatRequest{
				Model: "gpt-4o",
				Messages: []Message{
					msg(RoleSystem, loremProse),
					msg(RoleUser, userProse),
				},
			},
		},
		{
			name: "many-short-turns",
			req: &ChatRequest{
				Model: "gpt-4o",
				Messages: []Message{
					msg(RoleSystem, "Be terse."),
					msg(RoleUser, "hi"),
					msg(RoleAssistant, "Hello."),
					msg(RoleUser, "status?"),
					msg(RoleAssistant, "All green."),
					msg(RoleUser, "thanks"),
					msg(RoleAssistant, "Sure."),
					msg(RoleUser, "bye"),
				},
			},
		},
		{
			name: "code-review",
			req: &ChatRequest{
				Model: "claude-sonnet-4-5",
				Messages: []Message{
					msg(RoleSystem, "You review Go for correctness bugs only."),
					msg(RoleUser, goCode),
				},
			},
		},
		{
			name: "json-payload",
			req: &ChatRequest{
				Model: "gpt-4o-mini",
				Messages: []Message{
					msg(RoleUser, "Extract the total token count from this response:\n"+jsonPayload),
				},
			},
		},
		{
			name: "cjk",
			req: &ChatRequest{
				Model: "gemini-2.5-flash",
				Messages: []Message{
					msg(RoleUser, cjkText),
				},
			},
		},
		{
			name: "tool-heavy-agent",
			req: &ChatRequest{
				Model:      "gpt-5",
				Messages:   []Message{msg(RoleUser, "Any refunds for cust_812 last month?")},
				Tools:      json.RawMessage(toolSchema),
				ToolChoice: json.RawMessage(`"auto"`),
			},
		},
		{
			name: "long-single-turn",
			req: &ChatRequest{
				Model: "llama-3.3-70b",
				Messages: []Message{
					msg(RoleSystem, loremProse),
					msg(RoleUser, userProse+"\n\n"+userProse+"\n\n"+goCode),
				},
			},
		},
		{
			name: "named-participants",
			req: &ChatRequest{
				Model: "mistral-large",
				Messages: []Message{
					{Role: RoleSystem, Content: NewTextContent("Moderate the thread."), Name: "moderator"},
					{Role: RoleUser, Content: NewTextContent("The deploy broke staging again."), Name: "alice"},
					{Role: RoleUser, Content: NewTextContent("Rolling back now."), Name: "bob"},
				},
			},
		},
		{
			name: "tool-result-replay",
			req: &ChatRequest{
				Model: "gpt-4.1",
				Messages: []Message{
					msg(RoleUser, "Any refunds for cust_812 last month?"),
					{
						Role:      RoleAssistant,
						ToolCalls: json.RawMessage(`[{"id":"call_a1","type":"function","function":{"name":"search_orders","arguments":"{\"customer_id\":\"cust_812\",\"status\":\"refunded\"}"}}]`),
					},
					{
						Role:       RoleTool,
						ToolCallID: "call_a1",
						Content:    NewTextContent(`{"orders":[{"id":"o-4471","total_cents":8990,"refunded_at":"2026-06-14T09:12:00Z"}]}`),
					},
				},
				Tools: json.RawMessage(toolSchema),
			},
		},
	}
}

// mustUnmarshalReq decodes a request from JSON, so that fixtures exercising the
// union-typed content forms go through the real decoder rather than being hand-built
// (Content's private fields make hand-building the array form impossible from here,
// which is exactly the property the estimator relies on).
func mustUnmarshalReq(t *testing.T, body string) *ChatRequest {
	t.Helper()
	var r ChatRequest
	if err := json.Unmarshal([]byte(body), &r); err != nil {
		t.Fatalf("fixture does not decode: %v", err)
	}
	return &r
}
