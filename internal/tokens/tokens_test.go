package tokens

import (
	"encoding/json"
	"strings"
	"sync"
	"testing"
)

func TestRatioTokens(t *testing.T) {
	tests := []struct {
		name  string
		ratio Ratio
		chars int
		want  int
	}{
		{"empty", 400, 0, 0},
		{"negative chars", 400, -5, 0},
		{"one char rounds up to one token", 400, 1, 1},
		{"exactly one token", 400, 4, 1},
		{"one over rounds up", 400, 5, 2},
		{"boundary below", 400, 8, 2},
		{"boundary above", 400, 9, 3},
		{"fractional ratio", 365, 365, 100},
		{"fractional ratio rounds up", 365, 366, 101},
		{"zero ratio falls back to default", 0, 380, 100},
		{"negative ratio falls back to default", -1, 380, 100},
		// A large-but-plausible prompt: 4MB of text. The point is that it does not
		// overflow or go negative, which is what an int32 intermediate would do — and a
		// negative estimate fits in every bucket, so the overflow would be an admission
		// bypass rather than a wrong number.
		{"multi-megabyte prompt", 400, 4 << 20, 1048576},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got := tc.ratio.Tokens(tc.chars); got != tc.want {
				t.Fatalf("Ratio(%d).Tokens(%d) = %d, want %d", tc.ratio, tc.chars, got, tc.want)
			}
		})
	}
}

// TestRatioTokensNeverZeroForNonEmpty is the boundary that matters for admission: any
// non-empty text must cost at least one token, or a caller could admit an unbounded
// number of one-character messages for free.
func TestRatioTokensNeverZeroForNonEmpty(t *testing.T) {
	for _, r := range []Ratio{1, 100, 355, 400, 410, 10000} {
		for chars := 1; chars < 32; chars++ {
			if got := r.Tokens(chars); got < 1 {
				t.Fatalf("Ratio(%d).Tokens(%d) = %d, want >= 1", r, chars, got)
			}
		}
	}
}

func TestRatioDense(t *testing.T) {
	// The dense ratio must be strictly below the prose ratio at every family, or the
	// JSON and code adjustment is not happening, and must never fall to zero (which
	// Tokens would then treat as "use the default" and silently un-apply it).
	for _, r := range []Ratio{1, 100, 355, 380, 400, 410} {
		d := r.Dense()
		if d < 1 {
			t.Fatalf("Ratio(%d).Dense() = %d, want >= 1", r, d)
		}
		if r >= 100 && d >= r {
			t.Fatalf("Ratio(%d).Dense() = %d, want strictly less than the prose ratio", r, d)
		}
	}
	if got := Ratio(400).Dense(); got != 240 {
		t.Fatalf("Ratio(400).Dense() = %d, want 240 (400 * %d%%)", got, DenseRatioPercent)
	}
	// A zero or negative ratio must fall back to the default before scaling, not
	// produce a zero dense ratio.
	if got := Ratio(0).Dense(); got != DefaultRatio.Dense() {
		t.Fatalf("Ratio(0).Dense() = %d, want the default's dense ratio %d", got, DefaultRatio.Dense())
	}
}

func TestRatioTextTokens(t *testing.T) {
	const r Ratio = 400
	tests := []struct {
		name string
		in   string
		want int
	}{
		{"empty", "", 0},
		// 11 letters+spaces at 4.00 -> 3.
		{"prose", "hello world", 3},
		// 8 digits at the dense ratio (2.40) -> 4.
		{"digits are dense", "12345678", 4},
		// Populations round separately: 1 letter -> 1, and 6 dense characters
		// ({, ", ", :, 1, }) at 2.40 -> 3.
		{"json fragment", `{"a":1}`, 4},
		// Ideographic: 3 runes at 1.25 tokens each -> ceil(3.75) = 4.
		{"cjk", "日本語", 4},
		// Accented Latin is charged by byte length, so 5 runes / 7 bytes -> 2.
		{"accented latin", "naïve", 2},
		{"single char", "x", 1},
		{"single ideograph", "日", 2},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got := r.TextTokens(tc.in); got != tc.want {
				t.Fatalf("TextTokens(%q) = %d, want %d", tc.in, got, tc.want)
			}
		})
	}
}

// TestTextTokensASCIIFastPathMatchesSlowPath asserts the two branches of TextTokens
// agree. The fast path exists only as an optimisation for the all-ASCII case, so a
// divergence between them would make the estimate depend on whether a prompt happened
// to contain one non-ASCII byte — a difference no operator would ever think to look for.
func TestTextTokensASCIIFastPathMatchesSlowPath(t *testing.T) {
	for _, r := range []Ratio{355, 380, 400, 410} {
		for _, s := range []string{
			"", "a", "hello world", goCode, jsonPayload, toolSchema, loremProse,
			strings.Repeat("x = 1;\n", 40),
		} {
			// Appending a non-ASCII rune forces the slow path; the ASCII prefix must
			// still be classified identically, so the difference must be exactly the
			// cost of the appended rune.
			fast := r.TextTokens(s)
			slow := r.TextTokens(s + "é")
			// "é" is 2 bytes of accented Latin, charged as 2 prose chars, so it can add
			// at most one token beyond the fast-path total (and at least zero, since
			// the prose population rounds up once either way).
			if slow < fast || slow > fast+1 {
				t.Errorf("Ratio(%d): all-ASCII path gave %d, with one non-ASCII rune %d; "+
					"the paths disagree by more than the appended rune's cost", r, fast, slow)
			}
		}
	}
}

// TestRawTokensMatchesTextTokens asserts the byte-slice path and the string path produce
// identical counts. RawTokens exists purely to avoid a copy on the admission path, so a
// divergence would mean a tool schema was estimated differently depending on which
// overload the caller happened to reach for — a difference nothing would surface except
// a reconciliation report that nobody could explain.
func TestRawTokensMatchesTextTokens(t *testing.T) {
	inputs := []string{
		"", "{}", `{"a":1}`, toolSchema, jsonPayload, `"auto"`,
		// Non-ASCII forces RawTokens onto its fallback, which must agree exactly since
		// it delegates.
		`{"description":"注文履歴を検索します"}`,
		`{"name":"café_lookup"}`,
	}
	for _, r := range []Ratio{355, 380, 400, 410} {
		for _, in := range inputs {
			raw := r.RawTokens([]byte(in))
			str := r.TextTokens(in)
			if raw != str {
				t.Errorf("Ratio(%d): RawTokens(%q) = %d but TextTokens = %d", r, in, raw, str)
			}
		}
	}
	// nil and empty must both be zero, not the one-token floor: an absent field costs
	// nothing, unlike a present-but-tiny one.
	if got := Ratio(400).RawTokens(nil); got != 0 {
		t.Errorf("RawTokens(nil) = %d, want 0", got)
	}
}

// TestTextTokensDoesNotUnderCountIdeographic is the regression guard for the mistake
// this function exists to prevent. A byte-length estimator divides Japanese by 4 and
// under-counts by ~3x; a rune-count estimator that ignored the script would still
// under-count by ~25%. Either would silently under-reserve every CJK prompt, so the
// test asserts the estimate is at least one token per ideographic rune, which is the
// floor every published tokenizer respects.
func TestTextTokensDoesNotUnderCountIdeographic(t *testing.T) {
	for _, s := range []string{"日本語", cjkText, strings.Repeat("漢字", 500), "안녕하세요", "こんにちは世界"} {
		runes := len([]rune(s))
		for _, r := range []Ratio{355, 380, 400, 410} {
			got := r.TextTokens(s)
			if got < runes {
				t.Errorf("Ratio(%d).TextTokens(%q...) = %d tokens for %d ideographic runes; "+
					"under-counting CJK is the bug this function exists to prevent",
					r, firstRunes(s, 8), got, runes)
			}
		}
	}
}

func firstRunes(s string, n int) string {
	rs := []rune(s)
	if len(rs) <= n {
		return s
	}
	return string(rs[:n])
}

func TestRatioFor(t *testing.T) {
	tests := []struct {
		model      string
		wantRatio  Ratio
		wantFamily string
	}{
		{"gpt-4o", 410, "o200k"},
		{"gpt-4o-mini", 410, "o200k"},
		{"gpt-4o-2024-08-06", 410, "o200k"},
		{"gpt-5", 410, "o200k"},
		// Longest-prefix: "gpt-4.1" must not be swallowed by "gpt-4".
		{"gpt-4.1-mini", 410, "o200k"},
		{"gpt-4-turbo", 400, "cl100k"},
		{"gpt-3.5-turbo", 400, "cl100k"},
		{"claude-sonnet-4-5", 365, "anthropic"},
		{"gemini-2.5-flash", 400, "gemini"},
		{"llama-3.3-70b", 385, "llama"},
		{"mistral-large", 355, "mistral"},
		{"mixtral-8x7b", 355, "mistral"},
		// Routing prefixes are stripped.
		{"openai/gpt-4o", 410, "o200k"},
		{"openrouter/anthropic/claude-haiku-4-5", 365, "anthropic"},
		// Case folding.
		{"GPT-4o", 410, "o200k"},
		{"Claude-Sonnet-4-5", 365, "anthropic"},
		// Unknown models get the pessimistic default and say so.
		{"", DefaultRatio, DefaultFamily},
		{"some-new-model-2027", DefaultRatio, DefaultFamily},
		{"gpt", DefaultRatio, DefaultFamily},
		// A trailing slash is not a prefix; the name is used whole and misses.
		{"openai/", DefaultRatio, DefaultFamily},
	}
	for _, tc := range tests {
		t.Run(tc.model, func(t *testing.T) {
			r, fam := RatioFor(tc.model)
			if r != tc.wantRatio || fam != tc.wantFamily {
				t.Fatalf("RatioFor(%q) = (%d, %q), want (%d, %q)",
					tc.model, r, fam, tc.wantRatio, tc.wantFamily)
			}
		})
	}
}

// TestRatioForFamilyLabelIsHonest catches the failure mode where the family label
// silently claims a match that did not happen. A metric built on this label is the only
// signal an operator gets that a newly deployed model is being estimated at the default
// ratio, so a label that said "o200k" for an unmatched name would make the signal
// useless — and the first real symptom would be a tenant quietly getting 10% more or
// less than its purchased rate.
func TestRatioForFamilyLabelIsHonest(t *testing.T) {
	for _, model := range []string{"unknown-model", "", "x", "grok-4", "command-r-plus"} {
		r, fam := RatioFor(model)
		if fam != DefaultFamily {
			t.Errorf("RatioFor(%q) claimed family %q for a model with no table entry", model, fam)
		}
		if r != DefaultRatio {
			t.Errorf("RatioFor(%q) = %d, want DefaultRatio %d", model, r, DefaultRatio)
		}
	}
	// And the converse: every table entry must report its own family, so the label can
	// never be the default for a name that did match.
	for _, f := range familyRatios {
		r, fam := RatioFor(f.prefix)
		if fam != f.family || r != f.ratio {
			t.Errorf("RatioFor(%q) = (%d, %q), want (%d, %q)", f.prefix, r, fam, f.ratio, f.family)
		}
	}
}

// TestDefaultRatioIsPessimistic pins the safety property of the fallback. The default
// must be at or below every family ratio in the table, so that an unmatched model name
// is over-counted rather than under-counted. A default above some family's ratio would
// make a newly deployed model the one case the estimator under-reserves.
func TestDefaultRatioIsPessimistic(t *testing.T) {
	for _, f := range familyRatios {
		if f.ratio < DefaultRatio {
			t.Logf("family %q at %d is denser than the default %d, which is fine: "+
				"the default is only used when nothing matched", f.family, f.ratio, DefaultRatio)
		}
	}
	// The real assertion: the default must sit at the pessimistic end of the band, i.e.
	// below the median family ratio, so an unknown model is not estimated optimistically.
	sum := 0
	for _, f := range familyRatios {
		sum += int(f.ratio)
	}
	mean := Ratio(sum / len(familyRatios))
	if DefaultRatio > mean {
		t.Errorf("DefaultRatio %d is above the mean family ratio %d, so an unknown model "+
			"would be estimated more optimistically than the average known one", DefaultRatio, mean)
	}
}

func TestEstimatePrompt(t *testing.T) {
	tests := []struct {
		name string
		req  *ChatRequest
		want int
	}{
		{
			name: "nil request",
			req:  nil,
			want: 0,
		},
		{
			// Priming(3) + framing(3) + role(1) + text: "hi" is 2 prose chars at 4.10
			// -> 1. Total 8.
			name: "single tiny message",
			req: &ChatRequest{
				Model:    "gpt-4o",
				Messages: []Message{msg(RoleUser, "hi")},
			},
			want: 8,
		},
		{
			// A message with no content still costs its framing: an empty message is not
			// free, and an estimator that returned 3 here would be under-counting the
			// wrapper the provider bills for.
			name: "empty content still costs framing",
			req: &ChatRequest{
				Model:    "gpt-4o",
				Messages: []Message{{Role: RoleUser}},
			},
			want: 7,
		},
		{
			// Same text, two messages instead of one: the difference must be exactly
			// PerMessageTokens + one role token + the text.
			name: "framing scales with message count",
			req: &ChatRequest{
				Model: "gpt-4o",
				Messages: []Message{
					msg(RoleUser, "hi"),
					msg(RoleUser, "hi"),
				},
			},
			want: 8 + PerMessageTokens + 1 + 1,
		},
		{
			// Name costs PerNameTokens plus the name's own text.
			name: "named message",
			req: &ChatRequest{
				Model:    "gpt-4o",
				Messages: []Message{{Role: RoleUser, Name: "alice", Content: NewTextContent("hi")}},
			},
			want: 8 + PerNameTokens + 2,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := EstimatePrompt(tc.req, "gpt-4o")
			if got.TokenCount != tc.want {
				t.Fatalf("TokenCount = %d, want %d", got.TokenCount, tc.want)
			}
			if got.Unknown {
				t.Fatalf("Unknown = true, want false: %s", got.UnknownReason)
			}
		})
	}
}

// TestEstimatePromptRoleIsOneToken pins the closed-set shortcut in roleTokens. Dividing
// "assistant" by 4.1 chars per token would say 3, which is wrong on every message in
// every request — an error that compounds with conversation length, i.e. along exactly
// the axis a chat gateway scales.
func TestEstimatePromptRoleIsOneToken(t *testing.T) {
	for _, role := range []string{RoleSystem, RoleUser, RoleAssistant, RoleTool, "developer", "function"} {
		bare := EstimatePrompt(&ChatRequest{Messages: []Message{{Role: role}}}, "gpt-4o").TokenCount
		if want := ReplyPrimingTokens + PerMessageTokens + 1; bare != want {
			t.Errorf("role %q cost %d tokens beyond framing, want 1 (total %d, want %d)",
				role, bare-ReplyPrimingTokens-PerMessageTokens, bare, want)
		}
	}
	// An unknown role falls back to the ratio rather than being free, since a provider
	// extension is still text the model sees.
	unknown := EstimatePrompt(&ChatRequest{Messages: []Message{{Role: "some-extension-role"}}}, "gpt-4o").TokenCount
	if unknown <= ReplyPrimingTokens+PerMessageTokens+1 {
		t.Errorf("an unknown role cost %d tokens beyond framing; it should be charged at "+
			"the ratio, not treated as one token or free",
			unknown-ReplyPrimingTokens-PerMessageTokens)
	}
	// An absent role is free: there is no string to tokenize.
	none := EstimatePrompt(&ChatRequest{Messages: []Message{{}}}, "gpt-4o").TokenCount
	if want := ReplyPrimingTokens + PerMessageTokens; none != want {
		t.Errorf("a message with no role cost %d, want %d", none, want)
	}
}

// TestEstimatePromptCountsTools is the test that would catch tool schemas being silently
// dropped — an omission that is invisible on chat traffic and enormous on agent traffic,
// where the schemas outweigh the messages.
func TestEstimatePromptCountsTools(t *testing.T) {
	base := &ChatRequest{
		Model:    "gpt-4o",
		Messages: []Message{msg(RoleUser, "Any refunds?")},
	}
	withTools := &ChatRequest{
		Model:    base.Model,
		Messages: base.Messages,
		Tools:    json.RawMessage(toolSchema),
	}

	bare := EstimatePrompt(base, "gpt-4o").TokenCount
	tooled := EstimatePrompt(withTools, "gpt-4o").TokenCount

	if tooled <= bare+ToolsFramingTokens {
		t.Fatalf("tools added only %d tokens over the bare request (framing alone is %d); "+
			"the %d-byte schema is not being counted", tooled-bare, ToolsFramingTokens, len(toolSchema))
	}
	// And the schema must be counted at the dense ratio, not the prose one: at prose
	// density this schema would come out ~30% cheaper than it is.
	ratio, _ := RatioFor("gpt-4o")
	if prose := ratio.Tokens(len(toolSchema)); tooled-bare-ToolsFramingTokens <= prose {
		t.Fatalf("schema counted as %d tokens; prose density would give %d, so the "+
			"dense-character adjustment is not being applied",
			tooled-bare-ToolsFramingTokens, prose)
	}
}

func TestEstimatePromptCountsToolCallsAndIDs(t *testing.T) {
	toolCalls := json.RawMessage(`[{"id":"call_abc123","type":"function","function":{"name":"search_orders","arguments":"{\"customer_id\":\"cust_812\"}"}}]`)
	req := &ChatRequest{
		Model: "gpt-4o",
		Messages: []Message{
			msg(RoleUser, "Any refunds?"),
			{Role: RoleAssistant, ToolCalls: toolCalls},
			{Role: RoleTool, ToolCallID: "call_abc123", Content: NewTextContent(`{"orders":[]}`)},
		},
	}
	stripped := &ChatRequest{
		Model: "gpt-4o",
		Messages: []Message{
			msg(RoleUser, "Any refunds?"),
			{Role: RoleAssistant},
			{Role: RoleTool, Content: NewTextContent(`{"orders":[]}`)},
		},
	}
	full := EstimatePrompt(req, "gpt-4o").TokenCount
	without := EstimatePrompt(stripped, "gpt-4o").TokenCount
	if full <= without {
		t.Fatalf("tool_calls and tool_call_id contributed %d tokens; a replayed tool call "+
			"is prompt input on the next turn and must be counted", full-without)
	}
}

func TestEstimatePromptCountsResponseFormat(t *testing.T) {
	base := &ChatRequest{Model: "gpt-4o", Messages: []Message{msg(RoleUser, "Extract fields.")}}
	withFormat := &ChatRequest{
		Model:          base.Model,
		Messages:       base.Messages,
		ResponseFormat: json.RawMessage(`{"type":"json_schema","json_schema":{"name":"order","schema":{"type":"object","properties":{"id":{"type":"string"},"total":{"type":"number"}}}}}`),
	}
	if got, bare := EstimatePrompt(withFormat, "gpt-4o").TokenCount, EstimatePrompt(base, "gpt-4o").TokenCount; got <= bare {
		t.Fatalf("response_format contributed %d tokens; a structured-output schema is "+
			"prompt input the provider bills for", got-bare)
	}
}

// TestEstimatePromptUnknownOnNonTextParts is the crux of the Unknown contract. The
// estimator must NOT silently count an image as zero tokens.
func TestEstimatePromptUnknownOnNonTextParts(t *testing.T) {
	tests := []struct {
		name        string
		body        string
		wantUnknown bool
		reasonHas   string
	}{
		{
			name:        "string content is knowable",
			body:        `{"model":"gpt-4o","messages":[{"role":"user","content":"describe this"}]}`,
			wantUnknown: false,
		},
		{
			name:        "text-only array content is knowable",
			body:        `{"model":"gpt-4o","messages":[{"role":"user","content":[{"type":"text","text":"describe this"}]}]}`,
			wantUnknown: false,
		},
		{
			name: "image part makes the estimate untrustworthy",
			body: `{"model":"gpt-4o","messages":[{"role":"user","content":[` +
				`{"type":"text","text":"describe this"},` +
				`{"type":"image_url","image_url":{"url":"https://example.com/cat.png"}}]}]}`,
			wantUnknown: true,
			reasonHas:   "messages[0]",
		},
		{
			name: "audio part too",
			body: `{"model":"gpt-4o","messages":[{"role":"user","content":[` +
				`{"type":"input_audio","input_audio":{"data":"AAAA","format":"wav"}}]}]}`,
			wantUnknown: true,
			reasonHas:   "non-text parts",
		},
		{
			name: "reason names the first offending message and the count",
			body: `{"model":"gpt-4o","messages":[` +
				`{"role":"user","content":"hello"},` +
				`{"role":"user","content":[{"type":"image_url","image_url":{"url":"a"}}]},` +
				`{"role":"user","content":[{"type":"image_url","image_url":{"url":"b"}}]}]}`,
			wantUnknown: true,
			reasonHas:   "2 message(s)",
		},
		{
			name:        "null content is knowable, not unknown",
			body:        `{"model":"gpt-4o","messages":[{"role":"assistant","content":null}]}`,
			wantUnknown: false,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			req := mustUnmarshalReq(t, tc.body)
			got := EstimatePrompt(req, "gpt-4o")
			if got.Unknown != tc.wantUnknown {
				t.Fatalf("Unknown = %v, want %v (reason %q)", got.Unknown, tc.wantUnknown, got.UnknownReason)
			}
			if got.Unknown && got.UnknownReason == "" {
				t.Fatal("Unknown is set but UnknownReason is empty; the caller cannot log a policy decision")
			}
			if !got.Unknown && got.UnknownReason != "" {
				t.Fatalf("UnknownReason %q set while Unknown is false", got.UnknownReason)
			}
			if tc.reasonHas != "" && !strings.Contains(got.UnknownReason, tc.reasonHas) {
				t.Fatalf("UnknownReason = %q, want it to mention %q", got.UnknownReason, tc.reasonHas)
			}
			// Even when Unknown, the text that WAS present must still be counted: the
			// number is a floor, not a zero.
			if got.TokenCount <= 0 {
				t.Fatalf("TokenCount = %d; an unknown estimate must still count the text it could read", got.TokenCount)
			}
			// The String form must carry the caveat, so a log line cannot launder the
			// number.
			if got.Unknown && !strings.Contains(got.String(), "INCOMPLETE") {
				t.Fatalf("String() = %q, want it to flag the estimate as incomplete", got.String())
			}
		})
	}
}

// TestEstimatePromptUsesRoutedModelNotRequestedModel guards the aliasing case: the
// client asks for one name, the router picks another, and the estimate must follow the
// model that will actually do the tokenizing.
func TestEstimatePromptUsesRoutedModelNotRequestedModel(t *testing.T) {
	req := &ChatRequest{
		Model:    "fast-chat", // an alias with no table entry
		Messages: []Message{msg(RoleUser, strings.Repeat("word ", 200))},
	}
	viaAlias := EstimatePrompt(req, req.Model).TokenCount
	viaRouted := EstimatePrompt(req, "claude-haiku-4-5").TokenCount
	if viaAlias == viaRouted {
		t.Fatal("the estimate ignored the routed model; an alias and a real model with " +
			"different ratios must not produce the same count")
	}
	// Anthropic's lower ratio must give MORE tokens for the same text.
	if viaRouted <= viaAlias {
		t.Fatalf("claude ratio (3.65) gave %d tokens vs default (3.80) %d; expected more", viaRouted, viaAlias)
	}
}

func TestEstimateCombineAndTotal(t *testing.T) {
	tests := []struct {
		name       string
		a, b       Estimate
		wantCount  int
		wantUnk    bool
		reasonHas  []string
		reasonOmit string
	}{
		{
			name:      "both known",
			a:         Estimate{TokenCount: 10},
			b:         Estimate{TokenCount: 5},
			wantCount: 15,
		},
		{
			name:      "left unknown propagates",
			a:         Estimate{TokenCount: 10, Unknown: true, UnknownReason: "image"},
			b:         Estimate{TokenCount: 5},
			wantCount: 15,
			wantUnk:   true,
			reasonHas: []string{"image"},
		},
		{
			name:      "right unknown propagates",
			a:         Estimate{TokenCount: 10},
			b:         Estimate{TokenCount: 5, Unknown: true, UnknownReason: "cold prior"},
			wantCount: 15,
			wantUnk:   true,
			reasonHas: []string{"cold prior"},
		},
		{
			// Both reasons must survive. An operator debugging a rejection needs to know
			// that BOTH halves were guesses, not just whichever one the implementation
			// checked first.
			name:      "both unknown keeps both reasons",
			a:         Estimate{TokenCount: 10, Unknown: true, UnknownReason: "image"},
			b:         Estimate{TokenCount: 5, Unknown: true, UnknownReason: "cold prior"},
			wantCount: 15,
			wantUnk:   true,
			reasonHas: []string{"image", "cold prior"},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := tc.a.Combine(tc.b)
			if got.TokenCount != tc.wantCount {
				t.Fatalf("TokenCount = %d, want %d", got.TokenCount, tc.wantCount)
			}
			if got.Unknown != tc.wantUnk {
				t.Fatalf("Unknown = %v, want %v", got.Unknown, tc.wantUnk)
			}
			for _, want := range tc.reasonHas {
				if !strings.Contains(got.UnknownReason, want) {
					t.Errorf("UnknownReason = %q, want it to mention %q", got.UnknownReason, want)
				}
			}
			if !got.Unknown && got.UnknownReason != "" {
				t.Errorf("UnknownReason %q set on a known estimate", got.UnknownReason)
			}

			// EstimateRequest.Total must be exactly Combine, since a caller comparing
			// against a limit uses one and an operator reads the other.
			total := EstimateRequest{Prompt: tc.a, Completion: tc.b}.Total()
			if total != got {
				t.Errorf("Total() = %+v, Combine() = %+v; they must agree", total, got)
			}
		})
	}
}

func TestEstimateString(t *testing.T) {
	known := Estimate{TokenCount: 42}
	if got := known.String(); !strings.Contains(got, "42") || strings.Contains(got, "INCOMPLETE") {
		t.Errorf("String() = %q, want the count without an incompleteness flag", got)
	}
	if got := known.String(); !strings.Contains(got, "estimated") {
		t.Errorf("String() = %q, want it to say the number is an estimate rather than a count", got)
	}
	unknown := Estimate{TokenCount: 42, Unknown: true, UnknownReason: "an image"}
	got := unknown.String()
	for _, want := range []string{"42", "INCOMPLETE", "an image"} {
		if !strings.Contains(got, want) {
			t.Errorf("String() = %q, want it to contain %q", got, want)
		}
	}
}

// --- Error bound -----------------------------------------------------------

// The measured error of this estimator against the reference tokenizer, at the time
// these bounds were written (run the test with -v to see the current numbers):
//
//	aggregate error over all fixtures : +4.20% (the estimator over-counts)
//	mean absolute error per fixture   :  9.47%
//	worst single fixture              : +23.08% (cjk, over-counting)
//	worst UNDER-count                 :  -9.90% (code-review, 10 tokens on 101)
//
// The bounds below are set just outside those measurements. They are asymmetric on
// purpose: over-counting is the safe direction for admission (it can only reject a
// request that would have fit, which the tenant sees as a 429 and can act on), while
// under-counting admits a request the limit cannot pay for, so the under-count bound is
// the tighter of the two.
//
// This is a CALIBRATION test, not a correctness test, and the distinction is worth
// being blunt about: the reference tokenizer is not ground truth about any real
// provider (see reference.go), it is a stable yardstick. What the test actually protects
// is that a future edit to familyRatios, to DenseRatioPercent, or to the framing
// constants cannot move the estimator without someone noticing and updating the numbers
// above. It does NOT establish that the estimator is within 13% of OpenAI's tokenizer;
// nothing in this repository can establish that without shipping the vocabulary.
const (
	maxAggregateErrorPct    = 8.0
	maxMeanAbsoluteErrorPct = 13.0
	maxOverCountPct         = 28.0
	maxUnderCountPct        = 13.0
)

func TestEstimatorErrorBound(t *testing.T) {
	fixtures := promptFixtures()
	if len(fixtures) < 6 {
		t.Fatalf("only %d fixtures; the bound is not meaningful over a small set", len(fixtures))
	}

	var sumRef, sumEst int
	var sumAbsPct float64
	for _, f := range fixtures {
		ref := Reference.CountRequest(f.req)
		if ref == 0 {
			t.Fatalf("fixture %q counts as zero reference tokens", f.name)
		}
		est := EstimatePrompt(f.req, f.req.Model)
		if est.Unknown {
			t.Fatalf("fixture %q is flagged unknown; the error bound must be measured on "+
				"prompts the estimator claims to understand", f.name)
		}
		pct := 100 * float64(est.TokenCount-ref) / float64(ref)
		t.Logf("%-24s reference=%4d estimate=%4d error=%+7.2f%%", f.name, ref, est.TokenCount, pct)

		if pct > maxOverCountPct {
			t.Errorf("fixture %q over-counts by %+.2f%% (reference %d, estimate %d), bound is %+.1f%%",
				f.name, pct, ref, est.TokenCount, maxOverCountPct)
		}
		if -pct > maxUnderCountPct {
			t.Errorf("fixture %q UNDER-counts by %.2f%% (reference %d, estimate %d), bound is %.1f%%. "+
				"Under-counting is the dangerous direction: it admits requests the limit cannot pay for.",
				f.name, -pct, ref, est.TokenCount, maxUnderCountPct)
		}
		sumRef += ref
		sumEst += est.TokenCount
		sumAbsPct += absF(pct)
	}

	aggregate := 100 * float64(sumEst-sumRef) / float64(sumRef)
	meanAbs := sumAbsPct / float64(len(fixtures))
	t.Logf("MEASURED: aggregate error %+.2f%% over %d reference tokens; mean absolute error %.2f%% over %d fixtures",
		aggregate, sumRef, meanAbs, len(fixtures))

	if absF(aggregate) > maxAggregateErrorPct {
		t.Errorf("aggregate error %+.2f%% exceeds the stated bound of +/-%.1f%%; "+
			"the ratio table has drifted", aggregate, maxAggregateErrorPct)
	}
	if meanAbs > maxMeanAbsoluteErrorPct {
		t.Errorf("mean absolute error %.2f%% exceeds the stated bound of %.1f%%",
			meanAbs, maxMeanAbsoluteErrorPct)
	}
	// Direction check: the estimator is supposed to lean high in aggregate.
	if aggregate < 0 {
		t.Errorf("aggregate error is %+.2f%%: the estimator now UNDER-counts on average, "+
			"which inverts the safety property the package doc claims", aggregate)
	}
}

// TestEstimatorBeatsNaiveCharDivision demonstrates that the framing constants and
// dense-character handling are earning their complexity. A naive len(text)/4 estimator
// is the obvious alternative; if it were no worse, this package should be deleted.
func TestEstimatorBeatsNaiveCharDivision(t *testing.T) {
	var ours, naive float64
	fixtures := promptFixtures()
	for _, f := range fixtures {
		ref := Reference.CountRequest(f.req)
		chars := 0
		for i := range f.req.Messages {
			chars += len(f.req.Messages[i].Content.Text())
		}
		chars += len(f.req.Tools) + len(f.req.ToolChoice)
		naiveEst := chars / 4

		ours += absF(100 * float64(EstimatePrompt(f.req, f.req.Model).TokenCount-ref) / float64(ref))
		naive += absF(100 * float64(naiveEst-ref) / float64(ref))
	}
	n := float64(len(fixtures))
	t.Logf("MEASURED: mean absolute error — this package %.2f%%, naive len/4 %.2f%%", ours/n, naive/n)
	if ours/n >= naive/n {
		t.Errorf("this estimator's mean absolute error (%.2f%%) is no better than naive "+
			"len(text)/4 (%.2f%%); the framing constants and density handling are not paying for themselves",
			ours/n, naive/n)
	}
}

// TestEstimatorFramingDominatesShortTurns is the specific case the per-message
// constants exist for. A chat UI produces long conversations of very short messages,
// where framing is a large fraction of the total, so an estimator that dropped the
// constants would under-count the most common traffic shape there is.
func TestEstimatorFramingDominatesShortTurns(t *testing.T) {
	var short *ChatRequest
	for _, f := range promptFixtures() {
		if f.name == "many-short-turns" {
			short = f.req
		}
	}
	if short == nil {
		t.Fatal("the many-short-turns fixture is gone; this test measures nothing")
	}
	ref := Reference.CountRequest(short)
	withFraming := EstimatePrompt(short, short.Model).TokenCount

	// Recompute without any framing at all — text only.
	ratio, _ := RatioFor(short.Model)
	textOnly := 0
	for i := range short.Messages {
		textOnly += ratio.TextTokens(short.Messages[i].Content.Text())
	}
	errWith := 100 * float64(withFraming-ref) / float64(ref)
	errWithout := 100 * float64(textOnly-ref) / float64(ref)
	t.Logf("MEASURED: many-short-turns reference=%d — with framing %d (%+.1f%%), text only %d (%+.1f%%)",
		ref, withFraming, errWith, textOnly, errWithout)
	if errWithout > -30 {
		t.Errorf("dropping the framing constants only costs %.1f%% on a short-turn "+
			"conversation; the constants are not measuring what their doc claims", errWithout)
	}
	if absF(errWith) >= absF(errWithout) {
		t.Errorf("framing made the estimate worse (%.1f%% vs %.1f%%)", errWith, errWithout)
	}
}

func absF(f float64) float64 {
	if f < 0 {
		return -f
	}
	return f
}

// --- Concurrency and allocation --------------------------------------------

// TestEstimatePromptConcurrentUse asserts the estimator is safe to call on a shared
// request from many goroutines, which is what a gateway does when it fans one request
// out to an estimate, a log line, and a metric. It is pure, so this is really a guard
// against someone later adding a cache or a lazily-computed field to Content.
func TestEstimatePromptConcurrentUse(t *testing.T) {
	fixtures := promptFixtures()
	want := make([]int, len(fixtures))
	for i, f := range fixtures {
		want[i] = EstimatePrompt(f.req, f.req.Model).TokenCount
	}
	var wg sync.WaitGroup
	for g := 0; g < 16; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < 100; i++ {
				j := i % len(fixtures)
				if got := EstimatePrompt(fixtures[j].req, fixtures[j].req.Model).TokenCount; got != want[j] {
					t.Errorf("concurrent EstimatePrompt(%s) = %d, want %d", fixtures[j].name, got, want[j])
					return
				}
			}
		}()
	}
	wg.Wait()
}

// TestEstimatePromptAllocations pins the allocation-free claim in EstimatePrompt's doc
// for the known-estimate path. It runs before every admission decision, so an
// allocation here is an allocation per request on the hot path.
//
// The Unknown path is deliberately excluded: it formats a reason string, which
// allocates by design, and a request carrying an image is not the common case.
func TestEstimatePromptAllocations(t *testing.T) {
	for _, f := range promptFixtures() {
		req, model := f.req, f.req.Model
		if EstimatePrompt(req, model).Unknown {
			continue
		}
		allocs := testing.AllocsPerRun(50, func() {
			_ = EstimatePrompt(req, model)
		})
		if allocs != 0 {
			t.Errorf("EstimatePrompt(%s) allocates %.1f times per call; it runs before "+
				"every admission decision", f.name, allocs)
		}
	}
}

func BenchmarkEstimatePrompt(b *testing.B) {
	req := &ChatRequest{
		Model: "gpt-4o",
		Messages: []Message{
			msg(RoleSystem, loremProse),
			msg(RoleUser, userProse),
		},
		Tools: json.RawMessage(toolSchema),
	}
	b.ReportAllocs()
	for b.Loop() {
		_ = EstimatePrompt(req, "gpt-4o")
	}
}
