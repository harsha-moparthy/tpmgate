package mockllm

// Tests for the instrument.
//
// The bar here is higher than for the code the instrument measures, for the reason
// the package doc gives: a bug in the limiter fails a test, a bug here produces a
// number a reader believes. So the tests that matter most are not the ones that
// check the mock does something — they are the ones that check it cannot lie in the
// specific ways a mock provider is known to lie:
//
//	TestMaxTokensIsHonoured*        the bug this package exists because of
//	TestDeterminism*                without it the reconciliation has no ground truth
//	TestStreamed*MatchesUsage       reported counts equal what was actually emitted
//	TestUsageLogRoundTrips*         the log the reconciliation reads is the log written
//	TestConcurrent*                 no interleaved lines under -race
//	TestAbort*                      tokens really produced are really charged

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/harsha-moparthy/tpmgate/internal/ledger"
)

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

// testConfig returns a config with all artificial delay removed, so the suite
// runs in milliseconds. The delays are configuration and are exercised by their
// own test rather than being paid for by every other one.
func testConfig() *Config {
	return &Config{
		Listen:        "127.0.0.1:0",
		DefaultModel:  "m",
		DefaultTenant: "anonymous",
		Models: map[string]*ModelConfig{
			"m": {
				Lengths: []LengthBucket{{MinTokens: 4, MaxTokens: 400, Weight: 1}},
			},
			"reasoner": {
				ReasoningFraction: 0.5,
				Lengths:           []LengthBucket{{MinTokens: 20, MaxTokens: 200, Weight: 1}},
			},
			"cached": {
				CachedPromptFraction: 0.5,
				Lengths:              []LengthBucket{{MinTokens: 4, MaxTokens: 40, Weight: 1}},
			},
		},
	}
}

func newEngine(t *testing.T, cfg *Config) *Engine {
	t.Helper()
	eng, err := NewEngine(cfg)
	if err != nil {
		t.Fatalf("NewEngine: %v", err)
	}
	return eng
}

// testServer mounts the handler on an httptest.Server and captures the usage log
// in memory. Returns the server and a function that parses the captured log
// through ledger.ReadProvider — deliberately through the real reader, so the test
// exercises the same decode path the reconciliation does.
func testServer(t *testing.T, cfg *Config) (*httptest.Server, *Server, func() []ledger.ProviderRecord) {
	t.Helper()
	var buf syncBuffer
	srv, err := NewServer(cfg, Options{LogWriter: &buf})
	if err != nil {
		t.Fatalf("NewServer: %v", err)
	}
	ts := httptest.NewServer(srv.Handler())
	t.Cleanup(func() {
		ts.Close()
		_ = srv.Close()
	})
	read := func() []ledger.ProviderRecord {
		t.Helper()
		if err := srv.FlushLog(); err != nil {
			t.Fatalf("FlushLog: %v", err)
		}
		recs, err := readProviderFrom(buf.Bytes())
		if err != nil {
			t.Fatalf("parsing usage log: %v", err)
		}
		return recs
	}
	return ts, srv, read
}

// syncBuffer is a bytes.Buffer safe for concurrent writes.
//
// Needed because the usage log's own mutex protects the encode-and-write pair but
// the destination is a plain writer; under -race with many in-flight streams an
// unsynchronised buffer would report a race in the TEST rather than in the code,
// which would be an actively misleading failure.
type syncBuffer struct {
	mu  sync.Mutex
	buf bytes.Buffer
}

func (b *syncBuffer) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.Write(p)
}

func (b *syncBuffer) Bytes() []byte {
	b.mu.Lock()
	defer b.mu.Unlock()
	return append([]byte(nil), b.buf.Bytes()...)
}

// readProviderFrom decodes provider records from bytes using the same strictness
// ledger.ReadProvider applies: a malformed line is an error, never a skipped row.
func readProviderFrom(b []byte) ([]ledger.ProviderRecord, error) {
	dir, err := os.MkdirTemp("", "mockllm-log")
	if err != nil {
		return nil, err
	}
	defer os.RemoveAll(dir)
	p := filepath.Join(dir, "usage.jsonl")
	if err := os.WriteFile(p, b, 0o600); err != nil {
		return nil, err
	}
	return ledger.ReadProvider(p)
}

// postChat issues a chat request and returns the response.
func postChat(t *testing.T, ts *httptest.Server, body any, headers map[string]string) *http.Response {
	t.Helper()
	b, err := json.Marshal(body)
	if err != nil {
		t.Fatalf("marshal request: %v", err)
	}
	req, err := http.NewRequest(http.MethodPost, ts.URL+"/v1/chat/completions", bytes.NewReader(b))
	if err != nil {
		t.Fatalf("new request: %v", err)
	}
	req.Header.Set("Content-Type", "application/json")
	for k, v := range headers {
		req.Header.Set(k, v)
	}
	resp, err := ts.Client().Do(req)
	if err != nil {
		t.Fatalf("do request: %v", err)
	}
	return resp
}

// simpleReq builds a minimal request body.
func simpleReq(model, prompt string) map[string]any {
	return map[string]any{
		"model":    model,
		"messages": []map[string]any{{"role": "user", "content": prompt}},
	}
}

func decodeRequest(t *testing.T, body map[string]any) *ChatRequest {
	t.Helper()
	b, err := json.Marshal(body)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	var req ChatRequest
	if err := json.Unmarshal(b, &req); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	return &req
}

// ---------------------------------------------------------------------------
// max_tokens — the invariant this package exists for
// ---------------------------------------------------------------------------

// TestMaxTokensIsHonoured is the regression test for the sibling project's bug #8:
// a mock that ignored the client's cap made the gateway's estimator look like it
// under-counted, and a committed README repeated that as a finding about the
// estimator.
//
// It sweeps the whole prompt space rather than checking one request, because the
// completion length is drawn from a distribution and a single sample could pass by
// landing under the cap on its own.
func TestMaxTokensIsHonoured(t *testing.T) {
	eng := newEngine(t, testConfig())

	for _, capTok := range []int{1, 2, 5, 17, 32, 100, 399} {
		for i := 0; i < 200; i++ {
			body := simpleReq("m", fmt.Sprintf("prompt number %d", i))
			body["max_tokens"] = capTok
			req := decodeRequest(t, body)

			plan, err := eng.Plan(req)
			if err != nil {
				t.Fatalf("Plan: %v", err)
			}
			if plan.CompletionTokens > capTok {
				t.Fatalf("cap %d, prompt %d: completion_tokens %d exceeds the cap; this is bug #8 and it makes the estimator look wrong",
					capTok, i, plan.CompletionTokens)
			}
			if len(plan.Deltas)+plan.ReasoningTokens != plan.CompletionTokens {
				t.Fatalf("cap %d, prompt %d: deltas %d + reasoning %d != completion_tokens %d",
					capTok, i, len(plan.Deltas), plan.ReasoningTokens, plan.CompletionTokens)
			}
			// When the cap bit, both signals must be set; when it did not, neither.
			bit := plan.CompletionTokens == capTok && plan.Truncated
			if plan.Truncated != (plan.FinishReason == FinishLength) {
				t.Fatalf("cap %d prompt %d: truncated=%v but finish_reason=%q; the two must agree or the log and the response disagree about the same fact",
					capTok, i, plan.Truncated, plan.FinishReason)
			}
			if plan.Truncated && plan.CompletionTokens != capTok {
				t.Fatalf("cap %d prompt %d: truncated but completion_tokens is %d, not the cap", capTok, i, plan.CompletionTokens)
			}
			_ = bit
		}
	}
}

// TestMaxTokensBothSpellings checks max_completion_tokens is honoured too, and
// that it wins when both are present. Honouring only the deprecated spelling is
// bug #8 wearing a different hat: any client on the current SDK would be
// un-capped.
func TestMaxTokensBothSpellings(t *testing.T) {
	eng := newEngine(t, testConfig())

	body := simpleReq("m", "a prompt long enough to draw a long completion")
	body["max_completion_tokens"] = 7
	plan, err := eng.Plan(decodeRequest(t, body))
	if err != nil {
		t.Fatalf("Plan: %v", err)
	}
	if plan.CompletionTokens > 7 {
		t.Fatalf("max_completion_tokens ignored: got %d", plan.CompletionTokens)
	}

	// Both present: the newer spelling wins, matching EffectiveMaxTokens.
	body["max_tokens"] = 300
	plan2, err := eng.Plan(decodeRequest(t, body))
	if err != nil {
		t.Fatalf("Plan: %v", err)
	}
	if plan2.CompletionTokens > 7 {
		t.Fatalf("with both spellings present the tighter/newer cap must win, got %d", plan2.CompletionTokens)
	}
}

// TestMaxTokensCapsReasoningModelTotal is the subtle half of the invariant:
// reasoning tokens count against max_tokens because they are inside
// completion_tokens. A mock that capped only the visible text would exceed the
// client's ceiling by the entire reasoning budget.
func TestMaxTokensCapsReasoningModelTotal(t *testing.T) {
	eng := newEngine(t, testConfig())
	for i := 0; i < 100; i++ {
		body := simpleReq("reasoner", fmt.Sprintf("think about %d", i))
		body["max_tokens"] = 30
		plan, err := eng.Plan(decodeRequest(t, body))
		if err != nil {
			t.Fatalf("Plan: %v", err)
		}
		if plan.CompletionTokens > 30 {
			t.Fatalf("reasoning model exceeded the cap: total %d (visible %d + reasoning %d)",
				plan.CompletionTokens, len(plan.Deltas), plan.ReasoningTokens)
		}
		u := plan.Usage()
		if u.CompletionTokens != plan.CompletionTokens {
			t.Fatalf("usage completion_tokens %d != plan %d", u.CompletionTokens, plan.CompletionTokens)
		}
		// Reasoning is INSIDE completion, never added to it.
		if u.CompletionTokensDetails != nil && u.CompletionTokensDetails.ReasoningTokens > u.CompletionTokens {
			t.Fatalf("reasoning_tokens %d > completion_tokens %d: the details field must be a subset",
				u.CompletionTokensDetails.ReasoningTokens, u.CompletionTokens)
		}
		if u.TotalTokens != u.PromptTokens+u.CompletionTokens {
			t.Fatalf("total_tokens %d != prompt %d + completion %d; adding the details fields double-counts",
				u.TotalTokens, u.PromptTokens, u.CompletionTokens)
		}
	}
}

// TestMockHintCannotOverrideClientCap checks the escape hatch is still subject to
// max_tokens. A hint that could exceed the client's cap would reintroduce exactly
// the bug the package is built around, through a side door.
func TestMockHintCannotOverrideClientCap(t *testing.T) {
	eng := newEngine(t, testConfig())
	body := simpleReq("m", "hi")
	body["mock_completion_tokens"] = 5000
	body["max_tokens"] = 12
	plan, err := eng.Plan(decodeRequest(t, body))
	if err != nil {
		t.Fatalf("Plan: %v", err)
	}
	if plan.CompletionTokens != 12 || !plan.Truncated || plan.FinishReason != FinishLength {
		t.Fatalf("hint overrode the cap: completion=%d truncated=%v finish=%q",
			plan.CompletionTokens, plan.Truncated, plan.FinishReason)
	}
}

// TestUncappedLengthNotMarkedTruncated pins the narrow meaning of Truncated:
// hitting the top of the configured distribution is the model finishing, not the
// client's cap biting. Conflating them would put truncated=true on rows the
// reconciliation should read as complete responses.
func TestUncappedLengthNotMarkedTruncated(t *testing.T) {
	cfg := testConfig()
	cfg.Models["fixed"] = &ModelConfig{Lengths: []LengthBucket{{MinTokens: 40, MaxTokens: 40, Weight: 1}}}
	eng := newEngine(t, cfg)

	plan, err := eng.Plan(decodeRequest(t, simpleReq("fixed", "hello")))
	if err != nil {
		t.Fatalf("Plan: %v", err)
	}
	if plan.CompletionTokens != 40 {
		t.Fatalf("fixed-length model produced %d tokens, want 40", plan.CompletionTokens)
	}
	if plan.Truncated || plan.FinishReason != FinishStop {
		t.Fatalf("uncapped response marked truncated=%v finish=%q", plan.Truncated, plan.FinishReason)
	}
}

// ---------------------------------------------------------------------------
// determinism
// ---------------------------------------------------------------------------

// TestDeterminismSameRequestSameCounts is what gives the reconciliation an exact
// ground truth. Without it a re-run produces different numbers and there is no way
// to tell a regression from noise.
func TestDeterminismSameRequestSameCounts(t *testing.T) {
	eng := newEngine(t, testConfig())
	for i := 0; i < 50; i++ {
		body := simpleReq("m", fmt.Sprintf("deterministic prompt %d with some words", i))
		a, err := eng.Plan(decodeRequest(t, body))
		if err != nil {
			t.Fatalf("Plan: %v", err)
		}
		b, err := eng.Plan(decodeRequest(t, body))
		if err != nil {
			t.Fatalf("Plan: %v", err)
		}
		if a.Seed != b.Seed {
			t.Fatalf("prompt %d: seeds differ (%d vs %d)", i, a.Seed, b.Seed)
		}
		if a.PromptTokens != b.PromptTokens || a.CompletionTokens != b.CompletionTokens || a.ReasoningTokens != b.ReasoningTokens {
			t.Fatalf("prompt %d: counts differ: %+v vs %+v", i, a, b)
		}
		if a.Text() != b.Text() {
			t.Fatalf("prompt %d: text differs", i)
		}
		if a.FinishReason != b.FinishReason || a.Truncated != b.Truncated {
			t.Fatalf("prompt %d: finish/truncated differ", i)
		}
	}
}

// TestDeterminismAcrossEngineInstances checks the determinism is a property of the
// request and not of process state. A seed derived from an engine-local counter
// would pass the previous test and fail this one, and would make two mock
// instances behind one benchmark disagree.
func TestDeterminismAcrossEngineInstances(t *testing.T) {
	body := simpleReq("m", "the same request seen by two separate processes")
	a, err := newEngine(t, testConfig()).Plan(decodeRequest(t, body))
	if err != nil {
		t.Fatalf("Plan: %v", err)
	}
	b, err := newEngine(t, testConfig()).Plan(decodeRequest(t, body))
	if err != nil {
		t.Fatalf("Plan: %v", err)
	}
	if a.CompletionTokens != b.CompletionTokens || a.Text() != b.Text() {
		t.Fatalf("two engines disagree on the same request: %d/%q vs %d/%q",
			a.CompletionTokens, a.Text()[:min(20, len(a.Text()))], b.CompletionTokens, b.Text()[:min(20, len(b.Text()))])
	}
}

// TestDeterminismOverHTTP checks the property survives the whole HTTP path, since
// that is where a benchmark observes it.
func TestDeterminismOverHTTP(t *testing.T) {
	ts, _, _ := testServer(t, testConfig())

	usageOf := func() Usage {
		t.Helper()
		resp := postChat(t, ts, simpleReq("m", "an http request repeated twice"), nil)
		defer resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status %d", resp.StatusCode)
		}
		var out ChatResponse
		if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
			t.Fatalf("decode: %v", err)
		}
		return *out.Usage
	}
	a, b := usageOf(), usageOf()
	if a != b {
		t.Fatalf("identical HTTP requests gave different usage: %+v vs %+v", a, b)
	}
}

// TestSeedChangesLength checks the client's seed field actually reaches the length
// draw. Without it a benchmark could not get a spread of lengths from one prompt
// template, and every measured request would sit at the same point of the
// distribution.
func TestSeedChangesLength(t *testing.T) {
	eng := newEngine(t, testConfig())
	seen := map[int]bool{}
	for s := int64(0); s < 40; s++ {
		body := simpleReq("m", "same prompt, different seed")
		body["seed"] = s
		plan, err := eng.Plan(decodeRequest(t, body))
		if err != nil {
			t.Fatalf("Plan: %v", err)
		}
		seen[plan.CompletionTokens] = true
	}
	if len(seen) < 20 {
		t.Fatalf("40 seeds produced only %d distinct lengths; the seed is not reaching the draw", len(seen))
	}
}

// TestLengthDistributionHasATail is the property that makes this project's premise
// real. A mock whose lengths were tightly clustered would let a constant estimator
// score perfectly, and the reported estimator error would be a fact about the mock.
func TestLengthDistributionHasATail(t *testing.T) {
	cfg := testConfig()
	cfg.Models["dist"] = &ModelConfig{} // default mixture
	eng := newEngine(t, cfg)

	lengths := make([]int, 0, 4000)
	for i := 0; i < 4000; i++ {
		body := simpleReq("dist", "x")
		body["seed"] = i
		plan, err := eng.Plan(decodeRequest(t, body))
		if err != nil {
			t.Fatalf("Plan: %v", err)
		}
		lengths = append(lengths, plan.CompletionTokens)
	}
	minLen, maxLen := lengths[0], lengths[0]
	over768 := 0
	for _, n := range lengths {
		if n < minLen {
			minLen = n
		}
		if n > maxLen {
			maxLen = n
		}
		if n > 768 {
			over768++
		}
	}
	if maxLen < 10*minLen {
		t.Fatalf("length spread is only %d..%d; a distribution this flat makes a constant estimator look good", minLen, maxLen)
	}
	// The tail bucket is 3% by weight. Asserting it is merely non-empty rather
	// than close to 3% keeps the test from being a chi-squared test on a hash,
	// which would be flaky for reasons unrelated to the property.
	if over768 == 0 {
		t.Fatal("no sample exceeded 768 tokens; the heavy tail the estimator has to survive never occurs")
	}
	if over768 > len(lengths)/5 {
		t.Fatalf("%d/%d samples in the tail; the mixture weights are not being respected", over768, len(lengths))
	}
}

// ---------------------------------------------------------------------------
// token accounting identities
// ---------------------------------------------------------------------------

// TestLexiconWordsAreOneTokenEach pins the constraint the lexicon comment
// describes. Without it a later edit adding a longer word would break the identity
// between len(Deltas) and countText(Text()), and a reader who re-counted the reply
// would get a different number from the reported completion_tokens — the exact
// shape of "the instrument disagrees with itself".
func TestLexiconWordsAreOneTokenEach(t *testing.T) {
	for _, w := range lexicon {
		if got := countText(w); got != 1 {
			t.Errorf("lexicon word %q counts as %d tokens, want 1", w, got)
		}
		if got := countText(" " + w); got != 1 {
			t.Errorf("lexicon word %q with a leading space counts as %d tokens, want 1", w, got)
		}
	}
}

// TestPlanTextRoundTrips asserts the three-way identity the streaming path relies
// on: joined deltas are the reply text, and re-counting that text gives the visible
// token count back.
func TestPlanTextRoundTrips(t *testing.T) {
	eng := newEngine(t, testConfig())
	for i := 0; i < 100; i++ {
		body := simpleReq("m", fmt.Sprintf("round trip %d", i))
		plan, err := eng.Plan(decodeRequest(t, body))
		if err != nil {
			t.Fatalf("Plan: %v", err)
		}
		text := plan.Text()
		if got := strings.Join(plan.Deltas, ""); got != text {
			t.Fatalf("Text() is not the joined deltas")
		}
		visible := plan.CompletionTokens - plan.ReasoningTokens
		if got := countText(text); got != visible {
			t.Fatalf("prompt %d: countText(text)=%d but visible token count is %d", i, got, visible)
		}
	}
}

// TestPromptCountIncludesCachedTokens pins the "already included" relationship on
// the prompt side. A settlement path that subtracted cached tokens would
// under-charge every cache hit; one that added them would double-charge.
func TestPromptCountIncludesCachedTokens(t *testing.T) {
	eng := newEngine(t, testConfig())
	plan, err := eng.Plan(decodeRequest(t, simpleReq("cached", "a reasonably long prompt so the fraction rounds to something")))
	if err != nil {
		t.Fatalf("Plan: %v", err)
	}
	if plan.CachedPromptTokens == 0 {
		t.Fatal("cached model reported zero cached tokens; the fraction is not being applied")
	}
	if plan.CachedPromptTokens > plan.PromptTokens {
		t.Fatalf("cached_tokens %d > prompt_tokens %d: cached must be a subset", plan.CachedPromptTokens, plan.PromptTokens)
	}
	u := plan.Usage()
	if u.PromptTokens != plan.PromptTokens {
		t.Fatalf("usage prompt_tokens %d != plan %d; cached must not be added on top", u.PromptTokens, plan.PromptTokens)
	}
	if u.TotalTokens != u.PromptTokens+u.CompletionTokens {
		t.Fatalf("total %d != prompt %d + completion %d", u.TotalTokens, u.PromptTokens, u.CompletionTokens)
	}
}

// TestPromptCountGrowsWithContent is a sanity floor on countText: it must respond
// to the things that cost tokens. Deliberately not an assertion about the exact
// numbers — those are this package's own rules and pinning them would make the
// test a copy of the implementation.
func TestPromptCountGrowsWithContent(t *testing.T) {
	eng := newEngine(t, testConfig())

	countFor := func(body map[string]any) int {
		t.Helper()
		plan, err := eng.Plan(decodeRequest(t, body))
		if err != nil {
			t.Fatalf("Plan: %v", err)
		}
		return plan.PromptTokens
	}

	short := countFor(simpleReq("m", "hi"))
	long := countFor(simpleReq("m", strings.Repeat("some more words here ", 50)))
	if long <= short {
		t.Fatalf("a longer prompt counted %d, not more than %d", long, short)
	}

	// Tool schemas are billed as prompt tokens and dominate agent traffic.
	withTools := simpleReq("m", "hi")
	withTools["tools"] = []map[string]any{{
		"type": "function",
		"function": map[string]any{
			"name":        "get_weather",
			"description": "Get the current weather in a given location",
			"parameters":  map[string]any{"type": "object", "properties": map[string]any{"location": map[string]any{"type": "string"}}},
		},
	}}
	if got := countFor(withTools); got <= short {
		t.Fatalf("tool schemas counted %d, not more than the bare prompt's %d; agent traffic would be free", got, short)
	}

	// An image part costs something. Free would make a multimodal prompt look
	// cheap to the mock and the estimator alike, hiding the gap instead of
	// measuring it.
	withImage := map[string]any{"model": "m", "messages": []map[string]any{{
		"role": "user",
		"content": []map[string]any{
			{"type": "text", "text": "what is this"},
			{"type": "image_url", "image_url": map[string]any{"url": "https://example.invalid/x.png"}},
		},
	}}}
	textOnly := simpleReq("m", "what is this")
	if countFor(withImage) <= countFor(textOnly) {
		t.Fatal("an image part cost nothing")
	}
}

// TestPerMessageFramingIsCharged pins the framing overhead quantitatively.
//
// It asserts the exact per-turn delta rather than "more turns cost more", and that
// distinction is the whole test: the loose inequality passes even with the framing
// charge deleted, because each added turn also carries a role string that costs a
// token on its own. A mutation removing perMessageOverhead survived the loose
// version of this assertion, which is how it came to be written this way.
//
// The overhead matters because a conversation of many short turns is the shape
// where an estimator that counts only message text under-counts worst, so the
// instrument has to charge it or that error can never be observed.
func TestPerMessageFramingIsCharged(t *testing.T) {
	eng := newEngine(t, testConfig())
	countFor := func(turns int) int {
		t.Helper()
		msgs := make([]map[string]any, 0, turns)
		for i := 0; i < turns; i++ {
			// Identical role and identical single-token content on every turn, so
			// the ONLY thing that varies between the two counts is how many times
			// the per-message overhead is applied.
			msgs = append(msgs, map[string]any{"role": "user", "content": "the"})
		}
		plan, err := eng.Plan(decodeRequest(t, map[string]any{"model": "m", "messages": msgs}))
		if err != nil {
			t.Fatalf("Plan: %v", err)
		}
		return plan.PromptTokens
	}

	one, four := countFor(1), countFor(4)
	// Each turn costs: perMessageOverhead + countText("user") + countText("the").
	perTurn := perMessageOverhead + countText("user") + countText("the")
	if got, want := four-one, 3*perTurn; got != want {
		t.Fatalf("three extra identical turns cost %d tokens, want %d (per-message overhead %d + role %d + content %d each)",
			got, want, perMessageOverhead, countText("user"), countText("the"))
	}
	if one != replyPrimingTokens+perTurn {
		t.Fatalf("a one-turn request counted %d, want %d (reply priming %d + one turn %d)",
			one, replyPrimingTokens+perTurn, replyPrimingTokens, perTurn)
	}
	if perMessageOverhead == 0 {
		t.Fatal("perMessageOverhead is zero; a conversation of short turns would be counted as free framing")
	}
}

// TestCountTextRules checks countText against its documented rules. The point is
// not the specific numbers but that the rules in the doc comment are the rules the
// code follows — a "reference tokenizer" whose comment described something else
// would be worse than none.
func TestCountTextRules(t *testing.T) {
	cases := []struct {
		in   string
		want int
		why  string
	}{
		{"", 0, "empty"},
		{"the", 1, "3 letters, one word token"},
		{"abcd", 1, "exactly runesPerWordToken letters"},
		{"abcde", 2, "5 letters spills into a second token"},
		{"a b", 2, "single spaces are free, two words"},
		{"a  b", 3, "a run of two spaces costs one token"},
		{"123", 1, "3 digits"},
		{"1234", 2, "4 digits spills"},
		{"don't", 2, "apostrophe joins the run: 5 runes -> 2 tokens"},
		{"{}", 1, "2 punctuation runes cluster"},
		{"{}[]", 2, "4 punctuation runes -> 2 tokens"},
		{"日本語", 3, "one token per ideograph"},
	}
	for _, c := range cases {
		if got := countText(c.in); got != c.want {
			t.Errorf("countText(%q) = %d, want %d (%s)", c.in, got, c.want, c.why)
		}
	}
	// Invalid UTF-8 must terminate rather than spin. A tokenizer that looped on a
	// bad byte would hang the mock on one hostile request.
	if got := countText(string([]byte{0xff, 0xfe})); got != 2 {
		t.Errorf("countText on invalid UTF-8 = %d, want 2 (one per bad byte)", got)
	}
}

// ---------------------------------------------------------------------------
// streaming
// ---------------------------------------------------------------------------

// sseFrame is one decoded frame from a mock stream.
type sseFrame struct {
	data string
}

// readSSE reads frames from an SSE body. A minimal reader on purpose: the mock's
// encoder writes single-line data frames, and using a full split-tolerant decoder
// here would test the decoder rather than the encoder.
func readSSE(t *testing.T, r io.Reader) []sseFrame {
	t.Helper()
	var out []sseFrame
	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)
	var cur []string
	for sc.Scan() {
		line := sc.Text()
		if line == "" {
			if len(cur) > 0 {
				out = append(out, sseFrame{data: strings.Join(cur, "\n")})
				cur = nil
			}
			continue
		}
		if !strings.HasPrefix(line, "data:") {
			t.Fatalf("line is not a data field: %q", line)
		}
		v := line[len("data:"):]
		if strings.HasPrefix(v, " ") {
			v = v[1:]
		}
		cur = append(cur, v)
	}
	if err := sc.Err(); err != nil {
		t.Fatalf("scanning SSE: %v", err)
	}
	if len(cur) > 0 {
		out = append(out, sseFrame{data: strings.Join(cur, "\n")})
	}
	return out
}

// TestStreamIsWellFormedAndEndsInDone checks the frame sequence a client depends
// on: a role frame, content frames, a finish frame, a usage frame, then [DONE].
func TestStreamIsWellFormedAndEndsInDone(t *testing.T) {
	ts, _, read := testServer(t, testConfig())

	body := simpleReq("m", "stream me a response")
	body["stream"] = true
	body["stream_options"] = map[string]any{"include_usage": true}
	resp := postChat(t, ts, body, map[string]string{HeaderTenant: "acme", HeaderRequestID: "req-stream-1"})
	defer resp.Body.Close()

	if ct := resp.Header.Get("Content-Type"); !strings.HasPrefix(ct, "text/event-stream") {
		t.Fatalf("Content-Type is %q, want text/event-stream", ct)
	}
	frames := readSSE(t, resp.Body)
	if len(frames) < 4 {
		t.Fatalf("only %d frames", len(frames))
	}
	if got := frames[len(frames)-1].data; got != "[DONE]" {
		t.Fatalf("last frame is %q, want [DONE]", got)
	}

	var (
		content   strings.Builder
		nContent  int
		sawRole   bool
		finish    string
		usage     *Usage
		afterDone bool
	)
	for i, f := range frames {
		if f.data == "[DONE]" {
			if i != len(frames)-1 {
				afterDone = true
			}
			continue
		}
		var chunk ChatChunk
		if err := json.Unmarshal([]byte(f.data), &chunk); err != nil {
			t.Fatalf("frame %d is not valid JSON: %v (%q)", i, err, f.data)
		}
		if chunk.Object != ObjectChatChunk {
			t.Fatalf("frame %d object is %q, want %q", i, chunk.Object, ObjectChatChunk)
		}
		if chunk.ID == "" || chunk.Model == "" {
			t.Fatalf("frame %d is missing id or model", i)
		}
		if chunk.Usage != nil {
			usage = chunk.Usage
			continue
		}
		if len(chunk.Choices) == 0 {
			t.Fatalf("frame %d has no choices and no usage", i)
		}
		d := chunk.Choices[0].Delta
		if d == nil {
			t.Fatalf("frame %d has a nil delta", i)
		}
		if d.Role != "" {
			sawRole = true
		}
		if d.Content != nil {
			content.WriteString(*d.Content)
			nContent++
		}
		if fr := chunk.Choices[0].FinishReason; fr != nil {
			finish = *fr
		}
	}
	if afterDone {
		t.Fatal("frames appeared after [DONE]")
	}
	if !sawRole {
		t.Fatal("no opening role frame")
	}
	if finish != FinishStop {
		t.Fatalf("finish_reason is %q, want %q", finish, FinishStop)
	}
	if usage == nil {
		t.Fatal("include_usage was set but no usage frame arrived")
	}
	if nContent == 0 {
		t.Fatal("no content frames")
	}

	// The reported count must equal what was actually streamed. This is the check
	// that makes the usage frame evidence rather than an assertion: the mock said
	// N and the wire carried N.
	if usage.CompletionTokens != nContent {
		t.Fatalf("usage says %d completion tokens but %d content frames were streamed",
			usage.CompletionTokens, nContent)
	}
	if got := countText(content.String()); got != nContent {
		t.Fatalf("re-counting the streamed text gives %d, but %d frames arrived", got, nContent)
	}
	if usage.TotalTokens != usage.PromptTokens+usage.CompletionTokens {
		t.Fatalf("total %d != prompt %d + completion %d", usage.TotalTokens, usage.PromptTokens, usage.CompletionTokens)
	}

	// And the usage log must agree with the usage frame.
	recs := read()
	if len(recs) != 1 {
		t.Fatalf("usage log has %d rows, want 1", len(recs))
	}
	r := recs[0]
	if r.RequestID != "req-stream-1" || r.Tenant != "acme" {
		t.Fatalf("row attribution is wrong: %+v", r)
	}
	if r.PromptTokens != int64(usage.PromptTokens) || r.CompletionTokens != int64(usage.CompletionTokens) {
		t.Fatalf("log row %+v disagrees with the streamed usage %+v", r, usage)
	}
	if r.Aborted || r.Truncated {
		t.Fatalf("clean stream logged aborted=%v truncated=%v", r.Aborted, r.Truncated)
	}
}

// TestStreamingAndNonStreamingAgree checks the two code paths produce the same
// counts and the same text for the same request. They are separate functions, and a
// divergence between them would make every measurement depend on which mode the
// benchmark used.
func TestStreamingAndNonStreamingAgree(t *testing.T) {
	ts, _, _ := testServer(t, testConfig())

	body := simpleReq("m", "compare the two paths")
	resp := postChat(t, ts, body, nil)
	var nonStream ChatResponse
	if err := json.NewDecoder(resp.Body).Decode(&nonStream); err != nil {
		t.Fatalf("decode: %v", err)
	}
	resp.Body.Close()

	body["stream"] = true
	body["stream_options"] = map[string]any{"include_usage": true}
	sresp := postChat(t, ts, body, nil)
	frames := readSSE(t, sresp.Body)
	sresp.Body.Close()

	var text strings.Builder
	var usage *Usage
	for _, f := range frames {
		if f.data == "[DONE]" {
			continue
		}
		var c ChatChunk
		if err := json.Unmarshal([]byte(f.data), &c); err != nil {
			t.Fatalf("bad frame: %v", err)
		}
		if c.Usage != nil {
			usage = c.Usage
		}
		if len(c.Choices) > 0 && c.Choices[0].Delta != nil && c.Choices[0].Delta.Content != nil {
			text.WriteString(*c.Choices[0].Delta.Content)
		}
	}
	if usage == nil {
		t.Fatal("no usage frame")
	}
	if *usage != *nonStream.Usage {
		t.Fatalf("streaming usage %+v != non-streaming %+v", usage, nonStream.Usage)
	}
	if got, want := text.String(), nonStream.Choices[0].Message.Content.Text(); got != want {
		t.Fatalf("streamed text differs from the non-streamed body:\n got %q\nwant %q", got, want)
	}
}

// TestStreamOmitsUsageByDefault pins the inconvenient default. A mock that always
// sent usage would hide the case where the limiter has no measurement and must
// settle from an estimate — which is the one class of accounting gap the
// reconciliation exists to catch.
func TestStreamOmitsUsageByDefault(t *testing.T) {
	ts, _, _ := testServer(t, testConfig())
	body := simpleReq("m", "no usage please")
	body["stream"] = true
	resp := postChat(t, ts, body, nil)
	defer resp.Body.Close()
	for _, f := range readSSE(t, resp.Body) {
		if f.data == "[DONE]" {
			continue
		}
		var c ChatChunk
		if err := json.Unmarshal([]byte(f.data), &c); err != nil {
			t.Fatalf("bad frame: %v", err)
		}
		if c.Usage != nil {
			t.Fatal("a usage frame arrived without include_usage; OpenAI withholds it and so must the mock")
		}
	}
}

// TestStreamTruncationSignals checks that when the client's cap bites on a stream,
// the finish frame says "length" and the log row says truncated. Both, because the
// reconciliation reads the log and a human reads the response.
func TestStreamTruncationSignals(t *testing.T) {
	ts, _, read := testServer(t, testConfig())
	body := simpleReq("m", "a prompt whose natural completion is long")
	body["stream"] = true
	body["stream_options"] = map[string]any{"include_usage": true}
	body["max_tokens"] = 3
	resp := postChat(t, ts, body, map[string]string{HeaderRequestID: "req-trunc"})
	defer resp.Body.Close()

	frames := readSSE(t, resp.Body)
	nContent, finish := 0, ""
	var usage *Usage
	for _, f := range frames {
		if f.data == "[DONE]" {
			continue
		}
		var c ChatChunk
		if err := json.Unmarshal([]byte(f.data), &c); err != nil {
			t.Fatalf("bad frame: %v", err)
		}
		if c.Usage != nil {
			usage = c.Usage
			continue
		}
		if len(c.Choices) > 0 {
			if d := c.Choices[0].Delta; d != nil && d.Content != nil {
				nContent++
			}
			if fr := c.Choices[0].FinishReason; fr != nil {
				finish = *fr
			}
		}
	}
	if nContent > 3 {
		t.Fatalf("streamed %d content frames with max_tokens=3", nContent)
	}
	if finish != FinishLength {
		t.Fatalf("finish_reason is %q, want %q when the cap bites", finish, FinishLength)
	}
	if usage == nil || usage.CompletionTokens > 3 {
		t.Fatalf("usage exceeds the cap: %+v", usage)
	}
	recs := read()
	if len(recs) != 1 || !recs[0].Truncated {
		t.Fatalf("log row does not record the truncation: %+v", recs)
	}
	if recs[0].CompletionTokens != int64(usage.CompletionTokens) {
		t.Fatalf("log completion %d != streamed usage %d", recs[0].CompletionTokens, usage.CompletionTokens)
	}
}

// ---------------------------------------------------------------------------
// abort accounting
// ---------------------------------------------------------------------------

// TestMidStreamAbortLogsPartialTokens is the other direction of the instrument-
// honesty problem. The tokens emitted before an abort were really produced and
// really cost the tenant; a mock that logged nothing would make the limiter's
// correct decision to charge for them look like an over-charge.
func TestMidStreamAbortLogsPartialTokens(t *testing.T) {
	cfg := testConfig()
	cfg.Models["m"].Lengths = []LengthBucket{{MinTokens: 60, MaxTokens: 60, Weight: 1}}
	cfg.Faults = Faults{MidStreamAbortAfter: 7}
	ts, _, read := testServer(t, cfg)

	body := simpleReq("m", "abort me")
	body["stream"] = true
	resp := postChat(t, ts, body, map[string]string{HeaderTenant: "t1", HeaderRequestID: "req-abort"})

	// The abort closes the connection with no [DONE], so reading the body ends in
	// an error or a short read. Either is fine; what matters is what got logged.
	raw, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if strings.Contains(string(raw), "[DONE]") {
		t.Fatal("an aborted stream terminated with [DONE]; a client could not tell it was truncated")
	}

	nContent := 0
	for _, f := range readSSE(t, bytes.NewReader(raw)) {
		var c ChatChunk
		if err := json.Unmarshal([]byte(f.data), &c); err != nil {
			continue // a partial trailing frame is expected on an abort
		}
		if len(c.Choices) > 0 && c.Choices[0].Delta != nil && c.Choices[0].Delta.Content != nil {
			nContent++
		}
	}
	if nContent != 7 {
		t.Fatalf("streamed %d content frames, want 7 before the abort", nContent)
	}

	recs := read()
	if len(recs) != 1 {
		t.Fatalf("usage log has %d rows, want 1", len(recs))
	}
	r := recs[0]
	if !r.Aborted {
		t.Fatal("aborted stream logged with aborted=false")
	}
	if r.CompletionTokens != 7 {
		t.Fatalf("logged %d completion tokens, want the 7 actually emitted", r.CompletionTokens)
	}
	if r.PromptTokens == 0 {
		t.Fatal("aborted row logged zero prompt tokens; the prefill was still paid for")
	}
	if r.RequestID != "req-abort" || r.Tenant != "t1" {
		t.Fatalf("aborted row lost its attribution: %+v", r)
	}
	// The partial count must be strictly less than the full plan, or the test
	// would pass on a mock that logged the full count regardless.
	if r.CompletionTokens >= 60 {
		t.Fatalf("logged %d tokens, which is the full plan rather than the partial", r.CompletionTokens)
	}
}

// TestClientDisconnectLogsPartial checks the same accounting when the CLIENT
// leaves rather than the provider aborting. A provider stops spending when nobody
// is listening, but it does not un-spend what it already produced.
func TestClientDisconnectLogsPartial(t *testing.T) {
	cfg := testConfig()
	cfg.Models["m"].Lengths = []LengthBucket{{MinTokens: 200, MaxTokens: 200, Weight: 1}}
	cfg.Models["m"].InterTokenMillis = 5
	ts, _, read := testServer(t, cfg)

	body := simpleReq("m", "I will hang up on you")
	body["stream"] = true
	b, _ := json.Marshal(body)

	ctx, cancel := context.WithCancel(context.Background())
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, ts.URL+"/v1/chat/completions", bytes.NewReader(b))
	if err != nil {
		t.Fatalf("new request: %v", err)
	}
	req.Header.Set(HeaderRequestID, "req-hangup")
	resp, err := ts.Client().Do(req)
	if err != nil {
		t.Fatalf("do: %v", err)
	}
	// Read a few frames, then hang up mid-stream.
	buf := make([]byte, 1024)
	if _, err := resp.Body.Read(buf); err != nil {
		t.Fatalf("first read: %v", err)
	}
	cancel()
	resp.Body.Close()

	// The handler notices via its request context. Poll rather than sleep a fixed
	// amount, so the test is not a race on a magic duration.
	deadline := time.Now().Add(5 * time.Second)
	var recs []ledger.ProviderRecord
	for time.Now().Before(deadline) {
		recs = read()
		if len(recs) > 0 {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	if len(recs) != 1 {
		t.Fatalf("usage log has %d rows after a client disconnect, want 1", len(recs))
	}
	if !recs[0].Aborted {
		t.Fatal("disconnected stream logged with aborted=false")
	}
	if recs[0].CompletionTokens >= 200 {
		t.Fatalf("logged %d tokens, want fewer than the 200-token plan", recs[0].CompletionTokens)
	}
}

// ---------------------------------------------------------------------------
// usage log
// ---------------------------------------------------------------------------

// TestUsageLogRoundTripsThroughLedgerReader is the contract test between the two
// sides of the reconciliation. It goes through the real file path and the real
// ledger.ReadProvider, because a hand-rolled parser in the test would be the
// second definition of the schema that internal/ledger's doc comment warns about.
func TestUsageLogRoundTripsThroughLedgerReader(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "nested", "usage.jsonl")

	cfg := testConfig()
	cfg.LogPath = path
	srv, err := NewServer(cfg, Options{})
	if err != nil {
		t.Fatalf("NewServer: %v", err)
	}
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	type expect struct {
		prompt, completion int
		truncated          bool
	}
	want := map[string]expect{}

	for i := 0; i < 25; i++ {
		id := fmt.Sprintf("req-%02d", i)
		body := simpleReq("m", fmt.Sprintf("log round trip %d", i))
		if i%3 == 0 {
			body["max_tokens"] = 5
		}
		if i%2 == 0 {
			body["stream"] = true
			body["stream_options"] = map[string]any{"include_usage": true}
		}
		resp := postChat(t, ts, body, map[string]string{
			HeaderTenant:    fmt.Sprintf("tenant-%d", i%3),
			HeaderRequestID: id,
		})
		var u *Usage
		if body["stream"] == true {
			for _, f := range readSSE(t, resp.Body) {
				if f.data == "[DONE]" {
					continue
				}
				var c ChatChunk
				if err := json.Unmarshal([]byte(f.data), &c); err != nil {
					t.Fatalf("bad frame: %v", err)
				}
				if c.Usage != nil {
					u = c.Usage
				}
			}
		} else {
			var out ChatResponse
			if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
				t.Fatalf("decode: %v", err)
			}
			u = out.Usage
		}
		resp.Body.Close()
		if u == nil {
			t.Fatalf("%s: no usage reported", id)
		}
		want[id] = expect{prompt: u.PromptTokens, completion: u.CompletionTokens, truncated: i%3 == 0}
	}

	// Close, which flushes and fsyncs. A reconciliation reading the file without
	// this would see a truncated tail and report it as tokens generated against
	// nobody's limit.
	if err := srv.Shutdown(context.Background()); err != nil {
		t.Fatalf("Shutdown: %v", err)
	}

	recs, err := ledger.ReadProvider(path)
	if err != nil {
		t.Fatalf("ledger.ReadProvider: %v", err)
	}
	if len(recs) != len(want) {
		t.Fatalf("log has %d rows, want %d", len(recs), len(want))
	}
	seen := map[string]bool{}
	for _, r := range recs {
		w, ok := want[r.RequestID]
		if !ok {
			t.Fatalf("log has an unexpected request id %q", r.RequestID)
		}
		if seen[r.RequestID] {
			t.Fatalf("duplicate row for %q; internal/ledger reports provider duplicates as an instrument fault", r.RequestID)
		}
		seen[r.RequestID] = true
		if r.PromptTokens != int64(w.prompt) || r.CompletionTokens != int64(w.completion) {
			t.Fatalf("%s: log has %d/%d, response reported %d/%d",
				r.RequestID, r.PromptTokens, r.CompletionTokens, w.prompt, w.completion)
		}
		if r.Truncated != w.truncated {
			t.Fatalf("%s: log truncated=%v, want %v", r.RequestID, r.Truncated, w.truncated)
		}
		if r.Aborted {
			t.Fatalf("%s: clean request logged as aborted", r.RequestID)
		}
		if r.Total() != r.PromptTokens+r.CompletionTokens {
			t.Fatalf("%s: Total() disagrees with its parts", r.RequestID)
		}
		if r.UnixMicros == 0 {
			t.Fatalf("%s: no timestamp", r.RequestID)
		}
		if !strings.HasPrefix(r.Tenant, "tenant-") {
			t.Fatalf("%s: tenant is %q", r.RequestID, r.Tenant)
		}
	}
}

// TestUsageLogTruncatesPreviousRun checks the log is truncated at open. Stale rows
// from an earlier run would be reported as ReasonMissingLedger — the most alarming
// mismatch category — for no reason other than a leftover file.
func TestUsageLogTruncatesPreviousRun(t *testing.T) {
	path := filepath.Join(t.TempDir(), "usage.jsonl")
	if err := os.WriteFile(path, []byte(`{"request_id":"stale","tenant":"old"}`+"\n"), 0o600); err != nil {
		t.Fatalf("seed: %v", err)
	}
	cfg := testConfig()
	cfg.LogPath = path
	srv, err := NewServer(cfg, Options{})
	if err != nil {
		t.Fatalf("NewServer: %v", err)
	}
	if err := srv.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	recs, err := ledger.ReadProvider(path)
	if err != nil {
		t.Fatalf("ReadProvider: %v", err)
	}
	if len(recs) != 0 {
		t.Fatalf("log still holds %d rows from a previous run", len(recs))
	}
}

// TestErrorResponsesWriteNoUsageRow checks a failed request produces no provider
// row. A zero-token row would appear in the reconciliation as a provider record
// the limiter has no settlement for, which reads as an accounting bug rather than
// as a request that never ran.
func TestErrorResponsesWriteNoUsageRow(t *testing.T) {
	cfg := testConfig()
	cfg.Faults = Faults{StatusCode: 429, RetryAfterSeconds: 3, StatusBody: "slow down"}
	ts, _, read := testServer(t, cfg)

	resp := postChat(t, ts, simpleReq("m", "hi"), nil)
	defer resp.Body.Close()
	if resp.StatusCode != 429 {
		t.Fatalf("status %d, want 429", resp.StatusCode)
	}
	if got := resp.Header.Get("Retry-After"); got != "3" {
		t.Fatalf("Retry-After is %q, want 3", got)
	}
	if recs := read(); len(recs) != 0 {
		t.Fatalf("a rejected request wrote %d usage rows", len(recs))
	}
}

// TestFlushMakesRowsVisibleWhileRunning checks a reconciliation can read the log
// of a mock that is still serving. Without the flush it would read whatever the
// 128KiB buffer had spilled.
func TestFlushMakesRowsVisibleWhileRunning(t *testing.T) {
	ts, srv, read := testServer(t, testConfig())
	for i := 0; i < 5; i++ {
		resp := postChat(t, ts, simpleReq("m", fmt.Sprint("flush ", i)), nil)
		_, _ = io.Copy(io.Discard, resp.Body)
		resp.Body.Close()
	}
	if got := srv.LoggedRows(); got != 5 {
		t.Fatalf("LoggedRows() = %d, want 5", got)
	}
	if recs := read(); len(recs) != 5 {
		t.Fatalf("after flush the log has %d rows, want 5", len(recs))
	}
}

// ---------------------------------------------------------------------------
// concurrency
// ---------------------------------------------------------------------------

// TestConcurrentRequestsDoNotCorruptTheLog is the test the usage log's mutex
// exists for. json.Encoder writes a value in several calls to the underlying
// writer, so a lock held only around the final Write would interleave bytes and
// produce lines that are not valid JSON — silently at write time, and visibly only
// when the reconciliation cannot parse the log, after the run it was measuring is
// over.
//
// Run under -race. The assertion is threefold: every line parses, the row count
// matches, and every request id appears exactly once.
func TestConcurrentRequestsDoNotCorruptTheLog(t *testing.T) {
	cfg := testConfig()
	// A short but non-trivial completion so the streams genuinely overlap.
	cfg.Models["m"].Lengths = []LengthBucket{{MinTokens: 20, MaxTokens: 120, Weight: 1}}
	ts, srv, read := testServer(t, cfg)

	const (
		workers = 24
		perWork = 20
	)
	var failures atomic.Int64
	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			for i := 0; i < perWork; i++ {
				id := fmt.Sprintf("req-%02d-%02d", w, i)
				body := simpleReq("m", fmt.Sprintf("concurrent %d %d", w, i))
				if i%2 == 0 {
					body["stream"] = true
				}
				if i%5 == 0 {
					body["max_tokens"] = 8
				}
				resp := postChat(t, ts, body, map[string]string{
					HeaderTenant:    fmt.Sprintf("tenant-%d", w%4),
					HeaderRequestID: id,
				})
				if resp.StatusCode != http.StatusOK {
					failures.Add(1)
				}
				_, _ = io.Copy(io.Discard, resp.Body)
				resp.Body.Close()
			}
		}(w)
	}
	wg.Wait()

	if n := failures.Load(); n != 0 {
		t.Fatalf("%d requests failed", n)
	}
	const total = workers * perWork
	if got := srv.LoggedRows(); got != total {
		t.Fatalf("LoggedRows() = %d, want %d", got, total)
	}

	// read() goes through ledger.ReadProvider, which errors on any line that is
	// not valid JSON rather than skipping it — so an interleaved write fails here
	// rather than quietly reducing the row count.
	recs := read()
	if len(recs) != total {
		t.Fatalf("log parsed to %d rows, want %d", len(recs), total)
	}
	seen := make(map[string]bool, total)
	for _, r := range recs {
		if r.RequestID == "" {
			t.Fatal("a row has no request id")
		}
		if seen[r.RequestID] {
			t.Fatalf("duplicate row for %q", r.RequestID)
		}
		seen[r.RequestID] = true
		if r.PromptTokens <= 0 || r.CompletionTokens <= 0 {
			t.Fatalf("row %+v has a non-positive count", r)
		}
		if !strings.HasPrefix(r.Tenant, "tenant-") {
			t.Fatalf("row %q has tenant %q", r.RequestID, r.Tenant)
		}
	}
}

// TestConcurrentFaultChangesAreRaceFree exercises the admin path against live
// traffic, which is how a benchmark actually uses it: flip a fault mid-run without
// restarting and losing the log.
func TestConcurrentFaultChangesAreRaceFree(t *testing.T) {
	ts, srv, _ := testServer(t, testConfig())
	admin := httptest.NewServer(srv.AdminHandler())
	defer admin.Close()

	stop := make(chan struct{})
	var wg sync.WaitGroup
	wg.Add(1)
	go func() {
		defer wg.Done()
		for {
			select {
			case <-stop:
				return
			default:
			}
			resp := postChat(t, ts, simpleReq("m", "traffic during a fault flip"), nil)
			_, _ = io.Copy(io.Discard, resp.Body)
			resp.Body.Close()
		}
	}()

	for i := 0; i < 30; i++ {
		val := "0"
		if i%2 == 0 {
			val = "3"
		}
		resp, err := admin.Client().Post(admin.URL+"/admin/fault?added_latency_ms="+val, "", nil)
		if err != nil {
			t.Fatalf("admin post: %v", err)
		}
		resp.Body.Close()
	}
	close(stop)
	wg.Wait()

	if got := srv.Faults().Load().AddedLatencyMillis; got != 0 && got != 3 {
		t.Fatalf("fault store holds %d, want 0 or 3", got)
	}
}

// ---------------------------------------------------------------------------
// faults and admin surface
// ---------------------------------------------------------------------------

func TestDownFaultResetsConnections(t *testing.T) {
	cfg := testConfig()
	cfg.Faults = Faults{Down: true}
	ts, srv, _ := testServer(t, cfg)

	resp, err := ts.Client().Post(ts.URL+"/v1/chat/completions", "application/json",
		strings.NewReader(`{"model":"m","messages":[{"role":"user","content":"hi"}]}`))
	if err == nil {
		resp.Body.Close()
		t.Fatal("a down provider answered; the limiter's transport-error path would never be exercised")
	}

	admin := httptest.NewServer(srv.AdminHandler())
	defer admin.Close()
	hresp, err := admin.Client().Get(admin.URL + "/admin/health")
	if err != nil {
		t.Fatalf("health: %v", err)
	}
	defer hresp.Body.Close()
	if hresp.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("health returned %d while down; the provider would stay in rotation", hresp.StatusCode)
	}
}

// TestErrorRateIsDeterministic checks an injected error rate fails the same
// requests on every run. Without that a reconciliation with faults cannot be
// diffed against a previous one: a changed number could be a regression or luck.
func TestErrorRateIsDeterministic(t *testing.T) {
	run := func() []bool {
		cfg := testConfig()
		cfg.Faults = Faults{ErrorRate: 0.5}
		ts, _, _ := testServer(t, cfg)
		out := make([]bool, 0, 60)
		for i := 0; i < 60; i++ {
			resp := postChat(t, ts, simpleReq("m", fmt.Sprintf("deterministic failure %d", i)), nil)
			out = append(out, resp.StatusCode == http.StatusOK)
			_, _ = io.Copy(io.Discard, resp.Body)
			resp.Body.Close()
		}
		return out
	}
	a, b := run(), run()
	okCount := 0
	for i := range a {
		if a[i] != b[i] {
			t.Fatalf("request %d succeeded in one run and failed in the other; the error selection is not seeded from the request", i)
		}
		if a[i] {
			okCount++
		}
	}
	// A rate of 0.5 that produced all-or-nothing would pass the determinism check
	// while being a broken rate.
	if okCount == 0 || okCount == len(a) {
		t.Fatalf("error_rate 0.5 gave %d/%d successes; the rate is not being applied", okCount, len(a))
	}
}

func TestMalformedFaults(t *testing.T) {
	t.Run("sse", func(t *testing.T) {
		cfg := testConfig()
		cfg.Faults = Faults{MalformedSSE: true}
		ts, _, read := testServer(t, cfg)
		body := simpleReq("m", "give me garbage")
		body["stream"] = true
		resp := postChat(t, ts, body, nil)
		defer resp.Body.Close()
		raw, _ := io.ReadAll(resp.Body)
		if strings.Contains(string(raw), "data:") {
			t.Fatalf("malformed_sse still emitted a data field: %q", raw)
		}
		if recs := read(); len(recs) != 1 || !recs[0].Aborted {
			t.Fatalf("malformed stream should log an aborted row, got %+v", recs)
		}
	})

	t.Run("json", func(t *testing.T) {
		cfg := testConfig()
		cfg.Models["m"].Lengths = []LengthBucket{{MinTokens: 10, MaxTokens: 10, Weight: 1}}
		cfg.Faults = Faults{MalformedJSON: true}
		ts, _, _ := testServer(t, cfg)
		body := simpleReq("m", "give me bad json")
		body["stream"] = true
		resp := postChat(t, ts, body, nil)
		defer resp.Body.Close()
		bad := 0
		for _, f := range readSSE(t, resp.Body) {
			if f.data == "[DONE]" {
				continue
			}
			var c ChatChunk
			if err := json.Unmarshal([]byte(f.data), &c); err != nil {
				bad++
			}
		}
		if bad != 1 {
			t.Fatalf("got %d unparseable frames, want exactly 1", bad)
		}
	})
}

// TestOmitUsageFrameFault checks the fault that leaves the limiter without a
// measurement. That path must be reachable on demand, or the distinction between
// ledger.SourceMeasured and SourceEstimated can never be tested end to end.
func TestOmitUsageFrameFault(t *testing.T) {
	cfg := testConfig()
	cfg.AlwaysStreamUsage = true
	cfg.Faults = Faults{OmitUsageFrame: true}
	ts, _, _ := testServer(t, cfg)
	body := simpleReq("m", "no usage for you")
	body["stream"] = true
	body["stream_options"] = map[string]any{"include_usage": true}
	resp := postChat(t, ts, body, nil)
	defer resp.Body.Close()
	frames := readSSE(t, resp.Body)
	if len(frames) == 0 || frames[len(frames)-1].data != "[DONE]" {
		t.Fatal("stream did not terminate cleanly")
	}
	for _, f := range frames {
		if f.data == "[DONE]" {
			continue
		}
		var c ChatChunk
		if err := json.Unmarshal([]byte(f.data), &c); err != nil {
			t.Fatalf("bad frame: %v", err)
		}
		if c.Usage != nil {
			t.Fatal("omit_usage_frame did not suppress the usage frame")
		}
	}
}

// TestFaultAdminSurface checks the two ways of setting faults and, importantly,
// that an unknown field is rejected. A benchmark script with a typo would
// otherwise run the whole experiment with the fault off and report the results as
// though it had been on.
func TestFaultAdminSurface(t *testing.T) {
	_, srv, _ := testServer(t, testConfig())
	admin := httptest.NewServer(srv.AdminHandler())
	defer admin.Close()

	resp, err := admin.Client().Post(admin.URL+"/admin/fault?down=true&mid_stream_abort_after=4", "", nil)
	if err != nil {
		t.Fatalf("post: %v", err)
	}
	resp.Body.Close()
	f := srv.Faults().Load()
	if !f.Down || f.MidStreamAbortAfter != 4 {
		t.Fatalf("query-param faults not applied: %+v", f)
	}

	// A JSON body replaces the whole set, which is what a reproducible experiment
	// wants: no residue from a previous curl.
	resp, err = admin.Client().Post(admin.URL+"/admin/fault", "application/json",
		strings.NewReader(`{"added_latency_ms":7}`))
	if err != nil {
		t.Fatalf("post body: %v", err)
	}
	resp.Body.Close()
	f = srv.Faults().Load()
	if f.Down || f.MidStreamAbortAfter != 0 || f.AddedLatencyMillis != 7 {
		t.Fatalf("JSON body did not replace the whole fault set: %+v", f)
	}

	resp, err = admin.Client().Post(admin.URL+"/admin/fault?nonexistent=1", "", nil)
	if err != nil {
		t.Fatalf("post unknown: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusBadRequest {
		t.Fatalf("an unknown fault field returned %d, want 400", resp.StatusCode)
	}

	// An out-of-range rate is rejected too: a "rate" of 5 would silently mean
	// "always", and a config that reads as 500% would not look like an error.
	if err := srv.Faults().Set("error_rate", "5"); err == nil {
		t.Fatal("error_rate 5 was accepted")
	}
}

func TestLatencyFaultsAreApplied(t *testing.T) {
	cfg := testConfig()
	cfg.Faults = Faults{AddedLatencyMillis: 60}
	ts, _, _ := testServer(t, cfg)
	start := time.Now()
	resp := postChat(t, ts, simpleReq("m", "slow"), nil)
	_, _ = io.Copy(io.Discard, resp.Body)
	resp.Body.Close()
	if el := time.Since(start); el < 50*time.Millisecond {
		t.Fatalf("request took %v with added_latency_ms=60", el)
	}
}

// TestHangFaultRespectsClientCancellation checks the hang is bounded by the
// request context. A bare sleep would park a goroutine for the full duration after
// the client left, and under a benchmark that abandons slow requests the mock's own
// growth would be measured as the limiter leaking.
func TestHangFaultRespectsClientCancellation(t *testing.T) {
	cfg := testConfig()
	cfg.Faults = Faults{HangMillis: 30000}
	ts, _, _ := testServer(t, cfg)

	ctx, cancel := context.WithTimeout(context.Background(), 150*time.Millisecond)
	defer cancel()
	b, _ := json.Marshal(simpleReq("m", "hang"))
	req, _ := http.NewRequestWithContext(ctx, http.MethodPost, ts.URL+"/v1/chat/completions", bytes.NewReader(b))
	start := time.Now()
	resp, err := ts.Client().Do(req)
	if err == nil {
		resp.Body.Close()
		t.Fatal("a 30s hang answered within the client's 150ms deadline")
	}
	if el := time.Since(start); el > 5*time.Second {
		t.Fatalf("client cancellation took %v to take effect", el)
	}
}

// ---------------------------------------------------------------------------
// tenant attribution
// ---------------------------------------------------------------------------

func TestTenantAttribution(t *testing.T) {
	cases := []struct {
		name    string
		headers map[string]string
		want    string
	}{
		{"header wins", map[string]string{HeaderTenant: "acme", "Authorization": "Bearer sk-other-123"}, "acme"},
		{"bearer convention", map[string]string{"Authorization": "Bearer sk-globex-secret"}, "globex"},
		{"bearer opaque", map[string]string{"Authorization": "Bearer opaque-key"}, "opaque-key"},
		{"none", nil, "anonymous"},
		{"blank header falls back", map[string]string{HeaderTenant: "   "}, "anonymous"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			ts, _, read := testServer(t, testConfig())
			resp := postChat(t, ts, simpleReq("m", "who am i"), c.headers)
			_, _ = io.Copy(io.Discard, resp.Body)
			resp.Body.Close()
			recs := read()
			if len(recs) != 1 {
				t.Fatalf("%d rows", len(recs))
			}
			if recs[0].Tenant != c.want {
				t.Fatalf("tenant is %q, want %q", recs[0].Tenant, c.want)
			}
		})
	}
}

// TestOverlongTenantIsBounded checks a client cannot write an unbounded string
// into the log by way of a header.
func TestOverlongTenantIsBounded(t *testing.T) {
	ts, _, read := testServer(t, testConfig())
	resp := postChat(t, ts, simpleReq("m", "hi"), map[string]string{HeaderTenant: strings.Repeat("t", 5000)})
	_, _ = io.Copy(io.Discard, resp.Body)
	resp.Body.Close()
	recs := read()
	if len(recs) != 1 {
		t.Fatalf("%d rows", len(recs))
	}
	if len(recs[0].Tenant) > maxTenantLen {
		t.Fatalf("tenant is %d bytes, want at most %d", len(recs[0].Tenant), maxTenantLen)
	}
}

// TestGeneratedRequestIDsAreUnique checks the auto-generated ids do not collide.
// The seed is by design identical for identical requests, so an id derived from
// the seed alone would produce duplicate rows — which internal/ledger correctly
// reports as a fault in the instrument.
func TestGeneratedRequestIDsAreUnique(t *testing.T) {
	ts, _, read := testServer(t, testConfig())
	for i := 0; i < 10; i++ {
		resp := postChat(t, ts, simpleReq("m", "the very same request every time"), nil)
		_, _ = io.Copy(io.Discard, resp.Body)
		resp.Body.Close()
	}
	recs := read()
	seen := map[string]bool{}
	for _, r := range recs {
		if seen[r.RequestID] {
			t.Fatalf("duplicate generated request id %q across identical requests", r.RequestID)
		}
		seen[r.RequestID] = true
	}
	if len(seen) != 10 {
		t.Fatalf("%d distinct ids from 10 requests", len(seen))
	}
}

// ---------------------------------------------------------------------------
// config and errors
// ---------------------------------------------------------------------------

func TestUnknownModelIs404(t *testing.T) {
	ts, _, read := testServer(t, testConfig())
	resp := postChat(t, ts, simpleReq("no-such-model", "hi"), nil)
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusNotFound {
		t.Fatalf("status %d, want 404; silently substituting the default model would make a benchmark measure the wrong model's distribution", resp.StatusCode)
	}
	if recs := read(); len(recs) != 0 {
		t.Fatalf("a 404 wrote %d usage rows", len(recs))
	}
}

func TestFallbackToDefaultModelWhenEnabled(t *testing.T) {
	cfg := testConfig()
	cfg.FallbackToDefaultModel = true
	ts, _, _ := testServer(t, cfg)
	resp := postChat(t, ts, simpleReq("no-such-model", "hi"), nil)
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status %d with fallback enabled", resp.StatusCode)
	}
	var out ChatResponse
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		t.Fatalf("decode: %v", err)
	}
	if out.Model != cfg.DefaultModel {
		t.Fatalf("served model %q, want %q", out.Model, cfg.DefaultModel)
	}
}

func TestConfigValidation(t *testing.T) {
	cases := []struct {
		name string
		cfg  *Config
	}{
		{"no models", &Config{DefaultModel: "m"}},
		{"no default", &Config{Models: map[string]*ModelConfig{"m": {}}}},
		{"default not present", &Config{DefaultModel: "x", Models: map[string]*ModelConfig{"m": {}}}},
		{"zero weight bucket", &Config{DefaultModel: "m", Models: map[string]*ModelConfig{
			"m": {Lengths: []LengthBucket{{MinTokens: 1, MaxTokens: 2, Weight: 0}}}}}},
		{"inverted range", &Config{DefaultModel: "m", Models: map[string]*ModelConfig{
			"m": {Lengths: []LengthBucket{{MinTokens: 10, MaxTokens: 2, Weight: 1}}}}}},
		{"negative min", &Config{DefaultModel: "m", Models: map[string]*ModelConfig{
			"m": {Lengths: []LengthBucket{{MinTokens: -1, MaxTokens: 2, Weight: 1}}}}}},
		{"reasoning fraction 1", &Config{DefaultModel: "m", Models: map[string]*ModelConfig{
			"m": {ReasoningFraction: 1}}}},
		{"cached fraction over 1", &Config{DefaultModel: "m", Models: map[string]*ModelConfig{
			"m": {CachedPromptFraction: 1.5}}}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			if err := c.cfg.Validate(); err == nil {
				t.Fatal("Validate accepted a configuration it cannot sample")
			}
		})
	}
}

func TestDefaultConfigIsValidAndServes(t *testing.T) {
	cfg := DefaultConfig()
	cfg.Listen = "127.0.0.1:0"
	cfg.AdminListen = ""
	cfg.LogPath = ""
	// Strip the artificial delays: this checks the shipped config is coherent, not
	// that a 400ms TTFB works.
	for _, m := range cfg.Models {
		m.TTFBMillis, m.InterTokenMillis = 0, 0
	}
	ts, _, _ := testServer(t, cfg)
	for name := range cfg.Models {
		body := simpleReq(name, "does the shipped config serve")
		body["max_tokens"] = 64
		resp := postChat(t, ts, body, nil)
		var out ChatResponse
		if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
			t.Fatalf("%s: decode: %v", name, err)
		}
		resp.Body.Close()
		if out.Usage.CompletionTokens > 64 {
			t.Fatalf("%s: exceeded max_tokens: %d", name, out.Usage.CompletionTokens)
		}
		if out.Usage.CompletionTokens == 0 {
			t.Fatalf("%s: produced no completion", name)
		}
	}
}

func TestModelsEndpointIsSortedAndStable(t *testing.T) {
	ts, _, _ := testServer(t, testConfig())
	get := func() string {
		resp, err := ts.Client().Get(ts.URL + "/v1/models")
		if err != nil {
			t.Fatalf("get: %v", err)
		}
		defer resp.Body.Close()
		b, _ := io.ReadAll(resp.Body)
		return string(b)
	}
	a, b := get(), get()
	if a != b {
		t.Fatalf("/v1/models output is not stable:\n%s\n%s", a, b)
	}
	if !strings.Contains(a, `"cached"`) || !strings.Contains(a, `"m"`) {
		t.Fatalf("/v1/models is missing configured models: %s", a)
	}
}

// TestZeroMaxTokensIsUnsetNotZero pins the sentinel. Reading an explicit
// max_tokens:0 as a ceiling of zero would produce an empty completion where a real
// provider errors; reading unset as zero would empty every request that omits the
// field.
func TestZeroMaxTokensIsUnsetNotZero(t *testing.T) {
	eng := newEngine(t, testConfig())
	body := simpleReq("m", "zero cap")
	body["max_tokens"] = 0
	plan, err := eng.Plan(decodeRequest(t, body))
	if err != nil {
		t.Fatalf("Plan: %v", err)
	}
	if plan.CompletionTokens == 0 {
		t.Fatal("max_tokens:0 was read as a ceiling of zero rather than as unset")
	}
	if plan.Truncated {
		t.Fatal("max_tokens:0 marked the response truncated")
	}
}

func TestContentFormsAreAccepted(t *testing.T) {
	eng := newEngine(t, testConfig())
	bodies := []map[string]any{
		{"model": "m", "messages": []map[string]any{{"role": "user", "content": "a string"}}},
		{"model": "m", "messages": []map[string]any{{"role": "user", "content": []map[string]any{{"type": "text", "text": "an array"}}}}},
		{"model": "m", "messages": []map[string]any{{"role": "assistant", "content": nil, "tool_calls": []map[string]any{{"id": "c1"}}}}},
	}
	for i, b := range bodies {
		if _, err := eng.Plan(decodeRequest(t, b)); err != nil {
			t.Fatalf("body %d rejected: %v", i, err)
		}
	}

	// A number is not a legal content value and must be rejected rather than
	// silently counted as zero tokens.
	var req ChatRequest
	if err := json.Unmarshal([]byte(`{"model":"m","messages":[{"role":"user","content":42}]}`), &req); err == nil {
		t.Fatal("numeric content was accepted")
	}
}

// TestSSEFramingRoundTrip covers the encoder's multi-line rule. A payload with an
// embedded newline written as one data line would terminate the event early and
// desynchronise the stream — a bug that would corrupt every downstream token count
// rather than merely looking odd.
func TestSSEFramingRoundTrip(t *testing.T) {
	cases := []string{
		`{"a":1}`,
		"line one\nline two",
		"trailing newline\n",
		"crlf\r\nsplit",
		"",
		" leading space",
	}
	for _, payload := range cases {
		var buf bytes.Buffer
		enc := &sseWriter{w: &buf, f: nopFlusher{}, scratch: make([]byte, 0, 64)}
		if err := enc.writeData([]byte(payload)); err != nil {
			t.Fatalf("writeData(%q): %v", payload, err)
		}
		// Decode the way the spec says: join data lines with "\n".
		var lines []string
		for _, l := range strings.Split(strings.TrimSuffix(buf.String(), "\n"), "\n") {
			if l == "" {
				continue
			}
			if !strings.HasPrefix(l, "data:") {
				t.Fatalf("payload %q produced a non-data line %q", payload, l)
			}
			v := l[len("data:"):]
			if strings.HasPrefix(v, " ") {
				v = v[1:]
			}
			lines = append(lines, v)
		}
		got := strings.Join(lines, "\n")
		want := strings.ReplaceAll(payload, "\r\n", "\n")
		if got != want {
			t.Fatalf("round trip of %q gave %q", payload, got)
		}
	}
}

type nopFlusher struct{}

func (nopFlusher) Flush() {}

func min(a, b int) int {
	if a < b {
		return a
	}
	return b
}
