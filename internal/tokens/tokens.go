// Package tokens produces the prompt-side token estimate that admission runs on,
// and — this is the whole design commitment — it never pretends that estimate is a
// count.
//
// A token-per-minute limiter has to decide whether a request fits BEFORE the
// request runs, and neither half of the cost is knowable at that moment for the
// same reason:
//
//   - The prompt cost is knowable in principle but not in practice. Shipping a real
//     BPE tokenizer per model is not viable: cl100k_base alone is ~1.6MB of
//     vocabulary, o200k_base is larger, each model family needs its own, and the
//     vocabularies for several commercially interesting models are simply not
//     published. A limiter that bundled four of them would still guess on the
//     fifth, while paying megabytes of binary and a cold-start cost for the
//     illusion of exactness.
//   - The completion cost is not merely unpublished, it is *unknowable*: it does
//     not exist until generation finishes. That half lives in internal/priors,
//     which estimates it from what the tenant's completions have actually been and
//     is corrected against the provider's real count when the stream ends.
//
// So this package returns an Estimate that carries its own trustworthiness
// (Unknown, UnknownReason) rather than a bare int, and the estimate is deliberately
// biased in the safe direction:
//
//	prompt: characters / chars-per-token, plus the structural framing every chat
//	        format imposes. Approximate in both directions, but pinned by a test
//	        that asserts a measured error bound with a tighter tolerance on the
//	        under-counting side, so a regression in the ratio table fails the build.
//
// Over-estimating is the correct direction of error for a limiter: the worst it can
// do is reject a request that would have fit, which the tenant sees as a 429 and
// can act on. Under-estimating admits a request the limit cannot pay for, and
// nobody sees that until the accounting is already wrong — the tenant got more
// tokens per minute than it was sold, silently.
//
// Reconciliation against the provider's real counts happens after the fact; the
// estimate is admission control, never billing.
package tokens

import (
	"fmt"
	"strings"
	"unicode/utf8"
)

// Estimate is a token count plus an explicit statement of whether it can be
// trusted.
//
// Unknown is not "we failed"; it is "this number is a floor, not an estimate,
// because the input contained something whose token cost is not derivable from the
// text we can see". The canonical case is an image part: counting it as zero
// under-reserves by however much the image costs, so the caller must be able to see
// the difference and apply a policy (reject, charge a fixed image surcharge, or
// admit and reconcile after the fact). A bool the caller can ignore is still better
// than a silent lie, and UnknownReason means the policy decision can be logged with
// the reason attached instead of the operator having to guess why a tenant was
// throttled.
type Estimate struct {
	// TokenCount is the estimated tokens. When Unknown is true it is a lower bound
	// on the truth: the text parts were counted, the rest was not.
	TokenCount int
	// Unknown reports that part of the input could not be estimated from text.
	Unknown bool
	// UnknownReason is a short human-readable reason, empty iff !Unknown.
	UnknownReason string
}

// Combine adds two estimates, propagating untrustworthiness. Used to fold the
// prompt and completion sides into the single number admission compares against a
// per-minute limit.
func (e Estimate) Combine(o Estimate) Estimate {
	out := Estimate{TokenCount: e.TokenCount + o.TokenCount}
	switch {
	case e.Unknown && o.Unknown:
		out.Unknown, out.UnknownReason = true, e.UnknownReason+"; "+o.UnknownReason
	case e.Unknown:
		out.Unknown, out.UnknownReason = true, e.UnknownReason
	case o.Unknown:
		out.Unknown, out.UnknownReason = true, o.UnknownReason
	}
	return out
}

// String renders the estimate for logs, keeping the caveat attached to the number
// so it cannot be copied into a log line without it.
func (e Estimate) String() string {
	if !e.Unknown {
		return fmt.Sprintf("%d tokens (estimated)", e.TokenCount)
	}
	return fmt.Sprintf("%d tokens (estimated, INCOMPLETE: %s)", e.TokenCount, e.UnknownReason)
}

// EstimateRequest is both sides of the estimate plus their sum, which is what
// admission actually needs.
//
// The two sides are kept separate rather than pre-summed because they fail
// differently: an untrustworthy prompt side means an image was not counted, an
// untrustworthy completion side means the tenant has no history yet. An operator
// looking at a rejection needs to know which. internal/priors fills both fields;
// this package can only fill the first.
type EstimateRequest struct {
	Prompt     Estimate
	Completion Estimate
}

// Total folds the two sides together, propagating untrustworthiness from either.
func (r EstimateRequest) Total() Estimate { return r.Prompt.Combine(r.Completion) }

// Structural overhead of the chat format.
//
// Source: OpenAI's published counting guidance — the num_tokens_from_messages
// recipe in the "How to count tokens with tiktoken" cookbook. Every message is
// wrapped in framing tokens (<|start|>role<|message|>...<|end|>), and the request
// ends with a priming sequence for the assistant turn.
//
// These are APPROXIMATIONS, and knowingly so:
//
//   - The cookbook's own numbers are version-dependent: 3 per message for
//     gpt-3.5-turbo-0613 and later, 4 per message (and -1 per name) for
//     gpt-3.5-turbo-0301.
//   - Anthropic and Google do not publish their framing at all. Their formats are
//     of the same shape and order of magnitude, so the same constants are applied
//     rather than inventing a second unverifiable table.
//
// They matter most for the case they are least accurate on: a long conversation of
// very short messages, where framing is a large fraction of the total. That is
// exactly the shape a chat UI produces, so dropping them (the tempting
// simplification) would systematically under-estimate the most common traffic —
// and under-estimating is the direction that silently sells a tenant more capacity
// than it was allocated.
const (
	// PerMessageTokens is the framing cost of one message.
	PerMessageTokens = 3
	// PerNameTokens is the extra cost of a message carrying a `name`.
	PerNameTokens = 1
	// ReplyPrimingTokens is the once-per-request cost of priming the assistant
	// turn.
	ReplyPrimingTokens = 3
	// ToolsFramingTokens is the fixed preamble cost of sending any tool definitions
	// at all, on top of the serialized schemas themselves. The least certain
	// constant here: OpenAI injects a namespace wrapper whose exact text is not
	// published, and community measurements land in the 10-20 range. Rounded up,
	// because over-estimating is the safe direction.
	ToolsFramingTokens = 16
)

// Ratio is a chars-per-token ratio in hundredths of a character (400 = 4.00 chars
// per token).
//
// Hundredths of a char rather than a float64 for a reason specific to a
// *distributed* limiter: the estimate is compared against a shared limit, and three
// gateway nodes doing the same float division in a different order must not admit
// different requests against the same bucket. Integer arithmetic also keeps the hot
// path free of any rounding-mode argument — Tokens rounds one way, up, always.
type Ratio int

// DefaultRatio is used for models with no table entry.
//
// 3.80 sits at the pessimistic end of the 3.5-4.3 band that published English
// tokenizers occupy, which means an unknown model's prompt is over-counted rather
// than under-counted. For admission that is the direction we want; see the package
// doc.
const DefaultRatio Ratio = 380

// DefaultFamily is the family label reported for a model that matched no entry.
const DefaultFamily = "default"

// DenseRatioPercent scales a family ratio down for "dense" characters —
// punctuation, symbols, digits, and line structure — as a percentage (60 = the
// family ratio times 0.60).
//
// Every ratio in familyRatios is measured on English prose, and applying a prose
// ratio to text that is not prose is this estimator's largest systematic
// under-count. It is not a small one, and the direction is the dangerous one.
//
// Where 0.60 comes from: prose averages ~4.0 characters per token, while the
// characters this class covers average ~2.4. Digits are the clearest case, because
// both cl100k_base and o200k_base document three-digit grouping exactly (1 token
// per 3 characters). Punctuation clusters in JSON are similar — the vocabularies
// hold `":"` and `},` as units, so a `{"type":"string"}` run spends a token every
// two or three characters. Indentation is the same again: a newline plus a tab is
// one token for two characters, and formatted source code is a quarter indentation
// by volume.
//
// Agent traffic is mostly schema and code by volume, so pricing it as prose
// under-reserves exactly the workload that consumes the most tokens per minute.
//
// The scale is applied to whichever family ratio is in force rather than being an
// absolute chars-per-token number, so the relationship between families survives an
// edit to the table below.
const DenseRatioPercent = 60

// Dense returns the ratio to use for punctuation, symbols and digits at this
// family's efficiency.
func (r Ratio) Dense() Ratio {
	if r <= 0 {
		r = DefaultRatio
	}
	d := Ratio(int(r) * DenseRatioPercent / 100)
	if d < 1 {
		d = 1
	}
	return d
}

// Tokens converts a character count to tokens, rounding up, and never returning
// zero for non-empty input.
//
// Rounding up per counted segment (rather than summing characters across the whole
// request and dividing once) is deliberate: real tokenizers cannot merge across
// message boundaries either, so per-segment rounding is both closer to the truth
// and biased upward.
func (r Ratio) Tokens(chars int) int {
	if chars <= 0 {
		return 0
	}
	if r <= 0 {
		r = DefaultRatio
	}
	// int64 throughout: a 4GB prompt is not a realistic request, but a silently
	// negative token count from an overflowed multiply would be an admission bypass
	// (a negative estimate always fits), and the widening is free on the platforms
	// this runs on.
	n := (int64(chars)*100 + int64(r) - 1) / int64(r)
	if n < 1 {
		n = 1
	}
	return int(n)
}

// CharsPerToken renders the ratio as a float for human-facing output only. Nothing
// on the request path uses it.
func (r Ratio) CharsPerToken() float64 { return float64(r) / 100 }

// TextTokens estimates the tokens of a string at this ratio.
//
// It is deliberately not len(s)/ratio, because of two mistakes that would make.
//
// First, the byte length. Every ratio in the table is measured on English, where one
// character is one byte. Dividing Japanese — three bytes per character, and roughly
// one *token* per character in every published tokenizer — by 4.0 under-counts a
// CJK prompt by about 3x. Under-counting is the one direction of error this package
// may not have, and "it's fine for our traffic" is not an argument a limiter gets to
// make about a whole writing system.
//
// Second, the uniform ratio. A prose ratio applied to JSON or code under-counts by
// a third; see DenseRatioPercent.
//
// So the string is classified into three populations in one pass:
//
//	letters and spaces      — divided by the family ratio, as measured.
//	punctuation and digits  — divided by the Dense() ratio.
//	ideographic runes       — IdeographicTokensPerRuneX100 hundredths of a token
//	                          each, independent of the ratio, because that cost is a
//	                          property of the script rather than of the vocabulary's
//	                          efficiency on English.
//
// Each population is rounded up separately, which biases the total upward by up to
// two tokens per string. That is intentional and it is smaller than the ratio's own
// error.
func (r Ratio) TextTokens(s string) int {
	if s == "" {
		return 0
	}
	prose, dense, ideo := 0, 0, 0
	if !hasNonASCII(s) {
		// Fast path: no decoding, and it covers nearly all real traffic.
		for i := 0; i < len(s); i++ {
			if isDenseASCII(s[i]) {
				dense++
			} else {
				prose++
			}
		}
	} else {
		for _, ru := range s {
			switch {
			case ru < utf8.RuneSelf:
				if isDenseASCII(byte(ru)) {
					dense++
				} else {
					prose++
				}
			case ru >= ideographicFloor:
				ideo++
			default:
				// Accented Latin, Greek, Cyrillic, Arabic, Devanagari. Real
				// tokenizers are meaningfully less efficient on these than on
				// ASCII, and the UTF-8 byte length is a serviceable proxy for how
				// much less — it errs high, which is the safe way to be wrong.
				prose += utf8.RuneLen(ru)
			}
		}
	}
	return r.tokensFrom(prose, dense, ideo)
}

// RawTokens estimates the tokens of a JSON fragment that arrived as bytes — tool
// schemas, replayed tool_calls, tool_choice, response_format.
//
// It exists so that the estimator does not have to write string(raw) on the admission
// path. That conversion copies the bytes, and Go cannot elide the copy when the result
// is passed to a non-inlined function, so estimating a request carrying a 600-byte tool
// schema would allocate 600 bytes per admission decision — on the hot path of a
// component that sits in front of every model call the product makes, for a number that
// is thrown away immediately.
//
// The all-ASCII case, which every JSON payload a provider will accept in practice is,
// is classified directly over the bytes and allocates nothing. A fragment containing
// non-ASCII (a schema description in Japanese, a tool argument holding user text) falls
// back to the string path, which allocates once: sharing the rune-decoding logic is
// worth more than saving an allocation on the uncommon shape, because a second
// hand-written UTF-8 classifier is a second place for the ideographic boundary to drift.
func (r Ratio) RawTokens(b []byte) int {
	if len(b) == 0 {
		return 0
	}
	prose, dense := 0, 0
	for i := 0; i < len(b); i++ {
		c := b[i]
		if c >= utf8.RuneSelf {
			return r.TextTokens(string(b))
		}
		if isDenseASCII(c) {
			dense++
		} else {
			prose++
		}
	}
	return r.tokensFrom(prose, dense, 0)
}

// tokensFrom folds the three character populations into a token total.
//
// Each population is converted and rounded separately — see TextTokens for why that is
// both closer to the truth and biased upward — and the result is never zero for
// non-empty input, because a caller that could send an unbounded number of free
// one-character messages would have an admission bypass.
func (r Ratio) tokensFrom(prose, dense, ideo int) int {
	n := r.Tokens(prose) + r.Dense().Tokens(dense) + (ideo*IdeographicTokensPerRuneX100+99)/100
	if n < 1 {
		n = 1
	}
	return n
}

// isDenseASCII reports whether an ASCII byte is one real tokenizers spend tokens on
// fastest: punctuation, symbols, digits, and line structure.
//
// The space is the deliberate exception. A space merges into the word that follows
// it (" the" is one token in every GPT-family vocabulary), so it is nearly free and
// belongs with the prose. A newline or a tab does not merge into anything — it is a
// token, or part of a short indentation token — which is why the estimate on a code
// block is otherwise a quarter low: indentation is a large fraction of the
// characters in formatted source and none of it is free.
func isDenseASCII(c byte) bool {
	switch c {
	case ' ':
		return false
	case '\n', '\r', '\t', '\f', '\v':
		return true
	}
	switch {
	case c < ' ':
		return true
	case c >= 'a' && c <= 'z', c >= 'A' && c <= 'Z':
		return false
	default:
		return true
	}
}

// IdeographicTokensPerRuneX100 is the tokens-per-rune cost of ideographic script, in
// hundredths of a token.
//
// 1.25 sits above the ~1.0 that o200k_base achieves on Japanese and below the
// ~1.5-2.0 that cl100k_base needs for the same text, so it over-reserves on the
// newest models and roughly matches the older ones. Erring high is the point; see
// the package doc.
const IdeographicTokensPerRuneX100 = 125

// hasNonASCII reports whether s contains any byte outside ASCII. A plain byte loop
// rather than strings.IndexFunc, which would decode every rune.
func hasNonASCII(s string) bool {
	for i := 0; i < len(s); i++ {
		if s[i] >= utf8.RuneSelf {
			return true
		}
	}
	return false
}

// familyRatio maps a model-name prefix to a tokenizer family and its ratio.
//
// Matching is longest-prefix, because "gpt-4o-mini" must not be captured by the
// "gpt-4" entry when a more specific one exists. Values are approximate averages
// over English prose and are the thing the error-bound test pins: change one and
// TestEstimatorErrorBound tells you by how much it moved.
var familyRatios = []struct {
	prefix string
	family string
	ratio  Ratio
}{
	// o200k_base (gpt-4o, gpt-5, o-series). A larger vocabulary than cl100k, so
	// slightly more characters per token on English.
	{"gpt-5", "o200k", 410},
	{"gpt-4o", "o200k", 410},
	{"gpt-4.1", "o200k", 410},
	{"o1", "o200k", 410},
	{"o3", "o200k", 410},
	{"o4", "o200k", 410},
	// cl100k_base (gpt-4, gpt-3.5-turbo, text-embedding-3-*).
	{"gpt-4", "cl100k", 400},
	{"gpt-3.5", "cl100k", 400},
	{"text-embedding-3", "cl100k", 400},
	// Anthropic does not publish its vocabulary. Its counting endpoint consistently
	// reports more tokens than cl100k for the same English text, hence the lower
	// ratio.
	{"claude", "anthropic", 365},
	// Google documents "roughly 4 characters per token" for Gemini.
	{"gemini", "gemini", 400},
	// SentencePiece-based open models (Llama 3's 128k vocab, Mistral's 32k).
	// Mistral's smaller vocabulary is meaningfully less efficient.
	{"llama", "llama", 385},
	{"mistral", "mistral", 355},
	{"mixtral", "mistral", 355},
	{"qwen", "qwen", 380},
	{"deepseek", "deepseek", 380},
}

// RatioFor resolves a model name to its chars-per-token ratio and the family label
// it matched, which is DefaultFamily when nothing did.
//
// The family label is returned rather than kept private so that the caller can put
// it on a metric: a sudden shift in the share of traffic estimated at the default
// ratio is the signal that a new model was deployed and nobody updated this table.
// Without that signal, the first symptom is a tenant quietly getting 10% more or
// less than its purchased rate.
//
// A routing prefix is stripped ("openai/gpt-4o", "openrouter/openai/gpt-4o").
// Matching is case-insensitive on the ASCII range only, and allocation-free for the
// overwhelmingly common already-lower name.
func RatioFor(model string) (Ratio, string) {
	if model == "" {
		return DefaultRatio, DefaultFamily
	}
	name := model
	if i := strings.LastIndexByte(name, '/'); i >= 0 && i < len(name)-1 {
		name = name[i+1:]
	}
	best, bestLen := DefaultRatio, -1
	bestFamily := DefaultFamily
	for _, f := range familyRatios {
		if len(f.prefix) > bestLen && hasASCIIFoldPrefix(name, f.prefix) {
			best, bestFamily, bestLen = f.ratio, f.family, len(f.prefix)
		}
	}
	return best, bestFamily
}

// hasASCIIFoldPrefix reports whether s starts with prefix, folding ASCII case.
// prefix is assumed already lower-case (every entry in familyRatios is).
func hasASCIIFoldPrefix(s, prefix string) bool {
	if len(s) < len(prefix) {
		return false
	}
	for i := 0; i < len(prefix); i++ {
		c := s[i]
		if c >= 'A' && c <= 'Z' {
			c += 'a' - 'A'
		}
		if c != prefix[i] {
			return false
		}
	}
	return true
}

// roleTokens is the cost of a role string.
//
// The four legal roles are a closed set that every published vocabulary holds as a
// single token — they are the most frequent strings in the training data of a chat
// model. Dividing "assistant" by 4.1 characters per token and rounding up says 3,
// which is wrong on every message in every request: at 3 tokens per message the
// error compounds with conversation length, which is precisely the axis a chat
// gateway scales along. An unknown role (a provider extension) falls back to the
// ratio, where being approximate is acceptable because it is rare.
func roleTokens(role string, ratio Ratio) int {
	switch role {
	case RoleSystem, RoleUser, RoleAssistant, RoleTool, "developer", "function":
		return 1
	case "":
		return 0
	default:
		return ratio.TextTokens(role)
	}
}

// EstimatePrompt estimates the prompt tokens of a request.
//
// It walks the messages, counts each one's text through Ratio.TextTokens (which
// applies the family's chars-per-token ratio, with the density and script
// adjustments documented there), and adds the structural framing documented above.
// Tool definitions, replayed tool calls, and response_format are counted too: they
// are prompt input the provider bills for, and on agent traffic they outweigh the
// messages.
//
// model is passed separately from req.Model because a gateway in front of this
// limiter may route aliases: the client asks for "fast-chat" and the estimate must
// use the tokenizer of whatever upstream model was actually chosen. Estimating
// against the alias would quietly use the default ratio for every aliased route,
// and the family metric described on RatioFor is the only thing that would show it.
//
// Pure, and safe to call concurrently on a shared request: it reads the request and
// mutates nothing, which matters because a gateway fans one request out to an estimate,
// a log line and a metric.
//
// Allocation-free on every path except the two that cannot be, and both exceptions are
// tested rather than assumed (TestEstimatePromptAllocations):
//
//   - Array-form content does not allocate, because Content precomputes the flattened
//     text and the non-text flag at decode time.
//   - Raw JSON fields (tools, tool_calls, tool_choice, response_format) do not allocate
//     while they are ASCII, which is every JSON payload a provider accepts in practice;
//     see Ratio.RawTokens for the one fallback that copies.
//   - The Unknown path formats a reason string, which allocates by design. The
//     alternative is a bare bool, and a caller that cannot log *why* a tenant's estimate
//     was incomplete has to guess, so this one is paid deliberately — and only on
//     requests carrying an image, which is not the common shape.
func EstimatePrompt(req *ChatRequest, model string) Estimate {
	if req == nil {
		return Estimate{}
	}
	ratio, _ := RatioFor(model)

	var est Estimate
	total := ReplyPrimingTokens
	nonTextIdx := -1
	nonTextCount := 0

	for i := range req.Messages {
		m := &req.Messages[i]
		total += PerMessageTokens
		total += roleTokens(m.Role, ratio)
		if m.Name != "" {
			total += PerNameTokens + ratio.TextTokens(m.Name)
		}
		total += ratio.TextTokens(m.Content.Text())
		if m.ToolCallID != "" {
			total += ratio.TextTokens(m.ToolCallID)
		}
		// An assistant turn's tool_calls are replayed to the model as prompt on the
		// following turn, so they are prompt tokens now. Estimated from the raw JSON
		// we received, which is not byte-identical to what the provider
		// re-serializes, but is the right order of magnitude.
		if len(m.ToolCalls) > 0 {
			total += ratio.RawTokens(m.ToolCalls)
		}
		if m.Content.HasNonTextParts() {
			nonTextCount++
			if nonTextIdx < 0 {
				nonTextIdx = i
			}
		}
	}

	// Tool definitions are billed as prompt tokens by every provider that supports
	// them, and a realistic agent's tool schemas are frequently larger than its
	// messages. Omitting them is the single biggest under-count available to a naive
	// estimator.
	if len(req.Tools) > 0 {
		total += ToolsFramingTokens + ratio.RawTokens(req.Tools)
	}
	if len(req.ToolChoice) > 0 {
		total += ratio.RawTokens(req.ToolChoice)
	}
	if len(req.ResponseFormat) > 0 {
		total += ratio.RawTokens(req.ResponseFormat)
	}

	est.TokenCount = total
	if nonTextCount > 0 {
		est.Unknown = true
		est.UnknownReason = fmt.Sprintf(
			"%d message(s) carry non-text parts (first at messages[%d]); image/audio token cost is model-specific and not derivable from the request",
			nonTextCount, nonTextIdx)
	}
	return est
}
