// Package ledger is the independent record of what the limiter decided and what
// each request actually consumed, and the tool that measures enforcement
// accuracy against it.
//
// WHY THIS EXISTS SEPARATELY FROM THE LIMITER'S OWN COUNTERS. The limiter keeps
// per-tenant counters in Redis, and they are useful. They are also the limiter
// grading its own homework: if the enforcement arithmetic is wrong, the counters
// derived from that same arithmetic are wrong in the same direction, and the
// error cancels out. A limiter that over-admits by 8% and reports 0% over-admission
// is indistinguishable, from the counters alone, from one that is correct.
//
// So enforcement accuracy is measured here instead, from records written by the
// request path — one row per decision, one per settlement — and reconciled
// against the mock provider's independently-produced usage log. The two sides
// share no arithmetic. Agreement is therefore evidence rather than a tautology,
// which is the same reasoning that made the sibling gateway project reconcile its
// cost ledger against provider logs rather than against itself.
//
// WHAT "ENFORCEMENT ACCURACY" MEANS HERE, STATED NARROWLY. The question the
// spec asks is whether the tokens a tenant actually consumed in a window stayed
// within their configured limit. That is not the same question as "did the bucket
// arithmetic work", and the difference is the whole point:
//
//   - The bucket arithmetic can be perfect while a tenant still exceeds their
//     limit, because admission spends an estimate and the truth arrives later.
//   - So accuracy is computed from ACTUAL usage, summed per tenant per window,
//     compared against the limit that applied to that window.
//
// The reported number is therefore an over-admission ratio: actual consumption
// divided by the configured allowance, per window. A ratio of 1.0 means exactly
// at the limit. Above 1.0 is over-admission and the README states the measured
// bound; below 1.0 means the limiter left capacity unused, which is also worth
// reporting because a limiter that admits nothing is trivially "accurate".
//
// NO TOLERANCE PARAMETER. There is no epsilon anywhere in the reconciliation. A
// single token of disagreement between a settlement row and the provider's log is
// a mismatch. Every reconciliation that quietly passes in production does so
// because someone added a tolerance to stop a nightly page, and after that it
// tests nothing.
package ledger

import (
	"bufio"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sync"
)

// EventKind discriminates the row types.
type EventKind string

// Event kinds. Each decision and each settlement is its own row rather than one
// mutable row per request: an append-only log can be replayed and audited, and it
// cannot lose the fact that a decision happened if the settlement never arrives.
// That asymmetry matters, because a request admitted and never settled is exactly
// the case an accounting bug would hide.
const (
	KindDecision   EventKind = "decision"
	KindSettlement EventKind = "settlement"
)

// Event is one row in the ledger.
//
// Every field that a reconciliation keys on is present on both sides of the
// comparison, and the JSON names are the wire contract shared with the mock
// provider's log. The sibling gateway project hit a bug where a second,
// subtly-different parser read a flat field the writer nested, so the two
// disagreed about what "agree" meant; here both sides use this one type.
type Event struct {
	Kind EventKind `json:"kind"`

	// Tenant and RequestID identify the request. The pair (RequestID, Kind) is
	// unique in a well-formed log.
	Tenant    string `json:"tenant"`
	RequestID string `json:"request_id"`

	// UnixMicros is the timestamp. For a decision row this is Redis's own clock
	// (ServerTimeMicros), not the node's: with several gateway nodes writing to
	// one log, node clock skew would otherwise scramble the ordering and put
	// events in the wrong window. Settlement rows carry the node's clock, which is
	// stated here because it means settlement ordering across nodes is
	// approximate — and nothing in the reconciliation depends on it.
	UnixMicros int64 `json:"unix_micros"`

	// Decision is set on decision rows: admit, reject, infeasible, duplicate.
	Decision string `json:"decision,omitempty"`

	// EstimatedTokens is what a decision row reserved. PromptTokens is the
	// prompt-side half of that estimate, kept because when a settlement shows a
	// large error, knowing which half was wrong is the difference between fixing
	// the tokenizer approximation and fixing the completion prior.
	EstimatedTokens int64 `json:"estimated_tokens,omitempty"`
	PromptTokens    int64 `json:"prompt_tokens,omitempty"`

	// ActualPromptTokens and ActualCompletionTokens are set on settlement rows
	// from the provider's reported usage. They are stored separately rather than
	// pre-summed so that a reconciliation can catch a provider and a limiter
	// agreeing on the total while disagreeing about the split — which is a real
	// failure mode when one side counts a reasoning or cached-token field the
	// other does not.
	ActualPromptTokens     int64 `json:"actual_prompt_tokens,omitempty"`
	ActualCompletionTokens int64 `json:"actual_completion_tokens,omitempty"`

	// Billable is false when the attempt cost the tenant nothing.
	Billable bool `json:"billable"`

	// UsageSource records whether ActualTokens came from a measurement or an
	// estimate. A settlement built from an estimate — a request cancelled after
	// generation began, where no usage was ever reported — is NOT a measurement,
	// and the reconciliation counts it in its own category rather than as a clean
	// match. An estimator that guesses correctly has not turned a guess into a
	// measurement.
	UsageSource string `json:"usage_source,omitempty"`

	// Settled is false on a settlement row that found nothing to settle (a
	// duplicate settlement, or one whose reservation the sweep already reclaimed).
	Settled bool `json:"settled,omitempty"`

	// HeldTokens and AvailableAfter capture the limiter's state at settlement,
	// for forensics rather than for reconciliation.
	HeldTokens     int64 `json:"held_tokens,omitempty"`
	AvailableAfter int64 `json:"available_after,omitempty"`

	// FailedOpen marks a request admitted without enforcement because Redis was
	// unreachable. These rows are excluded from the enforcement-accuracy
	// numerator by name: counting a window in which the limiter was down as
	// evidence about the limiter's accuracy would be measuring the outage, not
	// the limiter. The count is reported separately so the exclusion is visible.
	FailedOpen bool `json:"failed_open,omitempty"`

	// Limit and Window are the allowance in force when this row was written.
	// They are recorded per row rather than assumed constant, so that a
	// mid-experiment limit change does not silently invalidate the accuracy
	// computation.
	LimitTokens  int64 `json:"limit_tokens,omitempty"`
	WindowMicros int64 `json:"window_micros,omitempty"`
}

// ActualTotal returns the settlement row's total actual tokens.
func (e Event) ActualTotal() int64 { return e.ActualPromptTokens + e.ActualCompletionTokens }

// UsageSource values.
const (
	// SourceMeasured means the provider reported the usage.
	SourceMeasured = "measured"

	// SourceEstimated means no usage was reported and the number is a guess —
	// the canonical case being a request cancelled mid-generation. Kept distinct
	// so the reconciliation never certifies a run containing one as exact.
	SourceEstimated = "estimated"

	// SourceNone means the attempt consumed nothing.
	SourceNone = "none"
)

// Writer appends events to a JSONL file.
//
// JSON Lines rather than a database: the file is the artifact a reader of this
// project inspects, `wc -l` and `jq` are the tools they already have, and an
// append-only text file cannot be corrupted by a crash into a state that reads as
// valid-but-wrong. The cost is that queries are linear scans, which is fine for a
// benchmark artifact and is stated here rather than discovered.
type Writer struct {
	mu   sync.Mutex
	f    *os.File
	bw   *bufio.Writer
	enc  *json.Encoder
	path string

	// count is the number of rows written, for the run report.
	count int64
}

// NewWriter creates or truncates the ledger at path.
func NewWriter(path string) (*Writer, error) {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return nil, fmt.Errorf("ledger: create directory for %s: %w", path, err)
	}
	f, err := os.Create(path)
	if err != nil {
		return nil, fmt.Errorf("ledger: create %s: %w", path, err)
	}
	bw := bufio.NewWriterSize(f, 128*1024)
	return &Writer{f: f, bw: bw, enc: json.NewEncoder(bw), path: path}, nil
}

// Append writes one event.
//
// It is safe for concurrent use, and the mutex is held across the encode as well
// as the write: json.Encoder writes the object and its newline in more than one
// call to the underlying writer, so two concurrent Appends without the lock would
// interleave bytes and produce lines that are not valid JSON. That failure is
// silent at write time and only surfaces when the reconciliation cannot parse the
// log — after the run it was measuring is over.
func (w *Writer) Append(e Event) error {
	w.mu.Lock()
	defer w.mu.Unlock()
	if err := w.enc.Encode(&e); err != nil {
		return fmt.Errorf("ledger: append: %w", err)
	}
	w.count++
	return nil
}

// Count returns the number of rows written.
func (w *Writer) Count() int64 {
	w.mu.Lock()
	defer w.mu.Unlock()
	return w.count
}

// Flush pushes buffered rows to the file without closing it.
func (w *Writer) Flush() error {
	w.mu.Lock()
	defer w.mu.Unlock()
	return w.bw.Flush()
}

// Close flushes and closes.
//
// It also fsyncs. For a benchmark artifact that a reconciliation is about to read
// that is the difference between measuring the run and measuring whatever the OS
// happened to have flushed — a truncated tail would show up as missing
// settlements, which reads as an accounting bug rather than as a lost write.
func (w *Writer) Close() error {
	w.mu.Lock()
	defer w.mu.Unlock()
	if err := w.bw.Flush(); err != nil {
		w.f.Close()
		return fmt.Errorf("ledger: flush %s: %w", w.path, err)
	}
	if err := w.f.Sync(); err != nil {
		w.f.Close()
		return fmt.Errorf("ledger: sync %s: %w", w.path, err)
	}
	return w.f.Close()
}

// Read loads a JSONL ledger.
//
// A malformed line is an error rather than a skipped row. Skipping would make a
// partially-corrupt log reconcile against a subset of itself and report success,
// which is precisely the kind of quiet pass this package is built to avoid.
func Read(path string) ([]Event, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("ledger: open %s: %w", path, err)
	}
	defer f.Close()
	return ReadFrom(f)
}

// ReadFrom decodes events from r.
func ReadFrom(r io.Reader) ([]Event, error) {
	var out []Event
	sc := bufio.NewScanner(r)
	// Rows are small, but a generous buffer costs nothing and a scanner that
	// fails on a long line would report it as a truncated log.
	sc.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)
	line := 0
	for sc.Scan() {
		line++
		b := sc.Bytes()
		if len(b) == 0 {
			continue
		}
		var e Event
		if err := json.Unmarshal(b, &e); err != nil {
			return nil, fmt.Errorf("ledger: line %d is not valid JSON: %w", line, err)
		}
		if e.Kind != KindDecision && e.Kind != KindSettlement {
			return nil, fmt.Errorf("ledger: line %d has unknown kind %q", line, e.Kind)
		}
		out = append(out, e)
	}
	if err := sc.Err(); err != nil {
		return nil, fmt.Errorf("ledger: read: %w", err)
	}
	return out, nil
}

// ProviderRecord is one row of the mock provider's independently-written usage
// log.
//
// The JSON names match Event's on purpose: the two logs are produced by
// different code with no shared arithmetic, and keeping the field names aligned
// means the reconciliation does not need a translation step between them. A
// translation step is a third place for a definition of "agree" to diverge, which
// is the bug the sibling gateway project actually hit.
type ProviderRecord struct {
	Tenant           string `json:"tenant"`
	RequestID        string `json:"request_id"`
	UnixMicros       int64  `json:"unix_micros"`
	PromptTokens     int64  `json:"actual_prompt_tokens"`
	CompletionTokens int64  `json:"actual_completion_tokens"`

	// Truncated is true when the response hit the client's max_tokens ceiling.
	// It is recorded because a provider that honours max_tokens is what makes the
	// capped-estimate case a genuine upper bound; a mock that ignored the cap
	// would slander the estimator, which is a bug the sibling project hit and
	// documented.
	Truncated bool `json:"truncated"`

	// Aborted is true when the stream ended without completing, in which case the
	// tokens generated so far were still produced and are still charged.
	Aborted bool `json:"aborted"`
}

// Total returns the record's total tokens.
func (p ProviderRecord) Total() int64 { return p.PromptTokens + p.CompletionTokens }

// ReadProvider loads the provider's log.
func ReadProvider(path string) ([]ProviderRecord, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("ledger: open provider log %s: %w", path, err)
	}
	defer f.Close()
	var out []ProviderRecord
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)
	line := 0
	for sc.Scan() {
		line++
		b := sc.Bytes()
		if len(b) == 0 {
			continue
		}
		var p ProviderRecord
		if err := json.Unmarshal(b, &p); err != nil {
			return nil, fmt.Errorf("ledger: provider log line %d is not valid JSON: %w", line, err)
		}
		out = append(out, p)
	}
	if err := sc.Err(); err != nil {
		return nil, fmt.Errorf("ledger: read provider log: %w", err)
	}
	return out, nil
}

// Errors returned by the reconciliation when its inputs are unusable.
var (
	// ErrEmptyLedger means there is nothing to reconcile. It is an error rather
	// than a vacuous pass: a reconciliation over zero rows agrees perfectly with
	// everything, and reporting that as success is how a broken harness looks
	// like a correct limiter.
	ErrEmptyLedger = errors.New("ledger: nothing to reconcile")
)

// windowKey identifies one tenant's window.
type windowKey struct {
	Tenant string
	Index  int64
}

// TenantWindow is one tenant's consumption over one window.
type TenantWindow struct {
	Tenant string `json:"tenant"`

	// WindowIndex is the window's ordinal, computed from the run's start so the
	// boundaries are the same for every tenant. Aligning windows to each tenant's
	// first request instead would make the ratios incomparable across tenants.
	WindowIndex int64 `json:"window_index"`

	// LimitTokens is the allowance for this window, and WindowMicros its length.
	LimitTokens  int64 `json:"limit_tokens"`
	WindowMicros int64 `json:"window_micros"`

	// AdmittedRequests and RejectedRequests count decisions in this window.
	AdmittedRequests int64 `json:"admitted_requests"`
	RejectedRequests int64 `json:"rejected_requests"`

	// ActualTokens is the sum of measured usage settled into this window. This
	// is the numerator of the accuracy ratio, and it is deliberately built from
	// settlements rather than from admissions: the question is what a tenant
	// consumed, not what the limiter thought they would.
	ActualTokens int64 `json:"actual_tokens"`

	// EstimatedTokens is what admissions in this window reserved, for comparing
	// the estimator against the truth.
	EstimatedTokens int64 `json:"estimated_tokens"`

	// EstimatedRowTokens is the portion of ActualTokens that came from an
	// estimate rather than a measurement. A window with any of these cannot be
	// certified exact.
	EstimatedRowTokens int64 `json:"estimated_row_tokens"`

	// FailedOpenRequests counts admissions made without enforcement. A window
	// containing any of these is excluded from the accuracy summary, because
	// measuring a window in which the limiter was down measures the outage.
	FailedOpenRequests int64 `json:"failed_open_requests"`
}

// OverAdmissionRatio returns actual consumption divided by the allowance.
//
// 1.0 is exactly at the limit. The value is returned as a float only for
// reporting; every underlying quantity is an exact integer count of tokens, and
// no decision anywhere in this codebase is made on this float.
func (w TenantWindow) OverAdmissionRatio() float64 {
	if w.LimitTokens <= 0 {
		return 0
	}
	return float64(w.ActualTokens) / float64(w.LimitTokens)
}

// ExcessTokens returns how many tokens over the allowance were consumed, or zero
// if the window stayed within it. Reported alongside the ratio because a 20%
// overshoot of a 100-token limit and of a 1M-token limit are very different
// operational facts.
func (w TenantWindow) ExcessTokens() int64 {
	if w.ActualTokens <= w.LimitTokens {
		return 0
	}
	return w.ActualTokens - w.LimitTokens
}
