package ledger

import (
	"fmt"
	"sort"
)

// Mismatch is one disagreement between the ledger and the provider's log.
type Mismatch struct {
	RequestID string `json:"request_id"`
	Tenant    string `json:"tenant"`
	Reason    string `json:"reason"`

	LedgerPromptTokens     int64 `json:"ledger_prompt_tokens"`
	LedgerCompletionTokens int64 `json:"ledger_completion_tokens"`
	ProviderPromptTokens   int64 `json:"provider_prompt_tokens"`
	ProviderCompletion     int64 `json:"provider_completion_tokens"`
}

// Mismatch reasons.
const (
	// ReasonTokenMismatch means both sides have a row and the token counts
	// disagree. There is no tolerance: one token is a mismatch.
	ReasonTokenMismatch = "token_mismatch"

	// ReasonSplitMismatch means the totals agree but the prompt/completion split
	// does not. It is separated from a plain token mismatch because it has a
	// specific cause worth naming: one side counting a reasoning or cached-token
	// field the other folds in differently. A reconciliation that compared only
	// totals would pass while both sides were wrong in compensating directions.
	ReasonSplitMismatch = "split_mismatch"

	// ReasonMissingProvider means the limiter recorded billable usage the
	// provider has no record of — the limiter charging for something that never
	// happened.
	ReasonMissingProvider = "missing_provider_record"

	// ReasonMissingLedger means the provider served a request the limiter never
	// accounted for. This is the serious direction: tokens were generated and
	// spent against nobody's limit.
	ReasonMissingLedger = "missing_ledger_record"

	// ReasonDuplicateLedger means two settlement rows exist for one request id,
	// which would double-count that request's usage.
	ReasonDuplicateLedger = "duplicate_ledger_record"
)

// Report is the result of a reconciliation.
type Report struct {
	// LedgerRows and ProviderRows are the input sizes, reported so a reader can
	// see the reconciliation covered the whole run rather than a subset.
	LedgerRows   int64 `json:"ledger_rows"`
	ProviderRows int64 `json:"provider_rows"`

	DecisionRows   int64 `json:"decision_rows"`
	SettlementRows int64 `json:"settlement_rows"`

	// Matched counts settlement rows that agree with the provider exactly, in
	// both the total and the prompt/completion split.
	Matched int64 `json:"matched"`

	// MatchedFromEstimate counts rows that agree but whose ledger value came from
	// an estimate rather than a measurement. They are counted separately and are
	// deliberately NOT included in Matched: an estimator that guesses correctly
	// has not turned a guess into a measurement, and a report that folded these in
	// would certify as exact a run it cannot vouch for.
	MatchedFromEstimate int64 `json:"matched_from_estimate"`

	TokenMismatches     int64 `json:"token_mismatches"`
	SplitMismatches     int64 `json:"split_mismatches"`
	MissingProviderRows int64 `json:"missing_provider_rows"`
	MissingLedgerRows   int64 `json:"missing_ledger_rows"`
	DuplicateLedgerRows int64 `json:"duplicate_ledger_rows"`

	// NonBillable counts settlements that cost the tenant nothing and therefore
	// correctly have no provider row. They are accounted for explicitly rather
	// than showing up as missing provider records.
	NonBillable int64 `json:"non_billable"`

	// UnsettledAdmissions counts requests admitted but never settled. Every one
	// is capacity held until the sweep reclaims it, so a non-zero count here is a
	// leak even when every other number is clean.
	UnsettledAdmissions int64 `json:"unsettled_admissions"`

	// Mismatches lists the disagreements, capped so a catastrophically broken run
	// produces a readable report rather than a gigabyte of JSON. MismatchesTruncated
	// says plainly when the list is incomplete — a truncated list presented as
	// complete would understate the damage.
	Mismatches           []Mismatch `json:"mismatches"`
	MismatchesTruncated  bool       `json:"mismatches_truncated"`
	MismatchesTotalCount int64      `json:"mismatches_total_count"`

	// Windows is the per-tenant, per-window accuracy breakdown.
	Windows []TenantWindow `json:"windows"`

	// Accuracy is the headline enforcement summary.
	Accuracy Accuracy `json:"accuracy"`
}

// maxReportedMismatches bounds the mismatch list.
const maxReportedMismatches = 200

// Accuracy summarises enforcement against the configured limits.
type Accuracy struct {
	// WindowsMeasured is how many tenant-windows contributed. Windows in which
	// the limiter failed open are excluded and counted in WindowsExcluded, because
	// a window where enforcement was off measures the outage rather than the
	// limiter.
	WindowsMeasured int64 `json:"windows_measured"`
	WindowsExcluded int64 `json:"windows_excluded"`

	// MaxOverAdmissionRatio is the worst window: actual consumption over the
	// allowance. This is the number the project's over-admission bound is stated
	// as, and taking the maximum rather than the mean is the point — a mean over
	// many quiet windows hides the one window that breached the limit, and the
	// breach is what a capacity plan has to survive.
	MaxOverAdmissionRatio float64 `json:"max_over_admission_ratio"`

	// MaxExcessTokens is the largest absolute overshoot, in tokens.
	MaxExcessTokens int64 `json:"max_excess_tokens"`

	// WorstWindow identifies where the maximum occurred, so a reader can go and
	// look at it rather than taking the number on trust.
	WorstTenant      string `json:"worst_tenant"`
	WorstWindowIndex int64  `json:"worst_window_index"`

	// WindowsOverLimit counts windows that exceeded the allowance at all.
	WindowsOverLimit int64 `json:"windows_over_limit"`

	// TotalActualTokens and TotalAllowanceTokens are the run-wide sums, which
	// give the aggregate utilisation. A limiter can have a perfect maximum ratio
	// by admitting almost nothing, so utilisation is reported next to accuracy
	// rather than left out.
	TotalActualTokens    int64   `json:"total_actual_tokens"`
	TotalAllowanceTokens int64   `json:"total_allowance_tokens"`
	AggregateUtilisation float64 `json:"aggregate_utilisation"`
}

// Exact reports whether the reconciliation found perfect agreement.
//
// It is strict on purpose, and the strictness includes two conditions a
// convenience-minded version would relax:
//
//   - Any row built from an estimate makes the run non-exact, even if that row
//     happened to agree with the provider. The alternative certifies a guess as a
//     measurement.
//   - Any unsettled admission makes the run non-exact. Those rows are not a
//     disagreement about numbers, but they are capacity unaccounted for at the end
//     of the run, and a report that called that exact would be hiding a leak.
//
// Callers that want the weaker statement can read the counters directly; the
// project's own reporting prints both rather than choosing the flattering one.
func (r Report) Exact() bool {
	return r.TokenMismatches == 0 &&
		r.SplitMismatches == 0 &&
		r.MissingProviderRows == 0 &&
		r.MissingLedgerRows == 0 &&
		r.DuplicateLedgerRows == 0 &&
		r.MatchedFromEstimate == 0 &&
		r.UnsettledAdmissions == 0
}

// ExactAmongSettled is the weaker claim: every settled, measured row agreed.
//
// It exists so a run containing estimated rows can still report what it does
// know, rather than collapsing to a bare "false" that says nothing about the
// thousands of rows that did match exactly.
func (r Report) ExactAmongSettled() bool {
	return r.TokenMismatches == 0 &&
		r.SplitMismatches == 0 &&
		r.MissingProviderRows == 0 &&
		r.MissingLedgerRows == 0 &&
		r.DuplicateLedgerRows == 0
}

// Reconcile compares the limiter's ledger against the provider's usage log and
// computes enforcement accuracy.
//
// windowMicros is the accounting window, and originMicros the timestamp windows
// are indexed from. Passing the origin explicitly rather than deriving it from the
// first row keeps window boundaries identical across tenants, which is what makes
// the per-tenant ratios comparable.
func Reconcile(events []Event, provider []ProviderRecord, windowMicros, originMicros int64) (Report, error) {
	if len(events) == 0 {
		return Report{}, ErrEmptyLedger
	}
	if windowMicros <= 0 {
		return Report{}, fmt.Errorf("ledger: window must be positive, got %d micros", windowMicros)
	}

	rep := Report{
		LedgerRows:   int64(len(events)),
		ProviderRows: int64(len(provider)),
	}

	// Index the provider log by request id. A duplicate id on the provider side
	// is a bug in the instrument rather than in the limiter, and it is reported as
	// such instead of being silently overwritten — a measurement rig that lies
	// makes the thing it measures look broken, which is a lesson this project's
	// sibling learned the hard way.
	provByID := make(map[string]ProviderRecord, len(provider))
	var provDupes int64
	for _, p := range provider {
		if _, seen := provByID[p.RequestID]; seen {
			provDupes++
			continue
		}
		provByID[p.RequestID] = p
	}

	settlements := make(map[string]Event, len(events)/2+1)
	admitted := make(map[string]Event, len(events)/2+1)
	windows := make(map[windowKey]*TenantWindow)

	// A window's index is computed from Redis's clock for decisions, so windows
	// are consistent across nodes whose own clocks differ.
	windowOf := func(tenant string, micros int64) *TenantWindow {
		idx := (micros - originMicros) / windowMicros
		k := windowKey{Tenant: tenant, Index: idx}
		w, ok := windows[k]
		if !ok {
			w = &TenantWindow{Tenant: tenant, WindowIndex: idx, WindowMicros: windowMicros}
			windows[k] = w
		}
		return w
	}

	addMismatch := func(m Mismatch) {
		rep.MismatchesTotalCount++
		if int64(len(rep.Mismatches)) < maxReportedMismatches {
			rep.Mismatches = append(rep.Mismatches, m)
		} else {
			rep.MismatchesTruncated = true
		}
	}

	for _, e := range events {
		switch e.Kind {
		case KindDecision:
			rep.DecisionRows++
			w := windowOf(e.Tenant, e.UnixMicros)
			if e.LimitTokens > 0 {
				// Recorded per row so a mid-run limit change is visible rather
				// than silently invalidating the computation. The last writer for a
				// window wins, and a change mid-window is reported by the caller's
				// own configuration record rather than reconstructed here.
				w.LimitTokens = e.LimitTokens
			}
			if e.Decision == "admit" {
				w.AdmittedRequests++
				w.EstimatedTokens += e.EstimatedTokens
				admitted[e.RequestID] = e
				if e.FailedOpen {
					w.FailedOpenRequests++
				}
			} else {
				w.RejectedRequests++
			}

		case KindSettlement:
			rep.SettlementRows++
			if _, dup := settlements[e.RequestID]; dup {
				rep.DuplicateLedgerRows++
				addMismatch(Mismatch{
					RequestID: e.RequestID, Tenant: e.Tenant, Reason: ReasonDuplicateLedger,
					LedgerPromptTokens: e.ActualPromptTokens, LedgerCompletionTokens: e.ActualCompletionTokens,
				})
				continue
			}
			settlements[e.RequestID] = e
		}
	}

	// Attribute each settlement's actual usage to the window of the ADMISSION,
	// not of the settlement.
	//
	// This matters and is easy to get wrong. A request admitted at 59.9s into a
	// window and settled at 60.1s consumed capacity the first window granted. If
	// its usage were attributed to the second window, the first would look
	// under-utilised and the second over — so both ratios would be wrong, and the
	// error would grow with request duration. Attributing to the admission is what
	// makes the ratio answer "did the tokens this window authorised stay within
	// its limit?".
	for id, s := range settlements {
		if !s.Settled {
			// A settlement that found nothing to settle is not usage. It is
			// counted in the limiter's own counters; here it would double-count.
			continue
		}
		var w *TenantWindow
		if a, ok := admitted[id]; ok {
			w = windowOf(a.Tenant, a.UnixMicros)
		} else {
			// A settlement with no admission row. The usage still happened, so it
			// is attributed to the settlement's own window rather than dropped —
			// dropping it would flatter the accuracy number.
			w = windowOf(s.Tenant, s.UnixMicros)
		}
		w.ActualTokens += s.ActualTotal()
		if s.UsageSource == SourceEstimated {
			w.EstimatedRowTokens += s.ActualTotal()
		}
	}

	// Compare settlements against the provider's log.
	for id, s := range settlements {
		if !s.Settled {
			continue
		}
		if !s.Billable {
			rep.NonBillable++
			continue
		}
		p, ok := provByID[id]
		if !ok {
			rep.MissingProviderRows++
			addMismatch(Mismatch{
				RequestID: id, Tenant: s.Tenant, Reason: ReasonMissingProvider,
				LedgerPromptTokens: s.ActualPromptTokens, LedgerCompletionTokens: s.ActualCompletionTokens,
			})
			continue
		}
		switch {
		case s.ActualTotal() != p.Total():
			rep.TokenMismatches++
			addMismatch(Mismatch{
				RequestID: id, Tenant: s.Tenant, Reason: ReasonTokenMismatch,
				LedgerPromptTokens: s.ActualPromptTokens, LedgerCompletionTokens: s.ActualCompletionTokens,
				ProviderPromptTokens: p.PromptTokens, ProviderCompletion: p.CompletionTokens,
			})
		case s.ActualPromptTokens != p.PromptTokens || s.ActualCompletionTokens != p.CompletionTokens:
			rep.SplitMismatches++
			addMismatch(Mismatch{
				RequestID: id, Tenant: s.Tenant, Reason: ReasonSplitMismatch,
				LedgerPromptTokens: s.ActualPromptTokens, LedgerCompletionTokens: s.ActualCompletionTokens,
				ProviderPromptTokens: p.PromptTokens, ProviderCompletion: p.CompletionTokens,
			})
		case s.UsageSource == SourceEstimated:
			rep.MatchedFromEstimate++
		default:
			rep.Matched++
		}
	}

	// The other direction: a provider row with no ledger settlement means tokens
	// were generated and charged against nobody's limit.
	for id, p := range provByID {
		s, ok := settlements[id]
		if ok && s.Settled {
			continue
		}
		rep.MissingLedgerRows++
		addMismatch(Mismatch{
			RequestID: id, Tenant: p.Tenant, Reason: ReasonMissingLedger,
			ProviderPromptTokens: p.PromptTokens, ProviderCompletion: p.CompletionTokens,
		})
	}

	// Admissions that never settled. Each is capacity held until the sweep.
	for id := range admitted {
		if s, ok := settlements[id]; !ok || !s.Settled {
			rep.UnsettledAdmissions++
		}
	}

	// Flatten and sort the windows so the report is deterministic: a report whose
	// row order changes between runs cannot be diffed, and diffing two runs is how
	// a regression in these numbers gets noticed.
	rep.Windows = make([]TenantWindow, 0, len(windows))
	for _, w := range windows {
		rep.Windows = append(rep.Windows, *w)
	}
	sort.Slice(rep.Windows, func(i, j int) bool {
		if rep.Windows[i].Tenant != rep.Windows[j].Tenant {
			return rep.Windows[i].Tenant < rep.Windows[j].Tenant
		}
		return rep.Windows[i].WindowIndex < rep.Windows[j].WindowIndex
	})
	sort.Slice(rep.Mismatches, func(i, j int) bool {
		if rep.Mismatches[i].Tenant != rep.Mismatches[j].Tenant {
			return rep.Mismatches[i].Tenant < rep.Mismatches[j].Tenant
		}
		return rep.Mismatches[i].RequestID < rep.Mismatches[j].RequestID
	})

	rep.Accuracy = summarise(rep.Windows)
	if provDupes > 0 {
		// Surfaced as a mismatch category rather than an error: the run's data is
		// still usable, but the reader must know the instrument produced duplicate
		// rows.
		rep.DuplicateLedgerRows += provDupes
	}
	return rep, nil
}

// summarise computes the headline accuracy numbers from the per-window rows.
func summarise(windows []TenantWindow) Accuracy {
	var a Accuracy
	for _, w := range windows {
		if w.LimitTokens <= 0 {
			// A window with no recorded limit cannot produce a ratio. It is
			// excluded rather than treated as unlimited, and counted so the
			// exclusion is visible.
			a.WindowsExcluded++
			continue
		}
		if w.FailedOpenRequests > 0 {
			a.WindowsExcluded++
			continue
		}
		a.WindowsMeasured++
		a.TotalActualTokens += w.ActualTokens
		a.TotalAllowanceTokens += w.LimitTokens

		if ratio := w.OverAdmissionRatio(); ratio > a.MaxOverAdmissionRatio {
			a.MaxOverAdmissionRatio = ratio
			a.WorstTenant = w.Tenant
			a.WorstWindowIndex = w.WindowIndex
		}
		if ex := w.ExcessTokens(); ex > a.MaxExcessTokens {
			a.MaxExcessTokens = ex
		}
		if w.ActualTokens > w.LimitTokens {
			a.WindowsOverLimit++
		}
	}
	if a.TotalAllowanceTokens > 0 {
		a.AggregateUtilisation = float64(a.TotalActualTokens) / float64(a.TotalAllowanceTokens)
	}
	return a
}
