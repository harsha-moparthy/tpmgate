package mockllm

// Fault injection.
//
// WHY THE FAULTS ARE PART OF THE INSTRUMENT. A rate limiter's interesting states
// are all failure states. A request that completes normally settles its
// reservation and nothing is learned. The cases that decide whether the
// enforcement bound in the README is true are: a provider that hangs past the
// hold TTL (does the sweep reclaim a live request's tokens?), a stream that dies
// half-way (are the tokens it did generate charged to anybody?), and a provider
// that returns 500 (is the reservation released, or leaked until the sweep?).
//
// So the faults are not a testing convenience bolted on the side. They are how the
// measurements this project publishes get taken, and each one below names the
// specific limiter behaviour it exists to provoke.

import (
	"fmt"
	"strconv"
	"sync"
)

// Faults are the programmable failure modes. Every field is off at zero, and
// every one is switchable at runtime through the admin endpoint so a benchmark can
// break the provider mid-run rather than having to restart it with a different
// config — restarting would also reset the usage log, losing the very rows the
// experiment is about.
type Faults struct {
	// Down makes the provider reset connections instead of answering. The basic
	// outage. Provokes the limiter's error path: a request that never reaches a
	// provider must still release its reservation.
	Down bool `json:"down"`

	// StatusCode, when non-zero, returns this HTTP status for every request.
	// A 429 from the provider is the interesting one: the limiter admitted the
	// request against its own budget and the provider refused anyway, so the
	// reservation must be released with zero actual usage rather than settled with
	// the estimate.
	StatusCode int    `json:"status_code"`
	StatusBody string `json:"status_body"`

	// RetryAfterSeconds sets a Retry-After header on the error response.
	RetryAfterSeconds int `json:"retry_after_s"`

	// ErrorRate, in [0,1], makes a deterministic fraction of requests fail. The
	// selection is derived from the request seed, so the same run fails the same
	// requests and a surprising result can be re-run.
	ErrorRate float64 `json:"error_rate"`

	// AddedLatencyMillis is constant extra latency on every response.
	AddedLatencyMillis int `json:"added_latency_ms"`

	// TailLatencyMillis and TailLatencyRate inject a latency tail: a
	// TailLatencyRate share of requests take an extra TailLatencyMillis. Without
	// this the mock's latency is flat and a reported p99 is a property of the mock's
	// own scheduling rather than of anything the limiter does.
	TailLatencyMillis int     `json:"tail_latency_ms"`
	TailLatencyRate   float64 `json:"tail_latency_rate"`

	// HangMillis makes the handler sleep before responding at all — a provider
	// that accepted the connection and then went away.
	//
	// This is the fault that tests the single most dangerous interaction in the
	// limiter: if HoldTTL is shorter than a request's real duration, the sweep
	// reclaims a reservation whose request is still generating, and the tokens it
	// eventually reports are charged against a hold that no longer exists. Setting
	// HangMillis above the configured HoldTTL is how that is provoked on purpose
	// rather than waited for.
	HangMillis int `json:"hang_ms"`

	// MidStreamAbortAfter emits this many content frames and then drops the
	// connection with no finish frame and no [DONE].
	//
	// The tokens generated before the abort were really produced and really cost
	// the tenant, so they are written to the usage log with aborted=true. A mock
	// that logged nothing on abort would make the limiter's (correct) decision to
	// charge for partial output look like an over-charge in the reconciliation —
	// the same shape of instrument error as bug #8, in the other direction.
	MidStreamAbortAfter int `json:"mid_stream_abort_after"`

	// MidStreamStallMillis stalls this long after MidStreamAbortAfter frames
	// instead of aborting, so a client's read deadline fires mid-stream. Bounded
	// rather than infinite so a test cannot hang forever.
	MidStreamStallMillis int `json:"mid_stream_stall_ms"`

	// MalformedSSE emits a frame that violates SSE framing, and MalformedJSON a
	// well-framed frame whose payload is not JSON. Both check that a client
	// surfaces the error rather than forwarding garbage as content — and for the
	// limiter specifically, that a stream it cannot parse settles from an estimate
	// marked as such instead of from a silently-zero usage.
	MalformedSSE  bool `json:"malformed_sse"`
	MalformedJSON bool `json:"malformed_json"`

	// OmitUsageFrame suppresses the usage frame on a stream that asked for one.
	//
	// Real providers do this: OpenAI omitted stream usage entirely until
	// stream_options existed, and some compatible servers still do. The limiter
	// then has no measurement and must settle from an estimate — which the
	// reconciliation must count as ledger.SourceEstimated rather than as a clean
	// match. Provoking that on demand is the only way to check the distinction is
	// actually made.
	OmitUsageFrame bool `json:"omit_usage_frame"`
}

// FaultStore holds the live faults.
//
// An RWMutex rather than a Mutex because reads are on the request path and writes
// come only from the admin endpoint, so the ratio is thousands to one. Loaded as a
// value copy per request, so a fault flipped mid-request cannot change behaviour
// halfway through one response — a stream that started well-formed and became
// malformed at frame 40 because an operator typed a curl would be a fault nobody
// could reproduce.
type FaultStore struct {
	mu sync.RWMutex
	f  Faults
}

// NewFaultStore returns a store seeded with f.
func NewFaultStore(f Faults) *FaultStore { return &FaultStore{f: f} }

// Load returns a snapshot of the current faults.
func (s *FaultStore) Load() Faults {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.f
}

// Replace swaps the whole fault set.
func (s *FaultStore) Replace(f Faults) {
	s.mu.Lock()
	s.f = f
	s.mu.Unlock()
}

// Set assigns one fault field from its JSON name and a string value.
//
// An unknown field is an error rather than a no-op. A benchmark script with a typo
// in a fault name would otherwise run the whole experiment with the fault off and
// report the results as though it were on, which is a wrong number rather than a
// failed run.
func (s *FaultStore) Set(field, value string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	return applyFault(&s.f, field, value)
}

func applyFault(f *Faults, field, value string) error {
	boolField := func(dst *bool) error {
		b, err := strconv.ParseBool(value)
		if err != nil {
			return fmt.Errorf("mockllm: fault %s: %w", field, err)
		}
		*dst = b
		return nil
	}
	intField := func(dst *int) error {
		n, err := strconv.Atoi(value)
		if err != nil {
			return fmt.Errorf("mockllm: fault %s: %w", field, err)
		}
		if n < 0 {
			return fmt.Errorf("mockllm: fault %s: %d is negative", field, n)
		}
		*dst = n
		return nil
	}
	rateField := func(dst *float64) error {
		v, err := strconv.ParseFloat(value, 64)
		if err != nil {
			return fmt.Errorf("mockllm: fault %s: %w", field, err)
		}
		if v < 0 || v > 1 {
			return fmt.Errorf("mockllm: fault %s: %g is not a rate in [0,1]", field, v)
		}
		*dst = v
		return nil
	}

	switch field {
	case "down":
		return boolField(&f.Down)
	case "status_code":
		return intField(&f.StatusCode)
	case "status_body":
		f.StatusBody = value
		return nil
	case "retry_after_s":
		return intField(&f.RetryAfterSeconds)
	case "error_rate":
		return rateField(&f.ErrorRate)
	case "added_latency_ms":
		return intField(&f.AddedLatencyMillis)
	case "tail_latency_ms":
		return intField(&f.TailLatencyMillis)
	case "tail_latency_rate":
		return rateField(&f.TailLatencyRate)
	case "hang_ms":
		return intField(&f.HangMillis)
	case "mid_stream_abort_after":
		return intField(&f.MidStreamAbortAfter)
	case "mid_stream_stall_ms":
		return intField(&f.MidStreamStallMillis)
	case "malformed_sse":
		return boolField(&f.MalformedSSE)
	case "malformed_json":
		return boolField(&f.MalformedJSON)
	case "omit_usage_frame":
		return boolField(&f.OmitUsageFrame)
	default:
		return fmt.Errorf("mockllm: unknown fault field %q", field)
	}
}

// fails reports whether this request should be failed, and with what status.
//
// The decision is derived from the request seed rather than from a global RNG, so
// an error_rate of 0.05 fails the same 5% of requests on every run of the same
// workload. That reproducibility is what lets a reconciliation with injected
// errors be diffed against a previous one; with a real RNG a changed number could
// be a regression or could be luck, and there would be no way to tell.
func (f Faults) fails(seed uint64) (int, bool) {
	if f.StatusCode == 0 && f.ErrorRate == 0 {
		return 0, false
	}
	if f.ErrorRate > 0 && unit(mix(seed, saltFault)) >= f.ErrorRate {
		return 0, false
	}
	status := f.StatusCode
	if status == 0 {
		status = 503
	}
	return status, true
}
