package server

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"errors"
	"sync"
	"time"

	"github.com/harsha-moparthy/tpmgate/internal/ledger"
	"github.com/harsha-moparthy/tpmgate/internal/limiter"
	"github.com/harsha-moparthy/tpmgate/internal/metrics"
	"github.com/harsha-moparthy/tpmgate/internal/resp"
)

// reservation is a hold taken by an admitted request, together with the machinery
// that guarantees it is settled exactly once.
//
// THE PROBLEM THIS TYPE SOLVES. A settlement that only happens on the happy path
// is a capacity leak on every error, and the leak is invisible: the hold is
// eventually reclaimed by the sweep, minutes later, so the symptom is a tenant
// intermittently limited below their configured rate with nothing in the logs to
// explain it. Handlers have many exit paths — success, upstream error, client
// disconnect, request deadline, panic — and relying on each one to remember to
// settle is relying on the least-attentive future edit to that function.
//
// So the settle call is established as a deferred closure the moment admission
// succeeds, and this type carries the state that closure needs. Two properties make
// that safe:
//
//   - IT RUNS AT MOST ONCE, enforced by sync.Once rather than by a boolean the
//     caller checks. A handler that settles explicitly on success and also has the
//     deferred cleanup — which is the natural way to write it, because the success
//     path knows the true token count and the cleanup does not — must not settle
//     twice. The limiter's settle is idempotent server-side, so a double call is
//     harmless to the accounting; the Once is here so the ledger does not get two
//     rows for one request, which would make the reconciliation report a duplicate.
//
//   - IT NEVER USES THE REQUEST'S CONTEXT. This is the subtle one. When a client
//     disconnects, the request context is already cancelled — and that is precisely
//     when settlement matters most, because the tokens generated before the
//     disconnect were really generated and really cost money. Settling on the
//     request context would fail with "context canceled" exactly in the case the
//     mechanism exists for. So the cleanup uses a fresh, short-deadline context
//     derived from the server's lifetime.
type reservation struct {
	limiter *limiter.Limiter
	limit   limiter.Limit

	Tenant    string
	RequestID string

	// Estimated is what the admission reserved, and PromptEstimate its prompt-side
	// half. Both are recorded in the ledger so that when a settlement shows a large
	// error, a reader can tell which half of the estimate was wrong — the
	// difference between fixing the tokenizer approximation and fixing the prior.
	Estimated      int64
	PromptEstimate int64

	// AdmittedAtServerMicros is Redis's clock at admission, not this node's. With
	// several nodes writing one ledger, node clock skew would scramble the ordering
	// and put events in the wrong accounting window.
	AdmittedAtServerMicros int64

	// FailedOpen records that this request was admitted without enforcement.
	FailedOpen bool

	ledgerW  *ledger.Writer
	baseCtx  context.Context
	once     sync.Once
	onSettle func(limiter.Settlement, error)
}

// settleTimeout bounds the cleanup settlement.
//
// It is short on purpose. The cleanup runs after the response is finished, so a
// slow settlement holds a goroutine and (via the pool) a Redis connection while
// contributing nothing to any client. If Redis is too slow to settle within this,
// the hold stays outstanding and the sweep reclaims it — the conservative outcome,
// and self-healing without a retry.
const settleTimeout = 2 * time.Second

// Usage is the true cost of a completed request.
type Usage struct {
	PromptTokens     int64
	CompletionTokens int64

	// Source distinguishes a measured count from an estimate. A request cancelled
	// after generation began, where the provider never reported usage, produces an
	// estimate — and the reconciliation must never count that as a measurement,
	// because an estimator that guesses correctly has not turned a guess into a
	// measurement.
	Source string

	// Billable is false when the attempt cost the tenant nothing: rejected upstream
	// before generation, or failed in a way the provider does not charge for.
	// Charging for those would bill a tenant for the infrastructure's own failure.
	Billable bool
}

// Total returns the usage total.
func (u Usage) Total() int64 { return u.PromptTokens + u.CompletionTokens }

// nonBillable is the usage of a request that consumed nothing.
func nonBillable() Usage {
	return Usage{Source: ledger.SourceNone, Billable: false}
}

// Settle reconciles the reservation against the true cost.
//
// Calling it more than once is safe and does nothing after the first call. The
// intended pattern is:
//
//	res, err := lim.Admit(...)
//	if !res.Decision.Admitted() { ... }
//	rsv := newReservation(...)
//	defer rsv.Settle(nonBillable())   // the safety net for every error path
//	...
//	rsv.Settle(measuredUsage)          // the real settlement, once known
//
// The deferred call with nonBillable() is the net: if the handler returns before
// the real usage is known, the whole hold is released rather than being left to
// the sweep. If the real settlement already ran, the deferred call is a no-op.
func (r *reservation) Settle(u Usage) {
	r.once.Do(func() { r.settle(u) })
}

func (r *reservation) settle(u Usage) {
	// A fresh context, deliberately not derived from the request's. See the type
	// doc: the request context is already cancelled when a client disconnects,
	// which is exactly when settlement matters most.
	base := r.baseCtx
	if base == nil {
		base = context.Background()
	}
	ctx, cancel := context.WithTimeout(base, settleTimeout)
	defer cancel()

	total := u.Total()
	if !u.Billable {
		// A non-billable attempt releases the whole hold. Passing the token count
		// anyway would be harmless (the script ignores it when billable is false),
		// but zeroing it here keeps the ledger row and the limiter call telling the
		// same story.
		total = 0
	}

	s, err := r.limiter.Settle(ctx, r.limit, r.Tenant, r.RequestID, total, u.Billable)

	if r.ledgerW != nil {
		// The ledger row is written whether or not the limiter call succeeded.
		//
		// That is the point of having an independent ledger: if settlement failed,
		// the reconciliation must be able to see that this request's hold was never
		// released, rather than the row simply being absent and the request looking
		// like it never happened. `Settled` carries which it was.
		row := ledger.Event{
			Kind:                   ledger.KindSettlement,
			Tenant:                 r.Tenant,
			RequestID:              r.RequestID,
			UnixMicros:             time.Now().UnixMicro(),
			ActualPromptTokens:     u.PromptTokens,
			ActualCompletionTokens: u.CompletionTokens,
			Billable:               u.Billable,
			UsageSource:            u.Source,
			Settled:                err == nil && s.Settled,
			HeldTokens:             s.HeldTokens,
			AvailableAfter:         s.AvailableTokens,
			FailedOpen:             r.FailedOpen,
			LimitTokens:            r.limit.TokensPerWindow,
			WindowMicros:           r.limit.Window.Microseconds(),
		}
		// A ledger write failure must not take down the request path: the ledger is
		// a measurement artifact, not an operational requirement. It is surfaced
		// through the observer instead.
		_ = r.ledgerW.Append(row)
	}

	if r.onSettle != nil {
		r.onSettle(s, err)
	}
}

// newReservation builds the settlement handle for an admitted request.
func newReservation(
	base context.Context,
	lim *limiter.Limiter,
	limit limiter.Limit,
	tenant, requestID string,
	estimated, promptEstimate int64,
	res limiter.Result,
	ledgerW *ledger.Writer,
	onSettle func(limiter.Settlement, error),
) *reservation {
	return &reservation{
		limiter:                lim,
		limit:                  limit,
		Tenant:                 tenant,
		RequestID:              requestID,
		Estimated:              estimated,
		PromptEstimate:         promptEstimate,
		AdmittedAtServerMicros: res.ServerTimeMicros,
		FailedOpen:             res.FailedOpen,
		ledgerW:                ledgerW,
		baseCtx:                base,
		onSettle:               onSettle,
	}
}

// isClientGone reports whether an error means the client disconnected rather than
// something being wrong upstream.
//
// The distinction matters for accounting rather than for logging: a client that
// hangs up mid-stream still owes for the tokens generated before it left, so the
// settlement is billable with the partial count. Treating a disconnect as a failed
// request and releasing the whole hold would let a client generate tokens for free
// by disconnecting — which, for a paid API, is a hole worth naming.
func isClientGone(err error) bool {
	if err == nil {
		return false
	}
	return errors.Is(err, context.Canceled)
}

// classifyRedisError maps an error to the closed set of metric labels.
//
// The classification is deliberately coarse and deliberately closed. The
// alternative — labelling by the server's own error prefix — would make the
// label's cardinality a property of something outside this process, since a
// confused or compromised server can emit arbitrary prefixes. The distinctions
// kept are the ones an operator acts on differently: a timeout under load is a
// capacity story, a protocol error is a bug or the wrong server, and a NOSCRIPT is
// a Redis restart the loader should have absorbed.
func classifyRedisError(err error) metrics.RedisErrorKind {
	switch {
	case err == nil:
		return metrics.ErrKindReply
	case errors.Is(err, context.DeadlineExceeded):
		return metrics.ErrKindTimeout
	case resp.IsPrefix(err, "NOSCRIPT"):
		return metrics.ErrKindNoScript
	case resp.IsPrefix(err, "LOADING"):
		return metrics.ErrKindLoading
	case resp.IsPrefix(err, "READONLY"):
		return metrics.ErrKindReadOnly
	case resp.IsPrefix(err, "OOM"):
		return metrics.ErrKindOOM
	case resp.IsPrefix(err, "WRONGTYPE"):
		return metrics.ErrKindWrongType
	case errors.Is(err, resp.ErrProtocol), errors.Is(err, resp.ErrTooLarge):
		return metrics.ErrKindProtocol
	default:
		return metrics.ErrKindIO
	}
}

// newID generates a request identifier for a client that supplied none.
//
// crypto/rand rather than math/rand: a predictable id is a way for one client to
// collide with another's reservation, which would report their request as a
// duplicate and deny it. The failure path panics deliberately — a system that
// cannot generate unique request ids cannot account for anything, and continuing
// with a degraded id source would silently produce collisions.
func newID() string {
	var b [16]byte
	if _, err := rand.Read(b[:]); err != nil {
		panic("server: crypto/rand unavailable, so request ids cannot be made unique: " + err.Error())
	}
	return hex.EncodeToString(b[:])
}

// Context keys for the correlation identifiers.
//
// The request id and tenant are carried through the context rather than re-derived from
// headers by each consumer, because the id may have been GENERATED by the handler when
// the client supplied none — and the generated value is the one the reservation was
// taken under. A consumer that re-read the headers would see nothing for exactly those
// requests, and the provider's usage log would then fail to join against the ledger for
// every keyless client. That failure is silent: the reconciliation reports total
// disagreement and the limiter looks broken.
type ctxKey int

const (
	ctxKeyRequestID ctxKey = iota
	ctxKeyTenant
)

// withCorrelation attaches the identifiers the upstream must propagate.
func withCorrelation(ctx context.Context, requestID, tenant string) context.Context {
	ctx = context.WithValue(ctx, ctxKeyRequestID, requestID)
	return context.WithValue(ctx, ctxKeyTenant, tenant)
}

// RequestIDFromContext returns the reservation's request id, or "" if none was set.
func RequestIDFromContext(ctx context.Context) string {
	v, _ := ctx.Value(ctxKeyRequestID).(string)
	return v
}

// TenantFromContext returns the tenant, or "" if none was set.
func TenantFromContext(ctx context.Context) string {
	v, _ := ctx.Value(ctxKeyTenant).(string)
	return v
}
