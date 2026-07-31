package limiter

import (
	"context"
	"sync"
	"time"
)

// Sweeper drains abandoned reservations in the background.
//
// WHY A BACKGROUND SWEEPER WHEN ADMISSION ALREADY SWEEPS. The admission path
// reclaims a bounded few expired reservations per call, which makes the system
// self-healing with no daemon required — a deliberate property, because a
// limiter whose correctness depends on a separate process being alive has just
// moved the failure. But the lazy sweep only makes progress when a tenant sends
// traffic, and it makes progress at a few reservations per request. Two cases
// need more than that:
//
//   - A NODE DIED HOLDING MANY RESERVATIONS. Clearing thousands of holds a few
//     at a time takes thousands of admissions, and until then the dead node's
//     tenants are limited by tokens nobody is using.
//   - A TENANT WENT QUIET AT THE WRONG MOMENT. Their reservations are never
//     reclaimed, because reclamation only happens on their own admission path.
//     Their bucket stays partly withdrawn until the idle TTL eventually expires
//     the whole key.
//
// So the sweeper exists to bound recovery time, not to provide it. That
// distinction is why it is safe for the sweeper to be down.
//
// WHAT IT DOES NOT DO: it does not scan the keyspace. Discovering which tenants
// have expired reservations by scanning would mean either KEYS (which blocks
// Redis for the duration — unacceptable in the request path of every AI call) or
// SCAN with a cursor, whose cost grows with the total keyspace rather than with
// the backlog. Instead the sweeper works from a caller-supplied tenant list: the
// configured tenants, which is the set that can have reservations at all. That
// choice is stated here because it is a real limitation for a deployment with
// dynamically-created tenants, and the README says so rather than implying the
// sweeper finds everything.
type Sweeper struct {
	lim *Limiter

	// tenants supplies the set to sweep and the limit for each. It is a function
	// rather than a slice so a config reload is picked up without restarting the
	// sweeper.
	tenants func() []TenantLimit

	interval time.Duration
	batch    int

	// maxRoundsPerTenant bounds work per tenant per tick, so one tenant with an
	// enormous backlog cannot starve the others of sweeping.
	maxRoundsPerTenant int

	mu      sync.Mutex
	stats   SweeperStats
	stopped chan struct{}
	once    sync.Once
}

// TenantLimit pairs a tenant with the limit in force for them, which the sweep
// script needs in order to do the bucket arithmetic.
type TenantLimit struct {
	Tenant string
	Limit  Limit
}

// SweeperStats counts what the sweeper has done, for the metrics surface.
type SweeperStats struct {
	Runs            int64
	TenantsSwept    int64
	Reservations    int64
	ReclaimedTokens int64
	Errors          int64

	// BucketMissing counts sweeps that found reservations outliving their bucket,
	// which means Redis evicted the bucket under maxmemory. It is surfaced because
	// it is a capacity-planning signal about Redis, not about the limiter.
	BucketMissing int64
}

// SweeperOptions configures a Sweeper.
type SweeperOptions struct {
	// Interval is the cadence. Zero disables the sweeper entirely, which is a
	// supported configuration: the lazy sweep still keeps the system correct.
	Interval time.Duration

	// Batch is how many reservations one script call reclaims. It bounds the time
	// Redis spends inside a single non-preemptible script.
	Batch int

	// MaxRoundsPerTenant bounds rounds per tenant per tick.
	MaxRoundsPerTenant int
}

// Defaults for the sweeper.
const (
	DefaultSweepInterval           = 5 * time.Second
	DefaultSweepBatch              = 128
	DefaultSweepMaxRoundsPerTenant = 8
)

// NewSweeper creates a sweeper. It does not start until Run is called.
func NewSweeper(lim *Limiter, tenants func() []TenantLimit, o SweeperOptions) *Sweeper {
	if o.Interval <= 0 {
		o.Interval = DefaultSweepInterval
	}
	if o.Batch <= 0 {
		o.Batch = DefaultSweepBatch
	}
	if o.MaxRoundsPerTenant <= 0 {
		o.MaxRoundsPerTenant = DefaultSweepMaxRoundsPerTenant
	}
	return &Sweeper{
		lim:                lim,
		tenants:            tenants,
		interval:           o.Interval,
		batch:              o.Batch,
		maxRoundsPerTenant: o.MaxRoundsPerTenant,
		stopped:            make(chan struct{}),
	}
}

// Run sweeps until the context is cancelled.
//
// It returns nil on cancellation rather than ctx.Err(): a sweeper that stops
// because it was told to has not failed, and returning an error would make a
// clean shutdown look like an incident in whatever supervises it.
func (s *Sweeper) Run(ctx context.Context) error {
	defer s.once.Do(func() { close(s.stopped) })

	t := time.NewTicker(s.interval)
	defer t.Stop()
	for {
		select {
		case <-ctx.Done():
			return nil
		case <-t.C:
			s.tick(ctx)
		}
	}
}

// Stopped returns a channel closed when Run has returned, so a shutdown path can
// wait for the sweeper to finish its current tick rather than racing it.
func (s *Sweeper) Stopped() <-chan struct{} { return s.stopped }

// Stats returns a snapshot of the counters.
func (s *Sweeper) Stats() SweeperStats {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.stats
}

// tick sweeps every tenant once.
func (s *Sweeper) tick(ctx context.Context) {
	tenants := s.tenants()

	s.mu.Lock()
	s.stats.Runs++
	s.mu.Unlock()

	for _, tl := range tenants {
		if ctx.Err() != nil {
			return
		}
		// Each tenant's sweep gets its own bounded context. Without one, a Redis
		// stall on the first tenant consumes the whole tick and the remaining
		// tenants are never swept — so a single slow tenant would indefinitely
		// starve everyone else's reclamation.
		tctx, cancel := context.WithTimeout(ctx, s.interval)
		res, err := s.lim.SweepAll(tctx, tl.Limit, tl.Tenant, s.batch, s.maxRoundsPerTenant)
		cancel()

		s.mu.Lock()
		if err != nil {
			// A sweep failure is counted and the loop continues to the next
			// tenant. Aborting the tick would let one unreachable tenant's error
			// block reclamation for every other tenant, and the sweep is
			// idempotent, so retrying on the next tick costs nothing.
			s.stats.Errors++
		} else if res.Swept > 0 {
			s.stats.TenantsSwept++
			s.stats.Reservations += res.Swept
			s.stats.ReclaimedTokens += res.ReclaimedTokens
			if res.BucketMissing {
				s.stats.BucketMissing++
			}
		}
		s.mu.Unlock()
	}
}
