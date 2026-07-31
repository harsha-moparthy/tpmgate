// Package clock is the injectable time source used throughout the limiter.
//
// It exists so that tests can advance time deliberately instead of sleeping.
// That matters more than usual here: the properties this project claims are
// about refill over windows measured in minutes, and a test suite that verified
// them by sleeping would either take minutes to run or verify them over a
// window too short to be the real one.
//
// A deliberate limit on what this package is for: the *enforcement* clock is
// Redis's own TIME, read inside the Lua scripts, and nothing here can override
// it. Three gateway nodes with skewed clocks must not disagree about how much a
// bucket has refilled, so the authoritative timestamp has to come from the one
// process they all talk to. This package times things that are local by
// nature — request latency, sweep intervals, prior decay — where a node using
// its own clock is correct.
package clock

import (
	"sync"
	"time"
)

// Clock reports the current time.
type Clock interface {
	Now() time.Time
}

// Real is the system clock.
type Real struct{}

// Now returns the current system time.
func (Real) Now() time.Time { return time.Now() }

// Manual is a clock that only moves when a test moves it.
//
// It is safe for concurrent use, because the code under test is concurrent: the
// sweeper reads the clock from its own goroutine while a test advances it, and a
// clock with a data race would make the race detector fire on the test harness
// rather than on the code being tested.
type Manual struct {
	mu  sync.Mutex
	now time.Time
}

// NewManual creates a manual clock set to t.
func NewManual(t time.Time) *Manual { return &Manual{now: t} }

// Now returns the current manual time.
func (m *Manual) Now() time.Time {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.now
}

// Advance moves the clock forward by d.
func (m *Manual) Advance(d time.Duration) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.now = m.now.Add(d)
}

// Set moves the clock to t, which may be backwards. Stepping backwards is
// supported on purpose: NTP corrections do it in production, and the refill
// arithmetic has a clamp specifically for that case which needs a way to be
// tested.
func (m *Manual) Set(t time.Time) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.now = t
}
