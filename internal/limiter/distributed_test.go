package limiter

import (
	"context"
	"fmt"
	"sync"
	"testing"
	"time"

	"github.com/harsha-moparthy/tpmgate/internal/resp"
	"github.com/harsha-moparthy/tpmgate/internal/rscript"
)

// These tests are the reason this project exists rather than reusing an
// in-process limiter.
//
// A per-process limiter is correct on one node and wrong the moment there are
// two: each replica enforces its own copy of the budget, so a tenant's effective
// limit multiplies by the replica count. The sibling gateway project states that
// as its own limitation and names Redis as the conventional answer. These tests
// are what verify the answer actually works — three independent Limiter instances,
// each with its own connection pool and its own script loader, exactly as three
// separate processes would have, sharing one Redis.
//
// Using separate pools and loaders rather than one shared Limiter is the whole
// point. A test that pointed three goroutines at one Limiter would prove only that
// the Go struct is thread-safe; it would not exercise the property that matters,
// which is that enforcement state lives outside the process.

// node is one simulated gateway instance.
type node struct {
	Lim  *Limiter
	Pool *resp.Pool
}

// newCluster builds n independent limiters against one Redis.
func newCluster(t *testing.T, n int, mutate ...func(*Config)) ([]*node, *testRedis) {
	t.Helper()
	r := startRedis(t)

	cfg := Config{
		KeyPrefix:          "cluster",
		HoldTTL:            30 * time.Second,
		MaxRequestDuration: 10 * time.Second,
		LazySweepMax:       8,
		IdleKeyTTL:         time.Hour,
		OnRedisError:       PolicyFailClosed,
	}
	for _, m := range mutate {
		m(&cfg)
	}

	nodes := make([]*node, 0, n)
	for i := 0; i < n; i++ {
		pool := resp.NewPool(resp.PoolOptions{
			Addr:        r.Addr,
			Size:        16,
			DialTimeout: 2 * time.Second,
			OpTimeout:   5 * time.Second,
		})
		t.Cleanup(func() { pool.Close() })

		loader, err := rscript.NewLoader(pool)
		if err != nil {
			t.Fatalf("node %d: new loader: %v", i, err)
		}
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		err = loader.Load(ctx)
		cancel()
		if err != nil {
			t.Fatalf("node %d: load scripts: %v", i, err)
		}
		lim, err := New(loader, cfg, nil)
		if err != nil {
			t.Fatalf("node %d: new limiter: %v", i, err)
		}
		nodes = append(nodes, &node{Lim: lim, Pool: pool})
	}
	return nodes, r
}

// TestThreeNodesShareOneLimit is the headline distributed property.
//
// Three independent limiter instances hammer one tenant simultaneously. The total
// admitted must equal what ONE limiter would have admitted — not three times it.
// This is the test that fails if enforcement state is per-process.
func TestThreeNodesShareOneLimit(t *testing.T) {
	nodes, _ := newCluster(t, 3)
	lim := Limit{TokensPerWindow: 3000, Window: time.Minute, Burst: 3000}

	const (
		perNode = 100
		est     = 100 // capacity 3000 => exactly 30 fit in total
	)
	var (
		mu       sync.Mutex
		admitted int
		byNode   = make([]int, len(nodes))
		// byNodeDecisions counts every decision a node returned, admitted or not. It is
		// what makes "was this node participating?" answerable without assuming anything
		// about which node's goroutines win a race.
		byNodeDecisions = make([]int, len(nodes))
		wg              sync.WaitGroup
	)
	for ni, n := range nodes {
		for i := 0; i < perNode; i++ {
			wg.Add(1)
			go func(ni, i int, n *node) {
				defer wg.Done()
				ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
				defer cancel()
				res, err := n.Lim.Admit(ctx, lim, Request{
					Tenant:          "shared",
					ID:              fmt.Sprintf("n%d-r%d", ni, i),
					EstimatedTokens: est,
				})
				if err != nil {
					t.Errorf("node %d request %d: %v", ni, i, err)
					return
				}
				mu.Lock()
				defer mu.Unlock()
				byNodeDecisions[ni]++
				if res.Decision == DecisionAdmit {
					admitted++
					byNode[ni]++
				}
			}(ni, i, n)
		}
	}
	wg.Wait()

	want := int(lim.Capacity() / est)
	if admitted != want {
		t.Errorf("three nodes admitted %d requests in total, want exactly %d; more means each node enforced its own copy of the limit",
			admitted, want)
	}

	// Every node must have SERVED requests — but not necessarily have won any
	// admissions, and the difference matters.
	//
	// The first version of this check required at least two nodes to have admitted
	// something, on the reasoning that otherwise one node could be doing all the work
	// while the others errored silently. It failed intermittently with [30 0 0]: with 300
	// goroutines racing for 30 slots, one node's goroutines legitimately can win all of
	// them. Which node wins is Go's scheduler's business, not the limiter's, so asserting
	// on the distribution was asserting something this project does not control and does
	// not claim.
	//
	// The concern behind it was still valid, so it is checked in a way that holds: every
	// node must have RETURNED a decision without error. A node erroring silently would
	// show up as a missing decision, which the total below already catches, and the
	// per-node decision counts catch it directly.
	for i, c := range byNodeDecisions {
		if c == 0 {
			t.Errorf("node %d returned no decisions at all (%v); it was not participating in enforcement",
				i, byNodeDecisions)
		}
	}
	t.Logf("admissions by node: %v (decisions by node: %v)", byNode, byNodeDecisions)

	// And what was reserved must equal what was admitted — read from a node that
	// did not necessarily do the admitting.
	//
	// Note this asserts on `reserved`, not on `available + reserved <= capacity`.
	// The latter is not an invariant over time: refill continues while
	// reservations are outstanding, by design, so a tenant mid-stream can hold a
	// full window and have earned a fresh one. See the package doc.
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	st, err := nodes[0].Lim.Inspect(ctx, lim, "shared")
	if err != nil {
		t.Fatalf("inspect: %v", err)
	}
	if st.ReservedTokens != int64(admitted)*est {
		t.Errorf("reserved %d tokens but %d requests of %d tokens were admitted (= %d)",
			st.ReservedTokens, admitted, est, int64(admitted)*est)
	}
	if st.Outstanding != int64(admitted) {
		t.Errorf("outstanding reservations = %d, want %d (one per admitted request)", st.Outstanding, admitted)
	}
}

// TestSettlementFromADifferentNodeThanAdmission is the failover case.
//
// A request can be admitted by one node and settled by another: the client
// reconnects to a different instance, or a request is retried elsewhere. Because
// the reservation lives in Redis rather than in the admitting process's memory,
// any node can settle it. If reservations were process-local, this would silently
// leak the hold on the original node and double-charge nothing — the tokens would
// simply never be reconciled.
func TestSettlementFromADifferentNodeThanAdmission(t *testing.T) {
	nodes, _ := newCluster(t, 3)
	lim := Limit{TokensPerWindow: 1000, Window: time.Minute, Burst: 1000}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	// Node 0 admits.
	res, err := nodes[0].Lim.Admit(ctx, lim, Request{Tenant: "roaming", ID: "r1", EstimatedTokens: 800})
	if err != nil {
		t.Fatalf("admit on node 0: %v", err)
	}
	if !res.Decision.Admitted() {
		t.Fatalf("admit on node 0: got %s", res.Decision)
	}

	// Node 2 settles.
	s, err := nodes[2].Lim.Settle(ctx, lim, "roaming", "r1", 200, true)
	if err != nil {
		t.Fatalf("settle on node 2: %v", err)
	}
	if !s.Settled {
		t.Fatal("node 2 could not settle a reservation node 0 created; the reservation is not shared state")
	}
	if s.HeldTokens != 800 || s.ActualTokens != 200 {
		t.Errorf("settlement reported held=%d actual=%d, want 800/200", s.HeldTokens, s.ActualTokens)
	}

	// Node 1 observes the result. The stored bucket is compared rather than the
	// Inspect projection: Inspect adds refill for wall time elapsed since the
	// admission, and starting three pools plus two round trips takes long enough
	// to earn a few tokens at 1000/minute — which would make an exact-equality
	// check here a race against the clock rather than a test of shared state.
	// The settle script writes the trued-up balance back without folding refill
	// in, so the stored value is exactly 800 tokens in scaled units.
	k := KeysFor("cluster", "roaming")
	v, err := nodes[1].Pool.Do(ctx, resp.String("HGET"), resp.String(k.Bucket), resp.String("avail"))
	if err != nil {
		t.Fatalf("read stored bucket via node 1: %v", err)
	}
	availScaled, err := v.Int64()
	if err != nil {
		t.Fatalf("parse stored avail %q: %v", v.Str, err)
	}
	if want := 800 * lim.Window.Microseconds(); availScaled != want {
		t.Errorf("node 1 sees stored avail %d after node 0 reserved 800 and node 2 settled at 200, want %d (800 tokens)",
			availScaled, want)
	}
	st, err := nodes[1].Lim.Inspect(ctx, lim, "roaming")
	if err != nil {
		t.Fatalf("inspect on node 1: %v", err)
	}
	if st.Outstanding != 0 {
		t.Errorf("node 1 sees %d outstanding reservations, want 0", st.Outstanding)
	}
}

// TestDuplicateAcrossNodesIsStillDetected covers the retry-to-a-different-node
// case, which is what a load balancer produces on a client retry.
//
// The idempotency key must be honoured across the fleet, not per process. If it
// were per process, a client retrying through a load balancer would take a second
// reservation on the second node and hold double the tokens.
func TestDuplicateAcrossNodesIsStillDetected(t *testing.T) {
	nodes, _ := newCluster(t, 3)
	lim := Limit{TokensPerWindow: 1000, Window: time.Minute, Burst: 1000}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	first, err := nodes[0].Lim.Admit(ctx, lim, Request{Tenant: "lb", ID: "same-id", EstimatedTokens: 300})
	if err != nil || !first.Decision.Admitted() {
		t.Fatalf("first admit: %v / %s", err, first.Decision)
	}

	for i, n := range nodes {
		dup, err := n.Lim.Admit(ctx, lim, Request{Tenant: "lb", ID: "same-id", EstimatedTokens: 300})
		if err != nil {
			t.Fatalf("retry on node %d: %v", i, err)
		}
		if dup.Decision != DecisionDuplicate {
			t.Errorf("retry on node %d: got %s, want duplicate; the idempotency key must be fleet-wide, not per process",
				i, dup.Decision)
		}
	}

	st, err := nodes[0].Lim.Inspect(ctx, lim, "lb")
	if err != nil {
		t.Fatalf("inspect: %v", err)
	}
	if st.Outstanding != 1 {
		t.Errorf("outstanding = %d after retries across three nodes, want 1", st.Outstanding)
	}
	if st.ReservedTokens != 300 {
		t.Errorf("reserved = %d, want 300", st.ReservedTokens)
	}
}

// TestNodesAgreeOnTimeDespiteLocalClocks pins the server-authoritative clock.
//
// Refill depends on elapsed time. If each node used its own clock, nodes with
// skewed clocks would disagree about how much a bucket had refilled, and the node
// with the fastest clock would systematically over-admit — a fairness bug
// invisible on one node that grows with the fleet. Every timestamp in the
// enforcement path comes from Redis's TIME, so every node's decision is stamped
// from the same clock. This test asserts they agree.
func TestNodesAgreeOnTimeDespiteLocalClocks(t *testing.T) {
	nodes, _ := newCluster(t, 3)
	lim := Limit{TokensPerWindow: 1000, Window: time.Minute, Burst: 1000}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	stamps := make([]int64, 0, len(nodes))
	for i, n := range nodes {
		res, err := n.Lim.Admit(ctx, lim, Request{
			Tenant: "clocks", ID: fmt.Sprintf("t%d", i), EstimatedTokens: 10,
		})
		if err != nil {
			t.Fatalf("admit on node %d: %v", i, err)
		}
		if res.ServerTimeMicros == 0 {
			t.Fatalf("node %d returned no server timestamp; decisions must be stamped from Redis's clock", i)
		}
		stamps = append(stamps, res.ServerTimeMicros)
	}

	// The three calls happen sequentially over loopback, so the spread should be
	// milliseconds. A spread of seconds would mean a node was using its own clock.
	minS, maxS := stamps[0], stamps[0]
	for _, s := range stamps {
		if s < minS {
			minS = s
		}
		if s > maxS {
			maxS = s
		}
	}
	if spread := maxS - minS; spread > 5_000_000 {
		t.Errorf("server timestamps from three nodes span %d micros (%v); they must all come from Redis's clock",
			spread, time.Duration(spread)*time.Microsecond)
	}
	// And the stamps must be non-decreasing in call order, which is what makes
	// them usable for ordering decisions across the fleet.
	for i := 1; i < len(stamps); i++ {
		if stamps[i] < stamps[i-1] {
			t.Errorf("server timestamp went backwards between sequential calls: %d then %d", stamps[i-1], stamps[i])
		}
	}
}

// TestSweeperReclaimsAcrossNodes verifies the background sweeper recovers holds
// left by a node that died.
//
// This is the scenario the sweeper exists for: node 0 takes reservations and then
// disappears, so nothing on node 0 will ever settle them. A sweeper running on a
// surviving node must return that capacity, because otherwise the dead node's
// tenants stay limited by tokens nobody is using.
func TestSweeperReclaimsAcrossNodes(t *testing.T) {
	nodes, _ := newCluster(t, 2)
	lim := Limit{TokensPerWindow: 1000, Window: time.Minute, Burst: 1000}
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()

	// Node 0 takes five holds and then "dies" — we simply never settle them.
	for i := 0; i < 5; i++ {
		res, err := nodes[0].Lim.Admit(ctx, lim, Request{
			Tenant: "orphaned", ID: fmt.Sprintf("dead-%d", i), EstimatedTokens: 200,
		})
		if err != nil || !res.Decision.Admitted() {
			t.Fatalf("setup admit %d: %v / %s", i, err, res.Decision)
		}
	}
	nodes[0].Pool.Close()

	// Age the reservations past their hold TTL.
	f := &fixture{T: t, Pool: nodes[1].Pool, Lim: nodes[1].Lim, Limit: lim}
	f.expireReservations("orphaned")

	// The sweeper runs on the surviving node.
	sw := NewSweeper(nodes[1].Lim, func() []TenantLimit {
		return []TenantLimit{{Tenant: "orphaned", Limit: lim}}
	}, SweeperOptions{Interval: 50 * time.Millisecond, Batch: 2, MaxRoundsPerTenant: 8})

	sctx, scancel := context.WithTimeout(ctx, 3*time.Second)
	go sw.Run(sctx)

	// Poll for recovery rather than sleeping a fixed duration, so the test is not
	// flaky on a loaded machine and not slower than necessary on an idle one.
	deadline := time.Now().Add(3 * time.Second)
	var st State
	for time.Now().Before(deadline) {
		var err error
		st, err = nodes[1].Lim.Inspect(ctx, lim, "orphaned")
		if err != nil {
			t.Fatalf("inspect: %v", err)
		}
		if st.Outstanding == 0 {
			break
		}
		time.Sleep(25 * time.Millisecond)
	}
	scancel()
	<-sw.Stopped()

	if st.Outstanding != 0 {
		t.Errorf("outstanding = %d after the sweeper ran; capacity held by a dead node was never reclaimed", st.Outstanding)
	}
	if st.AvailableTokens != lim.Capacity() {
		t.Errorf("available = %d after reclamation, want the full capacity %d", st.AvailableTokens, lim.Capacity())
	}
	stats := sw.Stats()
	if stats.Reservations != 5 {
		t.Errorf("sweeper reclaimed %d reservations, want 5", stats.Reservations)
	}
	if stats.ReclaimedTokens != 1000 {
		t.Errorf("sweeper reclaimed %d tokens, want 1000", stats.ReclaimedTokens)
	}
	if stats.Errors != 0 {
		t.Errorf("sweeper recorded %d errors", stats.Errors)
	}
}

// TestSweeperSurvivesRedisGoingAway asserts the sweeper does not die on error.
//
// A sweeper that exits when Redis blips would need a supervisor to restart it, and
// the whole point of the design is that recovery does not depend on a process
// being alive. It must count the error and keep ticking.
func TestSweeperSurvivesRedisGoingAway(t *testing.T) {
	nodes, r := newCluster(t, 1)
	lim := Limit{TokensPerWindow: 1000, Window: time.Minute, Burst: 1000}

	sw := NewSweeper(nodes[0].Lim, func() []TenantLimit {
		return []TenantLimit{{Tenant: "gone", Limit: lim}}
	}, SweeperOptions{Interval: 30 * time.Millisecond, Batch: 8, MaxRoundsPerTenant: 2})

	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	done := make(chan struct{})
	go func() {
		defer close(done)
		if err := sw.Run(ctx); err != nil {
			t.Errorf("sweeper returned an error on cancellation: %v", err)
		}
	}()

	// Let it tick once against a live Redis, then kill Redis under it.
	time.Sleep(80 * time.Millisecond)
	r.Kill(t)
	time.Sleep(300 * time.Millisecond)

	// It must still be running: cancel and confirm it exits cleanly rather than
	// having already died.
	cancel()
	select {
	case <-done:
	case <-time.After(3 * time.Second):
		t.Fatal("the sweeper did not exit after cancellation")
	}

	if got := sw.Stats().Errors; got == 0 {
		t.Error("the sweeper recorded no errors despite Redis being killed; failures must be counted, not swallowed")
	}
	if got := sw.Stats().Runs; got < 2 {
		t.Errorf("the sweeper ran %d times; it must keep ticking through Redis errors rather than exiting", got)
	}
}
