# tpmgate — a distributed token-based rate limiter for AI APIs

**Per-tenant tokens-per-minute enforcement across a fleet, in zero-dependency Go on Redis. 20,000 concurrent requests from three independent nodes against a bucket that fits 2,000 admit _exactly_ 2,000 — zero over-admission, zero errors. Because an LLM request's true cost is unknowable until its stream ends, admission spends an estimate and settles against the truth; that settlement is idempotent, and 200 replayed settlements credited exactly nothing. Every adversarial scenario the spec names — max-size bursts, long streams, sustained 10× under-estimation, retry storms — stays at or under 1.00× of the configured limit. The decision ledger reconciles against the mock provider's independently-written usage log: 120 of 120 rows exact, zero mismatches, zero orphans in either direction. The enforcement script costs under 0.02 ms p50 above a bare Redis `PING` — the round trip itself dominates by two orders of magnitude.**

---

## Why this project exists

Classic rate limiting counts requests, and for most APIs a request is a fine proxy for cost. For an LLM API it is not: two calls to the same endpoint can differ in cost by three orders of magnitude, so a requests-per-minute limit either throttles small requests pointlessly or lets large ones consume everything. The resource that is actually scarce is tokens.

Limiting on tokens introduces a problem that limiting on requests does not have, and it is the reason this is a fresh engineering problem rather than a solved one: **at admission time the request's cost is not known.** The prompt is known; the completion does not exist yet, and its length is not merely unmeasured but genuinely undetermined. So enforcement cannot be "check the cost against the limit". It has to be:

```
estimate  →  reserve the estimate  →  run  →  settle against the true cost
```

Every hard property this project claims is a property of that loop rather than of a counter.

This project is also the direct answer to its sibling's stated limitation. [`llmgw`](https://github.com/harsha-moparthy/llmgw) lists among its own honest limitations that *"all enforcement state is per-process; this is a single-replica gateway"* — so running two replicas multiplies every tenant's effective limit by the replica count — and says that fixing it *"means moving reservations and breaker state to something shared (Redis is the conventional answer, and the reservation protocol here — reserve, commit, expire — was designed to port to it), which is real work that is **not** done."* This is that work, done, and measured across three nodes.

## Zero dependencies, on purpose — including no Redis client

The `go.mod` has no `require` block. The RESP protocol codec, the connection pool, the Prometheus exposition, the SSE parsing, the fair-queueing scheduler — all stdlib.

A rate limiter sits in front of every request an AI product serves, so its dependency tree is its attack surface and its p99 is its reputation. But there is a second, more specific reason here, and it is about failure semantics rather than taste.

Every enforcement decision is a Lua script evaluated on the Redis server, so the limiter's correctness reduces to one property of the transport: **a reply must never be delivered to the wrong caller.** A connection returned to the pool while it still has unread bytes on it — because a read timed out halfway through a reply — hands the next borrower the previous borrower's reply. In a limiter that is one tenant receiving another tenant's admission decision: tenant A is told it has headroom because tenant B did, and the bound this whole project claims is silently void. It does not look like a bug; it looks like a slightly generous limiter.

So [`internal/resp`](internal/resp/) treats connection desynchronization as the failure mode to design against and makes it structurally impossible rather than unlikely: any error that is not a well-formed error *reply* poisons the connection, and a poisoned connection is closed instead of reused. Writing the codec is what makes that rule checkable in one place; wrapping a library would have left it as an assumption about the library's internals.

## What is guaranteed, and what is only bounded

Being precise about which is which is the point, because a limiter that claims a hard guarantee it does not have is worse than one that states a bound — the false guarantee is what a capacity plan gets built on.

### Guaranteed: no concurrent over-admission

At a single instant, with refill held fixed, N callers racing for room that fits K of them admit exactly K, never K+1 — for arbitrarily large N and arbitrarily many nodes, with no slack term.

This is guaranteed rather than bounded because the read ("is there room?") and the write ("take the room") happen inside one Lua script, which Redis evaluates atomically against its whole keyspace. There is no window in which two callers observe the same headroom. The naive alternative — read the counter, decide in Go, then increment — admits N concurrent callers into headroom that fits one, and the overshoot grows with the node count exactly when a tenant is being hammered.

**A property that is NOT an invariant, and looks like one.** The quantity `available + reserved` is *not* bounded by capacity over time, and that is correct behaviour rather than a leak. Refill continues while reservations are outstanding: a tenant holding a reservation for a 60-second stream legitimately earns a fresh window's tokens during it. Freezing refill until every stream settled would collapse a tenant's sustained throughput to one request per stream duration regardless of their configured rate — penalising exactly the long-running requests this limiter exists for. A test pins this so a future change does not "fix" it into a real bug.

### Bounded, not guaranteed: total tokens consumed per window

A tenant can exceed their limit within a window, and the excess has exactly two sources. Both are named because the project measures them rather than hoping they are small.

**1. Under-estimation.** A reservation holds the estimate; settlement replaces it with the truth. If a completion runs longer than estimated, the tokens were already generated by the time anyone knew, so the limiter cannot un-spend them. Settlement takes the shortfall out of the tenant's *current* bucket, which can drive it negative — the tenant then admits nothing until refill clears the debt. **That is what makes the excess a one-window overshoot rather than a permanent licence.** Forgiving it instead (clamping at zero) would let a tenant whose completions consistently exceed the estimate exceed their limit forever. The one deliberate forgiveness term is a floor at −capacity, so a single pathological request cannot ban a tenant for hours; it is named in the code and covered by a test.

**2. A hold swept while its request is still running.** Unsettled holds are reclaimed after `HoldTTL`, because a reservation whose node died would otherwise withdraw its tokens permanently. If `HoldTTL` is shorter than a real request's duration, the sweep reclaims a live hold and the tokens that request goes on to use are charged against a reservation that no longer exists. So `HoldTTL` **must** exceed the longest request deadline, and `Config.Validate` enforces the relationship against `MaxRequestDuration` rather than leaving it to a comment.

## The Lua 5.1 numeric trap, which shapes the whole design

Redis embeds Lua 5.1. Lua 5.1 has exactly one numeric type: the IEEE-754 double. It has no integers. Every arithmetic operation a script performs is therefore floating-point, exact only below 2⁵³.

Two consequences are load-bearing, and both were **confirmed against the real server rather than assumed**:

1. `tostring(n)` on a large number renders in scientific notation with 14 significant digits. A microsecond timestamp is 16 digits, so `tostring(1785415847549700)` yields `"1.7854158475497e+15"`. Written into a Redis field that is a corrupted timestamp — and it round-trips back through `tonumber()` without error, so nothing detects it. Every script here formats integers with `string.format("%d", n)`, never `tostring(n)`.

2. A value above 2⁵³ read out of Redis into a Lua number loses precision **silently**. Measured: a counter holding `9007199254740993`, read with `GET` and passed through `tonumber()`, comes back `9007199254740992`. Off by one, no error anywhere.

Three design consequences follow. Bucket arithmetic works in *scaled units* of tokens × window-microseconds, chosen so refill is exact integer arithmetic with no fractional remainder to carry. Any value that could exceed 2⁵³ is returned as a **string** and parsed into an `int64` on the Go side. And `Limit.Validate` **rejects at config-load time** any limit whose capacity × window would breach the boundary — which is the difference between a config error and accounting that is quietly wrong under load.

That check earned its place immediately: it rejected two of this project's own benchmark configurations on first run (a 10M-token limit over an hour, and a `MaxInt32` limit over a minute). The alternative was a results file full of numbers that were subtly wrong.

## Measured results

Measured on an **Apple M4 Pro (14 cores, 48 GB), Go 1.26.5, macOS, Redis 8.10.0** over loopback. Every figure reproduces with `make bench` and its raw JSON is committed under [`results/`](results/).

### No over-admission across three nodes

Three **independent** `Limiter` instances — each with its own connection pool and script loader, exactly as three separate processes would have — hammer one tenant simultaneously.

| metric | value |
|---|---|
| concurrent attempts | **20,000** |
| capacity (in requests) | 2,000 |
| admitted | **2,000** |
| over-admitted | **0** |
| errors | 0 |

Exactly the capacity, not one more. Using separate pools and loaders is the whole point: a test pointing three goroutines at one `Limiter` would prove only that the Go struct is thread-safe, not that enforcement state lives outside the process.

### Adversarial traffic: every scenario within the limit

The scenarios the spec names, with over-admission computed from **actual consumption** against the configured allowance — never from the limiter's own counters, which are derived from the same arithmetic as its decisions and would cancel out an error in it.

| scenario | consumption vs. limit | notes |
|---|---|---|
| **max-size burst** — 500 concurrent requests each estimating the *entire* capacity | **1.00×** | exactly 1 admitted, 499 rejected |
| **long streams** — 100 reservations held open simultaneously | 0.75× | a sweep during the run reclaimed **0** live holds |
| **sustained 10× under-estimation** — every request estimates 100, consumes 1000 | **1.00×** | the resulting debt denied 490 subsequent requests, which is what bounds the overshoot to one window |
| **mixed large/small** — interleaved 10%-of-capacity and 0.1%-of-capacity requests | **1.00×** | 9 large + 100 small admitted |
| **retry storm** — 1000 concurrent admissions sharing 10 request ids | 0.10× | exactly **10** reservations for 10 ids; 990 reported duplicate |

The under-estimation row is the interesting one. A 10× estimator error sustained across 500 requests still lands at 1.00× of the limit, because the debt mechanism charges the shortfall and denies subsequent traffic until refill clears it. That is the bound working, not the absence of error.

### Settlement is idempotent: 200 replays credited nothing

| metric | value |
|---|---|
| requests settled | 2,000 |
| settlements replayed against already-settled reservations | **200** |
| replays that wrongly applied | **0** |

A stream can end more than once from the limiter's point of view — the handler settles on completion, the disconnect path settles on cleanup, a retried settlement arrives after a timeout. If the second settlement credited its refund again, a client could inflate its own bucket by retrying, which would mean the limiter has no bound at all.

The verification is on **settlement outcomes, not on the bucket balance**, and that choice matters: comparing balances would require tolerating the refill that legitimately happens between two reads, and a tolerance wide enough to absorb refill is also wide enough to hide a small double credit.

### Ledger reconciliation: 120 of 120 exact

The limiter's decision ledger and the mock provider's usage log are produced by **independent code paths with no shared arithmetic** — `internal/mockllm` deliberately does not import `internal/tokens`. That independence is the entire point: if both sides counted tokens with the same code, a bug in it would cancel out and the reconciliation would pass while every number was wrong. Agreement is therefore *evidence*, not a tautology.

| | count |
|---|---|
| matched exactly (prompt **and** completion) | **120 / 120** |
| token mismatches | **0** |
| prompt/completion split mismatches | **0** |
| ledger rows with no provider record | **0** |
| provider rows with no ledger record | **0** |
| unsettled admissions | **0** |
| `EXACT (strict)` | **true** |

**There is no tolerance parameter anywhere in the reconciliation.** A single token of disagreement is a mismatch. Every reconciliation that quietly passes in production does so because someone added an epsilon to stop a nightly page, and after that it tests nothing. Reproduce with `make selfcheck`, which CI also runs.

Two refinements worth naming. The split is compared separately from the total, because one side counting a reasoning or cached-token field the other folds in differently produces agreeing totals and disagreeing splits — both wrong in compensating directions, which is the hardest kind of accounting bug to notice. And a settlement built from an *estimate* (a stream that produced content but never reported usage) is counted in its own category and can never make a run `EXACT`: an estimator that guesses correctly has not turned a guess into a measurement.

### Enforcement overhead: under 0.02 ms above a bare PING

20,000 admit+settle cycles, concurrency 32, across 3 nodes, 0 errors.

| measurement | p50 | p99 |
|---|---|---|
| `Admit` round trip (client-observed) | 0.789 ms | 1.293 ms |
| bare Redis `PING`, same pool, same load | 0.788 ms | 1.172 ms |
| **enforcement script overhead** | **0.0010 ms** | — |

The overhead figure is a *difference between two millisecond-scale measurements*, so it varies with machine load between runs — observed between 0.001 ms and 0.014 ms p50 across runs on this machine. The honest claim is therefore the bound (under 0.02 ms), not a point estimate: the script's cost is small enough that it is dominated by measurement noise on the round trip it is subtracted from, which is itself the finding.

The absolute latency is almost entirely transport, and reporting it without that context would be the easy dishonesty here. This machine's loopback round-trip floor is over a millisecond: `redis-benchmark`'s own `PING` reports p50 ≈ 1.3 ms, and the same enforcement script driven by `redis-benchmark` reports p50 ≈ 2.2 ms — so this client is marginally *faster* than Redis's own tool. The number that describes the limiter is the **difference**, measured by interleaving `PING` calls on the same connections under the same load. Taking the baseline separately on an idle system would have understated it and inflated the apparent script cost.

Quantiles are **exact order statistics over the full sample** (nearest-rank), not interpolations over histogram buckets. A published p99 that is an artifact of a bucket layout is worse than no number.

Each request costs two round trips (admit + settle). That is inherent to estimate-then-reconcile, not an implementation choice.

### Fairness: no starvation in either direction

The waiting room's two failure modes pull in opposite directions, so both are measured.

| property | measurement |
|---|---|
| small requests behind an un-admittable large one | all 4 admitted; the large one still queued |
| **large request vs. continuous small arrivals** | waited **27 ms** while 56,181 small requests were admitted |
| cross-tenant share, one tenant flooding 4× harder | **48 / 44 / 44** across three equal-weight tenants |
| weighted share under scarcity (weight 8 vs weight 1) | **18 / 2** of 20 available |
| admission attempts over a 300 ms wait (10 ms floor) | **27** — event-driven, not polling |
| outcomes accounted for under mixed-load stress | 300 / 300, exactly one each |

### Crash recovery: 5,000 abandoned holds reclaimed in single-digit milliseconds

A node that dies holding reservations would otherwise withdraw those tokens from its tenants permanently.

| metric | value |
|---|---|
| abandoned reservations | 5,000 |
| reclaimed | **5,000** |
| bounded batches | 20 |
| wall time | **7.1 ms** (varies with load; 24 ms observed on a busier run) |
| fully recovered (bucket back to capacity) | **true** |

Recovery does not depend on the sweeper being alive: the admission path itself reclaims a **bounded** few expired holds per call, so the system self-heals with no daemon required. The bound exists because Redis runs scripts on one thread without preemption — an unbounded inline sweep would stall every other tenant's decision behind one crashed node, which moves the outage rather than containing it. The background sweeper bounds recovery *time*; it does not provide recovery.

## Bugs found and fixed

Each was found by distrusting something that looked fine — including three found only by refusing to dismiss an intermittent test failure as flakiness, and four that were defects in my own tests or claims rather than in the code.

**1. The weighted fair queueing had no observable effect, and a passing test said otherwise.** The scheduler had an exponentially-growing "age credit" subtracted from a waiter's virtual finish time, to help a long-waiting large request overtake a stream of small ones. Measured against a scarce bucket, a weight-8 tenant and a weight-1 tenant were admitted in *exactly equal numbers* — 10 and 10. The cause was a units error: the credit was denominated in tokens while virtual finish times are denominated in tokens/weight, so within a few aging intervals the credit exceeded the entire spread of finish times across the queue and the ordering collapsed to first-come-first-served. The weighting was still in the code, still covered by a test that only checked it did not crash, and had no effect whatsoever. It was **removed rather than retuned**, because start-time fair queueing already provides the no-starvation property it was added for: a waiter's finish time is fixed at enqueue while every later request from that tenant gets a larger one, so a long-waiting request becomes its tenant's minimum and gets first refusal on freed tokens. Weight-8 vs weight-1 now measures 18 to 2.

**2. Getting the fairness test right took three attempts, and the first two would have passed on a limiter with no fairness at all.** Attempt one used a bucket that refilled on every admission attempt, so given enough attempts every request eventually fitted and both tenants were admitted 96 of 96 times — exact parity, which a scheduler with no weighting would also produce, because when supply eventually meets demand the order affects latency but not counts. Attempt two made the budget scarce but left the bucket *full* at the start, so the first twenty arrivals were admitted by the handler's immediate fast path before anything was ever enqueued; the counts measured which goroutines the Go runtime happened to schedule first, and reported 9 versus 11. Only the third version — empty bucket, all 120 requests confirmed queued, *then* capacity released — measures the scheduler. The reasoning is recorded in the test, because a fairness test that cannot fail is worse than none.

**3. A duplicate request id could release another request's live reservation.** The HTTP handler had no case for `DecisionDuplicate`, so a retried idempotency key fell through into the rejection dispatch and answered `500`. The dangerous half was subtler: in the window where the original reservation had settled, the retry was admitted afresh and the handler attached a **new** settlement to it — so against a still-live original hold, the duplicate's deferred settlement would release a reservation belonging to a request that was still generating tokens. Those tokens would then be charged against a hold that no longer existed. That is over-admission, not a confusing status code. Found by smoke-testing the built binary, not by the unit suite. Now answered `409` with `retryable: false` before any reservation is created, and pinned by a regression test that asserts the live hold survives untouched.

**4. The upstream proxy dropped the correlation headers, making reconciliation report total disagreement.** The proxy's header filter strips `Authorization`, `X-Tenant` and `Idempotency-Key` — correctly, since a client's credential authenticates it to the limiter and must not leak upstream. But `X-Tenant` and the request id are also the **join key** between the limiter's ledger and the provider's usage log. With them stripped, the provider logged its own generated id and an `anonymous` tenant, so all 10 rows of the first end-to-end run failed to match and the reconciliation reported complete disagreement. The symptom looked like a broken limiter; the cause was a dropped header. Fixed by propagating both explicitly after the general copy — and from the **request context** rather than from the inbound headers, because the handler *generates* an id when the client supplies none, and re-deriving from headers would have produced an empty string for exactly those requests and silently broken the join for every keyless client.

**5. The waiting room could exceed its own memory bound — and fixing it took three passes, each caught by the same test.** `Depth()` was computed from the heap length alone. But the scheduler removes the chosen waiter from the heap *before* offering it to the admitter — deliberately, so a waiter is never offered twice concurrently — and re-pushes it if admission fails. During that window the waiter still occupies the waiting room and was not counted, so `MaxDepth` could be exceeded and `Depth()` flickered below true occupancy. `MaxDepth` is the *memory* bound, and the whole argument for it is that an unbounded queue turns a recoverable rate-limit rejection into an out-of-memory kill — so a bound that admits more than it says has to be documented rather than trusted.

Found because `TestQueueFullRejectsImmediately` failed about one run in five: the overflow arrival intermittently landed in the mid-attempt window, saw room, and was enqueued to time out instead of being rejected. The easy response was to loosen the assertion; the flake was reporting a real bound violation.

The first fix added an in-flight counter — and the new regression test still failed. The second problem was that a cancellation arriving *during* an attempt found the waiter absent from the heap, concluded the scheduler had already completed it, and blocked reading a result nobody would send; the request hung to its deadline and reported a timeout instead of a cancellation. The third was subtler and is the one worth remembering: clearing the in-flight flag in its own critical section and re-pushing to the heap in a *later* one leaves a window where the waiter is in neither — the identical bug with a smaller window. Occupancy has to transfer **atomically**, so every path now clears the flag in the same critical section that either completes the waiter or requeues it.

Both halves are verified load-bearing by reverting them: dropping the counter fails the test immediately (`depth = 3 while 4 waiters are queued`), and splitting the transfer into two critical sections fails it intermittently — reproducing the original symptom exactly.

**6. One of my own tests asserted something the project does not control.** `TestThreeNodesShareOneLimit` required at least two of the three nodes to have won an admission, reasoning that otherwise one node could be doing all the work while the others errored silently. It failed intermittently with `[30 0 0]`: with 300 goroutines racing for 30 slots, one node's goroutines legitimately can win all of them. Which node wins is Go's scheduler's business, not the limiter's — so the assertion was testing something this project neither controls nor claims, and the headline property (exactly 30 admitted, never 31) never failed once. The concern behind it was still valid, so it is now checked in a way that holds: every node must have *returned a decision without error*, which catches a silently-erroring node without assuming anything about who wins a race.

**7. `EstimatePrompt` claimed to be allocation-free and allocated on every call.** The doc comment asserted the property; `string(req.Tools)` copied the tool schema on every admission — a per-request allocation on the hot path of a component sitting in front of every model call. Found by writing the test that pins the claim. Fixed with a byte-slice path, and the doc now enumerates the exceptions that genuinely remain.

**8. My own over-admission invariant was wrong, and the test that caught it was right.** The package doc claimed `available + reserved <= capacity` holds at every instant. The three-node test failed with `available(1) + reserved(3000) = 3001 > 3000`. Verifying against the live server showed the behaviour is correct and the *claim* was wrong: refill legitimately continues while reservations are outstanding, so a tenant mid-stream can hold a full window and have earned a fresh one. The invariant was restated precisely (a burst admits K, never K+1, at a fixed instant), and the misleading assertion was replaced — including one in a concurrency test that had been passing only because `reserved` was zero by the time it ran, making it an assertion that could never fail.

**9. Two benchmark configurations were silently past the exactness boundary.** The reconcile and sweep modes used a 10M-token limit over a one-hour window, which scales to 3.6 × 10¹⁶ — well past 2⁵³. `Limit.Validate` refused to start. This is the validation doing exactly its job: the alternative was a committed results file whose numbers were quietly inexact.

**10. My own idempotency verification used the epsilon this project criticizes.** The reconcile benchmark verified idempotency by comparing bucket balances before and after 200 replayed settlements, with a 5000-token tolerance to absorb the refill that happens between the two reads. That tolerance is also wide enough to hide a small double credit. Replaced with an exact, refill-independent assertion on the settlement outcomes themselves: every replay must report `Settled=false`.

## Controls and honesty checks

- **No tolerance parameter, anywhere in the reconciliation.** One token of disagreement is a mismatch.
- **Over-admission is measured from actual consumption, never from the limiter's own counters.** Those counters derive from the same arithmetic as the decisions, so an error in it would cancel out and a limiter that over-admits by 8% would report 0%.
- **An empty ledger is an error, not a vacuous pass.** A reconciliation over zero rows agrees perfectly with everything; reporting that as success is how a broken harness looks like a correct limiter.
- **Estimated and measured costs are separately counted, and estimated rows can never make a run `EXACT`.**
- **Over- and under-estimation are tracked as two counters, never netted.** A signed total near zero is indistinguishable from an estimator with no error when it may be one that is wildly wrong in both directions and cancelling — and the priors are corrected from these numbers.
- **The RESP codec is fuzzed.** Framing is the one place a parser bug silently corrupts every reply rather than failing loudly, and a reply delivered to the wrong caller is one tenant getting another's decision. ~7.9M executions across two targets (decode-never-panics, and encode→decode round-trips losslessly so a payload can never forge a frame boundary), no crashers. `make fuzz` runs 30 s; CI runs 20 s per push.
- **Tests run against a real Redis, not a fake.** Every property here rests on Redis semantics a fake would have to reimplement — script atomicity, `TIME`, and the Lua 5.1 precision loss — and would therefore be free to get wrong in the same direction as the code under test. A suite that verified the limiter against a Go reimplementation of the Lua would have passed while the real thing miscounted.
- **The mock provider honours `max_tokens`.** Its sibling project learned this the hard way: a mock that ignored the client's cap made the reconciliation show the estimator under-counting, and an earlier README repeated that as a finding about the estimator. The instrument was wrong. Here the cap is applied to the *total* completion budget before the reasoning/visible split — capping only visible text would let a thinking model exceed the client's ceiling by its entire reasoning budget.
- **The mock's token accounting is independent by construction.** `internal/mockllm` does not import `internal/tokens`, so the estimator error this project reports is not zero by construction.
- **The whole suite runs under `-race`.** A distributed limiter is a concurrency artifact end to end, and a data race in the connection pool would hand one tenant another tenant's admission decision — a bug that surfaces as an inexplicably generous limiter rather than a crash.

## Honest limitations

1. **Measured against a local Redis over loopback, on one machine.** The mock provider is deterministic and fast by design — it is the *instrument*, chosen so the numbers are reproducible and the reconciliation has an exact ground truth. Real network latency to Redis, cross-AZ round trips, and real provider behaviour are not exercised. The *script overhead* is independent of transport latency so that number transfers; the absolute latencies do not.
2. **`max_tokens` is not reserved in full, so a request that runs to its cap is under-reserved.** The estimate is `min(prior, max_tokens)`, not `max_tokens`. Reserving the full cap would be strictly safer for the accounting but would throttle a client that sets a generous ceiling "just in case" — the common and reasonable habit — to a fraction of its real capacity. The cost is that a request genuinely running to its cap has its shortfall taken from the tenant's bucket at settlement. This is the bounded over-admission source #1, measured in the adversarial suite, and the trade is stated in the code rather than glossed.
3. **The token estimator is not a real tokenizer.** It is a documented character-ratio approximation with a measured error characteristic (+4.20% aggregate, 9.47% mean absolute, worst under-count −9.90%, versus 34.03% for naive `len/4`), used only for admission — never for billing, which uses the provider's reported counts. Shipping real BPE vocabularies would be megabytes and still wrong for models whose tokenizers are unpublished. The error bound is *calibration against a reference splitter*, not agreement with OpenAI's tokenizer, which nothing here can establish.
4. **No Redis Cluster support.** Keys are laid out with hash tags so all three of a tenant's keys share a slot, and scripts declare every key they touch — so the layout is not what blocks cluster mode — but multi-node routing, `MOVED`/`ASK` redirection and resharding are not implemented. Neither is Sentinel discovery or replica read routing.
5. **The background sweeper works from a configured tenant list, not a keyspace scan.** Discovering tenants with expired reservations by scanning would mean `KEYS` (which blocks Redis) or `SCAN` (whose cost grows with the whole keyspace rather than the backlog). A deployment creating tenants dynamically therefore relies on the bounded lazy sweep on the admission path — which is correct and self-healing, just slower to drain a large backlog.
6. **A tenant with a bimodal workload is over-reserved.** The prior tracks one high quantile per (tenant, model), so a tenant mixing 50-token and 5000-token completions gets an estimate covering the large ones. Fixing it needs a finer key than the caller can currently supply.
7. **A tenant that is only ever rejected can age out of the prior table.** Rejected requests call `Reserve` but never `Observe`, so they do not refresh LRU recency. The degradation is conservative (they fall back to the cold-start default) and it is accepted to keep the admission path lock-free.
8. **Fail-open versus fail-closed is configuration with no default.** Both are dangerous in different circumstances — fail-open abandons the limit during a Redis outage, fail-closed refuses traffic it cannot account for — so a config that does not state one is rejected at load time rather than silently picking.
9. **The `/metrics` and operator endpoints are unauthenticated by default.** They carry per-tenant token volume and remaining headroom, which is one customer's commercial data. The default stays open deliberately, because refusing to serve metrics without a token would silently break every existing scrape on upgrade; the process logs a warning at startup and `server.operator_token_env` gates them.
10. **No k6 load test is committed.** `cmd/tpmbench` measures overhead and correctness in isolation, which is where those numbers belong; a load generator on the same machine contends for cores with the thing it measures.

## Tech stack

| Component | Choice |
|---|---|
| Language | Go 1.26, **zero external dependencies** (stdlib only) |
| Enforcement | Redis 7+ Lua scripts via `EVALSHA` with `NOSCRIPT` reload-and-retry |
| Redis client | hand-rolled RESP2/RESP3 codec + pool; desync poisoning is structural |
| Bucket | token bucket in scaled integer units; refill exact, clamped at both ends |
| Clock | Redis `TIME`, server-authoritative — never the calling node's |
| Accounting | estimate → reserve → settle; idempotent, debt-carrying true-up |
| Waiting room | start-time fair queueing on a virtual clock, weighted per tier |
| Estimator | char-ratio prompt estimate + per-tenant sliding-window p95 completion prior |
| Metrics | hand-rolled Prometheus text exposition; bounded label cardinality |
| Config | JSON with exhaustive load-time validation; unknown fields rejected |
| CI | GitHub Actions: gofmt, vet, `go test -race`, Lua compile check, RESP fuzz, end-to-end reconciliation, adversarial bounds |

## Quickstart

Redis is the only prerequisite. No credentials, no network.

```bash
make build          # tpmgate, mockllm, tpmbench (stdlib only)
make test           # all tests
make race           # the whole suite under -race (the important one)
make scripts        # verify every Lua script compiles
make selfcheck      # end-to-end: real traffic, ledger reconciled exactly
```

Reproduce every number above:

```bash
make bench          # writes results/run-<timestamp>/
```

Run it and poke it by hand:

```bash
redis-server --port 6379 &
./bin/tpmgate                       # dev default: one tier, fail-closed, queue on

curl -s localhost:8080/v1/chat/completions \
  -H 'X-Tenant: acme' -H 'Content-Type: application/json' \
  -d '{"model":"gpt-4o-mini","messages":[{"role":"user","content":"hi"}],"max_tokens":64}'

curl -s localhost:8080/v1/limits/acme        # headroom, reservations, counters
./bin/tpmgate -print-example                 # fully annotated config
```

## Repository layout

```
tpmgate/
├── cmd/
│   ├── tpmgate/         # the limiter: composition root wiring every dependency
│   ├── mockllm/         # programmable OpenAI-compatible mock provider (the instrument)
│   └── tpmbench/        # overhead / contention / adversarial / reconcile / sweep
├── internal/
│   ├── resp/            # RESP codec + pool; desync poisoning; fuzzed
│   ├── rscript/         # the Lua enforcement scripts, embedded; EVALSHA + NOSCRIPT
│   │   └── lua/         #   admit, reconcile, sweep, inspect
│   ├── limiter/         # the enforcement API; the bound, stated and tested
│   ├── wfq/             # waiting room: start-time fair queueing, measured fairness
│   ├── tokens/          # prompt estimator + deterministic reference splitter
│   ├── priors/          # per-tenant completion priors, corrected on stream end
│   ├── ledger/          # append-only decision log; exact reconciliation, no tolerance
│   ├── server/          # HTTP surface; settle-exactly-once on every exit path
│   ├── mockllm/         # the mock's engine (independent token accounting)
│   ├── metrics/         # dependency-free Prometheus; bounded label cardinality
│   ├── config/          # JSON config, exhaustive validation, every error names its path
│   └── clock/           # injectable time; enforcement clock is Redis's, not this
├── scripts/             # selfcheck, bench-all, check-scripts, with-redis
└── results/             # committed benchmark JSON — every number above reproduces
```

## The claim, stated narrowly

On one machine against a local Redis: three independent limiter instances enforce one per-tenant token limit with **zero over-admission across 20,000 concurrent attempts**; settlement is idempotent under 200 replays; every adversarial scenario in the spec's list stays at or under 1.00× of the configured limit, including sustained 10× estimator error; the decision ledger reconciles against an independently-computed provider log with **zero mismatches and zero orphans across 120 rows, with no tolerance term**; the enforcement script costs **under 0.02 ms p50** above a bare `PING`; and the waiting room prevents starvation in both directions with measured cross-tenant and weighted shares.

It does **not** claim real-network latencies, Redis Cluster support, a production-grade tokenizer, or that `max_tokens` is reserved in full — those limits are listed above. The bugs in "Bugs found" are there because the reconciliation, the three-node tests, and smoke-testing the actual binary caught them, and I would rather that class of error keep being caught by the harness than by a reader.
