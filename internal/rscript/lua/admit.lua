-- admit.lua — the admission decision, evaluated atomically on the server.
--
-- This script is the whole reason Redis is in this project. Admission is a
-- read-modify-write: look at what the tenant has available, decide whether the
-- request fits, and take the room if it does. Split across a network round trip
-- that sequence has a window in which N gateway nodes all read the same
-- headroom and all admit into it. Inside one script there is no such window.
--
-- UNITS. All bucket arithmetic is in "scaled units", where one token is
-- windowUs scaled units. The unit is chosen so the refill is exact integer
-- arithmetic: the bucket refills at `limit` tokens per windowUs microseconds,
-- which in scaled units is exactly `limit` units per microsecond — no division,
-- no fractional remainder to carry, no drift. Lua 5.1 has no integer type (see
-- the package doc), so an exact-integer formulation is not a nicety here; it is
-- the only way the accounting stays exact.
--
-- Every integer that leaves this script is formatted with string.format('%d').
-- tostring() on a 16-digit microsecond timestamp yields '1.7854e+15', which
-- round-trips through tonumber() without error and is silently wrong.

local bucketKey  = KEYS[1]  -- HASH: avail, ts, resv, and counters
local resvKey    = KEYS[2]  -- HASH: reqId -> packed reservation record
local resvIdxKey = KEYS[3]  -- ZSET: reqId -> expiry (us), for sweeping

local limit      = tonumber(ARGV[1])   -- tokens per window
local burst      = tonumber(ARGV[2])   -- bucket capacity, in tokens
local windowUs   = tonumber(ARGV[3])   -- window length in microseconds
local reqId      = ARGV[4]
local estTokens  = tonumber(ARGV[5])   -- pre-flight estimate: prompt + completion
local holdTtlUs  = tonumber(ARGV[6])   -- how long a reservation may go unsettled
local sweepMax   = tonumber(ARGV[7])   -- max expired reservations reclaimed here
local promptTok  = tonumber(ARGV[8])   -- recorded for reconciliation forensics
local keyTtlMs   = tonumber(ARGV[9])   -- idle-tenant key expiry
local dryRun     = ARGV[10] == '1'     -- evaluate without reserving

-- Decision codes. These are returned as integers and mirrored by Go constants.
local ADMIT       = 1
local INSUFFICIENT= 0
local INFEASIBLE  = -1  -- estimate exceeds capacity: can never fit, do not queue
local DUPLICATE   = -2  -- reqId already holds a reservation

local cap = burst * windowUs

-- Server-authoritative clock.
--
-- The timestamp comes from Redis, never from the calling node. Three gateway
-- nodes with even tens of milliseconds of clock skew would otherwise disagree
-- about how much the bucket has refilled, and the node with the fastest clock
-- would systematically over-admit — a fairness bug that is invisible on one
-- node and grows with the fleet. Using TIME makes the script non-deterministic,
-- which is fine on Redis 5+ where effects (not the script body) are replicated.
local t = redis.call('TIME')
local nowUs = tonumber(t[1]) * 1000000 + tonumber(t[2])

local function fmt(n) return string.format('%d', n) end

-- Read current state. A missing bucket starts full: a tenant that has never
-- been seen has consumed nothing, and starting empty would reject the first
-- request from every new tenant.
local avail, ts, resv
local h = redis.call('HMGET', bucketKey, 'avail', 'ts', 'resv')
if h[1] == false then
  avail, ts, resv = cap, nowUs, 0
else
  avail = tonumber(h[1])
  ts    = tonumber(h[2])
  resv  = tonumber(h[3]) or 0
end

-- ---------------------------------------------------------------------------
-- Lazy sweep of expired reservations.
--
-- A reservation is settled by reconcile.lua when its stream ends. If the node
-- holding that stream dies, nothing settles it, and the tokens it holds are
-- withdrawn from the tenant's capacity forever — a slow leak that ends with a
-- tenant limited to nothing and no error message explaining why. So expired
-- reservations are reclaimed here, on the admission path, which means the
-- system self-heals without depending on a background job being alive.
--
-- The sweep is BOUNDED, and that bound is the important part. Redis executes
-- scripts on one thread, and a script is not preemptible: sweeping an unbounded
-- backlog of expired reservations inside an admission call blocks every other
-- tenant's decision for as long as it takes. A limiter whose p99 collapses when
-- one tenant's node crashed has moved the outage rather than contained it.
-- Reclaiming at most sweepMax per call keeps this script O(sweepMax); the
-- background sweeper drains any backlog at its own pace.
-- ---------------------------------------------------------------------------
local swept = 0
local reclaimed = 0
if sweepMax > 0 then
  local stale = redis.call('ZRANGEBYSCORE', resvIdxKey, '-inf', fmt(nowUs), 'LIMIT', 0, sweepMax)
  for i = 1, #stale do
    local id = stale[i]
    local rec = redis.call('HGET', resvKey, id)
    if rec then
      -- Packed as est:expiry:prompt (see the write below).
      local est = tonumber(string.match(rec, '^(-?%d+)'))
      if est then
        avail = avail + est
        resv = resv - est
        reclaimed = reclaimed + est
      end
      redis.call('HDEL', resvKey, id)
    end
    redis.call('ZREM', resvIdxKey, id)
    swept = swept + 1
  end
  if resv < 0 then resv = 0 end
  if avail > cap then avail = cap end
end

-- ---------------------------------------------------------------------------
-- Refill.
--
-- elapsed is clamped at both ends, for different reasons.
--
-- Below zero: if the server's clock steps backwards (NTP correction), elapsed
-- goes negative and a naive `avail + limit*elapsed` would *remove* tokens a
-- tenant already earned. Clamping to zero, and advancing ts only forwards,
-- makes a backward step cost the tenant some refill rather than corrupting the
-- bucket. That is the conservative direction: under-refill under-admits.
--
-- Above the fill time: an idle tenant's elapsed can be days. limit * elapsed
-- then exceeds 2^53 and Lua's double arithmetic stops being exact — silently.
-- Clamping elapsed to the time it takes to refill from the current level to
-- capacity bounds the product by cap, which config validation has already
-- proven fits. The clamp changes no outcome, because refill saturates at cap
-- anyway; it only keeps the intermediate value inside the exact range.
-- ---------------------------------------------------------------------------
local elapsed = nowUs - ts
if elapsed < 0 then elapsed = 0 end
if avail < cap then
  local deficit = cap - avail
  -- Microseconds needed to cover the deficit, rounded up.
  local needed = math.ceil(deficit / limit)
  if elapsed > needed then elapsed = needed end
  avail = avail + limit * elapsed
  if avail > cap then avail = cap end
end
if nowUs > ts then ts = nowUs end

local cost = estTokens * windowUs

-- ---------------------------------------------------------------------------
-- The decision.
-- ---------------------------------------------------------------------------
local decision, retryAfterUs = INSUFFICIENT, 0

if redis.call('HEXISTS', resvKey, reqId) == 1 then
  -- The same request id already holds a reservation.
  --
  -- Admitting again would create a second hold and orphan the first, leaking
  -- its tokens until the sweep. Clients retry — especially agents, and
  -- especially on a timeout where the first attempt may well have succeeded —
  -- so this is a normal event, not an anomaly. It is reported as its own code
  -- so the caller can tell "your retry was already admitted" from "you were
  -- rejected", which are opposite instructions.
  decision = DUPLICATE
elseif cost > cap then
  -- The request cannot fit even in an empty-of-nothing, completely full bucket.
  --
  -- This is a distinct outcome from "no room right now", and conflating them is
  -- a hang: a request larger than capacity placed in the waiting room waits
  -- forever, because no amount of refill will ever make it fit. It must be
  -- rejected immediately and told the ceiling.
  decision = INFEASIBLE
elseif avail >= cost then
  decision = ADMIT
  if not dryRun then
    avail = avail - cost
    resv = resv + cost
    local expiry = nowUs + holdTtlUs
    redis.call('HSET', resvKey, reqId,
      fmt(cost) .. ':' .. fmt(expiry) .. ':' .. fmt(promptTok))
    redis.call('ZADD', resvIdxKey, fmt(expiry), reqId)
  end
else
  -- Time until the shortfall has refilled, rounded up so the client that obeys
  -- it succeeds rather than arriving one microsecond early and being rejected
  -- again. Capacity is guaranteed reachable here because cost <= cap.
  retryAfterUs = math.ceil((cost - avail) / limit)
end

if not dryRun then
  redis.call('HSET', bucketKey, 'avail', fmt(avail), 'ts', fmt(ts), 'resv', fmt(resv))
  if decision == ADMIT then
    redis.call('HINCRBY', bucketKey, 'n_admit', 1)
    redis.call('HINCRBY', bucketKey, 'tok_reserved', estTokens)
  elseif decision == INSUFFICIENT then
    redis.call('HINCRBY', bucketKey, 'n_reject', 1)
  elseif decision == INFEASIBLE then
    redis.call('HINCRBY', bucketKey, 'n_infeasible', 1)
  elseif decision == DUPLICATE then
    redis.call('HINCRBY', bucketKey, 'n_duplicate', 1)
  end
  if swept > 0 then
    redis.call('HINCRBY', bucketKey, 'n_swept', swept)
  end
  -- Refresh the idle expiry on every touch. A tenant with an outstanding
  -- reservation was touched by definition, so no live reservation can be
  -- expired out from under its settlement by this TTL.
  redis.call('PEXPIRE', bucketKey, fmt(keyTtlMs))
  if redis.call('EXISTS', resvKey) == 1 then
    redis.call('PEXPIRE', resvKey, fmt(keyTtlMs))
    redis.call('PEXPIRE', resvIdxKey, fmt(keyTtlMs))
  end
end

-- Returned as strings, not numbers.
--
-- A Lua number returned to Redis is truncated to an integer reply, which would
-- be fine for these magnitudes — but the scaled values here reach 1e14 and a
-- future limit raise would push them past 2^53, where the truncation is
-- silently lossy. Returning formatted text and parsing it into an int64 on the
-- Go side is exact for the whole int64 range, so the boundary cannot move under
-- the code later.
return {
  decision,
  fmt(avail),      -- scaled units remaining
  fmt(resv),       -- scaled units held by outstanding reservations
  fmt(retryAfterUs),
  swept,
  fmt(nowUs),
  fmt(cap),
  fmt(reclaimed),
}
