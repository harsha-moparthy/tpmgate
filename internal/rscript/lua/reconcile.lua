-- reconcile.lua — settle a reservation against the tokens actually used.
--
-- This is the second half of estimate-then-reconcile, and it is where this
-- project's headline property is enforced. Admission spent an *estimate*,
-- because a request's true cost is not knowable until its stream finishes. When
-- the stream ends, the real count arrives and the difference has to be returned
-- to or taken from the tenant's bucket.
--
-- THE SETTLEMENT IS IDEMPOTENT, and that is the design's load-bearing property
-- rather than a convenience. A stream can end more than once from the limiter's
-- point of view: the handler settles on completion, a client disconnect settles
-- on cleanup, a retry of the settlement call arrives after a network timeout.
-- If settling twice credited the refund twice, the tenant's bucket would be
-- inflated by the difference — and a limiter that can be made to over-admit by
-- retrying a settlement is a limiter with no bound at all. Deleting the
-- reservation record is what makes the second call a no-op, and because the
-- delete happens in the same atomic script as the credit, there is no window in
-- which both a refund and a re-refund can be observed.
--
-- The four outcomes are distinguished rather than collapsed, because they mean
-- different things to an operator reading the counters: a settlement of an
-- unknown id is a bug or a very late arrival, and a settlement of an already
-- swept reservation means the hold TTL is too short for real request durations.

local bucketKey  = KEYS[1]
local resvKey    = KEYS[2]
local resvIdxKey = KEYS[3]

local limit     = tonumber(ARGV[1])
local burst     = tonumber(ARGV[2])
local windowUs  = tonumber(ARGV[3])
local reqId     = ARGV[4]
local actualTok = tonumber(ARGV[5])  -- true total: prompt + completion, as reported
local keyTtlMs  = tonumber(ARGV[6])
local billable  = ARGV[7] == '1'     -- false when the attempt cost the tenant nothing

local SETTLED   = 1
local UNKNOWN   = 0   -- no such reservation: already settled, or never existed
local NEGATIVE  = -1  -- actual token count was negative: refuse rather than credit

local cap = burst * windowUs

local function fmt(n) return string.format('%d', n) end

-- A negative actual is rejected outright rather than clamped.
--
-- Clamping would silently convert a caller bug (or a hostile client reporting
-- -2^31 tokens to mint capacity) into a plausible-looking zero-cost settlement.
-- A negative token count has no correct interpretation, so the script refuses
-- and leaves the reservation in place for the sweep to reclaim honestly.
if actualTok < 0 then
  return {NEGATIVE, '0', '0', '0', '0'}
end

local rec = redis.call('HGET', resvKey, reqId)
if not rec then
  -- Nothing to settle. Either this is a duplicate settlement (the common case,
  -- and the reason this script is idempotent) or the reservation was swept as
  -- expired before the stream finished.
  --
  -- Crucially, no tokens are credited here. Crediting on an unknown id is
  -- exactly the exploit the idempotency exists to prevent: a client that calls
  -- settle repeatedly with a random id would otherwise inflate the bucket.
  redis.call('HINCRBY', bucketKey, 'n_settle_unknown', 1)
  redis.call('PEXPIRE', bucketKey, fmt(keyTtlMs))
  return {UNKNOWN, '0', '0', '0', '0'}
end

local held    = tonumber(string.match(rec, '^(-?%d+)'))
local promptS = string.match(rec, ':(-?%d+)$')
local promptT = tonumber(promptS) or 0
if not held then
  -- A malformed record cannot be settled arithmetically. Drop it so the key does
  -- not wedge the tenant forever, and count it: this is a corruption signal, and
  -- silently ignoring it would hide a real bug in the packing format.
  redis.call('HDEL', resvKey, reqId)
  redis.call('ZREM', resvIdxKey, reqId)
  redis.call('HINCRBY', bucketKey, 'n_settle_corrupt', 1)
  return {UNKNOWN, '0', '0', '0', '0'}
end

-- Read the bucket. It must exist (the reservation implies it did), but a bucket
-- evicted under maxmemory is possible, so the missing case is handled rather
-- than assumed: rebuild from capacity minus what is still held.
local avail, ts, resv
local h = redis.call('HMGET', bucketKey, 'avail', 'ts', 'resv')
local t = redis.call('TIME')
local nowUs = tonumber(t[1]) * 1000000 + tonumber(t[2])
if h[1] == false then
  avail, ts, resv = cap - held, nowUs, held
  if avail < 0 then avail = 0 end
else
  avail = tonumber(h[1])
  ts    = tonumber(h[2])
  resv  = tonumber(h[3]) or 0
end

-- The actual cost, in scaled units. A non-billable attempt (a request that
-- failed before the provider generated anything) costs zero: the whole hold is
-- returned. Billing a tenant for a request that produced nothing would be a
-- charge for the limiter's own failure.
local actualCost = 0
if billable then
  actualCost = actualTok * windowUs
end

-- ---------------------------------------------------------------------------
-- The true-up.
--
-- delta > 0 means the estimate was high: return the excess.
-- delta < 0 means the estimate was low: take the shortfall.
--
-- The under-estimate case is why this project reports an over-admission BOUND
-- rather than claiming zero. Taking the shortfall here can drive avail
-- negative, and that is deliberate: a negative bucket means the tenant is in
-- debt and admits nothing until refill clears it, which is how the tokens they
-- actually used get paid for. Clamping avail at zero instead would *forgive*
-- the excess, and a tenant whose completions consistently exceed the estimate
-- would then exceed their limit forever, by design. Debt is the honest
-- representation; the README states the resulting bound and measures it.
--
-- The floor at -cap exists so one pathological request cannot put a tenant into
-- debt so deep that they are effectively banned for hours. It is a real
-- forgiveness term and it is named as such rather than hidden: config
-- validation keeps the estimator conservative enough that reaching it requires
-- an actual usage many times the cap.
-- ---------------------------------------------------------------------------
local delta = held - actualCost
avail = avail + delta
resv = resv - held

if avail > cap then avail = cap end
if avail < -cap then avail = -cap end
if resv < 0 then resv = 0 end

-- Delete before writing the bucket. Both happen in one atomic script so the
-- order is not observable from outside, but the reservation record is the
-- idempotency token: removing it is what makes a second settlement a no-op.
redis.call('HDEL', resvKey, reqId)
redis.call('ZREM', resvIdxKey, reqId)

redis.call('HSET', bucketKey, 'avail', fmt(avail), 'ts', fmt(ts), 'resv', fmt(resv))
redis.call('HINCRBY', bucketKey, 'n_settle', 1)
redis.call('HINCRBY', bucketKey, 'tok_actual', actualTok)

-- Estimator error is accumulated on the server, in tokens, split by direction.
--
-- Two separate counters rather than one signed sum: a signed total near zero is
-- indistinguishable from an estimator with no error at all, when it may in fact
-- be one that is wildly wrong in both directions and cancelling. The per-tenant
-- prior that drives estimation is corrected from these, so conflating them
-- would make a bimodal workload look perfectly calibrated.
if delta < 0 then
  redis.call('HINCRBY', bucketKey, 'tok_under', math.floor(-delta / windowUs))
  redis.call('HINCRBY', bucketKey, 'n_under', 1)
elseif delta > 0 then
  redis.call('HINCRBY', bucketKey, 'tok_over', math.floor(delta / windowUs))
  redis.call('HINCRBY', bucketKey, 'n_over', 1)
end

redis.call('PEXPIRE', bucketKey, fmt(keyTtlMs))
if redis.call('EXISTS', resvKey) == 1 then
  redis.call('PEXPIRE', resvKey, fmt(keyTtlMs))
  redis.call('PEXPIRE', resvIdxKey, fmt(keyTtlMs))
end

return {
  SETTLED,
  fmt(avail),
  fmt(resv),
  fmt(held),        -- scaled units the reservation held
  fmt(actualCost),  -- scaled units actually charged
}
