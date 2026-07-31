-- sweep.lua — reclaim reservations whose holder died, in bounded batches.
--
-- The admission path sweeps a few expired reservations per call, which makes the
-- system self-healing without a background job. This script is the background
-- job that drains a real backlog: when a gateway node dies holding thousands of
-- in-flight reservations, the lazy sweep would take thousands of admissions to
-- clear it, and during that time the dead node's tenants are limited by tokens
-- nobody is using.
--
-- WHY A HOLD TTL AND NOT A REDIS TTL ON EACH RESERVATION. Letting Redis expire
-- each reservation key would reclaim the record but not the tokens: the bucket's
-- `avail` field would never learn that the hold was released, so the capacity
-- would be lost permanently. Expiry has to be an explicit arithmetic step
-- against the bucket, which means it has to be a script.
--
-- The batch is bounded for the same reason the lazy sweep is: Redis runs scripts
-- on one thread and does not preempt them. An unbounded sweep of a large backlog
-- stalls every tenant's admission decision for the duration. The caller loops
-- until the reply reports nothing left, which yields the server between batches.

local bucketKey  = KEYS[1]
local resvKey    = KEYS[2]
local resvIdxKey = KEYS[3]

local limit    = tonumber(ARGV[1])
local burst    = tonumber(ARGV[2])
local windowUs = tonumber(ARGV[3])
local batch    = tonumber(ARGV[4])
local keyTtlMs = tonumber(ARGV[5])

local cap = burst * windowUs
local function fmt(n) return string.format('%d', n) end

local t = redis.call('TIME')
local nowUs = tonumber(t[1]) * 1000000 + tonumber(t[2])

-- The reply is {swept, avail, reclaimed, remaining, bucketMissing}. The
-- bucket-missing condition gets its own field rather than being encoded into the
-- others: inferring it from a combination of values would make the Go side's
-- parse depend on a coincidence of counts, and the first run that happened to
-- produce that combination legitimately would be misread.
local stale = redis.call('ZRANGEBYSCORE', resvIdxKey, '-inf', fmt(nowUs), 'LIMIT', 0, batch)
if #stale == 0 then
  return {0, '0', '0', 0, 0}
end

local avail, resv
local h = redis.call('HMGET', bucketKey, 'avail', 'resv')
if h[1] == false then
  -- The bucket was evicted while reservations survived. Reclaiming into a
  -- bucket that does not exist would resurrect it at an arbitrary level, so the
  -- records are dropped and counted instead: losing the reclaim is safe (the
  -- fresh bucket starts full), inventing capacity is not.
  local dropped = 0
  for i = 1, #stale do
    redis.call('HDEL', resvKey, stale[i])
    redis.call('ZREM', resvIdxKey, stale[i])
    dropped = dropped + 1
  end
  local left = redis.call('ZCOUNT', resvIdxKey, '-inf', fmt(nowUs))
  return {dropped, '0', '0', left, 1}
end
avail = tonumber(h[1])
resv = tonumber(h[2]) or 0

local reclaimed, n = 0, 0
for i = 1, #stale do
  local id = stale[i]
  local rec = redis.call('HGET', resvKey, id)
  if rec then
    local held = tonumber(string.match(rec, '^(-?%d+)'))
    if held then
      avail = avail + held
      resv = resv - held
      reclaimed = reclaimed + held
    end
    redis.call('HDEL', resvKey, id)
  end
  redis.call('ZREM', resvIdxKey, id)
  n = n + 1
end

if avail > cap then avail = cap end
if resv < 0 then resv = 0 end

redis.call('HSET', bucketKey, 'avail', fmt(avail), 'resv', fmt(resv))
redis.call('HINCRBY', bucketKey, 'n_swept', n)
redis.call('HINCRBY', bucketKey, 'tok_swept', math.floor(reclaimed / windowUs))
redis.call('PEXPIRE', bucketKey, fmt(keyTtlMs))
if redis.call('EXISTS', resvKey) == 1 then
  redis.call('PEXPIRE', resvKey, fmt(keyTtlMs))
  redis.call('PEXPIRE', resvIdxKey, fmt(keyTtlMs))
end

-- The remaining count tells the caller whether to loop again. Reporting it lets
-- the sweeper drain a backlog without either stalling the server in one call or
-- guessing at how many rounds to run.
local remaining = redis.call('ZCOUNT', resvIdxKey, '-inf', fmt(nowUs))
return {n, fmt(avail), fmt(reclaimed), remaining, 0}
