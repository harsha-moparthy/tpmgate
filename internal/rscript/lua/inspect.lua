-- inspect.lua — read a tenant's state without mutating it, refill included.
--
-- This exists so that observability does not lie in either direction.
--
-- A plain HGETALL of the bucket returns the `avail` value as of the last
-- admission, which for an idle tenant is however empty the bucket was when
-- traffic stopped. An operator reading that sees a tenant pinned at zero
-- headroom who in fact has a full bucket, and a dashboard built on it shows a
-- limiter throttling traffic it would happily admit. So the refill is applied
-- here, using the same clamped arithmetic as admit.lua.
--
-- But applying refill for a *reader* must not write it back, which is the other
-- half: if inspection persisted the refilled value it would also have to
-- advance `ts`, and then a monitoring scrape would be indistinguishable from
-- traffic. Two scrapes a second would keep advancing the timestamp in tiny
-- increments — arithmetically harmless, but it means the observability system
-- has become a participant in the thing it observes. Read-only is a property
-- worth keeping literal.
--
-- The refill logic is duplicated from admit.lua rather than shared, because Lua
-- scripts in Redis have no include mechanism. That duplication is a real hazard:
-- a change to the clamping rules in one script and not the other produces a
-- monitor that disagrees with the enforcer, which is the worst kind of
-- observability bug because it makes the enforcer look broken. TestInspect
-- MatchesAdmitRefill pins the two against each other precisely so the
-- duplication cannot drift silently.

local bucketKey  = KEYS[1]
local resvKey    = KEYS[2]
local resvIdxKey = KEYS[3]

local limit    = tonumber(ARGV[1])
local burst    = tonumber(ARGV[2])
local windowUs = tonumber(ARGV[3])

local cap = burst * windowUs
local function fmt(n) return string.format('%d', n) end

local t = redis.call('TIME')
local nowUs = tonumber(t[1]) * 1000000 + tonumber(t[2])

local exists = 1
local avail, ts, resv
local h = redis.call('HMGET', bucketKey, 'avail', 'ts', 'resv')
if h[1] == false then
  exists = 0
  avail, ts, resv = cap, nowUs, 0
else
  avail = tonumber(h[1])
  ts    = tonumber(h[2])
  resv  = tonumber(h[3]) or 0
end

-- Same clamped refill as admit.lua. See that script for why each clamp exists.
local elapsed = nowUs - ts
if elapsed < 0 then elapsed = 0 end
if avail < cap then
  local deficit = cap - avail
  local needed = math.ceil(deficit / limit)
  if elapsed > needed then elapsed = needed end
  avail = avail + limit * elapsed
  if avail > cap then avail = cap end
end

-- Counters, defaulting to zero so a caller never has to distinguish "field
-- absent" from "zero" — they mean the same thing for a monotonic counter.
local names = {
  'n_admit', 'n_reject', 'n_infeasible', 'n_duplicate', 'n_settle',
  'n_settle_unknown', 'n_settle_corrupt', 'n_swept', 'n_under', 'n_over',
  'tok_reserved', 'tok_actual', 'tok_under', 'tok_over', 'tok_swept',
}
local counters = {}
for i = 1, #names do
  local v = redis.call('HGET', bucketKey, names[i])
  counters[#counters + 1] = names[i]
  counters[#counters + 1] = v and v or '0'
end

local outstanding = redis.call('HLEN', resvKey)
local expired = redis.call('ZCOUNT', resvIdxKey, '-inf', fmt(nowUs))

return {
  exists,
  fmt(avail),
  fmt(resv),
  fmt(cap),
  fmt(nowUs),
  outstanding,
  expired,
  counters,
}
