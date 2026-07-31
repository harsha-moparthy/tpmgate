#!/usr/bin/env bash
# End-to-end gate: real traffic through the limiter against the mock provider, with the
# ledger reconciled against the provider's independently-written usage log.
#
# This is the check that would catch a regression the unit tests cannot: the ledger and
# the provider log are produced by different code with no shared arithmetic, so their
# agreement is evidence rather than a tautology. A unit test can only compare the
# limiter against itself.
set -euo pipefail
cd "$(dirname "$0")/.."

REDIS_PORT="${SELFCHECK_REDIS_PORT:-7642}"
GATE_PORT="${SELFCHECK_GATE_PORT:-8642}"
MOCK_PORT="${SELFCHECK_MOCK_PORT:-9642}"

REDIS_SERVER="${TPMGATE_TEST_REDIS:-$(command -v redis-server 2>/dev/null || ls /opt/homebrew/bin/redis-server 2>/dev/null || true)}"
if [[ -z "${REDIS_SERVER}" || ! -x "${REDIS_SERVER}" ]]; then
  echo "selfcheck: no redis-server found. Install Redis or set TPMGATE_TEST_REDIS." >&2
  exit 1
fi

RUNDIR="$(mktemp -d)"
PIDS=()
cleanup() {
  for pid in "${PIDS[@]:-}"; do kill "${pid}" 2>/dev/null || true; done
  for pid in "${PIDS[@]:-}"; do wait "${pid}" 2>/dev/null || true; done
  rm -rf "${RUNDIR}"
}
trap cleanup EXIT

wait_port() {
  local port="$1" name="$2"
  for _ in $(seq 1 150); do
    if (exec 3<>/dev/tcp/127.0.0.1/"${port}") 2>/dev/null; then exec 3<&- 2>/dev/null || true; return 0; fi
    sleep 0.1
  done
  echo "selfcheck: ${name} never came up on port ${port}" >&2
  return 1
}

echo "== starting redis on ${REDIS_PORT} =="
"${REDIS_SERVER}" --port "${REDIS_PORT}" --dir "${RUNDIR}" --save '' --appendonly no \
  --bind 127.0.0.1 --logfile "${RUNDIR}/redis.log" &
PIDS+=($!)
wait_port "${REDIS_PORT}" redis

echo "== starting the mock provider on ${MOCK_PORT} =="
./bin/mockllm -listen "127.0.0.1:${MOCK_PORT}" -admin "127.0.0.1:$((MOCK_PORT+1))" -log "${RUNDIR}/provider.jsonl" \
  >"${RUNDIR}/mockllm.log" 2>&1 &
PIDS+=($!)
wait_port "${MOCK_PORT}" mockllm

cat > "${RUNDIR}/config.json" <<CFG
{
  "redis": {"addr": "127.0.0.1:${REDIS_PORT}", "op_timeout": "1s"},
  "limiter": {"on_redis_error": "fail_closed", "hold_ttl": "5m", "max_request_duration": "2m"},
  "queue": {"enabled": true, "max_depth": 256, "max_depth_per_tenant": 64, "max_wait": "5s"},
  "server": {
    "addr": "127.0.0.1:${GATE_PORT}",
    "upstream_url": "http://127.0.0.1:${MOCK_PORT}",
    "ledger_path": "${RUNDIR}/ledger.jsonl"
  },
  "tiers": [
    {"name": "small", "tokens_per_window": 20000, "window": "60s", "max_completion_tokens": 512},
    {"name": "large", "tokens_per_window": 200000, "window": "60s", "weight": 4, "max_completion_tokens": 2048}
  ],
  "tenants": [
    {"id": "acme", "tier": "large"},
    {"id": "hobby", "tier": "small"}
  ],
  "default_tier": "small"
}
CFG

echo "== starting tpmgate on ${GATE_PORT} =="
./bin/tpmgate -config "${RUNDIR}/config.json" >"${RUNDIR}/tpmgate.log" 2>&1 &
GATE_PID=$!
PIDS+=("${GATE_PID}")
wait_port "${GATE_PORT}" tpmgate

echo "== driving traffic =="
ADMITTED=0; REJECTED=0; OTHER=0
for i in $(seq 1 60); do
  for tenant in acme hobby; do
    code=$(curl -sS -o /dev/null -w '%{http_code}' \
      -XPOST "localhost:${GATE_PORT}/v1/chat/completions" \
      -H "X-Tenant: ${tenant}" -H "Idempotency-Key: sc-${tenant}-${i}" \
      -H 'Content-Type: application/json' \
      -d '{"model":"mock-chat","messages":[{"role":"user","content":"selfcheck request please answer briefly"}],"max_tokens":128}' \
      || echo 000)
    case "${code}" in
      200) ADMITTED=$((ADMITTED+1)) ;;
      429|503) REJECTED=$((REJECTED+1)) ;;
      *) OTHER=$((OTHER+1)); echo "  unexpected status ${code} for ${tenant}/${i}" ;;
    esac
  done
done
echo "   admitted=${ADMITTED} rejected=${REJECTED} other=${OTHER}"

if [[ "${ADMITTED}" -eq 0 ]]; then
  echo "selfcheck FAILED: nothing was admitted, so the run proves nothing" >&2
  tail -20 "${RUNDIR}/tpmgate.log" >&2
  exit 1
fi
if [[ "${OTHER}" -ne 0 ]]; then
  echo "selfcheck FAILED: ${OTHER} requests returned an unexpected status" >&2
  tail -20 "${RUNDIR}/tpmgate.log" >&2
  exit 1
fi

echo "== checking every admitted request settled =="
for tenant in acme hobby; do
  body=$(curl -sS "localhost:${GATE_PORT}/v1/limits/${tenant}")
  outstanding=$(printf '%s' "${body}" | sed -n 's/.*"outstanding":\([0-9-]*\).*/\1/p')
  admit=$(printf '%s' "${body}" | sed -n 's/.*"Admit":\([0-9-]*\).*/\1/p')
  settle=$(printf '%s' "${body}" | sed -n 's/.*"Settle":\([0-9-]*\).*/\1/p')
  echo "   ${tenant}: admit=${admit} settle=${settle} outstanding=${outstanding}"
  if [[ "${outstanding:-1}" -ne 0 ]]; then
    echo "selfcheck FAILED: ${tenant} has ${outstanding} unsettled reservations; every admitted request must settle" >&2
    exit 1
  fi
  if [[ "${admit:-0}" -ne "${settle:-0}" ]]; then
    echo "selfcheck FAILED: ${tenant} recorded ${admit} admissions but ${settle} settlements" >&2
    exit 1
  fi
done

# Both logs are buffered for throughput, so both must be flushed before a
# reconciliation reads them. Reconciling against a partially-written log would report
# spurious "missing record" mismatches and look like an accounting bug in the limiter —
# which is exactly what happened the first time this script was run.
echo "== flushing both logs =="
curl -sS -XPOST "localhost:$((MOCK_PORT+1))/admin/flush" >/dev/null
# Stopping tpmgate flushes and fsyncs its ledger on the way out, which is also the
# shutdown path being exercised: it must drain in-flight requests and settle them before
# the process exits.
kill "${GATE_PID}" 2>/dev/null || true
for _ in $(seq 1 100); do
  kill -0 "${GATE_PID}" 2>/dev/null || break
  sleep 0.1
done

echo "== reconciling the ledger against the provider's log =="
./bin/tpmbench -mode verify-ledger \
  -ledger "${RUNDIR}/ledger.jsonl" \
  -provider "${RUNDIR}/provider.jsonl" \
  -redis "127.0.0.1:${REDIS_PORT}"

echo "selfcheck PASSED"
