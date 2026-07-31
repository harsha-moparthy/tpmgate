#!/usr/bin/env bash
# Reproduces every number in the README into a timestamped results directory.
#
# Each mode starts from a clean Redis, so the numbers do not depend on what a previous
# mode left behind. Without that, the suite is only reproducible in the order it happens
# to be run in — which is the sort of thing that makes a benchmark irreproducible in a
# way nobody notices.
set -euo pipefail
cd "$(dirname "$0")/.."

RESULTS="${1:-results/run-$(date -u +%Y%m%d-%H%M%S)}"
PORT="${BENCH_REDIS_PORT:-7640}"
mkdir -p "${RESULTS}"

REDIS_SERVER="${TPMGATE_TEST_REDIS:-$(command -v redis-server 2>/dev/null || ls /opt/homebrew/bin/redis-server 2>/dev/null || true)}"
if [[ -z "${REDIS_SERVER}" || ! -x "${REDIS_SERVER}" ]]; then
  echo "bench-all: no redis-server found. Install Redis or set TPMGATE_TEST_REDIS." >&2
  exit 1
fi

RUNDIR="$(mktemp -d)"
cleanup() {
  [[ -n "${REDIS_PID:-}" ]] && { kill "${REDIS_PID}" 2>/dev/null || true; wait "${REDIS_PID}" 2>/dev/null || true; }
  rm -rf "${RUNDIR}"
}
trap cleanup EXIT

"${REDIS_SERVER}" --port "${PORT}" --dir "${RUNDIR}" --save '' --appendonly no \
  --bind 127.0.0.1 --logfile "${RUNDIR}/redis.log" &
REDIS_PID=$!
for _ in $(seq 1 100); do
  if (exec 3<>/dev/tcp/127.0.0.1/"${PORT}") 2>/dev/null; then exec 3<&- 2>/dev/null || true; break; fi
  sleep 0.1
done

LABEL="${BENCH_LABEL:-$(uname -m)-$(uname -s)}"
echo "== results -> ${RESULTS} (label ${LABEL}) =="

for mode in overhead contention adversarial reconcile sweep; do
  echo "== ${mode} =="
  # A clean keyspace per mode: see the header.
  "${REDIS_SERVER%-server}-cli" -p "${PORT}" FLUSHALL >/dev/null 2>&1 || true
  ./bin/tpmbench -mode "${mode}" -redis "127.0.0.1:${PORT}" \
    -out "${RESULTS}" -label "${LABEL}" -nodes 3 >/dev/null
done

echo "== done. Committed artifacts: =="
ls -1 "${RESULTS}"
