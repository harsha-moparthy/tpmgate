#!/usr/bin/env bash
# Runs a command against a throwaway Redis on a given port, then tears it down.
#
# Every benchmark needs a Redis in a known-empty state. Reusing a developer's
# running instance would mean the numbers depend on whatever else is in that
# keyspace, and would risk a FLUSHALL against something that matters — so this
# starts its own, on a non-default port, with persistence off.
set -euo pipefail

PORT="${1:?usage: with-redis.sh PORT COMMAND...}"
shift

REDIS_SERVER="${TPMGATE_TEST_REDIS:-$(command -v redis-server 2>/dev/null || ls /opt/homebrew/bin/redis-server 2>/dev/null || true)}"
if [[ -z "${REDIS_SERVER}" || ! -x "${REDIS_SERVER}" ]]; then
  echo "with-redis.sh: no redis-server found. Install Redis or set TPMGATE_TEST_REDIS." >&2
  exit 1
fi

RUNDIR="$(mktemp -d)"
cleanup() {
  if [[ -n "${REDIS_PID:-}" ]]; then
    kill "${REDIS_PID}" 2>/dev/null || true
    wait "${REDIS_PID}" 2>/dev/null || true
  fi
  rm -rf "${RUNDIR}"
}
trap cleanup EXIT

"${REDIS_SERVER}" --port "${PORT}" --dir "${RUNDIR}" --save '' --appendonly no \
  --bind 127.0.0.1 --logfile "${RUNDIR}/redis.log" &
REDIS_PID=$!

# Wait for readiness by connecting rather than sleeping a fixed duration: a fixed
# sleep is either slower than necessary or flaky on a loaded machine.
for _ in $(seq 1 100); do
  if (exec 3<>/dev/tcp/127.0.0.1/"${PORT}") 2>/dev/null; then
    exec 3<&- 2>/dev/null || true
    break
  fi
  sleep 0.1
done

"$@" -redis "127.0.0.1:${PORT}"
