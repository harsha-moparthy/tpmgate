#!/usr/bin/env bash
# Loads every Lua script into a throwaway Redis.
#
# SCRIPT LOAD compiles the script, so this catches a syntax error at build time
# rather than on the first admission in production — where the symptom would be
# every request failing with NOSCRIPT-adjacent noise and no obvious cause.
set -euo pipefail

cd "$(dirname "$0")/.."
PORT="${SCRIPT_CHECK_PORT:-7641}"

REDIS_SERVER="${TPMGATE_TEST_REDIS:-$(command -v redis-server 2>/dev/null || ls /opt/homebrew/bin/redis-server 2>/dev/null || true)}"
REDIS_CLI="${TPMGATE_TEST_REDIS_CLI:-$(command -v redis-cli 2>/dev/null || ls /opt/homebrew/bin/redis-cli 2>/dev/null || true)}"
if [[ -z "${REDIS_SERVER}" || -z "${REDIS_CLI}" ]]; then
  echo "check-scripts.sh: redis-server/redis-cli not found; skipping" >&2
  exit 0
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
  if "${REDIS_CLI}" -p "${PORT}" PING >/dev/null 2>&1; then break; fi
  sleep 0.1
done

fail=0
for f in internal/rscript/lua/*.lua; do
  name="$(basename "$f")"
  if sha="$("${REDIS_CLI}" -p "${PORT}" SCRIPT LOAD "$(cat "$f")" 2>&1)"; then
    case "${sha}" in
      *ERR*|*error*) echo "FAIL ${name}: ${sha}"; fail=1 ;;
      *)             echo "ok   ${name}  ${sha}" ;;
    esac
  else
    echo "FAIL ${name}: ${sha}"; fail=1
  fi
done
exit "${fail}"
