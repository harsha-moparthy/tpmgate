# Every target here runs offline with no credentials. The measurements are taken
# against a local Redis and a local mock provider, which is what makes the numbers
# in the README reproducible by a reader rather than a claim they have to trust.
#
# Redis is the one external requirement, and it is a real Redis rather than a fake:
# every property this project claims rests on Redis semantics a fake would have to
# reimplement, and would therefore be free to get wrong in the same direction as
# the code under test. The tests SKIP rather than fail when no redis-server is
# found, so a contributor without it installed does not see a red suite for an
# environment problem — and CI installs it, so the skip cannot hide a regression
# there.

GO      ?= go
GOFLAGS ?=
BIN     := bin
STAMP   := $(shell date -u +%Y%m%d-%H%M%S)
RESULTS := results/run-$(STAMP)

# Where the test harness and the benchmarks look for redis-server. Override if
# yours lives somewhere else.
REDIS_SERVER ?= $(shell command -v redis-server 2>/dev/null || \
                        ls /opt/homebrew/bin/redis-server 2>/dev/null || \
                        ls /usr/local/bin/redis-server 2>/dev/null || \
                        echo redis-server)
REDIS_CLI    ?= $(shell command -v redis-cli 2>/dev/null || \
                        ls /opt/homebrew/bin/redis-cli 2>/dev/null || \
                        echo redis-cli)

# Ports the demo stack uses.
GATE_PORT  ?= 8080
MOCK_PORT  ?= 9101
REDIS_PORT ?= 7639
BENCH_REDIS_PORT ?= 7640

export TPMGATE_TEST_REDIS = $(REDIS_SERVER)

.PHONY: all
all: lint test build

.PHONY: build
build:
	@mkdir -p $(BIN)
	$(GO) build $(GOFLAGS) -o $(BIN)/tpmgate  ./cmd/tpmgate
	$(GO) build $(GOFLAGS) -o $(BIN)/mockllm  ./cmd/mockllm
	$(GO) build $(GOFLAGS) -o $(BIN)/tpmbench ./cmd/tpmbench

.PHONY: test
test:
	$(GO) test ./... -count=1

# The race detector is not optional for this project. A distributed limiter is a
# concurrency artifact end to end: the connection pool, the waiting room, the
# per-tenant priors and the metrics registry are all touched by every in-flight
# request simultaneously, and a data race in the pool in particular would hand one
# tenant another tenant's admission decision — a bug that surfaces in production as
# a limiter that is inexplicably generous, not as a crash in CI.
.PHONY: race
race:
	$(GO) test ./... -race -count=1

.PHONY: cover
cover:
	$(GO) test ./... -coverprofile=coverage.out -covermode=atomic
	$(GO) tool cover -func=coverage.out | tail -30

.PHONY: lint
lint:
	$(GO) vet ./...
	@gofmt -l . | grep -v '^$$' && { echo "gofmt: files need formatting (run 'make fmt')"; exit 1; } || echo "gofmt: clean"

.PHONY: fmt
fmt:
	gofmt -w .

# Fuzz the RESP codec. Framing is the one place in this project where a parser bug
# silently corrupts every reply rather than failing loudly — and a reply delivered
# to the wrong caller is one tenant receiving another tenant's admission decision,
# so it gets fuzzed rather than only unit-tested.
.PHONY: fuzz
fuzz:
	$(GO) test ./internal/resp/ -run=Fuzz -fuzz=FuzzReadValue -fuzztime=30s

# --- Lua script checks ----------------------------------------------------

# Load every script into a throwaway Redis. SCRIPT LOAD compiles, so a syntax
# error in the Lua is caught here rather than on the first admission in
# production.
.PHONY: scripts
scripts:
	@./scripts/check-scripts.sh

# --- the demo stack -------------------------------------------------------

.PHONY: stack-up
stack-up: build
	@./scripts/stack.sh up

.PHONY: stack-down
stack-down:
	@./scripts/stack.sh down

.PHONY: selfcheck
selfcheck: build
	@./scripts/selfcheck.sh

# --- measurements ---------------------------------------------------------

# Reproduces every number in the README into a fresh timestamped directory.
.PHONY: bench
bench: build
	@./scripts/bench-all.sh $(RESULTS)

.PHONY: bench-overhead
bench-overhead: build
	@./scripts/with-redis.sh $(BENCH_REDIS_PORT) $(BIN)/tpmbench -mode overhead -n 20000 -c 32 -out $(RESULTS)

.PHONY: bench-contention
bench-contention: build
	@./scripts/with-redis.sh $(BENCH_REDIS_PORT) $(BIN)/tpmbench -mode contention -n 5000 -c 64 -out $(RESULTS)

.PHONY: bench-adversarial
bench-adversarial: build
	@./scripts/with-redis.sh $(BENCH_REDIS_PORT) $(BIN)/tpmbench -mode adversarial -out $(RESULTS)

.PHONY: bench-reconcile
bench-reconcile: build
	@./scripts/with-redis.sh $(BENCH_REDIS_PORT) $(BIN)/tpmbench -mode reconcile -out $(RESULTS)

.PHONY: bench-sweep
bench-sweep: build
	@./scripts/with-redis.sh $(BENCH_REDIS_PORT) $(BIN)/tpmbench -mode sweep -out $(RESULTS)

.PHONY: loadtest
loadtest:
	k6 run scripts/loadtest.js

.PHONY: clean
clean:
	rm -rf $(BIN) coverage.out run/ data/
