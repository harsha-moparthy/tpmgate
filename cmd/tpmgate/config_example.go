package main

// exampleConfig is printed by -print-example.
//
// It carries the comments the JSON file cannot: JSON has no comment syntax, which is
// the one real cost of choosing it over YAML, and this is how that cost is paid. The
// annotations here are the ones that prevent the mistakes internal/config's validation
// exists to catch — so a reader who starts from this file does not have to discover
// them by being rejected at boot.
const exampleConfig = `{
  "_comment": "tpmgate example configuration. Delete the _comment keys before use: unknown fields are rejected at load time, deliberately, so a misspelled key fails the boot rather than being silently ignored.",

  "redis": {
    "addr": "127.0.0.1:6379",
    "_comment_password": "PasswordEnv names an ENVIRONMENT VARIABLE, never the password itself. A config file with credentials in it gets committed eventually.",
    "password_env": "",
    "db": 0,
    "pool_size": 32,
    "dial_timeout": "2s",
    "_comment_op_timeout": "The most consequential timeout here: how long a request waits on the limiter before the on_redis_error policy applies. Must be well below max_request_duration, or a Redis stall becomes a client-visible stall instead of a policy decision.",
    "op_timeout": "500ms",
    "_comment_max_lifetime": "Recycles connections. The purpose is topology change, not leak defence: a connection to a node demoted behind a virtual IP stays established forever otherwise.",
    "max_lifetime": "30m"
  },

  "limiter": {
    "key_prefix": "tpmgate",
    "_comment_policy": "REQUIRED, and there is no default. fail_open keeps serving during a Redis outage and abandons the limit while it lasts; fail_closed refuses traffic it cannot account for. Both are dangerous in different circumstances, so the choice must be explicit.",
    "on_redis_error": "fail_closed",
    "_comment_hold_ttl": "How long a reservation may go unsettled before the sweep reclaims it. MUST exceed max_request_duration: if it does not, the sweep reclaims holds whose requests are still generating tokens, making the sweep itself a source of over-admission.",
    "hold_ttl": "5m",
    "max_request_duration": "2m",
    "_comment_lazy_sweep": "How many expired reservations one admission reclaims inline. Bounded because Redis runs scripts on one thread without preemption: an unbounded inline sweep stalls every other tenant behind one crashed node.",
    "lazy_sweep_max": 8,
    "_comment_idle_ttl": "Expires an idle tenant's keys. Must exceed hold_ttl, or a bucket can expire while a reservation against it is outstanding and that request's accounting is lost.",
    "idle_key_ttl": "2h",
    "_comment_sweep": "Background sweeper cadence. Zero disables it; the bounded lazy sweep still keeps the system correct, so this only bounds recovery TIME.",
    "sweep_interval": "5s"
  },

  "queue": {
    "_comment": "The waiting room. Holds requests that do not fit yet but could shortly, so clients do not implement the waiting badly themselves.",
    "enabled": true,
    "_comment_bounds": "Both bounds are required when enabled. An unbounded queue converts a rate-limit rejection into an out-of-memory kill; an unbounded per-tenant depth lets one tenant occupy every slot.",
    "max_depth": 1024,
    "max_depth_per_tenant": 128,
    "_comment_wait": "Must be shorter than the client's own timeout, or the client gives up first and the slot was held for nothing.",
    "max_wait": "10s"
  },

  "server": {
    "addr": "127.0.0.1:8080",
    "_comment_upstream": "Where admitted requests are proxied. Empty means decision-only mode: the limiter answers with the verdict and makes no upstream call, which is how it is used as a sidecar.",
    "upstream_url": "",
    "read_header_timeout": "10s",
    "idle_timeout": "90s",
    "_comment_grace": "How long in-flight requests get on shutdown. It matters more here than usual: a request killed mid-generation leaves its reservation unsettled, so too short a grace turns every deploy into a burst of holds waiting on the sweep.",
    "shutdown_grace": "20s",
    "_comment_operator": "Names the env var holding the token that guards /metrics and the operator endpoints. Those endpoints expose per-tenant token volume and remaining headroom — one customer's commercial data. The default is open so an upgrade does not silently break existing scrapes, but any deployment reachable beyond its monitoring network should set this.",
    "operator_token_env": "",
    "_comment_ledger": "Where decision and settlement rows are written, for reconciliation. Empty disables it: the ledger is a measurement artifact, not an operational requirement.",
    "ledger_path": ""
  },

  "_comment_tiers": "Limits are tiers, not per-tenant values, because that is how they are sold and operated: a handful of plans, many tenants. A per-tenant limit means a config that grows with the customer base and a deploy for every signup.",
  "tiers": [
    {
      "name": "free",
      "tokens_per_window": 10000,
      "window": "60s",
      "_comment_burst": "Bucket capacity in tokens. Omitted means the same as the rate, the standard token-bucket behaviour: a tenant idle for a full window may spend a window's worth at once.",
      "_comment_max_completion": "Caps what the estimator assumes for a request that sets no max_tokens of its own. Without it, a tenant whose observed prior has drifted high reserves enormous holds and effectively limits themselves.",
      "max_completion_tokens": 2048
    },
    {
      "name": "pro",
      "tokens_per_window": 200000,
      "window": "60s",
      "burst": 400000,
      "_comment_weight": "Share of the waiting room relative to other tiers. Weight 4 gets roughly four times the dequeue rate of weight 1 when both are backlogged.",
      "weight": 4,
      "max_completion_tokens": 8192
    }
  ],

  "_comment_tenants": "api_key_env names an environment variable, never the key. When ANY tenant has credentials configured, the X-Tenant header is no longer accepted — otherwise a configured deployment would be bypassable by setting a header.",
  "tenants": [
    {"id": "acme", "tier": "pro", "api_key_env": "TPMGATE_KEY_ACME"},
    {"id": "hobby-user", "tier": "free", "api_key_env": "TPMGATE_KEY_HOBBY"}
  ],

  "_comment_default_tier": "Applied to a tenant with no explicit assignment. Omitting it means an unknown tenant is REJECTED, which is the safe default: silently granting an unrecognised caller some limit is how an unauthenticated client ends up with capacity.",
  "default_tier": ""
}
`

// devConfig is the zero-argument default.
//
// Deliberately fail-closed, single-tenant, and queue-enabled: a permissive zero-config
// default is the thing someone accidentally runs in production. It accepts the
// X-Tenant header because no credentials are configured, which is what makes it usable
// for a local poke without inventing keys.
const devConfig = `{
  "redis": {"addr": "127.0.0.1:6379", "op_timeout": "500ms"},
  "limiter": {"on_redis_error": "fail_closed", "hold_ttl": "5m", "max_request_duration": "2m"},
  "queue": {"enabled": true, "max_depth": 256, "max_depth_per_tenant": 32, "max_wait": "5s"},
  "server": {"addr": "127.0.0.1:8080"},
  "tiers": [{"name": "dev", "tokens_per_window": 10000, "window": "60s", "max_completion_tokens": 2048}],
  "default_tier": "dev"
}
`
