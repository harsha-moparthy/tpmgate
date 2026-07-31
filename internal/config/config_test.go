package config

import (
	"strings"
	"testing"
	"time"

	"github.com/harsha-moparthy/tpmgate/internal/limiter"
)

// minimal is a config that loads cleanly, so each test can state only the mutation
// it cares about rather than restating a whole valid document.
const minimal = `{
  "redis": {"addr": "127.0.0.1:6379"},
  "limiter": {"on_redis_error": "fail_closed"},
  "server": {"addr": "127.0.0.1:8080"},
  "tiers": [{"name": "free", "tokens_per_window": 10000, "window": "60s"}],
  "tenants": [{"id": "acme", "tier": "free"}]
}`

func TestMinimalConfigLoads(t *testing.T) {
	c, err := Parse([]byte(minimal))
	if err != nil {
		t.Fatalf("the minimal config did not load: %v", err)
	}
	if len(c.Tiers) != 1 || c.Tiers[0].Name != "free" {
		t.Errorf("tiers = %+v", c.Tiers)
	}
	tier, err := c.Tier("acme")
	if err != nil {
		t.Fatalf("Tier(acme): %v", err)
	}
	if tier.TokensPerWindow != 10000 {
		t.Errorf("tokens per window = %d, want 10000", tier.TokensPerWindow)
	}
	if tier.Window.Std() != time.Minute {
		t.Errorf("window = %s, want 1m", tier.Window.Std())
	}
}

// TestMissingErrorPolicyIsRejected is the config-level statement of a design
// commitment: fail-open and fail-closed are both dangerous in different
// circumstances, so there is no safe default and a config that omits the choice
// must not boot.
func TestMissingErrorPolicyIsRejected(t *testing.T) {
	doc := `{
	  "limiter": {},
	  "tiers": [{"name": "free", "tokens_per_window": 1000, "window": "60s"}]
	}`
	_, err := Parse([]byte(doc))
	if err == nil {
		t.Fatal("a config with no on_redis_error policy loaded; it must be rejected because neither default is safe")
	}
	if !strings.Contains(err.Error(), "on_redis_error") {
		t.Errorf("the error does not name the offending field: %v", err)
	}
}

// TestUnknownFieldIsRejected closes the typo hole.
//
// The canonical failure is `on_redis_errors` with a trailing s: silently ignored,
// the limiter falls back to whatever unset does, and the deployment believes it
// chose a policy. A rate limiter that starts with a subtly wrong config does not
// crash — it enforces the wrong thing for weeks.
func TestUnknownFieldIsRejected(t *testing.T) {
	doc := `{
	  "limiter": {"on_redis_error": "fail_closed", "on_redis_errors": "fail_open"},
	  "tiers": [{"name": "free", "tokens_per_window": 1000, "window": "60s"}]
	}`
	_, err := Parse([]byte(doc))
	if err == nil {
		t.Fatal("a misspelled config key was silently ignored; it must fail the boot")
	}
}

// TestBareNumberDurationIsRejected covers the unit trap.
//
// `"window": 60` means one minute to the author and 60 nanoseconds to a naive
// parser — a limiter whose window is effectively instantaneous, which admits almost
// nothing and gives no clue why. Guessing a unit is wrong for someone, so the
// parser refuses.
func TestBareNumberDurationIsRejected(t *testing.T) {
	doc := `{
	  "limiter": {"on_redis_error": "fail_closed"},
	  "tiers": [{"name": "free", "tokens_per_window": 1000, "window": 60}]
	}`
	_, err := Parse([]byte(doc))
	if err == nil {
		t.Fatal("a bare-number duration was accepted; the unit must be explicit")
	}
	if !strings.Contains(err.Error(), "unit") {
		t.Errorf("the error does not explain that a unit is required: %v", err)
	}
}

// TestDurationRoundTrips checks the string form both ways.
func TestDurationRoundTrips(t *testing.T) {
	for _, s := range []string{"500ms", "60s", "1m30s", "2h"} {
		var d Duration
		if err := d.UnmarshalJSON([]byte(`"` + s + `"`)); err != nil {
			t.Fatalf("unmarshal %q: %v", s, err)
		}
		want, _ := time.ParseDuration(s)
		if d.Std() != want {
			t.Errorf("%q parsed as %s, want %s", s, d.Std(), want)
		}
		b, err := d.MarshalJSON()
		if err != nil {
			t.Fatalf("marshal %q: %v", s, err)
		}
		var back Duration
		if err := back.UnmarshalJSON(b); err != nil {
			t.Fatalf("re-unmarshal %s: %v", b, err)
		}
		if back != d {
			t.Errorf("%q did not round-trip: %s vs %s", s, back.Std(), d.Std())
		}
	}
}

// TestHoldTTLMustExceedRequestDuration is the duration relationship that makes the
// sweep safe.
//
// If the hold TTL is shorter than the longest request, the sweep reclaims holds
// whose requests are still generating tokens — so the sweep itself becomes a source
// of over-admission. It is not checkable by looking at one field, which is exactly
// why it is easy to get wrong.
func TestHoldTTLMustExceedRequestDuration(t *testing.T) {
	doc := `{
	  "limiter": {
	    "on_redis_error": "fail_closed",
	    "hold_ttl": "10s",
	    "max_request_duration": "30s"
	  },
	  "tiers": [{"name": "free", "tokens_per_window": 1000, "window": "60s"}]
	}`
	_, err := Parse([]byte(doc))
	if err == nil {
		t.Fatal("a hold TTL shorter than the request duration was accepted; the sweep would reclaim live reservations")
	}
	if !strings.Contains(err.Error(), "over-admission") {
		t.Errorf("the error does not explain the consequence: %v", err)
	}
}

// TestIdleKeyTTLMustExceedHoldTTL is the second duration relationship: a bucket
// that expires while a reservation against it is outstanding loses that request's
// accounting entirely.
func TestIdleKeyTTLMustExceedHoldTTL(t *testing.T) {
	doc := `{
	  "limiter": {
	    "on_redis_error": "fail_closed",
	    "hold_ttl": "5m",
	    "max_request_duration": "1m",
	    "idle_key_ttl": "1m"
	  },
	  "tiers": [{"name": "free", "tokens_per_window": 1000, "window": "60s"}]
	}`
	_, err := Parse([]byte(doc))
	if err == nil {
		t.Fatal("an idle key TTL below the hold TTL was accepted; a bucket could expire under a live reservation")
	}
}

// TestLimitPast2To53IsRejected is the arithmetic-feasibility check, and it is the
// one most likely to be dismissed as paranoia.
//
// Redis embeds Lua 5.1, whose only numeric type is a double. The enforcement
// scripts work in units of tokens × window-microseconds so refill is exact integer
// arithmetic, which means capacity × window must stay under 2^53. Verified against a
// real server: a value above that read back through a Lua number comes back off by
// one, with no error raised anywhere. Rejecting at load time is the difference
// between a config error and accounting that is quietly wrong under load.
func TestLimitPast2To53IsRejected(t *testing.T) {
	// 10 million tokens over an hour scales to 3.6e16, past 2^53 (~9.007e15).
	doc := `{
	  "limiter": {"on_redis_error": "fail_closed"},
	  "tiers": [{"name": "huge", "tokens_per_window": 10000000, "window": "1h"}]
	}`
	_, err := Parse([]byte(doc))
	if err == nil {
		t.Fatal("a limit past the 2^53 exactness boundary was accepted; the accounting would be silently inexact")
	}
	if !strings.Contains(err.Error(), "2^53") {
		t.Errorf("the error does not name the boundary: %v", err)
	}

	// The same token count over a one-minute window is fine, which shows the check
	// is about the product rather than about the limit alone.
	ok := `{
	  "limiter": {"on_redis_error": "fail_closed"},
	  "tiers": [{"name": "huge", "tokens_per_window": 10000000, "window": "60s"}]
	}`
	if _, err := Parse([]byte(ok)); err != nil {
		t.Errorf("the same token count over a minute window was rejected: %v", err)
	}
}

// TestTenantOnUndefinedTierIsRejected catches the config error whose runtime
// symptom would be one customer mysteriously receiving no service.
func TestTenantOnUndefinedTierIsRejected(t *testing.T) {
	doc := `{
	  "limiter": {"on_redis_error": "fail_closed"},
	  "tiers": [{"name": "free", "tokens_per_window": 1000, "window": "60s"}],
	  "tenants": [{"id": "acme", "tier": "enterprise"}]
	}`
	_, err := Parse([]byte(doc))
	if err == nil {
		t.Fatal("a tenant assigned to an undefined tier was accepted")
	}
	if !strings.Contains(err.Error(), "enterprise") {
		t.Errorf("the error does not name the missing tier: %v", err)
	}
}

// TestDuplicateNamesAreRejected covers both tiers and tenants. A duplicate is
// ambiguous rather than harmless: whichever entry the lookup happens to find first
// wins, so the effective config depends on ordering.
func TestDuplicateNamesAreRejected(t *testing.T) {
	tiers := `{
	  "limiter": {"on_redis_error": "fail_closed"},
	  "tiers": [
	    {"name": "free", "tokens_per_window": 1000, "window": "60s"},
	    {"name": "free", "tokens_per_window": 9000, "window": "60s"}
	  ]
	}`
	if _, err := Parse([]byte(tiers)); err == nil {
		t.Error("a duplicated tier name was accepted")
	}

	tenants := `{
	  "limiter": {"on_redis_error": "fail_closed"},
	  "tiers": [{"name": "free", "tokens_per_window": 1000, "window": "60s"}],
	  "tenants": [{"id": "acme", "tier": "free"}, {"id": "acme", "tier": "free"}]
	}`
	if _, err := Parse([]byte(tenants)); err == nil {
		t.Error("a duplicated tenant id was accepted")
	}
}

// TestUnknownTenantWithoutDefaultTierIsAnError is the safe-by-default choice.
//
// Granting an unrecognised tenant some limit is how an unauthenticated caller ends
// up with capacity, so the absence of a default is a rejection rather than a
// permissive fallback.
func TestUnknownTenantWithoutDefaultTierIsAnError(t *testing.T) {
	c, err := Parse([]byte(minimal))
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	if _, err := c.Tier("stranger"); err == nil {
		t.Error("an unknown tenant resolved to a tier with no default_tier configured; that would grant capacity to an unrecognised caller")
	}

	withDefault := `{
	  "limiter": {"on_redis_error": "fail_closed"},
	  "tiers": [{"name": "free", "tokens_per_window": 1000, "window": "60s"}],
	  "default_tier": "free"
	}`
	c2, err := Parse([]byte(withDefault))
	if err != nil {
		t.Fatalf("parse with default: %v", err)
	}
	tier, err := c2.Tier("stranger")
	if err != nil {
		t.Fatalf("with a default tier configured, an unknown tenant should resolve: %v", err)
	}
	if tier.Name != "free" {
		t.Errorf("resolved to tier %q, want \"free\"", tier.Name)
	}
}

// TestQueueBoundsAreRequiredWhenEnabled asserts the waiting room cannot be
// unbounded. An unbounded queue converts a rate-limit rejection into an
// out-of-memory kill.
func TestQueueBoundsAreRequiredWhenEnabled(t *testing.T) {
	// Per-tenant depth above the global depth can never bind, which is a config
	// mistake worth catching rather than silently accepting.
	doc := `{
	  "limiter": {"on_redis_error": "fail_closed", "max_request_duration": "60s"},
	  "queue": {"enabled": true, "max_depth": 10, "max_depth_per_tenant": 100, "max_wait": "5s"},
	  "tiers": [{"name": "free", "tokens_per_window": 1000, "window": "60s"}]
	}`
	if _, err := Parse([]byte(doc)); err == nil {
		t.Error("a per-tenant queue depth above the global depth was accepted; the per-tenant bound could never bind")
	}

	// A wait longer than the request deadline means the request can spend its whole
	// budget waiting and never run.
	doc2 := `{
	  "limiter": {"on_redis_error": "fail_closed", "max_request_duration": "10s", "hold_ttl": "5m"},
	  "queue": {"enabled": true, "max_depth": 100, "max_depth_per_tenant": 10, "max_wait": "30s"},
	  "tiers": [{"name": "free", "tokens_per_window": 1000, "window": "60s"}]
	}`
	if _, err := Parse([]byte(doc2)); err == nil {
		t.Error("a queue wait exceeding the request deadline was accepted")
	}
}

// TestQueueDefaultsAreAppliedWhenEnabled checks the defaults are bounded rather
// than zero, since a zero bound would mean unbounded.
func TestQueueDefaultsAreAppliedWhenEnabled(t *testing.T) {
	doc := `{
	  "limiter": {"on_redis_error": "fail_closed"},
	  "queue": {"enabled": true},
	  "tiers": [{"name": "free", "tokens_per_window": 1000, "window": "60s"}]
	}`
	c, err := Parse([]byte(doc))
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	if c.Queue.MaxDepth <= 0 || c.Queue.MaxDepthPerTenant <= 0 || c.Queue.MaxWait <= 0 {
		t.Errorf("queue defaults left an unbounded dimension: %+v", c.Queue)
	}
}

// TestOpTimeoutMustBeBelowRequestDeadline covers the timeout relationship that
// turns a Redis stall into a client-visible stall rather than a policy decision.
func TestOpTimeoutMustBeBelowRequestDeadline(t *testing.T) {
	doc := `{
	  "redis": {"op_timeout": "90s"},
	  "limiter": {"on_redis_error": "fail_closed", "max_request_duration": "60s", "hold_ttl": "5m"},
	  "tiers": [{"name": "free", "tokens_per_window": 1000, "window": "60s"}]
	}`
	_, err := Parse([]byte(doc))
	if err == nil {
		t.Fatal("a Redis op timeout above the request deadline was accepted")
	}
}

// TestUpstreamURLSchemeIsChecked catches a config value that would fail on every
// request rather than at boot.
func TestUpstreamURLSchemeIsChecked(t *testing.T) {
	doc := `{
	  "limiter": {"on_redis_error": "fail_closed"},
	  "server": {"upstream_url": "localhost:9000"},
	  "tiers": [{"name": "free", "tokens_per_window": 1000, "window": "60s"}]
	}`
	if _, err := Parse([]byte(doc)); err == nil {
		t.Error("an upstream URL with no scheme was accepted")
	}
}

// TestValidationReportsEveryProblemAtOnce is an ergonomic property worth pinning.
//
// A validator that stops at the first error makes fixing a broken config an
// N-round trip. Reporting all of them means one edit pass.
func TestValidationReportsEveryProblemAtOnce(t *testing.T) {
	doc := `{
	  "redis": {"pool_size": -1},
	  "limiter": {"on_redis_error": "nonsense"},
	  "server": {"upstream_url": "ftp://x"},
	  "tiers": [{"name": "", "tokens_per_window": -5, "window": "60s"}]
	}`
	_, err := Parse([]byte(doc))
	if err == nil {
		t.Fatal("a config with four independent problems loaded")
	}
	msg := err.Error()
	for _, want := range []string{"pool_size", "on_redis_error", "upstream_url", "name"} {
		if !strings.Contains(msg, want) {
			t.Errorf("the error does not mention %q; every problem should be reported in one pass:\n%s", want, msg)
		}
	}
}

// TestErrorPolicyParsing covers the accepted spellings and the rejections.
func TestErrorPolicyParsing(t *testing.T) {
	for _, s := range []string{"fail_open", "fail-open", "open", "FAIL_OPEN"} {
		p, err := limiter.ParseErrorPolicy(s)
		if err != nil || p != limiter.PolicyFailOpen {
			t.Errorf("ParseErrorPolicy(%q) = %v, %v; want fail-open", s, p, err)
		}
	}
	for _, s := range []string{"fail_closed", "fail-closed", "closed"} {
		p, err := limiter.ParseErrorPolicy(s)
		if err != nil || p != limiter.PolicyFailClosed {
			t.Errorf("ParseErrorPolicy(%q) = %v, %v; want fail-closed", s, p, err)
		}
	}
	for _, s := range []string{"", "maybe", "fail"} {
		if _, err := limiter.ParseErrorPolicy(s); err == nil {
			t.Errorf("ParseErrorPolicy(%q) accepted an unknown policy", s)
		}
	}
}

// TestSecretComesFromTheEnvironmentNotTheConfig pins the credential-handling rule.
//
// The config holds the NAME of an environment variable, never the secret, because a
// config file containing credentials gets committed eventually. An empty variable is
// an error rather than an empty string: an empty password silently becomes "no
// authentication".
func TestSecretComesFromTheEnvironmentNotTheConfig(t *testing.T) {
	if v, err := Secret(""); err != nil || v != "" {
		t.Errorf("Secret(\"\") = %q, %v; an unset name should yield no secret and no error", v, err)
	}
	if _, err := Secret("TPMGATE_TEST_DEFINITELY_UNSET_VAR"); err == nil {
		t.Error("a config naming an unset environment variable was accepted; it must be an error")
	}
	t.Setenv("TPMGATE_TEST_EMPTY", "")
	if _, err := Secret("TPMGATE_TEST_EMPTY"); err == nil {
		t.Error("an empty environment variable was accepted; it would silently disable authentication")
	}
	t.Setenv("TPMGATE_TEST_SECRET", "s3cret")
	v, err := Secret("TPMGATE_TEST_SECRET")
	if err != nil || v != "s3cret" {
		t.Errorf("Secret = %q, %v; want the variable's value", v, err)
	}
}

// TestLimiterConfigConversionPreservesEverything guards against a field being added
// to the config and forgotten in the conversion — which would silently apply a
// default instead of the operator's value.
func TestLimiterConfigConversionPreservesEverything(t *testing.T) {
	doc := `{
	  "limiter": {
	    "on_redis_error": "fail_open",
	    "key_prefix": "custom",
	    "hold_ttl": "7m",
	    "max_request_duration": "90s",
	    "lazy_sweep_max": 17,
	    "idle_key_ttl": "3h"
	  },
	  "tiers": [{"name": "free", "tokens_per_window": 1000, "window": "60s"}]
	}`
	c, err := Parse([]byte(doc))
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	lc, err := c.LimiterConfig()
	if err != nil {
		t.Fatalf("LimiterConfig: %v", err)
	}
	if lc.KeyPrefix != "custom" {
		t.Errorf("key prefix = %q", lc.KeyPrefix)
	}
	if lc.HoldTTL != 7*time.Minute {
		t.Errorf("hold TTL = %s", lc.HoldTTL)
	}
	if lc.MaxRequestDuration != 90*time.Second {
		t.Errorf("max request duration = %s", lc.MaxRequestDuration)
	}
	if lc.LazySweepMax != 17 {
		t.Errorf("lazy sweep max = %d", lc.LazySweepMax)
	}
	if lc.IdleKeyTTL != 3*time.Hour {
		t.Errorf("idle key TTL = %s", lc.IdleKeyTTL)
	}
	if lc.OnRedisError != limiter.PolicyFailOpen {
		t.Errorf("policy = %s", lc.OnRedisError)
	}
	// The converted config must itself validate, otherwise the config layer has
	// accepted something the limiter will reject at construction.
	if err := lc.Validate(); err != nil {
		t.Errorf("the converted limiter config does not validate: %v", err)
	}
}

// TestBurstDefaultsToTheRate documents the token-bucket default.
func TestBurstDefaultsToTheRate(t *testing.T) {
	c, err := Parse([]byte(minimal))
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	lim := c.Tiers[0].Limit()
	if lim.Capacity() != 10000 {
		t.Errorf("capacity = %d, want the rate 10000 when no burst is configured", lim.Capacity())
	}
}

// TestKeyPrefixRejectsBraces covers the Redis Cluster hash-tag delimiter. A brace in
// the prefix would open a second hash tag and reroute keys unpredictably.
func TestKeyPrefixRejectsBraces(t *testing.T) {
	doc := `{
	  "limiter": {"on_redis_error": "fail_closed", "key_prefix": "bad{prefix"},
	  "tiers": [{"name": "free", "tokens_per_window": 1000, "window": "60s"}]
	}`
	if _, err := Parse([]byte(doc)); err == nil {
		t.Error("a key prefix containing a brace was accepted")
	}
}

// TestTenantIDsListsConfiguredTenants supports the metrics layer's bounded label
// set: tenant identifiers arrive in requests and a Prometheus label is a
// permanently retained series, so anything not on this list is collapsed.
func TestTenantIDsListsConfiguredTenants(t *testing.T) {
	c, err := Parse([]byte(minimal))
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	ids := c.TenantIDs()
	if len(ids) != 1 || ids[0] != "acme" {
		t.Errorf("TenantIDs() = %v, want [acme]", ids)
	}
}
