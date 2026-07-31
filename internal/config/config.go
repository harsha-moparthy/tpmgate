// Package config loads and validates the limiter's configuration.
//
// The design commitment here is that every error a configuration can contain is
// caught at load time, names the exact path that is wrong, and says what a valid
// value looks like. A rate limiter that starts with a subtly bad config does not
// crash — it silently enforces the wrong thing, which is worse, because the
// symptom appears weeks later as an unexplained cost overrun or a customer
// complaining about throttling they should not have hit.
//
// Two categories of validation are worth calling out because they are not
// boilerplate:
//
//  1. ARITHMETIC FEASIBILITY. Redis embeds Lua 5.1, whose only numeric type is a
//     double, so the enforcement scripts are exact only below 2^53. A limit large
//     enough to breach that boundary is rejected here rather than producing
//     accounting that is quietly off by a token or two under load. See
//     limiter.Limit.Validate, which this package calls for every configured tier.
//
//  2. RELATIONSHIPS BETWEEN DURATIONS. The hold TTL must exceed the longest
//     request, or the sweep reclaims reservations whose requests are still
//     generating — making the sweep itself a source of over-admission. The idle
//     key TTL must exceed the hold TTL, or a tenant's bucket can expire while a
//     reservation against it is outstanding. Neither is checkable by looking at a
//     single field, which is exactly why they are so easy to get wrong.
//
// JSON rather than YAML, and no parser dependency: the config surface is small,
// JSON is in the standard library, and a YAML parser is a dependency in the boot
// path of a process that sits in front of every request. The cost is no comments
// in the config file, which is a real loss and is why cmd/tpmgate can print a
// fully-annotated example.
package config

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"strings"
	"time"

	"github.com/harsha-moparthy/tpmgate/internal/limiter"
)

// Duration wraps time.Duration so it can be written as "60s" in JSON.
//
// Without this, a duration field is an int64 count of nanoseconds, and a config
// author writing `"window": 60` means one minute but gets 60 nanoseconds — a
// limiter whose window is effectively instantaneous, which admits almost nothing
// and gives no clue why. The string form makes the unit impossible to omit.
type Duration time.Duration

// UnmarshalJSON accepts a duration string such as "1m30s".
//
// A bare number is rejected rather than interpreted. Accepting it would require
// guessing a unit, and every possible guess is wrong for some author.
func (d *Duration) UnmarshalJSON(b []byte) error {
	var s string
	if err := json.Unmarshal(b, &s); err != nil {
		var n float64
		if jerr := json.Unmarshal(b, &n); jerr == nil {
			return fmt.Errorf("duration must be a string with a unit such as \"60s\" or \"1m\", got the bare number %v", n)
		}
		return fmt.Errorf("duration must be a string such as \"60s\": %w", err)
	}
	parsed, err := time.ParseDuration(s)
	if err != nil {
		return fmt.Errorf("duration %q is not valid (want a form like \"500ms\", \"60s\", \"1m30s\"): %w", s, err)
	}
	*d = Duration(parsed)
	return nil
}

// MarshalJSON writes the duration as a string.
func (d Duration) MarshalJSON() ([]byte, error) {
	return json.Marshal(time.Duration(d).String())
}

// Std returns the standard library duration.
func (d Duration) Std() time.Duration { return time.Duration(d) }

// Tier is a named limit that tenants are assigned to.
//
// Limits are tiers rather than per-tenant values because that is how they are
// actually sold and operated: a handful of plans, many tenants. Storing a limit
// per tenant would mean a config file that grows with the customer base and a
// deploy for every signup.
type Tier struct {
	Name string `json:"name"`

	// TokensPerWindow is the sustained allowance.
	TokensPerWindow int64 `json:"tokens_per_window"`

	// Window is the period the allowance is quoted over. One minute is the
	// industry convention (TPM); the code does not assume it.
	Window Duration `json:"window"`

	// Burst is the bucket capacity in tokens. Zero means "same as
	// TokensPerWindow", the standard token-bucket behaviour: a tenant idle for a
	// full window may spend a window's worth at once.
	Burst int64 `json:"burst,omitempty"`

	// Weight is this tier's share of the waiting room relative to others. A tier
	// with weight 2 gets roughly twice the dequeue rate of a tier with weight 1
	// when both are backlogged. Zero means 1.
	Weight int64 `json:"weight,omitempty"`

	// MaxCompletionTokens caps what the estimator will assume for a request that
	// sets no max_tokens of its own. Without a cap, a tenant whose observed prior
	// has drifted high reserves enormous holds and limits themselves; with one,
	// the estimate is bounded and the true-up corrects it.
	MaxCompletionTokens int64 `json:"max_completion_tokens,omitempty"`
}

// Limit converts a tier to the limiter's type.
func (t Tier) Limit() limiter.Limit {
	return limiter.Limit{
		TokensPerWindow: t.TokensPerWindow,
		Window:          t.Window.Std(),
		Burst:           t.Burst,
	}
}

// EffectiveWeight returns the tier's queue weight, defaulting to 1.
func (t Tier) EffectiveWeight() int64 {
	if t.Weight <= 0 {
		return 1
	}
	return t.Weight
}

// TenantConfig assigns a tenant to a tier.
type TenantConfig struct {
	// ID is the tenant identifier as it arrives in requests.
	ID string `json:"id"`

	// Tier names the tier this tenant is on.
	Tier string `json:"tier"`

	// APIKeyEnv is the NAME of an environment variable holding this tenant's API
	// key — never the key itself. A config file containing credentials gets
	// committed to a repository eventually; a config file containing the names of
	// environment variables does not leak anything when it does.
	APIKeyEnv string `json:"api_key_env,omitempty"`
}

// RedisConfig configures the connection to Redis.
type RedisConfig struct {
	Addr string `json:"addr"`

	// Username and PasswordEnv follow the same rule as tenant keys: the config
	// holds the NAME of the environment variable, not the secret.
	Username    string `json:"username,omitempty"`
	PasswordEnv string `json:"password_env,omitempty"`

	DB int `json:"db,omitempty"`

	// PoolSize caps concurrent connections. Without a cap, a traffic spike opens
	// a connection per in-flight request and the limiter's own resource use
	// becomes the outage.
	PoolSize int `json:"pool_size,omitempty"`

	DialTimeout Duration `json:"dial_timeout,omitempty"`

	// OpTimeout bounds one command. It is the most consequential timeout in the
	// file: it is how long a request will wait on the limiter before the
	// fail-open/fail-closed policy applies, so it must be small relative to the
	// request deadline or a Redis stall becomes a client-visible stall.
	OpTimeout Duration `json:"op_timeout,omitempty"`

	// MaxLifetime recycles connections. Its purpose is topology change, not leak
	// defence: a connection to a node that has been demoted behind a virtual IP
	// stays established indefinitely, and a bounded lifetime is what eventually
	// moves traffic to the current primary.
	MaxLifetime Duration `json:"max_lifetime,omitempty"`
}

// LimiterConfig configures enforcement.
type LimiterConfig struct {
	KeyPrefix string `json:"key_prefix,omitempty"`

	// HoldTTL is how long a reservation may go unsettled before the sweep
	// reclaims it. It MUST exceed MaxRequestDuration; see the package doc.
	HoldTTL Duration `json:"hold_ttl,omitempty"`

	// MaxRequestDuration is the server's request deadline, recorded here so
	// HoldTTL can be validated against it rather than trusted to a comment.
	MaxRequestDuration Duration `json:"max_request_duration,omitempty"`

	LazySweepMax int      `json:"lazy_sweep_max,omitempty"`
	IdleKeyTTL   Duration `json:"idle_key_ttl,omitempty"`

	// OnRedisError is "fail_open" or "fail_closed". There is deliberately no
	// default: both are dangerous in different circumstances, so a config that
	// does not state one is rejected. See limiter's package doc.
	OnRedisError string `json:"on_redis_error"`

	// SweepInterval is the background sweeper's cadence. Zero disables the
	// background sweeper, leaving only the bounded lazy sweep on the admission
	// path — which is self-healing but drains a large backlog slowly.
	SweepInterval Duration `json:"sweep_interval,omitempty"`
}

// QueueConfig configures the waiting room.
type QueueConfig struct {
	// Enabled turns queueing on. When off, a request that does not fit is
	// rejected immediately.
	Enabled bool `json:"enabled"`

	// MaxDepth and MaxDepthPerTenant bound the waiting room. Both are required
	// when queueing is on: an unbounded queue converts a rate-limit rejection into
	// an out-of-memory kill, and an unbounded per-tenant depth lets one tenant
	// occupy every slot.
	MaxDepth          int `json:"max_depth,omitempty"`
	MaxDepthPerTenant int `json:"max_depth_per_tenant,omitempty"`

	// MaxWait is how long a request may wait before being rejected. It must be
	// shorter than the client's own timeout, or the client gives up first and the
	// slot was held for nothing.
	MaxWait Duration `json:"max_wait,omitempty"`
}

// ServerConfig configures the HTTP surface.
type ServerConfig struct {
	Addr string `json:"addr"`

	// UpstreamURL is where admitted requests are proxied. Empty means the server
	// runs in decision-only mode, answering with the admission verdict and no
	// upstream call — which is how the limiter is used as a sidecar or tested in
	// isolation.
	UpstreamURL string `json:"upstream_url,omitempty"`

	ReadHeaderTimeout Duration `json:"read_header_timeout,omitempty"`
	WriteTimeout      Duration `json:"write_timeout,omitempty"`
	IdleTimeout       Duration `json:"idle_timeout,omitempty"`

	// ShutdownGrace is how long in-flight requests get to finish on shutdown.
	// It matters more here than in a typical service: a request killed
	// mid-generation leaves its reservation unsettled, so too short a grace turns
	// every deploy into a burst of holds waiting on the sweep.
	ShutdownGrace Duration `json:"shutdown_grace,omitempty"`

	// OperatorTokenEnv names the environment variable holding the token that
	// guards the metrics and admin endpoints.
	//
	// The metrics endpoint carries per-tenant token volume and headroom — one
	// customer's commercial data. Prometheus endpoints are conventionally left
	// open because they conventionally carry nothing sensitive; this one does.
	OperatorTokenEnv string `json:"operator_token_env,omitempty"`

	// LedgerPath is where decision and settlement rows are written. Empty
	// disables the ledger, which is the right default for production (the log is
	// a measurement artifact, not an operational requirement) and wrong for a
	// benchmark run, where it is the ground truth.
	LedgerPath string `json:"ledger_path,omitempty"`
}

// Config is the whole configuration.
type Config struct {
	Redis   RedisConfig    `json:"redis"`
	Limiter LimiterConfig  `json:"limiter"`
	Queue   QueueConfig    `json:"queue"`
	Server  ServerConfig   `json:"server"`
	Tiers   []Tier         `json:"tiers"`
	Tenants []TenantConfig `json:"tenants"`

	// DefaultTier is applied to a tenant with no explicit assignment. Empty means
	// an unknown tenant is rejected, which is the safe default: silently granting
	// an unrecognised tenant some limit is how an unauthenticated caller ends up
	// with capacity.
	DefaultTier string `json:"default_tier,omitempty"`
}

// Load reads and validates a config file.
func Load(path string) (*Config, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("config: read %s: %w", path, err)
	}
	return Parse(b)
}

// Parse decodes and validates a config document.
func Parse(b []byte) (*Config, error) {
	var c Config
	dec := json.NewDecoder(strings.NewReader(string(b)))
	// Unknown fields are an error, not a warning.
	//
	// A typo'd key is otherwise silently ignored, and the operator believes they
	// configured something they did not. The canonical version of this is
	// `"on_redis_errors"` with a trailing s: the limiter falls back to whatever
	// the unset behaviour is, and the deployment believes it chose a policy. That
	// is precisely the class of failure this package exists to prevent, so a
	// misspelled key must fail the boot.
	dec.DisallowUnknownFields()
	if err := dec.Decode(&c); err != nil {
		return nil, fmt.Errorf("config: %w", err)
	}
	c.applyDefaults()
	if err := c.Validate(); err != nil {
		return nil, err
	}
	return &c, nil
}

// applyDefaults fills values that have a defensible default. Anything whose
// default would be a policy choice is deliberately left empty so Validate can
// reject it.
func (c *Config) applyDefaults() {
	if c.Redis.Addr == "" {
		c.Redis.Addr = "127.0.0.1:6379"
	}
	if c.Redis.PoolSize == 0 {
		c.Redis.PoolSize = 32
	}
	if c.Redis.DialTimeout == 0 {
		c.Redis.DialTimeout = Duration(2 * time.Second)
	}
	if c.Redis.OpTimeout == 0 {
		c.Redis.OpTimeout = Duration(500 * time.Millisecond)
	}
	if c.Redis.MaxLifetime == 0 {
		c.Redis.MaxLifetime = Duration(30 * time.Minute)
	}
	if c.Limiter.KeyPrefix == "" {
		c.Limiter.KeyPrefix = limiter.DefaultKeyPrefix
	}
	if c.Limiter.MaxRequestDuration == 0 {
		c.Limiter.MaxRequestDuration = Duration(2 * time.Minute)
	}
	if c.Limiter.HoldTTL == 0 {
		// Comfortably above the default request duration, so the relationship
		// Validate enforces holds for the default pairing.
		c.Limiter.HoldTTL = Duration(5 * time.Minute)
	}
	if c.Limiter.LazySweepMax == 0 {
		c.Limiter.LazySweepMax = limiter.DefaultLazySweepMax
	}
	if c.Limiter.IdleKeyTTL == 0 {
		c.Limiter.IdleKeyTTL = Duration(limiter.DefaultIdleKeyTTL)
	}
	if c.Limiter.SweepInterval == 0 {
		c.Limiter.SweepInterval = Duration(5 * time.Second)
	}
	if c.Server.Addr == "" {
		c.Server.Addr = "127.0.0.1:8080"
	}
	if c.Server.ReadHeaderTimeout == 0 {
		c.Server.ReadHeaderTimeout = Duration(10 * time.Second)
	}
	if c.Server.IdleTimeout == 0 {
		c.Server.IdleTimeout = Duration(90 * time.Second)
	}
	if c.Server.ShutdownGrace == 0 {
		c.Server.ShutdownGrace = Duration(20 * time.Second)
	}
	if c.Queue.Enabled {
		if c.Queue.MaxDepth == 0 {
			c.Queue.MaxDepth = 1024
		}
		if c.Queue.MaxDepthPerTenant == 0 {
			c.Queue.MaxDepthPerTenant = 128
		}
		if c.Queue.MaxWait == 0 {
			c.Queue.MaxWait = Duration(10 * time.Second)
		}
	}
	for i := range c.Tiers {
		if c.Tiers[i].Window == 0 {
			c.Tiers[i].Window = Duration(time.Minute)
		}
		if c.Tiers[i].Weight == 0 {
			c.Tiers[i].Weight = 1
		}
	}
}

// Validate checks the whole document, naming the offending path in every error.
func (c *Config) Validate() error {
	var problems []string
	add := func(format string, args ...any) {
		problems = append(problems, fmt.Sprintf(format, args...))
	}

	if c.Redis.Addr == "" {
		add("redis.addr must be set")
	}
	if c.Redis.PoolSize <= 0 {
		add("redis.pool_size must be positive, got %d", c.Redis.PoolSize)
	}
	if c.Redis.OpTimeout <= 0 {
		add("redis.op_timeout must be positive")
	}
	if c.Redis.DB < 0 {
		add("redis.db must not be negative, got %d", c.Redis.DB)
	}

	// The timeout relationship that turns a Redis stall into a client stall.
	if c.Redis.OpTimeout.Std() >= c.Limiter.MaxRequestDuration.Std() {
		add("redis.op_timeout (%s) must be well below limiter.max_request_duration (%s), or a Redis stall becomes a client-visible stall rather than a policy decision",
			c.Redis.OpTimeout.Std(), c.Limiter.MaxRequestDuration.Std())
	}

	policy, err := limiter.ParseErrorPolicy(c.Limiter.OnRedisError)
	if err != nil {
		add("limiter.on_redis_error: %v", err)
	}

	lc := limiter.Config{
		KeyPrefix:          c.Limiter.KeyPrefix,
		HoldTTL:            c.Limiter.HoldTTL.Std(),
		MaxRequestDuration: c.Limiter.MaxRequestDuration.Std(),
		LazySweepMax:       c.Limiter.LazySweepMax,
		IdleKeyTTL:         c.Limiter.IdleKeyTTL.Std(),
		OnRedisError:       policy,
	}
	if err := lc.Validate(); err != nil {
		// The limiter's own validation already explains the duration
		// relationships; surface it verbatim rather than paraphrasing, so there is
		// one authoritative wording per rule.
		add("limiter: %v", err)
	}

	if len(c.Tiers) == 0 {
		add("tiers must contain at least one tier")
	}
	seenTier := make(map[string]bool, len(c.Tiers))
	for i, t := range c.Tiers {
		path := fmt.Sprintf("tiers[%d]", i)
		if t.Name == "" {
			add("%s.name must be set", path)
		}
		if seenTier[t.Name] {
			add("%s.name %q is defined more than once", path, t.Name)
		}
		seenTier[t.Name] = true

		// Delegate the arithmetic feasibility check, including the 2^53 boundary.
		if err := t.Limit().Validate(); err != nil {
			add("%s (%q): %v", path, t.Name, err)
		}
		if t.Weight < 0 {
			add("%s.weight must not be negative, got %d", path, t.Weight)
		}
		if t.MaxCompletionTokens < 0 {
			add("%s.max_completion_tokens must not be negative, got %d", path, t.MaxCompletionTokens)
		}
		if t.MaxCompletionTokens > 0 && t.MaxCompletionTokens > t.Limit().Capacity() {
			add("%s.max_completion_tokens (%d) exceeds the tier's capacity (%d), so a request using the full assumed completion could never be admitted",
				path, t.MaxCompletionTokens, t.Limit().Capacity())
		}
	}

	seenTenant := make(map[string]bool, len(c.Tenants))
	for i, tn := range c.Tenants {
		path := fmt.Sprintf("tenants[%d]", i)
		if tn.ID == "" {
			add("%s.id must be set", path)
		}
		if seenTenant[tn.ID] {
			add("%s.id %q is defined more than once", path, tn.ID)
		}
		seenTenant[tn.ID] = true
		if tn.Tier == "" {
			add("%s.tier must be set", path)
		} else if !seenTier[tn.Tier] {
			add("%s.tier %q does not name a defined tier", path, tn.Tier)
		}
	}

	if c.DefaultTier != "" && !seenTier[c.DefaultTier] {
		add("default_tier %q does not name a defined tier", c.DefaultTier)
	}

	if c.Queue.Enabled {
		if c.Queue.MaxDepth <= 0 {
			add("queue.max_depth must be positive when the queue is enabled; an unbounded waiting room turns a rate-limit rejection into an out-of-memory kill")
		}
		if c.Queue.MaxDepthPerTenant <= 0 {
			add("queue.max_depth_per_tenant must be positive when the queue is enabled, or one tenant can occupy every slot")
		}
		if c.Queue.MaxDepthPerTenant > c.Queue.MaxDepth {
			add("queue.max_depth_per_tenant (%d) exceeds queue.max_depth (%d), so the per-tenant bound can never bind",
				c.Queue.MaxDepthPerTenant, c.Queue.MaxDepth)
		}
		if c.Queue.MaxWait <= 0 {
			add("queue.max_wait must be positive when the queue is enabled")
		}
		if c.Queue.MaxWait.Std() >= c.Limiter.MaxRequestDuration.Std() {
			add("queue.max_wait (%s) must be below limiter.max_request_duration (%s), or a request can spend its whole deadline waiting and never run",
				c.Queue.MaxWait.Std(), c.Limiter.MaxRequestDuration.Std())
		}
	}

	if c.Server.Addr == "" {
		add("server.addr must be set")
	}
	if c.Server.UpstreamURL != "" && !strings.HasPrefix(c.Server.UpstreamURL, "http://") && !strings.HasPrefix(c.Server.UpstreamURL, "https://") {
		add("server.upstream_url %q must start with http:// or https://", c.Server.UpstreamURL)
	}

	if len(problems) > 0 {
		return fmt.Errorf("config: %d problem(s):\n  - %s", len(problems), strings.Join(problems, "\n  - "))
	}
	return nil
}

// Tier returns the tier a tenant belongs to.
//
// An unknown tenant with no default tier is an error rather than a permissive
// fallback. Granting an unrecognised tenant some limit is how an unauthenticated
// caller ends up with capacity, and "no tier configured" is a config bug the
// operator should see rather than a runtime condition to paper over.
func (c *Config) Tier(tenant string) (Tier, error) {
	name := ""
	for _, tn := range c.Tenants {
		if tn.ID == tenant {
			name = tn.Tier
			break
		}
	}
	if name == "" {
		name = c.DefaultTier
	}
	if name == "" {
		return Tier{}, fmt.Errorf("config: tenant %q is not assigned to a tier and no default_tier is configured", tenant)
	}
	for _, t := range c.Tiers {
		if t.Name == name {
			return t, nil
		}
	}
	return Tier{}, fmt.Errorf("config: tier %q is not defined", name)
}

// TenantIDs returns every configured tenant, for pre-registering bounded metric
// label values. Tenant identifiers arrive in requests and a Prometheus label is a
// permanently retained series, so the metrics layer collapses anything not on this
// list to "unknown".
func (c *Config) TenantIDs() []string {
	out := make([]string, 0, len(c.Tenants))
	for _, tn := range c.Tenants {
		out = append(out, tn.ID)
	}
	return out
}

// LimiterConfig converts to the limiter's config type.
func (c *Config) LimiterConfig() (limiter.Config, error) {
	policy, err := limiter.ParseErrorPolicy(c.Limiter.OnRedisError)
	if err != nil {
		return limiter.Config{}, err
	}
	return limiter.Config{
		KeyPrefix:          c.Limiter.KeyPrefix,
		HoldTTL:            c.Limiter.HoldTTL.Std(),
		MaxRequestDuration: c.Limiter.MaxRequestDuration.Std(),
		LazySweepMax:       c.Limiter.LazySweepMax,
		IdleKeyTTL:         c.Limiter.IdleKeyTTL.Std(),
		OnRedisError:       policy,
	}, nil
}

// Secret reads a secret from the environment variable named by envVar.
//
// It exists so that no call site is tempted to read a secret straight from a
// config field: the config holds the NAME of the variable, and this is the one
// function that resolves it. A missing variable is an error rather than an empty
// string, because an empty password silently becomes "no authentication".
func Secret(envVar string) (string, error) {
	if envVar == "" {
		return "", nil
	}
	v, ok := os.LookupEnv(envVar)
	if !ok {
		return "", fmt.Errorf("config: environment variable %s is named in the config but not set", envVar)
	}
	if v == "" {
		return "", fmt.Errorf("config: environment variable %s is set but empty, which would silently disable authentication", envVar)
	}
	return v, nil
}

// ErrNoUpstream is returned when a proxying path is used in decision-only mode.
var ErrNoUpstream = errors.New("config: no upstream_url configured (the server is in decision-only mode)")
