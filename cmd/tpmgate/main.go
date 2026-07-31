// Command tpmgate is the rate limiter: an HTTP surface that admits, queues, or
// rejects requests against per-tenant token-per-minute limits and reconciles each
// reservation against what the request actually consumed.
//
// This file is the composition root. Every dependency is constructed here and passed
// down explicitly — there is no package-level state, no init() wiring, and no
// singleton registry. That is worth the verbosity for one reason specific to this
// project: the distributed tests and the benchmark construct several complete limiters
// in one process to simulate a fleet, and any hidden global would make those instances
// share what they must not share.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"log/slog"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/harsha-moparthy/tpmgate/internal/config"
	"github.com/harsha-moparthy/tpmgate/internal/ledger"
	"github.com/harsha-moparthy/tpmgate/internal/limiter"
	"github.com/harsha-moparthy/tpmgate/internal/metrics"
	"github.com/harsha-moparthy/tpmgate/internal/priors"
	"github.com/harsha-moparthy/tpmgate/internal/resp"
	"github.com/harsha-moparthy/tpmgate/internal/rscript"
	"github.com/harsha-moparthy/tpmgate/internal/server"
	"github.com/harsha-moparthy/tpmgate/internal/wfq"
)

func main() {
	var (
		configPath   = flag.String("config", "", "path to the JSON config file")
		printExample = flag.Bool("print-example", false, "print an annotated example config and exit")
		addr         = flag.String("addr", "", "override server.addr")
		redisAddr    = flag.String("redis", "", "override redis.addr")
		logLevel     = flag.String("log-level", "info", "debug, info, warn, or error")
	)
	flag.Parse()

	if *printExample {
		fmt.Print(exampleConfig)
		return
	}

	log := newLogger(*logLevel)

	cfg, err := loadConfig(*configPath)
	if err != nil {
		// A config error is fatal and its message is the whole point: every
		// validation error names the offending path and what a valid value looks
		// like, so this is the one place a wall of text is the right output.
		log.Error("configuration is not usable", "error", err)
		os.Exit(2)
	}
	if *addr != "" {
		cfg.Server.Addr = *addr
	}
	if *redisAddr != "" {
		cfg.Redis.Addr = *redisAddr
	}

	if err := run(cfg, log); err != nil {
		log.Error("exiting", "error", err)
		os.Exit(1)
	}
}

func newLogger(level string) *slog.Logger {
	var l slog.Level
	switch level {
	case "debug":
		l = slog.LevelDebug
	case "warn":
		l = slog.LevelWarn
	case "error":
		l = slog.LevelError
	default:
		l = slog.LevelInfo
	}
	return slog.New(slog.NewJSONHandler(os.Stderr, &slog.HandlerOptions{Level: l}))
}

// loadConfig reads the config file, or builds a single-tenant development default
// when none is given.
//
// The development default exists so `tpmgate` with no arguments does something
// useful, and it is deliberately fail-closed and single-tenant: a zero-config default
// that was permissive would be the thing someone accidentally runs in production.
func loadConfig(path string) (*config.Config, error) {
	if path != "" {
		return config.Load(path)
	}
	return config.Parse([]byte(devConfig))
}

func run(cfg *config.Config, log *slog.Logger) error {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	// --- Redis ------------------------------------------------------------
	password, err := config.Secret(cfg.Redis.PasswordEnv)
	if err != nil {
		return err
	}
	pool := resp.NewPool(resp.PoolOptions{
		Addr:        cfg.Redis.Addr,
		Username:    cfg.Redis.Username,
		Password:    password,
		DB:          cfg.Redis.DB,
		Size:        cfg.Redis.PoolSize,
		DialTimeout: cfg.Redis.DialTimeout.Std(),
		OpTimeout:   cfg.Redis.OpTimeout.Std(),
		MaxLifetime: cfg.Redis.MaxLifetime.Std(),
	})
	defer pool.Close()

	loader, err := rscript.NewLoader(pool)
	if err != nil {
		return err
	}

	// Load the scripts at startup, but do NOT make it fatal.
	//
	// Redis being unreachable at boot must not prevent the process from starting: an
	// orchestrator that restart-loops every limiter node because Redis is briefly
	// down turns a degraded-but-recoverable state into a total outage. The scripts
	// reload transparently on the first NOSCRIPT, so a late Redis costs one retry
	// rather than a redeploy. Whether requests are served meanwhile is exactly what
	// the fail-open/fail-closed policy decides — which is the operator's call, and
	// they already made it in the config.
	loadCtx, loadCancel := context.WithTimeout(ctx, 5*time.Second)
	if err := loader.Load(loadCtx); err != nil {
		log.Warn("could not load enforcement scripts at startup; they will load on first use",
			"redis", cfg.Redis.Addr, "on_redis_error", cfg.Limiter.OnRedisError, "error", err)
	}
	loadCancel()

	// --- the limiter ------------------------------------------------------
	limCfg, err := cfg.LimiterConfig()
	if err != nil {
		return err
	}
	met := metrics.NewLimiter()
	// Declare the tenants that may appear as metric label values. Tenant identifiers
	// arrive in requests and a Prometheus label is a permanently retained series, so
	// anything not declared here collapses to a single "unknown" series rather than
	// minting one per distinct string a client sends.
	met.RegisterTenants(cfg.TenantIDs()...)

	lim, err := limiter.New(loader, limCfg, nil)
	if err != nil {
		return err
	}

	// --- priors -----------------------------------------------------------
	priorTable, err := priors.New(priors.DefaultConfig())
	if err != nil {
		return err
	}

	// --- the ledger -------------------------------------------------------
	var ledgerW *ledger.Writer
	if cfg.Server.LedgerPath != "" {
		ledgerW, err = ledger.NewWriter(cfg.Server.LedgerPath)
		if err != nil {
			return err
		}
		defer func() {
			if cerr := ledgerW.Close(); cerr != nil {
				log.Error("closing the ledger", "error", cerr)
			}
		}()
		log.Info("writing the decision ledger", "path", cfg.Server.LedgerPath)
	}

	// --- the waiting room -------------------------------------------------
	var queue server.Queue
	if cfg.Queue.Enabled {
		q, err := wfq.New(wfq.Config{
			MaxDepth:          cfg.Queue.MaxDepth,
			MaxDepthPerTenant: cfg.Queue.MaxDepthPerTenant,
			MaxWait:           cfg.Queue.MaxWait.Std(),
		}, &limiterAdmitter{lim: lim})
		if err != nil {
			return err
		}
		defer q.Close()
		queue = &queueAdapter{q: q}
		log.Info("waiting room enabled",
			"max_depth", cfg.Queue.MaxDepth,
			"max_depth_per_tenant", cfg.Queue.MaxDepthPerTenant,
			"max_wait", cfg.Queue.MaxWait.Std())
	}

	// --- the background sweeper -------------------------------------------
	//
	// It bounds recovery time for reservations left by a crashed node; it does not
	// provide that recovery, which the bounded lazy sweep on the admission path does.
	// That distinction is why the sweeper being down is safe.
	if cfg.Limiter.SweepInterval.Std() > 0 {
		tenantList := func() []limiter.TenantLimit {
			out := make([]limiter.TenantLimit, 0, len(cfg.Tenants))
			for _, tn := range cfg.Tenants {
				tier, err := cfg.Tier(tn.ID)
				if err != nil {
					continue
				}
				out = append(out, limiter.TenantLimit{Tenant: tn.ID, Limit: tier.Limit()})
			}
			return out
		}
		sw := limiter.NewSweeper(lim, tenantList, limiter.SweeperOptions{
			Interval: cfg.Limiter.SweepInterval.Std(),
		})
		go func() {
			if err := sw.Run(ctx); err != nil {
				log.Error("the sweeper stopped", "error", err)
			}
		}()
		log.Info("background sweeper started", "interval", cfg.Limiter.SweepInterval.Std())
	}

	// --- credentials ------------------------------------------------------
	tenantKeys, err := loadTenantKeys(cfg)
	if err != nil {
		return err
	}
	operatorToken, err := config.Secret(cfg.Server.OperatorTokenEnv)
	if err != nil {
		return err
	}
	if operatorToken == "" {
		// Said plainly rather than left implicit. These metrics carry per-tenant token
		// volume and headroom, which is one customer's commercial data; the default is
		// open because refusing to serve metrics without a token would silently break
		// every existing scrape on upgrade.
		log.Warn("the metrics and operator endpoints are UNAUTHENTICATED",
			"detail", "they expose per-tenant token volume and remaining headroom; set server.operator_token_env if this port is reachable beyond your monitoring network")
	}

	// --- the upstream -----------------------------------------------------
	//
	// Nil means decision-only mode: the limiter answers with the admission verdict and
	// makes no upstream call. That is the correct default for a sidecar deployment and
	// is what the tests exercise in isolation, so it is a supported configuration rather
	// than a degraded one.
	var upstream server.Upstream
	if cfg.Server.UpstreamURL != "" {
		up, err := server.NewHTTPUpstream(server.UpstreamOptions{BaseURL: cfg.Server.UpstreamURL})
		if err != nil {
			return err
		}
		upstream = up
		log.Info("proxying admitted requests", "upstream", cfg.Server.UpstreamURL)
	} else {
		log.Info("decision-only mode: no upstream configured, so responses report the admission verdict")
	}

	// --- the HTTP surface -------------------------------------------------
	srv, err := server.New(server.Options{
		Config:        cfg,
		Limiter:       lim,
		Priors:        priorTable,
		Metrics:       met,
		Ledger:        ledgerW,
		Logger:        log,
		Queue:         queue,
		Upstream:      upstream,
		OperatorToken: operatorToken,
		TenantKeys:    tenantKeys,
	})
	if err != nil {
		return err
	}

	httpSrv := &http.Server{
		Addr:    cfg.Server.Addr,
		Handler: srv.Handler(),
		// ReadHeaderTimeout is the one timeout that must always be set: without it a
		// client can hold a connection open indefinitely by never finishing its
		// headers, which is a trivial resource exhaustion against any Go server.
		ReadHeaderTimeout: cfg.Server.ReadHeaderTimeout.Std(),
		IdleTimeout:       cfg.Server.IdleTimeout.Std(),
		// WriteTimeout is deliberately left at zero when unset. A streaming response
		// legitimately takes longer than any fixed write timeout, and setting one
		// would truncate long generations mid-stream — the request path bounds itself
		// with contexts instead.
		WriteTimeout: cfg.Server.WriteTimeout.Std(),
		ErrorLog:     nil,
	}

	errCh := make(chan error, 1)
	go func() {
		log.Info("listening",
			"addr", cfg.Server.Addr,
			"redis", cfg.Redis.Addr,
			"tiers", len(cfg.Tiers),
			"tenants", len(cfg.Tenants),
			"on_redis_error", cfg.Limiter.OnRedisError,
			"queue", cfg.Queue.Enabled)
		if err := httpSrv.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
			errCh <- err
		}
	}()

	select {
	case err := <-errCh:
		return err
	case <-ctx.Done():
		log.Info("shutting down", "grace", cfg.Server.ShutdownGrace.Std())
	}

	// Shutdown order matters and is not arbitrary.
	//
	// The HTTP server drains first, so in-flight requests finish and settle their
	// reservations. Only then does the server's own Shutdown run, which waits for any
	// settlement still in flight before cancelling the context those settlements use.
	// Reversing the order would cancel exactly the settlements that keep the
	// accounting whole, leaving their holds for the sweep to reclaim minutes later.
	shutCtx, shutCancel := context.WithTimeout(context.Background(), cfg.Server.ShutdownGrace.Std())
	defer shutCancel()
	if err := httpSrv.Shutdown(shutCtx); err != nil {
		log.Warn("the HTTP server did not drain within the grace period; some reservations will be reclaimed by the sweeper instead of being settled",
			"error", err)
	}
	srv.Shutdown()
	if ledgerW != nil {
		if err := ledgerW.Flush(); err != nil {
			log.Error("flushing the ledger", "error", err)
		}
	}
	log.Info("stopped")
	return nil
}

// loadTenantKeys resolves each tenant's credential from the environment.
//
// The config holds the NAME of an environment variable, never the key: a config file
// containing credentials gets committed to a repository eventually, and one containing
// variable names leaks nothing when it does.
func loadTenantKeys(cfg *config.Config) (map[string]string, error) {
	keys := make(map[string]string)
	for _, tn := range cfg.Tenants {
		if tn.APIKeyEnv == "" {
			continue
		}
		v, err := config.Secret(tn.APIKeyEnv)
		if err != nil {
			return nil, fmt.Errorf("tenant %q: %w", tn.ID, err)
		}
		if other, clash := keys[v]; clash {
			// Two tenants sharing a credential would make requests attributable to
			// whichever the map lookup found, which is a silent cross-tenant
			// accounting error. It is a boot failure instead.
			return nil, fmt.Errorf("tenants %q and %q resolve to the same API key, so requests could not be attributed to either", other, tn.ID)
		}
		keys[v] = tn.ID
	}
	return keys, nil
}

// limiterAdmitter adapts the limiter to the waiting room's Admitter interface.
//
// The adapter is what keeps internal/wfq free of any Redis dependency, so every
// fairness property in that package is testable with no server running.
type limiterAdmitter struct {
	lim *limiter.Limiter
}

func (a *limiterAdmitter) Try(ctx context.Context, item wfq.Item) (wfq.Verdict, error) {
	// The tier's limit travels with the item because the queue is tenant-agnostic: it
	// schedules by weight and token cost and does not know what a tier is.
	lim, ok := item.Payload.(limiter.Limit)
	if !ok {
		return wfq.Verdict{}, fmt.Errorf("tpmgate: queue item for tenant %q carried no limit", item.Tenant)
	}
	res, err := a.lim.Admit(ctx, lim, limiter.Request{
		Tenant:          item.Tenant,
		ID:              item.ID,
		EstimatedTokens: item.Tokens,
	})
	if err != nil {
		var unenforced *limiter.UnenforcedError
		if errors.As(err, &unenforced) {
			// Fail-open admitted it. The queue treats that as an admission, and the
			// result carries FailedOpen so the request path can record that the limit
			// was not enforced.
			return wfq.Verdict{Admitted: true, Result: res}, nil
		}
		return wfq.Verdict{}, err
	}
	return wfq.Verdict{
		Admitted:   res.Decision.Admitted(),
		Infeasible: res.Decision == limiter.DecisionInfeasible,
		RetryAfter: res.RetryAfter,
		Result:     res,
	}, nil
}

// queueAdapter bridges the wfq queue to the server's Queue interface.
//
// Two interfaces rather than one shared type, because the server should not import a
// concrete queue implementation and the queue should not know what an HTTP outcome is.
// The mapping between their vocabularies lives here, in the composition root, where
// both are already visible.
type queueAdapter struct {
	q *wfq.Queue
}

func (a *queueAdapter) Wait(ctx context.Context, req server.QueueRequest) (server.QueueOutcome, error) {
	res := a.q.Wait(ctx, wfq.Item{
		Tenant:  req.Tenant,
		ID:      req.RequestID,
		Tokens:  req.Tokens,
		Weight:  req.Weight,
		Payload: req.Limit,
	})
	out := server.QueueOutcome{Waited: res.Waited}
	switch res.Outcome {
	case wfq.OutcomeAdmitted:
		out.Admitted = true
		out.Reason = server.QueueAdmitted
		if r, ok := res.Result.(limiter.Result); ok {
			out.Result = r
		}
	case wfq.OutcomeTimeout:
		out.Reason = server.QueueTimeout
		out.Result.RetryAfter = res.RetryAfter
	case wfq.OutcomeQueueFull, wfq.OutcomeTenantFull:
		out.Reason = server.QueueFull
	case wfq.OutcomeInfeasible:
		out.Reason = server.QueueInfeasible
	case wfq.OutcomeCancelled:
		out.Reason = server.QueueCancelled
	default:
		out.Reason = server.QueueError
	}
	return out, res.Err
}

func (a *queueAdapter) Depth() int { return a.q.Depth() }
