// Command mockllm runs the programmable mock LLM provider this project is
// measured against.
//
// It is the upstream the limiter sits in front of. Its independently-computed
// usage log is one side of the reconciliation in internal/ledger; its admin
// endpoint lets a benchmark break the provider mid-run; and its completion-length
// distribution is what makes the limiter's estimator face genuine uncertainty
// rather than a constant it could trivially learn. See internal/mockllm for the
// design and for the instrument bug the whole package is shaped around.
//
// Runnable with no arguments:
//
//	go run ./cmd/mockllm
//
// and it will serve on 127.0.0.1:9101 with an admin endpoint on :9191, writing
// results/mockllm-usage.jsonl. -print-example dumps the default config as JSON so
// a real config file can start from something that works.
package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"log/slog"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/harsha-moparthy/tpmgate/internal/mockllm"
)

func main() {
	def := mockllm.DefaultConfig()
	var (
		cfgPath = flag.String("config", "", "path to a JSON config file; empty uses the built-in defaults")
		listen  = flag.String("listen", def.Listen, "address for the OpenAI-compatible endpoint")
		admin   = flag.String("admin", def.AdminListen, "address for the fault-control admin endpoint")
		logPath = flag.String("log", def.LogPath, "path to the JSONL usage log; empty disables logging")
		example = flag.Bool("print-example", false, "print the default config as JSON and exit")
	)
	flag.Parse()

	if *example {
		// Printed rather than written, so it composes with a shell redirect and
		// cannot clobber a file the operator did not name.
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		if err := enc.Encode(def); err != nil {
			fmt.Fprintln(os.Stderr, "encoding example config:", err)
			os.Exit(1)
		}
		return
	}

	log := slog.New(slog.NewTextHandler(os.Stderr, &slog.HandlerOptions{Level: slog.LevelInfo}))

	cfg := def
	if *cfgPath != "" {
		loaded, err := loadConfig(*cfgPath)
		if err != nil {
			log.Error("loading config", "err", err)
			os.Exit(1)
		}
		cfg = loaded
	}

	// Flags win over the file, but only when the operator actually set them.
	//
	// Comparing against the default rather than using flag.Visit would silently
	// override a config file whose listen address happens to equal the built-in
	// default — so Visit it is. Getting this backwards is how two mock instances
	// started from one config file end up fighting over a port.
	setFlags := map[string]bool{}
	flag.Visit(func(f *flag.Flag) { setFlags[f.Name] = true })
	if setFlags["listen"] || cfg.Listen == "" {
		cfg.Listen = *listen
	}
	if setFlags["admin"] || cfg.AdminListen == "" {
		cfg.AdminListen = *admin
	}
	if setFlags["log"] {
		cfg.LogPath = *logPath
	}

	srv, err := mockllm.NewServer(cfg, mockllm.Options{})
	if err != nil {
		log.Error("building server", "err", err)
		os.Exit(1)
	}
	if err := srv.Start(); err != nil {
		log.Error("starting server", "err", err)
		os.Exit(1)
	}
	log.Info("mock llm provider up",
		"endpoint", "http://"+srv.Addr()+"/v1/chat/completions",
		"admin", "http://"+srv.AdminAddr(),
		"usage_log", cfg.LogPath,
		"models", len(cfg.Models),
		"kill_hint", fmt.Sprintf("curl -XPOST 'http://%s/admin/fault?down=true'", srv.AdminAddr()),
		"flush_hint", fmt.Sprintf("curl -XPOST 'http://%s/admin/flush'", srv.AdminAddr()),
	)

	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()
	<-ctx.Done()

	// Graceful, with a deadline. The deadline exists so that a stalled stream —
	// which this mock can be told to produce — cannot hold shutdown open forever;
	// the usage log is closed either way, because a lost log tail reads to a
	// reconciliation as tokens generated against nobody's limit.
	log.Info("shutting down")
	shutdownCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if err := srv.Shutdown(shutdownCtx); err != nil {
		log.Error("shutdown", "err", err, "usage_rows", srv.LoggedRows())
		os.Exit(1)
	}
	log.Info("stopped", "usage_rows", srv.LoggedRows())
}

func loadConfig(path string) (*mockllm.Config, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer func() { _ = f.Close() }()
	var cfg mockllm.Config
	dec := json.NewDecoder(f)
	// Unknown fields are an error. A config with a misspelled fault name would
	// otherwise run the whole experiment with the fault off and report the results
	// as though it had been on.
	dec.DisallowUnknownFields()
	if err := dec.Decode(&cfg); err != nil {
		return nil, fmt.Errorf("parsing %s: %w", path, err)
	}
	return &cfg, nil
}
