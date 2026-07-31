package mockllm

// The usage log: the provider side of the reconciliation in internal/ledger.
//
// The rows are ledger.ProviderRecord values, imported rather than redeclared. The
// sibling gateway project duplicated the type in its mock with a comment arguing
// that duplication kept the two accountings independent, and that argument is
// wrong in a way worth naming: independence has to be in the ARITHMETIC, not in
// the struct definition. The counts in this package are computed by code that
// shares nothing with the limiter (see the package doc). What the shared type buys
// is that "agree" has exactly one definition — the sibling hit a bug where a
// second, subtly-different reader looked for a flat field the writer had nested,
// so the two logs disagreed about their own schema and the reconciliation was
// comparing the wrong columns. One type makes that class of bug a compile error.

import (
	"bufio"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sync"

	"github.com/harsha-moparthy/tpmgate/internal/ledger"
)

// usageLog appends ledger.ProviderRecord rows as JSON Lines.
//
// JSONL rather than a database for the same reasons ledger.Writer gives: the file
// is the artifact a reader inspects, jq and wc are the tools they have, and an
// append-only text file cannot be corrupted by a crash into a state that reads as
// valid-but-wrong.
type usageLog struct {
	// mu is held across the encode AND the write, not just the write.
	//
	// json.Encoder makes more than one call to the underlying writer per value, so
	// two concurrent Appends holding the lock only for the final Write would
	// interleave bytes and produce lines that are not valid JSON. The failure is
	// silent at write time and surfaces only when the reconciliation cannot parse
	// the log — after the run it was measuring has ended and cannot be repeated.
	// This is the exact bug ledger.Writer.Append documents, and the mock is under
	// more concurrency than the limiter is.
	mu  sync.Mutex
	f   *os.File
	bw  *bufio.Writer
	enc *json.Encoder

	// closer is retained separately from f so an injected writer (tests) can be
	// closed without pretending it is a file.
	closer io.Closer

	count int64
	path  string
}

// newUsageLog creates or truncates the log at path.
//
// Truncating rather than appending, because a reconciliation reads the whole file
// and attributes every row to the run: rows left over from a previous run would be
// counted as this run's provider records with no ledger rows to match, and would
// be reported as ReasonMissingLedger — the most alarming mismatch category — for
// no reason other than a stale file.
func newUsageLog(path string) (*usageLog, error) {
	if dir := filepath.Dir(path); dir != "" && dir != "." {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return nil, fmt.Errorf("mockllm: create directory for %s: %w", path, err)
		}
	}
	f, err := os.Create(path)
	if err != nil {
		return nil, fmt.Errorf("mockllm: create usage log %s: %w", path, err)
	}
	bw := bufio.NewWriterSize(f, 128*1024)
	return &usageLog{f: f, bw: bw, enc: json.NewEncoder(bw), closer: f, path: path}, nil
}

// newUsageLogWriter wraps an arbitrary writer, for tests that want the rows in
// memory. Buffered the same way as the file path so that the flush-and-count
// behaviour under test is the behaviour that runs in production.
func newUsageLogWriter(w io.Writer) *usageLog {
	bw := bufio.NewWriterSize(w, 128*1024)
	ul := &usageLog{bw: bw, enc: json.NewEncoder(bw), path: "<writer>"}
	if c, ok := w.(io.Closer); ok {
		ul.closer = c
	}
	return ul
}

// append writes one record.
func (l *usageLog) append(rec ledger.ProviderRecord) error {
	if l == nil {
		// A nil log is "logging disabled", which is a legitimate configuration for
		// a smoke test. Returning nil rather than an error keeps the caller from
		// having to check twice.
		return nil
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.enc == nil {
		return nil
	}
	if err := l.enc.Encode(&rec); err != nil {
		return fmt.Errorf("mockllm: append usage log: %w", err)
	}
	l.count++
	return nil
}

// count of rows written, for the run report.
func (l *usageLog) rows() int64 {
	if l == nil {
		return 0
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.count
}

// flush pushes buffered rows to the file and fsyncs.
//
// Exposed and called by the admin endpoint as well as by Close, because a
// reconciliation is often run against a mock that is still up: the benchmark
// finishes, the harness reads the log, and the mock keeps serving. Without a way
// to force the flush, the harness would read whatever the 128KiB buffer happened
// to have spilled, see the missing tail as absent provider rows, and report it as
// tokens generated against nobody's limit — an accounting alarm caused entirely by
// a buffer.
func (l *usageLog) flush() error {
	if l == nil {
		return nil
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.flushLocked()
}

func (l *usageLog) flushLocked() error {
	if l.bw == nil {
		return nil
	}
	if err := l.bw.Flush(); err != nil {
		return fmt.Errorf("mockllm: flush usage log %s: %w", l.path, err)
	}
	if l.f != nil {
		// fsync, not just flush. For an artifact a reconciliation is about to read,
		// the difference is between measuring the run and measuring whatever the OS
		// chose to write out.
		if err := l.f.Sync(); err != nil {
			return fmt.Errorf("mockllm: sync usage log %s: %w", l.path, err)
		}
	}
	return nil
}

// close flushes, syncs and closes.
func (l *usageLog) close() error {
	if l == nil {
		return nil
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.bw == nil {
		return nil
	}
	err := l.flushLocked()
	l.bw = nil
	l.enc = nil
	if l.closer != nil {
		if cerr := l.closer.Close(); err == nil {
			err = cerr
		}
		l.closer = nil
	}
	l.f = nil
	return err
}
