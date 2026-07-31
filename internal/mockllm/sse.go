package mockllm

// Server-Sent Events framing, encoder only, deliberately local to this package
// rather than in a shared internal/sse.
//
// WHY NOT A SHARED PACKAGE. The sibling gateway project has a full internal/sse
// with both an encoder and a split-tolerant decoder, and porting it wholesale was
// the obvious move. It is the wrong move here for a reason that is the same reason
// internal/ledger reconciles against this mock instead of against itself: the mock
// is the instrument, and the limiter is the thing being measured. If the limiter
// later needs to read a provider's stream to observe its usage frame, it needs its
// own decoder, and the two implementations agreeing about where a frame ends is
// then evidence. Sharing the framing code would make a framing bug cancel out —
// the mock would write a malformed frame and the limiter would read it back
// "correctly", and nothing in the test suite would notice.
//
// So what is here is the minimum this package writes and nothing more: data
// frames, the [DONE] sentinel, and the response headers. There is no decoder, no
// event types, no id/retry fields, no keep-alive comments. That is a real
// limitation and it is the point — a mock provider that grew a general-purpose SSE
// library would be a second thing to keep correct.

import (
	"bytes"
	"io"
	"net/http"
)

// doneSentinel is the payload every OpenAI-compatible completion stream ends
// with. It is not part of the SSE specification — it is a convention layered on
// top — so it is written exactly rather than approximated.
const doneSentinel = "[DONE]"

// sseWriter writes SSE data frames and flushes each one.
//
// Not safe for concurrent use, and that is not an oversight: SSE frames have an
// order, one response body has one writer, and a mutex here would only hide a
// caller that had two goroutines racing to define that order.
type sseWriter struct {
	w io.Writer
	f http.Flusher

	// scratch is reused across frames. A completion stream is one frame per
	// token, and allocating a buffer per token turns the mock's own latency
	// distribution into a GC artifact — which matters because the benchmark
	// measures latency through this code path.
	scratch []byte

	// frames counts frames written, which is how the abort path knows how many
	// tokens actually reached the client.
	frames int
}

// newSSEWriter wraps w. The returned writer flushes per frame when w supports
// it; ok is false when it does not.
//
// A buffering SSE writer is not a slow streamer, it is a broken one — the client
// receives the whole response at once, and every inter-token timing the benchmark
// reports becomes a measurement of the buffer rather than of the mock. So the
// caller is told, and refuses the request, instead of silently degrading.
func newSSEWriter(w io.Writer) (*sseWriter, bool) {
	f, ok := w.(http.Flusher)
	if !ok {
		return nil, false
	}
	return &sseWriter{w: w, f: f, scratch: make([]byte, 0, 512)}, true
}

// writeHeaders sets the headers an SSE response requires.
//
// X-Accel-Buffering is not a standard header but it is load-bearing in practice:
// nginx buffers proxied responses by default, so a mock that streams perfectly
// and is reached through a default nginx config appears not to stream at all.
func writeHeaders(h http.Header) {
	h.Set("Content-Type", "text/event-stream; charset=utf-8")
	h.Set("Cache-Control", "no-cache, no-transform")
	h.Set("Connection", "keep-alive")
	h.Set("X-Accel-Buffering", "no")
}

// writeData writes one data frame carrying payload.
//
// A payload containing a newline is split across several "data:" lines, which is
// the inverse of the joining rule a decoder applies. Writing it as one line would
// terminate the event early and desynchronise the whole stream — the single most
// likely encoder bug, and the one that would make every downstream token count
// wrong rather than making the response merely look odd.
func (e *sseWriter) writeData(payload []byte) error {
	e.scratch = e.scratch[:0]
	e.scratch = appendDataLines(e.scratch, payload)
	e.scratch = append(e.scratch, '\n') // the blank line terminates the event
	n, err := e.w.Write(e.scratch)
	if n > 0 {
		e.frames++
	}
	if err != nil {
		return err
	}
	// Flushed per frame. Batching would improve throughput and destroy the only
	// property a streaming client cares about, which is that tokens appear as
	// they are produced.
	e.f.Flush()
	return nil
}

// writeDone writes the terminating [DONE] sentinel.
func (e *sseWriter) writeDone() error { return e.writeData([]byte(doneSentinel)) }

// writeRaw writes bytes with no framing at all, used only by the malformed-frame
// fault. Kept separate from writeData so that no ordinary path can accidentally
// bypass framing.
func (e *sseWriter) writeRaw(s string) error {
	_, err := io.WriteString(e.w, s)
	e.f.Flush()
	return err
}

// appendDataLines appends payload as one or more "data:" lines.
func appendDataLines(dst, payload []byte) []byte {
	if len(payload) == 0 {
		// An empty payload is still a data field: "data:" with no value.
		return append(dst, "data:\n"...)
	}
	rest := payload
	for {
		i := bytes.IndexAny(rest, "\r\n")
		if i < 0 {
			dst = append(dst, "data: "...)
			dst = append(dst, rest...)
			dst = append(dst, '\n')
			return dst
		}
		dst = append(dst, "data: "...)
		dst = append(dst, rest[:i]...)
		dst = append(dst, '\n')
		if rest[i] == '\r' && i+1 < len(rest) && rest[i+1] == '\n' {
			rest = rest[i+2:]
		} else {
			rest = rest[i+1:]
		}
		if len(rest) == 0 {
			// The payload ended with a newline, so a final empty data line keeps
			// the round trip exact.
			return append(dst, "data:\n"...)
		}
	}
}
