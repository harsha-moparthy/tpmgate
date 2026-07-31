package resp

import (
	"bufio"
	"bytes"
	"errors"
	"fmt"
	"io"
	"math"
	"runtime"
	"strconv"
	"strings"
	"testing"
)

// The codec is tested against byte strings rather than a socket, deliberately.
// Framing is the one layer in this package where a bug corrupts every
// *subsequent* reply instead of failing on the spot, so the tests below are
// mostly about what the reader REFUSES: a decoder that resynchronizes onto a
// boundary that is not a real one is exactly the desynchronization the package
// doc says must be structurally impossible.

// decode reads one value from in using the default buffer size.
func decode(in string) (Value, error) {
	return decodeSized(in, 4096)
}

// decodeSized reads one value from in with an explicit bufio buffer size, which
// is how the "line longer than the read buffer" path is reached.
func decodeSized(in string, bufSize int) (Value, error) {
	return NewReader(bufio.NewReaderSize(strings.NewReader(in), bufSize)).ReadValue()
}

// valueEqual compares two decoded values structurally.
//
// It compares Str with bytes.Equal, which treats nil and empty as equal. That is
// the right choice for the tables below and the WRONG choice for the
// null-versus-empty distinction, so that distinction has its own test
// (TestEmptyBulkAndEmptyArrayAreDistinctFromNull) that inspects the fields
// directly instead of going through this helper.
func valueEqual(a, b Value) bool {
	if a.Kind != b.Kind || !bytes.Equal(a.Str, b.Str) || a.Int != b.Int || a.Bool != b.Bool {
		return false
	}
	if len(a.Elems) != len(b.Elems) {
		return false
	}
	for i := range a.Elems {
		if !valueEqual(a.Elems[i], b.Elems[i]) {
			return false
		}
	}
	return true
}

func showValue(v Value) string {
	switch v.Kind {
	case KindArray, KindMap, KindSet, KindPush:
		parts := make([]string, 0, len(v.Elems))
		for _, e := range v.Elems {
			parts = append(parts, showValue(e))
		}
		return fmt.Sprintf("%s[%s]", v.Kind, strings.Join(parts, " "))
	case KindInteger:
		return fmt.Sprintf("%s(%d)", v.Kind, v.Int)
	case KindBoolean:
		return fmt.Sprintf("%s(%t)", v.Kind, v.Bool)
	case KindNull, KindInvalid:
		return v.Kind.String()
	default:
		return fmt.Sprintf("%s(%q)", v.Kind, v.Str)
	}
}

// str is shorthand for an expected byte payload.
func str(s string) []byte { return []byte(s) }

func TestReadValueDecodesEveryRESP2Type(t *testing.T) {
	tests := []struct {
		name string
		in   string
		want Value
	}{
		{"simple string", "+OK\r\n", Value{Kind: KindSimpleString, Str: str("OK")}},
		{"empty simple string", "+\r\n", Value{Kind: KindSimpleString}},
		{"simple string with spaces", "+two words\r\n", Value{Kind: KindSimpleString, Str: str("two words")}},
		{"error", "-ERR unknown command 'FOO'\r\n", Value{Kind: KindError, Str: str("ERR unknown command 'FOO'")}},
		{"integer", ":1234\r\n", Value{Kind: KindInteger, Int: 1234}},
		{"zero integer", ":0\r\n", Value{Kind: KindInteger, Int: 0}},
		{"negative integer", ":-7\r\n", Value{Kind: KindInteger, Int: -7}},
		// The integer bounds matter: Redis sends counters this way and the
		// limiter's accounting is int64, so a decoder that narrowed to a float or
		// an int32 would silently wrap at the extremes.
		{"max int64", ":9223372036854775807\r\n", Value{Kind: KindInteger, Int: math.MaxInt64}},
		{"min int64", ":-9223372036854775808\r\n", Value{Kind: KindInteger, Int: math.MinInt64}},
		{"bulk string", "$5\r\nhello\r\n", Value{Kind: KindBulkString, Str: str("hello")}},
		// A bulk payload is read by length, never by scanning for CRLF. If it were
		// scanned, a value containing CRLF — which a tenant identifier or a packed
		// reservation record legitimately could — would truncate and the rest of
		// the payload would be reinterpreted as the next frame.
		{"bulk string containing CRLF", "$4\r\na\r\nb\r\n", Value{Kind: KindBulkString, Str: str("a\r\nb")}},
		{"bulk string containing NUL", "$3\r\na\x00b\r\n", Value{Kind: KindBulkString, Str: str("a\x00b")}},
		{"bulk string containing invalid UTF-8", "$2\r\n\xff\xfe\r\n", Value{Kind: KindBulkString, Str: str("\xff\xfe")}},
		{"null bulk", "$-1\r\n", Value{Kind: KindNull}},
		{"empty bulk", "$0\r\n\r\n", Value{Kind: KindBulkString, Str: str("")}},
		{"array", "*2\r\n$3\r\nfoo\r\n:42\r\n", Value{Kind: KindArray, Elems: []Value{
			{Kind: KindBulkString, Str: str("foo")},
			{Kind: KindInteger, Int: 42},
		}}},
		{"nested array", "*2\r\n*2\r\n:1\r\n:2\r\n+x\r\n", Value{Kind: KindArray, Elems: []Value{
			{Kind: KindArray, Elems: []Value{{Kind: KindInteger, Int: 1}, {Kind: KindInteger, Int: 2}}},
			{Kind: KindSimpleString, Str: str("x")},
		}}},
		{"null array", "*-1\r\n", Value{Kind: KindNull}},
		{"empty array", "*0\r\n", Value{Kind: KindArray}},
		// The shape HMGET returns for a partially-present hash, which the limiter
		// reads when loading bucket state: a null element inside an array must stay
		// a null element and must not shorten the array.
		{"array with an embedded null", "*3\r\n$1\r\na\r\n$-1\r\n$1\r\nb\r\n", Value{Kind: KindArray, Elems: []Value{
			{Kind: KindBulkString, Str: str("a")},
			{Kind: KindNull},
			{Kind: KindBulkString, Str: str("b")},
		}}},
		{"array of arrays of mixed kinds", "*2\r\n*1\r\n-ERR inner\r\n*1\r\n$0\r\n\r\n", Value{Kind: KindArray, Elems: []Value{
			{Kind: KindArray, Elems: []Value{{Kind: KindError, Str: str("ERR inner")}}},
			{Kind: KindArray, Elems: []Value{{Kind: KindBulkString, Str: str("")}}},
		}}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := decode(tc.in)
			if err != nil {
				t.Fatalf("ReadValue(%q) error = %v, want nil", tc.in, err)
			}
			if !valueEqual(got, tc.want) {
				t.Errorf("ReadValue(%q)\n got %s\nwant %s", tc.in, showValue(got), showValue(tc.want))
			}
		})
	}
}

func TestReadValueDecodesRESP3Additions(t *testing.T) {
	tests := []struct {
		name string
		in   string
		want Value
	}{
		{"null", "_\r\n", Value{Kind: KindNull}},
		{"double", ",3.14159\r\n", Value{Kind: KindDouble, Str: str("3.14159")}},
		{"negative double", ",-0.5\r\n", Value{Kind: KindDouble, Str: str("-0.5")}},
		{"double infinity", ",inf\r\n", Value{Kind: KindDouble, Str: str("inf")}},
		{"boolean true", "#t\r\n", Value{Kind: KindBoolean, Bool: true}},
		{"boolean false", "#f\r\n", Value{Kind: KindBoolean, Bool: false}},
		{"set", "~2\r\n+a\r\n+b\r\n", Value{Kind: KindSet, Elems: []Value{
			{Kind: KindSimpleString, Str: str("a")},
			{Kind: KindSimpleString, Str: str("b")},
		}}},
		{"empty set", "~0\r\n", Value{Kind: KindSet}},
		{"push", ">3\r\n$7\r\nmessage\r\n$2\r\nch\r\n$1\r\nx\r\n", Value{Kind: KindPush, Elems: []Value{
			{Kind: KindBulkString, Str: str("message")},
			{Kind: KindBulkString, Str: str("ch")},
			{Kind: KindBulkString, Str: str("x")},
		}}},
		// Big numbers stay text on purpose: this is the escape hatch for values
		// above 2^53, which is where a Lua-computed number would already have lost
		// precision. Parsing it into a float64 here would throw away the exactness
		// the text was preserving.
		{"big number", "(3492890328409238509324850943850943825024385\r\n",
			Value{Kind: KindBigNumber, Str: str("3492890328409238509324850943850943825024385")}},
		{"verbatim string", "=15\r\ntxt:Some string\r\n", Value{Kind: KindVerbatim, Str: str("txt:Some string")}},
		{"empty verbatim string", "=0\r\n\r\n", Value{Kind: KindVerbatim, Str: str("")}},
		// A verbatim string is length-prefixed like a bulk string, so it is
		// binary-safe in the same way.
		{"verbatim string containing CRLF", "=8\r\ntxt:a\r\nb\r\n", Value{Kind: KindVerbatim, Str: str("txt:a\r\nb")}},
		{"map", "%2\r\n+k1\r\n:1\r\n+k2\r\n:2\r\n", Value{Kind: KindMap, Elems: []Value{
			{Kind: KindSimpleString, Str: str("k1")},
			{Kind: KindInteger, Int: 1},
			{Kind: KindSimpleString, Str: str("k2")},
			{Kind: KindInteger, Int: 2},
		}}},
		{"empty map", "%0\r\n", Value{Kind: KindMap}},
		// RESP3 has no null map, but the shared aggregate path reads %-1 as a null.
		// That is a safe reading rather than a misparse: the frame is fully
		// consumed and the caller sees a null, not a value of the wrong shape.
		{"map with RESP2 null length", "%-1\r\n", Value{Kind: KindNull}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := decode(tc.in)
			if err != nil {
				t.Fatalf("ReadValue(%q) error = %v, want nil", tc.in, err)
			}
			if !valueEqual(got, tc.want) {
				t.Errorf("ReadValue(%q)\n got %s\nwant %s", tc.in, showValue(got), showValue(tc.want))
			}
		})
	}
}

// TestMapDeclaredLengthIsInPairs pins down the one RESP3 length that is not an
// element count. A reader that treated %N as N elements would consume half the
// map and leave the rest of it in the buffer — which is a desynchronized
// connection that still looks healthy, the worst failure this package has.
func TestMapDeclaredLengthIsInPairs(t *testing.T) {
	// Two pairs declared, four frames on the wire, and a sentinel frame after the
	// map so a short read is detectable rather than invisible.
	in := "%2\r\n+a\r\n:1\r\n+b\r\n:2\r\n+SENTINEL\r\n"
	br := bufio.NewReader(strings.NewReader(in))
	r := NewReader(br)

	m, err := r.ReadValue()
	if err != nil {
		t.Fatalf("map decode: %v", err)
	}
	if m.Kind != KindMap {
		t.Fatalf("Kind = %s, want map", m.Kind)
	}
	if len(m.Elems) != 4 {
		t.Fatalf("len(Elems) = %d, want 4 (2 pairs flattened to key,value,key,value)", len(m.Elems))
	}

	// The sentinel proves the map consumed exactly its own bytes: if the reader had
	// stopped after two elements, this would decode as ":1" instead.
	next, err := r.ReadValue()
	if err != nil {
		t.Fatalf("sentinel decode: %v", err)
	}
	if next.Text() != "SENTINEL" {
		t.Errorf("frame after the map = %s, want the sentinel; the map read the wrong number of elements", showValue(next))
	}
}

// TestEmptyBulkAndEmptyArrayAreDistinctFromNull checks the distinction that
// bytes.Equal-based comparison hides. Redis uses null to mean "no such key" and
// an empty bulk to mean "a key holding the empty string"; in the limiter, one is
// "this tenant has no bucket yet" and the other is a corrupt bucket field.
// Flattening them would make a missing key read as present.
func TestEmptyBulkAndEmptyArrayAreDistinctFromNull(t *testing.T) {
	emptyBulk, err := decode("$0\r\n\r\n")
	if err != nil {
		t.Fatalf("empty bulk: %v", err)
	}
	if emptyBulk.Kind != KindBulkString {
		t.Errorf("$0 Kind = %s, want bulk-string", emptyBulk.Kind)
	}
	if emptyBulk.IsNull() {
		t.Error("$0 reported IsNull; an empty string is not a missing value")
	}
	if emptyBulk.Str == nil {
		t.Error("$0 produced a nil Str; the payload should be a non-nil empty slice")
	}
	if len(emptyBulk.Str) != 0 {
		t.Errorf("$0 Str = %q, want empty", emptyBulk.Str)
	}

	nullBulk, err := decode("$-1\r\n")
	if err != nil {
		t.Fatalf("null bulk: %v", err)
	}
	if !nullBulk.IsNull() {
		t.Errorf("$-1 Kind = %s, want null", nullBulk.Kind)
	}

	emptyArray, err := decode("*0\r\n")
	if err != nil {
		t.Fatalf("empty array: %v", err)
	}
	if emptyArray.Kind != KindArray {
		t.Errorf("*0 Kind = %s, want array", emptyArray.Kind)
	}
	if emptyArray.Elems == nil {
		t.Error("*0 produced a nil Elems; an empty aggregate should be a non-nil empty slice")
	}

	nullArray, err := decode("*-1\r\n")
	if err != nil {
		t.Fatalf("null array: %v", err)
	}
	if !nullArray.IsNull() {
		t.Errorf("*-1 Kind = %s, want null", nullArray.Kind)
	}
}

// TestErrorReplyIsASuccessfulDecode is the distinction the whole poisoning rule
// rests on. ReadValue must return a nil Go error for a well-formed error reply:
// Conn.Do decides whether to poison the connection by whether ReadValue failed,
// so an error reply reported as a decode failure would close a perfectly healthy
// connection on every NOSCRIPT — turning the script-reload path into a
// connection storm.
func TestErrorReplyIsASuccessfulDecode(t *testing.T) {
	v, err := decode("-NOSCRIPT No matching script\r\n")
	if err != nil {
		t.Fatalf("ReadValue on an error reply returned err = %v, want nil", err)
	}
	if v.Kind != KindError {
		t.Fatalf("Kind = %s, want error", v.Kind)
	}
	replyErr := v.Error()
	if replyErr == nil {
		t.Fatal("Value.Error() = nil for an error reply")
	}
	if !IsPrefix(replyErr, "NOSCRIPT") {
		t.Errorf("IsPrefix(%v, NOSCRIPT) = false", replyErr)
	}
	if got, want := replyErr.Error(), "redis: NOSCRIPT No matching script"; got != want {
		t.Errorf("Error() = %q, want %q", got, want)
	}
}

func TestValueErrorIsNilForNonErrorKinds(t *testing.T) {
	for _, in := range []string{"+OK\r\n", ":1\r\n", "$1\r\na\r\n", "*0\r\n", "_\r\n", "#t\r\n"} {
		v, err := decode(in)
		if err != nil {
			t.Fatalf("decode(%q): %v", in, err)
		}
		if got := v.Error(); got != nil {
			t.Errorf("decode(%q).Error() = %v, want nil", in, got)
		}
	}
}

// TestReadValueRejectsMalformedFrames is the core safety table. Every case here
// must produce an error, never a value: a codec that guesses at a malformed
// frame is a codec that hands the next caller someone else's reply.
func TestReadValueRejectsMalformedFrames(t *testing.T) {
	tests := []struct {
		name    string
		in      string
		wantErr error // sentinel the error must wrap
	}{
		// A bare LF is the resynchronization hazard: a stream that has drifted by
		// one byte contains plenty of lone newlines, and a reader that accepts them
		// will happily frame on a boundary that does not exist.
		{"simple string with bare LF", "+OK\n", ErrProtocol},
		{"error with bare LF", "-ERR bad\n", ErrProtocol},
		{"integer with bare LF", ":5\n", ErrProtocol},
		{"bulk header with bare LF", "$1\na\r\n", ErrProtocol},
		{"bulk payload with bare LF terminator", "$2\r\nab\nX", ErrProtocol},
		{"bulk payload with LFCR terminator", "$2\r\nab\n\r", ErrProtocol},
		{"array header with bare LF", "*1\n+a\r\n", ErrProtocol},

		// A payload one byte short shifts the terminator, so the CRLF check is what
		// catches an off-by-one length rather than letting it eat the next frame.
		{"bulk payload longer than declared", "$2\r\nabc\r\n", ErrProtocol},

		{"unknown type byte", "!oops\r\n", ErrProtocol},
		{"unknown type byte @", "@1\r\n", ErrProtocol},
		// An inline command or a plain-text banner (an HTTP response, a proxy
		// error page) must be rejected outright rather than partially interpreted.
		{"plain text line", "PING\r\n", ErrProtocol},
		{"http response line", "HTTP/1.1 200 OK\r\n", ErrProtocol},
		{"empty type byte position", "\r\n", ErrProtocol},

		{"non-numeric bulk length", "$abc\r\nfoo\r\n", ErrProtocol},
		{"empty bulk length", "$\r\n", ErrProtocol},
		{"float bulk length", "$1.5\r\nx\r\n", ErrProtocol},
		{"space-padded bulk length", "$ 1\r\nx\r\n", ErrProtocol},
		{"non-numeric integer", ":12x\r\n", ErrProtocol},
		{"empty integer", ":\r\n", ErrProtocol},
		{"integer beyond int64", ":99999999999999999999\r\n", ErrProtocol},
		{"non-numeric array length", "*x\r\n", ErrProtocol},

		// Only exactly -1 is a null. Conflating any negative length with null would
		// let a corrupt frame read as a legitimate "missing key".
		{"bulk length -2", "$-2\r\n", ErrProtocol},
		{"bulk length -1000", "$-1000\r\n", ErrProtocol},
		{"array length -2", "*-2\r\n", ErrProtocol},
		{"set length -3", "~-3\r\n", ErrProtocol},
		{"verbatim length -2", "=-2\r\n", ErrProtocol},

		{"boolean with a bad value", "#x\r\n", ErrProtocol},
		{"empty boolean", "#\r\n", ErrProtocol},
		{"multi-character boolean", "#true\r\n", ErrProtocol},

		// A nested element that is malformed must fail the whole aggregate rather
		// than yielding a short array with the garbage silently dropped.
		{"malformed element inside an array", "*2\r\n:1\r\n!bad\r\n", ErrProtocol},
		{"malformed element inside a map value", "%1\r\n+k\r\n!bad\r\n", ErrProtocol},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			v, err := decode(tc.in)
			if err == nil {
				t.Fatalf("ReadValue(%q) = %s, want an error", tc.in, showValue(v))
			}
			if !errors.Is(err, tc.wantErr) {
				t.Errorf("ReadValue(%q) error = %v, want one wrapping %v", tc.in, err, tc.wantErr)
			}
		})
	}
}

// TestTruncatedStreamIsAnError covers the shape a killed server or a half-closed
// socket produces. The requirement is only that it errors: a truncated frame
// must never be rounded up into a value, because Conn.Do turns any read error
// into a poisoned connection and that is the correct response here.
func TestTruncatedStreamIsAnError(t *testing.T) {
	tests := []struct {
		name    string
		in      string
		wantErr error
	}{
		{"empty stream", "", io.EOF},
		{"type byte only", "$", io.EOF},
		{"array type byte only", "*", io.EOF},
		{"header without CRLF", "$5", io.EOF},
		{"header with CR but no LF", "$5\r", io.EOF},
		{"simple string without terminator", "+OK", io.EOF},
		// Mid-payload truncation is distinguishable: io.ReadFull reports
		// ErrUnexpectedEOF once it has read some but not all of the payload.
		{"payload truncated", "$5\r\nhel", io.ErrUnexpectedEOF},
		{"payload complete but CRLF truncated", "$5\r\nhello\r", io.ErrUnexpectedEOF},
		{"array missing its last element", "*2\r\n:1\r\n", io.EOF},
		{"map missing its value", "%1\r\n+k\r\n", io.EOF},
		{"nested array truncated", "*1\r\n*2\r\n:1\r\n", io.EOF},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			v, err := decode(tc.in)
			if err == nil {
				t.Fatalf("ReadValue(%q) = %s, want an error", tc.in, showValue(v))
			}
			if !errors.Is(err, tc.wantErr) {
				t.Errorf("ReadValue(%q) error = %v, want one wrapping %v", tc.in, err, tc.wantErr)
			}
		})
	}
}

// TestReadValueEnforcesSizeLimits checks that a declared length is validated
// before it is trusted. Without these checks, twelve bytes from a compromised or
// confused server turn into a multi-gigabyte allocation — a limiter that dies of
// OOM fails every request, which is a worse outage than the one it prevents.
func TestReadValueEnforcesSizeLimits(t *testing.T) {
	tests := []struct {
		name    string
		in      string
		wantErr error
	}{
		{"bulk length above maxBulkLen", "$" + strconv.Itoa(maxBulkLen+1) + "\r\n", ErrTooLarge},
		{"bulk length far above maxBulkLen", "$9223372036854775807\r\n", ErrTooLarge},
		{"verbatim length above maxBulkLen", "=" + strconv.Itoa(maxBulkLen+1) + "\r\n", ErrTooLarge},
		{"array length above maxAggregateLen", "*" + strconv.Itoa(maxAggregateLen+1) + "\r\n", ErrTooLarge},
		{"set length above maxAggregateLen", "~" + strconv.Itoa(maxAggregateLen+1) + "\r\n", ErrTooLarge},
		{"push length above maxAggregateLen", ">" + strconv.Itoa(maxAggregateLen+1) + "\r\n", ErrTooLarge},
		// The interesting one: the declared pair count is under the limit but the
		// element count it implies is over it. A limit applied to the declared
		// number rather than the resulting number would pass this through.
		{"map pair count whose doubled element count is over the limit",
			"%" + strconv.Itoa(maxAggregateLen/2+1) + "\r\n", ErrTooLarge},
		// An aggregate length large enough to overflow when doubled must not wrap
		// into a small positive number.
		{"map pair count that overflows when doubled", "%4611686018427387905\r\n", ErrTooLarge},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			v, err := decode(tc.in)
			if err == nil {
				t.Fatalf("ReadValue(%q) = %s, want an error", tc.in, showValue(v))
			}
			if !errors.Is(err, tc.wantErr) {
				t.Errorf("ReadValue(%q) error = %v, want one wrapping %v", tc.in, err, tc.wantErr)
			}
		})
	}
}

// TestALargeAggregateDoesNotTrustItsDeclaredLengthForAllocation covers the
// preallocation clamp.
//
// The limit checks above stop an absurd length, but a length that is legal and
// still enormous — anything up to maxAggregateLen, i.e. 16 million elements — must
// not be preallocated on the strength of the header alone. Otherwise twelve bytes
// from a confused server become a gigabyte-scale allocation before a single
// element has been read, and the limiter dies of OOM rather than returning an
// error. So the decoder allocates a bounded hint and grows by appending.
func TestALargeAggregateDoesNotTrustItsDeclaredLengthForAllocation(t *testing.T) {
	// First: a genuinely large aggregate still decodes correctly, so the clamp
	// cannot be mistaken for a cap on real replies.
	const n = 3000
	var sb strings.Builder
	sb.WriteString("*" + strconv.Itoa(n) + "\r\n")
	for i := 0; i < n; i++ {
		sb.WriteString(":" + strconv.Itoa(i) + "\r\n")
	}
	v, err := decodeSized(sb.String(), 4096)
	if err != nil {
		t.Fatalf("decoding a %d-element array: %v", n, err)
	}
	if len(v.Elems) != n {
		t.Fatalf("len(Elems) = %d, want %d", len(v.Elems), n)
	}
	for i, e := range v.Elems {
		if e.Int != int64(i) {
			t.Fatalf("Elems[%d].Int = %d, want %d", i, e.Int, i)
		}
	}

	// Second: a header declaring the maximum legal element count, with nothing
	// behind it. This must fail on the truncated stream, having allocated a
	// bounded amount rather than 16 million Values.
	var before, after runtime.MemStats
	runtime.GC()
	runtime.ReadMemStats(&before)
	if _, err := decode("*" + strconv.Itoa(maxAggregateLen) + "\r\n"); err == nil {
		t.Fatal("a huge declared length with no elements decoded successfully")
	}
	runtime.ReadMemStats(&after)

	allocated := after.TotalAlloc - before.TotalAlloc
	// A decoder that preallocated would need maxAggregateLen * sizeof(Value),
	// which is on the order of a gigabyte. The bounded hint is a few kilobytes;
	// 8 MiB leaves ample room for test-harness noise while still failing by two
	// orders of magnitude if the header were trusted.
	const budget = 8 << 20
	if allocated > budget {
		t.Errorf("decoding a %d-element header allocated %d bytes, want under %d: the declared length was trusted",
			maxAggregateLen, allocated, budget)
	}
}

// TestReadValueBoundsNesting prevents a stack-overflow crash, which is not a
// recoverable failure mode: unlike an error, a blown stack takes the whole
// process down and with it every tenant's admission path.
func TestReadValueBoundsNesting(t *testing.T) {
	// maxDepth levels of nesting plus a leaf is legal.
	ok := strings.Repeat("*1\r\n", maxDepth) + ":1\r\n"
	v, err := decodeSized(ok, 4096)
	if err != nil {
		t.Fatalf("nesting to maxDepth (%d) must be accepted, got %v", maxDepth, err)
	}
	// Walk down to confirm the whole chain survived rather than being truncated.
	depth := 0
	for v.Kind == KindArray {
		if len(v.Elems) != 1 {
			t.Fatalf("at depth %d: len(Elems) = %d, want 1", depth, len(v.Elems))
		}
		v = v.Elems[0]
		depth++
	}
	if depth != maxDepth || v.Int != 1 {
		t.Errorf("walked %d levels to %s, want %d levels to integer(1)", depth, showValue(v), maxDepth)
	}

	// One level deeper is a protocol error, not a panic and not a truncated value.
	tooDeep := strings.Repeat("*1\r\n", maxDepth+2) + ":1\r\n"
	if _, err := decode(tooDeep); !errors.Is(err, ErrProtocol) {
		t.Errorf("nesting past maxDepth: error = %v, want one wrapping ErrProtocol", err)
	}
}

// TestReadValueRejectsAnOverlongProtocolLine covers the two ways an unterminated
// line is stopped. Both matter: bufio's buffer is the practical bound on a real
// connection, and maxLineLen is the bound when the buffer is larger than that. A
// stream that never sends CRLF must not grow a buffer without limit.
func TestReadValueRejectsAnOverlongProtocolLine(t *testing.T) {
	t.Run("line longer than the bufio buffer", func(t *testing.T) {
		// A 16-byte buffer is bufio's minimum, so this reaches ErrBufferFull with a
		// tiny input instead of allocating megabytes to prove the point.
		in := "+" + strings.Repeat("x", 64) + "\r\n"
		_, err := decodeSized(in, 16)
		if !errors.Is(err, ErrTooLarge) {
			t.Errorf("error = %v, want one wrapping ErrTooLarge", err)
		}
	})

	t.Run("line longer than maxLineLen", func(t *testing.T) {
		// With a buffer larger than maxLineLen, the explicit length check is the
		// one that fires. Testing it separately means neither bound can be removed
		// without a failure.
		in := "+" + strings.Repeat("x", maxLineLen+10) + "\r\n"
		_, err := decodeSized(in, 2*maxLineLen)
		if !errors.Is(err, ErrTooLarge) {
			t.Errorf("error = %v, want one wrapping ErrTooLarge", err)
		}
	})

	t.Run("a line at the limit is still accepted", func(t *testing.T) {
		// The boundary in the other direction, so the check cannot be made
		// over-strict without a failure either. maxLineLen counts the CRLF.
		payload := strings.Repeat("x", maxLineLen-2)
		v, err := decodeSized("+"+payload+"\r\n", 2*maxLineLen)
		if err != nil {
			t.Fatalf("a line of exactly maxLineLen bytes must be accepted, got %v", err)
		}
		if string(v.Str) != payload {
			t.Errorf("payload round-trip failed: got %d bytes, want %d", len(v.Str), len(payload))
		}
	})
}

// TestReadValueStaysFramedAcrossASequence is the positive form of the desync
// test: several replies on one stream must decode in order, each consuming
// exactly its own bytes. Over-reading or under-reading a single frame is how a
// connection starts handing out the previous caller's reply.
func TestReadValueStaysFramedAcrossASequence(t *testing.T) {
	in := strings.Join([]string{
		"+OK\r\n",
		"$-1\r\n",
		"$0\r\n\r\n",
		"*2\r\n$4\r\na\r\nb\r\n:-1\r\n",
		"%1\r\n+k\r\n$3\r\nv\x00w\r\n",
		"~1\r\n#f\r\n",
		"_\r\n",
		"-ERR last\r\n",
		":7\r\n",
	}, "")
	wantKinds := []Kind{
		KindSimpleString, KindNull, KindBulkString, KindArray,
		KindMap, KindSet, KindNull, KindError, KindInteger,
	}

	r := NewReader(bufio.NewReader(strings.NewReader(in)))
	for i, want := range wantKinds {
		v, err := r.ReadValue()
		if err != nil {
			t.Fatalf("value %d: %v", i, err)
		}
		if v.Kind != want {
			t.Fatalf("value %d: Kind = %s, want %s (the stream lost framing here)", i, v.Kind, want)
		}
	}
	// And the stream must be exactly exhausted: a leftover byte means some frame
	// under-read, which on a socket would be the next caller's problem.
	if _, err := r.ReadValue(); !errors.Is(err, io.EOF) {
		t.Errorf("after the last value, error = %v, want io.EOF (unconsumed bytes remain)", err)
	}
}

// TestReadValueDoesNotAliasTheBufioBuffer guards a subtle lifetime bug.
// bufio.ReadSlice returns a view into its own buffer, so a decoder that handed
// that slice to a caller would see it silently rewritten by the next read — one
// reply's contents appearing inside another's, with no error anywhere.
func TestReadValueDoesNotAliasTheBufioBuffer(t *testing.T) {
	in := "+first-value\r\n+second-value\r\n"
	r := NewReader(bufio.NewReaderSize(strings.NewReader(in), 16))
	first, err := r.ReadValue()
	if err != nil {
		t.Fatalf("first: %v", err)
	}
	keep := string(first.Str)
	if _, err := r.ReadValue(); err != nil {
		t.Fatalf("second: %v", err)
	}
	if string(first.Str) != keep {
		t.Errorf("the first value's payload changed to %q after reading the second; Str aliases the read buffer", first.Str)
	}
	if keep != "first-value" {
		t.Errorf("first value = %q, want %q", keep, "first-value")
	}
}

func TestAppendCommandEncodesAnArrayOfBulkStrings(t *testing.T) {
	tests := []struct {
		name string
		args []Arg
		want string
	}{
		{"single arg", []Arg{String("PING")}, "*1\r\n$4\r\nPING\r\n"},
		{"three args", []Arg{String("SET"), String("k"), Int(42)},
			"*3\r\n$3\r\nSET\r\n$1\r\nk\r\n$2\r\n42\r\n"},
		{"empty string arg", []Arg{String("ECHO"), String("")},
			"*2\r\n$4\r\nECHO\r\n$0\r\n\r\n"},
		{"bytes arg", []Arg{String("GET"), Bytes([]byte("key"))},
			"*2\r\n$3\r\nGET\r\n$3\r\nkey\r\n"},
		{"nil bytes arg", []Arg{String("GET"), Bytes(nil)},
			"*2\r\n$3\r\nGET\r\n$0\r\n\r\n"},
		{"negative int arg", []Arg{String("EXPIRE"), String("k"), Int(-1)},
			"*3\r\n$6\r\nEXPIRE\r\n$1\r\nk\r\n$2\r\n-1\r\n"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := AppendCommand(nil, tc.args...)
			if err != nil {
				t.Fatalf("AppendCommand: %v", err)
			}
			if string(got) != tc.want {
				t.Errorf("AppendCommand = %q, want %q", got, tc.want)
			}
		})
	}
}

func TestAppendCommandRejectsZeroArgs(t *testing.T) {
	// An empty command would encode as "*0\r\n", which Redis accepts and ignores —
	// so the caller would wait for a reply that never comes and eventually poison
	// a healthy connection on a timeout. Failing at the encoder is loud instead.
	dst := []byte("existing")
	got, err := AppendCommand(dst)
	if err == nil {
		t.Fatalf("AppendCommand() with no args = %q, want an error", got)
	}
	if string(got) != "existing" {
		t.Errorf("the destination buffer was modified: %q", got)
	}
}

// TestAppendCommandPreservesTheDestinationBuffer matters because Conn.Do encodes
// into a reused buffer and the pipelining callers append several commands
// back-to-back. An encoder that reset dst would silently drop earlier commands
// in a pipeline while their replies still arrived — the exact reply/caller
// mismatch this package exists to prevent.
func TestAppendCommandPreservesTheDestinationBuffer(t *testing.T) {
	buf, err := AppendCommand(nil, String("PING"))
	if err != nil {
		t.Fatalf("first: %v", err)
	}
	buf, err = AppendCommand(buf, String("GET"), String("k"))
	if err != nil {
		t.Fatalf("second: %v", err)
	}
	want := "*1\r\n$4\r\nPING\r\n*2\r\n$3\r\nGET\r\n$1\r\nk\r\n"
	if string(buf) != want {
		t.Errorf("pipelined encoding = %q, want %q", buf, want)
	}

	// And both commands must decode back out as two frames, in order.
	r := NewReader(bufio.NewReader(bytes.NewReader(buf)))
	for i, want := range [][]string{{"PING"}, {"GET", "k"}} {
		v, err := r.ReadValue()
		if err != nil {
			t.Fatalf("decode command %d: %v", i, err)
		}
		got := argStrings(v)
		if strings.Join(got, "\x00") != strings.Join(want, "\x00") {
			t.Errorf("command %d = %q, want %q", i, got, want)
		}
	}
}

// argStrings flattens a decoded command frame back into its arguments.
func argStrings(v Value) []string {
	out := make([]string, 0, len(v.Elems))
	for _, e := range v.Elems {
		out = append(out, string(e.Str))
	}
	return out
}

// TestAppendCommandIsBinarySafe is the command-injection test.
//
// Tenant identifiers, request IDs and script bodies all reach the encoder from
// outside the process. If commands were sent inline — whitespace-delimited —
// then an argument containing a space or a CRLF would change the command's
// ARITY, and an attacker-supplied tenant name could append a FLUSHALL. Bulk
// strings are length-prefixed, so the assertion here is not just "the bytes come
// back" but "the argument count is unchanged": a payload can never forge a frame
// boundary.
func TestAppendCommandIsBinarySafe(t *testing.T) {
	hostile := []string{
		"plain",
		"with spaces",
		"with\nnewline",
		"with\r\ncrlf",
		"\r\n*1\r\n$8\r\nFLUSHALL\r\n", // a complete injected command
		"$5\r\nhello\r\n",              // a complete injected bulk string
		"*-1\r\n",                      // a null frame
		"with\x00nul\x00bytes",
		"\xff\xfe\x80invalid utf8",
		"", // empty argument
		"quote\"and'apostrophe",
		strings.Repeat("long", 300),
	}
	args := make([]Arg, 0, len(hostile)+1)
	args = append(args, String("SET"))
	for i, h := range hostile {
		// Alternate String and Bytes so both Arg representations are covered.
		if i%2 == 0 {
			args = append(args, String(h))
		} else {
			args = append(args, Bytes([]byte(h)))
		}
	}

	buf, err := AppendCommand(nil, args...)
	if err != nil {
		t.Fatalf("AppendCommand: %v", err)
	}

	r := NewReader(bufio.NewReaderSize(bytes.NewReader(buf), 64*1024))
	v, err := r.ReadValue()
	if err != nil {
		t.Fatalf("decode: %v", err)
	}
	if v.Kind != KindArray {
		t.Fatalf("Kind = %s, want array", v.Kind)
	}
	// The arity assertion is the security property.
	if len(v.Elems) != len(args) {
		t.Fatalf("arity = %d, want %d: a payload forged a frame boundary", len(v.Elems), len(args))
	}
	if string(v.Elems[0].Str) != "SET" {
		t.Errorf("argv[0] = %q, want SET", v.Elems[0].Str)
	}
	for i, h := range hostile {
		if got := string(v.Elems[i+1].Str); got != h {
			t.Errorf("argv[%d] = %q, want %q", i+1, got, h)
		}
	}
	// Nothing may remain: an injected payload must not leave a second frame behind
	// for the server (or, symmetrically, a decoder) to execute.
	if _, err := r.ReadValue(); !errors.Is(err, io.EOF) {
		t.Errorf("bytes remain after the command frame: err = %v, want io.EOF", err)
	}
}

// TestIntArgIsAlwaysDecimal exists because a float-formatted number is a real
// bug this project can produce: token counts and microsecond timestamps are
// large, and "1e+06" is a valid Lua number but not a valid argument to a script
// that compares strings or indexes by exact value.
func TestIntArgIsAlwaysDecimal(t *testing.T) {
	tests := []struct {
		in   int64
		want string
	}{
		{0, "0"},
		{1, "1"},
		{-1, "-1"},
		{1000000, "1000000"},
		{1e15, "1000000000000000"},
		// A microsecond timestamp: ~1.7e15 today, comfortably in the range where a
		// float64 formatter switches to scientific notation.
		{1750000000000000, "1750000000000000"},
		{9007199254740993, "9007199254740993"},
		{math.MaxInt64, "9223372036854775807"},
		{math.MinInt64, "-9223372036854775808"},
	}
	for _, tc := range tests {
		got := string(Int(tc.in).bytes())
		if got != tc.want {
			t.Errorf("Int(%d) = %q, want %q", tc.in, got, tc.want)
		}
		if strings.ContainsAny(got, "eE.+") {
			t.Errorf("Int(%d) = %q, which is not plain decimal", tc.in, got)
		}
	}
}

// TestInt64IsExactAcrossTheFullInt64Range is load-bearing, not a formality.
//
// Redis Lua is Lua 5.1, whose only numeric type is a double, so a script that
// returns a value above 2^53 as a number has already lost precision by the time
// it hits the wire. The scripts in this project therefore return large integers
// as STRINGS, and this method is the only place that exactness is recovered. A
// Int64 implementation that went through a float64 would pass a test using small
// numbers and silently miscount a large tenant's budget.
func TestInt64IsExactAcrossTheFullInt64Range(t *testing.T) {
	values := []int64{
		0, 1, -1, 42, -42,
		1 << 52,
		(1 << 53) - 1,
		1 << 53,       // 9007199254740992: the last integer a float64 holds exactly
		(1 << 53) + 1, // 9007199254740993: the first one it does NOT
		1 << 62,
		math.MaxInt64, // 9223372036854775807
		math.MinInt64, // -9223372036854775808
		math.MaxInt64 - 1,
		math.MinInt64 + 1,
	}
	for _, want := range values {
		text := strconv.FormatInt(want, 10)

		// Through the real decoder, as a bulk string — the exact path a script's
		// large return value takes.
		frame := "$" + strconv.Itoa(len(text)) + "\r\n" + text + "\r\n"
		v, err := decode(frame)
		if err != nil {
			t.Fatalf("decode(%q): %v", frame, err)
		}
		got, err := v.Int64()
		if err != nil {
			t.Fatalf("Int64() on bulk %q: %v", text, err)
		}
		if got != want {
			t.Errorf("bulk %q -> Int64() = %d, want %d", text, got, want)
		}

		// And as a RESP integer, which Redis parses itself.
		intFrame := ":" + text + "\r\n"
		iv, err := decode(intFrame)
		if err != nil {
			t.Fatalf("decode(%q): %v", intFrame, err)
		}
		if got, err := iv.Int64(); err != nil || got != want {
			t.Errorf(":%s -> Int64() = %d, %v; want %d, nil", text, got, err, want)
		}
	}

	// The counterfactual, asserted rather than described: 2^53+1 does not survive a
	// float64, so a decoder that routed this value through one would be wrong here
	// and only here. This is why the value above is in the table.
	const beyondFloat64 = int64(1)<<53 + 1
	if int64(float64(beyondFloat64)) == beyondFloat64 {
		t.Fatal("premise broken: float64 now represents 2^53+1 exactly, so this test no longer proves anything")
	}
}

func TestInt64AcceptsTheTextCarryingKinds(t *testing.T) {
	tests := []struct {
		name string
		in   string
		want int64
	}{
		{"integer", ":123\r\n", 123},
		{"bulk string", "$3\r\n123\r\n", 123},
		{"simple string", "+123\r\n", 123},
		{"big number", "(123\r\n", 123},
		{"verbatim string", "=7\r\ntxt:123\r\n", 0}, // see below: the txt: prefix is not stripped
		{"boolean true", "#t\r\n", 1},
		{"boolean false", "#f\r\n", 0},
		{"negative bulk string", "$4\r\n-123\r\n", -123},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			v, err := decode(tc.in)
			if err != nil {
				t.Fatalf("decode: %v", err)
			}
			got, err := v.Int64()
			if tc.name == "verbatim string" {
				// A verbatim string's payload includes its "txt:" type marker, so it
				// is not a number. Documenting that here rather than pretending the
				// kind is interchangeable with a bulk string: the project never
				// receives one, and if it started to, this is the behaviour.
				if err == nil {
					t.Errorf("Int64() on a verbatim string with a type marker = %d, want an error", got)
				}
				return
			}
			if err != nil {
				t.Fatalf("Int64(): %v", err)
			}
			if got != tc.want {
				t.Errorf("Int64() = %d, want %d", got, tc.want)
			}
		})
	}

	// A verbatim string whose payload happens to be numeric does convert.
	v, err := decode("=3\r\n123\r\n")
	if err != nil {
		t.Fatalf("decode: %v", err)
	}
	if got, err := v.Int64(); err != nil || got != 123 {
		t.Errorf("verbatim 123 -> Int64() = %d, %v; want 123, nil", got, err)
	}
}

// TestInt64RejectsNullAndWrongKinds is about failing loudly. A null returned as
// 0 would be the worst possible default here: "no reservation found" would read
// as "zero tokens held", and the limiter would release budget it never reserved.
func TestInt64RejectsNullAndWrongKinds(t *testing.T) {
	tests := []struct {
		name string
		in   string
	}{
		{"null bulk", "$-1\r\n"},
		{"null array", "*-1\r\n"},
		{"RESP3 null", "_\r\n"},
		{"array", "*1\r\n:1\r\n"},
		{"empty array", "*0\r\n"},
		{"map", "%1\r\n+k\r\n:1\r\n"},
		{"set", "~1\r\n:1\r\n"},
		{"push", ">1\r\n:1\r\n"},
		{"double", ",1.5\r\n"},
		{"error", "-ERR nope\r\n"},
		{"non-numeric bulk string", "$3\r\nabc\r\n"},
		{"empty bulk string", "$0\r\n\r\n"},
		{"bulk string with a float", "$3\r\n1.5\r\n"},
		{"bulk string beyond int64", "$20\r\n99999999999999999999\r\n"},
		{"bulk string with trailing space", "$4\r\n123 \r\n"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			v, err := decode(tc.in)
			if err != nil {
				t.Fatalf("decode(%q): %v", tc.in, err)
			}
			got, err := v.Int64()
			if err == nil {
				t.Fatalf("Int64() = %d, want an error", got)
			}
			if got != 0 {
				t.Errorf("Int64() returned %d alongside an error; want the zero value", got)
			}
		})
	}

	// The zero Value is also not an int64: an accidentally-unset Value must be
	// detectably wrong rather than reading as a legitimate 0.
	var zero Value
	if got, err := zero.Int64(); err == nil {
		t.Errorf("zero Value Int64() = %d, want an error", got)
	}
}

func TestReplyErrorPrefix(t *testing.T) {
	tests := []struct {
		msg  string
		want string
	}{
		{"NOSCRIPT foo", "NOSCRIPT"},
		{"WRONGTYPE Operation against a key holding the wrong kind of value", "WRONGTYPE"},
		{"ERR unknown command", "ERR"},
		{"LOADING Redis is loading the dataset in memory", "LOADING"},
		{"READONLY You can't write against a read only replica.", "READONLY"},
		// A single-word message is entirely the class name.
		{"NOSCRIPT", "NOSCRIPT"},
		{"MASTERDOWN", "MASTERDOWN"},
		// A message that does not start with an upper-case word has no class. The
		// alternative — returning the first word regardless — would let a
		// server-controlled string masquerade as a class the caller switches on.
		{"noscript foo", ""},
		{"err lowercase", ""},
		{"Mixed Case", ""},
		{"", ""},
		{" leading space", ""},
		{"-ERR with a dash", ""},
		{"ERR1 with a digit", ""},
		// The prefix stops at the first space, so a class followed by anything is
		// still recognised.
		{"NOSCRIPT  double space", "NOSCRIPT"},
		{"CROSSSLOT Keys in request don't hash to the same slot", "CROSSSLOT"},
	}
	for _, tc := range tests {
		e := &ReplyError{Msg: tc.msg}
		if got := e.Prefix(); got != tc.want {
			t.Errorf("ReplyError{%q}.Prefix() = %q, want %q", tc.msg, got, tc.want)
		}
	}
}

// TestIsPrefixThroughWrappedErrors is the form callers actually use. The
// NOSCRIPT recovery path in rscript sees an error that has been wrapped by
// Conn.Do and possibly again by its own caller, so prefix matching has to work
// through errors.As rather than on a bare *ReplyError.
func TestIsPrefixThroughWrappedErrors(t *testing.T) {
	base := &ReplyError{Msg: "NOSCRIPT No matching script. Please use EVAL."}
	wrapped := fmt.Errorf("resp: read: %w", base)
	doubleWrapped := fmt.Errorf("rscript: eval: %w", wrapped)

	for _, err := range []error{base, wrapped, doubleWrapped} {
		if !IsPrefix(err, "NOSCRIPT") {
			t.Errorf("IsPrefix(%v, NOSCRIPT) = false, want true", err)
		}
		if IsPrefix(err, "WRONGTYPE") {
			t.Errorf("IsPrefix(%v, WRONGTYPE) = true, want false", err)
		}
		// Prefix matching must be exact, not a substring test: a "NOSCRIPTX" class
		// invented later must not be mistaken for NOSCRIPT.
		if IsPrefix(err, "NOSCRIPT No matching script. Please use EVAL.") {
			t.Errorf("IsPrefix matched the whole message for %v", err)
		}
		if IsPrefix(err, "NOSCRIP") {
			t.Errorf("IsPrefix matched a truncated class for %v", err)
		}
	}

	// A non-reply error is not a prefix match, whatever it says. This is what keeps
	// a transport failure from being mistaken for a NOSCRIPT and retried on a
	// connection whose position is unknown.
	if IsPrefix(errors.New("NOSCRIPT but not a reply"), "NOSCRIPT") {
		t.Error("IsPrefix matched a plain error whose text happens to start with the class")
	}
	if IsPrefix(fmt.Errorf("resp: read: %w", ErrProtocol), "ERR") {
		t.Error("IsPrefix matched a protocol error")
	}
	if IsPrefix(nil, "ERR") {
		t.Error("IsPrefix(nil) = true")
	}
}

func TestValueText(t *testing.T) {
	tests := []struct {
		name string
		in   string
		want string
	}{
		{"simple string", "+OK\r\n", "OK"},
		{"bulk string", "$3\r\nfoo\r\n", "foo"},
		{"empty bulk string", "$0\r\n\r\n", ""},
		{"bulk string with binary content", "$3\r\na\x00b\r\n", "a\x00b"},
		{"error", "-ERR nope\r\n", "ERR nope"},
		// Integers render in decimal so a caller reading a field Redis may send
		// either as :N or as $N does not have to branch on the kind.
		{"integer", ":123\r\n", "123"},
		{"negative integer", ":-123\r\n", "-123"},
		{"max int64", ":9223372036854775807\r\n", "9223372036854775807"},
		{"double", ",1.5\r\n", "1.5"},
		{"big number", "(12345678901234567890123\r\n", "12345678901234567890123"},
		{"verbatim string", "=7\r\ntxt:abc\r\n", "txt:abc"},
		{"boolean true", "#t\r\n", "1"},
		{"boolean false", "#f\r\n", "0"},
		// Aggregates and nulls have no text form. Returning "" rather than
		// improvising a rendering keeps a kind confusion visible at the call site.
		{"null", "_\r\n", ""},
		{"null bulk", "$-1\r\n", ""},
		{"array", "*1\r\n:1\r\n", ""},
		{"map", "%1\r\n+k\r\n:1\r\n", ""},
		{"set", "~1\r\n:1\r\n", ""},
		{"push", ">1\r\n:1\r\n", ""},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			v, err := decode(tc.in)
			if err != nil {
				t.Fatalf("decode: %v", err)
			}
			if got := v.Text(); got != tc.want {
				t.Errorf("Text() = %q, want %q", got, tc.want)
			}
		})
	}

	var zero Value
	if got := zero.Text(); got != "" {
		t.Errorf("zero Value Text() = %q, want empty", got)
	}
}

func TestIsNull(t *testing.T) {
	nulls := []string{"$-1\r\n", "*-1\r\n", "_\r\n", "~-1\r\n", ">-1\r\n"}
	for _, in := range nulls {
		v, err := decode(in)
		if err != nil {
			t.Fatalf("decode(%q): %v", in, err)
		}
		if !v.IsNull() {
			t.Errorf("decode(%q).IsNull() = false, want true", in)
		}
	}
	notNulls := []string{"+OK\r\n", "$0\r\n\r\n", "*0\r\n", ":0\r\n", "#f\r\n", "-ERR x\r\n"}
	for _, in := range notNulls {
		v, err := decode(in)
		if err != nil {
			t.Fatalf("decode(%q): %v", in, err)
		}
		if v.IsNull() {
			t.Errorf("decode(%q).IsNull() = true, want false", in)
		}
	}
	// The zero Value is KindInvalid, which is not null. That is the point of
	// KindInvalid being the zero value: an unset Value must not read as a
	// legitimate "missing key".
	var zero Value
	if zero.IsNull() {
		t.Error("zero Value reported IsNull; an unset value must be detectably invalid, not null")
	}
	if zero.Kind != KindInvalid {
		t.Errorf("zero Value Kind = %s, want invalid", zero.Kind)
	}
}

func TestKindString(t *testing.T) {
	want := map[Kind]string{
		KindInvalid:      "invalid",
		KindSimpleString: "simple-string",
		KindError:        "error",
		KindInteger:      "integer",
		KindBulkString:   "bulk-string",
		KindNull:         "null",
		KindArray:        "array",
		KindDouble:       "double",
		KindBoolean:      "boolean",
		KindMap:          "map",
		KindSet:          "set",
		KindPush:         "push",
		KindBigNumber:    "big-number",
		KindVerbatim:     "verbatim",
	}
	for k, s := range want {
		if got := k.String(); got != s {
			t.Errorf("Kind(%d).String() = %q, want %q", k, got, s)
		}
	}
	// An unnamed kind must not render as a legitimate one.
	if got := Kind(200).String(); got != "invalid" {
		t.Errorf("Kind(200).String() = %q, want %q", got, "invalid")
	}
	// Every named kind must have a distinct name, so an "unexpected kind" error
	// message actually identifies the kind.
	seen := make(map[string]Kind, len(want))
	for k, s := range want {
		if prev, dup := seen[s]; dup {
			t.Errorf("kinds %d and %d share the name %q", prev, k, s)
		}
		seen[s] = k
	}
}

// FuzzReadValue asserts the one property a decoder on a network boundary must
// have unconditionally: arbitrary bytes produce a value or an error, never a
// panic. A panic here is a process crash triggered by whatever is on the other
// end of the socket, which for a limiter means every tenant's requests fail at
// once.
func FuzzReadValue(f *testing.F) {
	seeds := []string{
		"+OK\r\n",
		"-ERR bad\r\n",
		":42\r\n",
		"$3\r\nfoo\r\n",
		"$-1\r\n",
		"$0\r\n\r\n",
		"*2\r\n$3\r\nfoo\r\n:1\r\n",
		"*-1\r\n",
		"*0\r\n",
		"*2\r\n*1\r\n:1\r\n+x\r\n",
		"_\r\n",
		",3.14\r\n",
		"#t\r\n",
		"#f\r\n",
		"%2\r\n+a\r\n:1\r\n+b\r\n:2\r\n",
		"~2\r\n+a\r\n+b\r\n",
		">2\r\n$7\r\nmessage\r\n$1\r\nx\r\n",
		"(123456789012345678901234567890\r\n",
		"=15\r\ntxt:Some string\r\n",
		// Malformed and adversarial seeds, so the mutator starts near the
		// interesting boundaries rather than having to find them.
		"",
		"\r\n",
		"+OK\n",
		"!bad\r\n",
		"$abc\r\nx\r\n",
		"$-2\r\n",
		"*-2\r\n",
		"$5\r\nhel",
		"%1\r\n+k\r\n",
		"$999999999999999999999\r\n",
		"*99999999\r\n",
		strings.Repeat("*1\r\n", 40) + ":1\r\n",
		"#\r\n",
		"$1\r\nab\r\n",
	}
	for _, s := range seeds {
		f.Add([]byte(s))
	}

	f.Fuzz(func(t *testing.T, in []byte) {
		// A declared bulk length is validated but still trusted for the allocation,
		// up to Redis's own 512 MiB ceiling. Honouring that in the fuzzer would
		// spend the whole budget zeroing memory, so inputs that only prove "a large
		// length allocates a large buffer" are skipped; the size-limit tests above
		// cover the boundary deterministically.
		if len(in) < 32 && bytes.ContainsAny(in, "$=") {
			if declaresHugeLength(in) {
				t.Skip()
			}
		}
		v, err := NewReader(bufio.NewReaderSize(bytes.NewReader(in), 4096)).ReadValue()
		if err != nil {
			return
		}
		// A successful decode must produce a usable value. A nil error paired with
		// the zero Value would mean the caller is handed KindInvalid and has to
		// guess, which is the ambiguity the discriminated Kind exists to remove.
		if v.Kind == KindInvalid {
			t.Fatalf("ReadValue(%q) returned no error and an invalid kind", in)
		}
		// The accessors must be total: none of them may panic on any decoded value.
		_ = v.Text()
		_ = v.IsNull()
		_, _ = v.Int64()
		_ = v.Error()
		_ = v.Kind.String()
	})
}

// declaresHugeLength reports whether in looks like a bulk or verbatim header
// with a length big enough to make the decoder allocate hundreds of megabytes.
func declaresHugeLength(in []byte) bool {
	for i := 0; i < len(in); i++ {
		if in[i] != '$' && in[i] != '=' {
			continue
		}
		j := i + 1
		if j < len(in) && (in[j] == '+' || in[j] == '-') {
			j++
		}
		start := j
		for j < len(in) && in[j] >= '0' && in[j] <= '9' {
			j++
		}
		if j == start {
			continue
		}
		n, err := strconv.ParseInt(string(in[start:j]), 10, 64)
		if err == nil && n > 1<<20 {
			return true
		}
	}
	return false
}

// FuzzCommandRoundTrip asserts the encoder's security property as a round-trip
// law: whatever bytes go in as arguments come back out as the SAME NUMBER of
// arguments with the same contents. That is precisely "an argument cannot forge
// a frame boundary" — the property that makes a tenant-supplied identifier safe
// to put in a command, and the one an inline-command encoder would violate.
func FuzzCommandRoundTrip(f *testing.F) {
	f.Add([]byte("GET"), []byte("key"), []byte("value"))
	f.Add([]byte("SET"), []byte(""), []byte(""))
	f.Add([]byte("EVALSHA"), []byte("\r\n"), []byte("*1\r\n$8\r\nFLUSHALL\r\n"))
	f.Add([]byte("\x00"), []byte("\xff\xfe"), []byte("a b c"))
	f.Add([]byte("*"), []byte("$-1\r\n"), []byte("\n\r"))
	f.Add([]byte(""), []byte(""), []byte(""))

	f.Fuzz(func(t *testing.T, a, b, c []byte) {
		args := []Arg{Bytes(a), String(string(b)), Bytes(c)}
		buf, err := AppendCommand(nil, args...)
		if err != nil {
			t.Fatalf("AppendCommand on %d args returned %v", len(args), err)
		}
		// A generous buffer: the reader's line limit applies to the length prefixes,
		// which are short, but a fuzzer-sized payload still has to fit the frame.
		br := bufio.NewReaderSize(bytes.NewReader(buf), 64*1024)
		v, err := NewReader(br).ReadValue()
		if err != nil {
			t.Fatalf("decoding an encoded command failed: %v (encoded %q)", err, buf)
		}
		if v.Kind != KindArray {
			t.Fatalf("Kind = %s, want array", v.Kind)
		}
		if len(v.Elems) != len(args) {
			t.Fatalf("arity = %d, want %d: an argument forged a frame boundary (encoded %q)",
				len(v.Elems), len(args), buf)
		}
		for i, want := range [][]byte{a, b, c} {
			if v.Elems[i].Kind != KindBulkString {
				t.Errorf("argv[%d] kind = %s, want bulk-string", i, v.Elems[i].Kind)
			}
			if !bytes.Equal(v.Elems[i].Str, want) {
				t.Errorf("argv[%d] = %q, want %q", i, v.Elems[i].Str, want)
			}
		}
		// Nothing may be left over: a trailing frame would be a second command the
		// caller never wrote.
		if _, err := br.ReadByte(); !errors.Is(err, io.EOF) {
			t.Errorf("unconsumed bytes after the command frame (encoded %q)", buf)
		}
	})
}
