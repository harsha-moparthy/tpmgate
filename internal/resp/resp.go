// Package resp implements the subset of the Redis serialization protocol this
// project needs, together with a connection pool, in stdlib Go.
//
// WHY NOT A REDIS CLIENT LIBRARY. A rate limiter is in the request path of
// every call an AI product serves, so its dependency tree is its attack surface
// and its p99 is its reputation. But there is a second, more specific reason
// here, and it is about failure semantics rather than taste.
//
// Every enforcement decision this project makes is a Lua script evaluated on
// the Redis server. That means the correctness of the limiter reduces to one
// property of this package: a reply must never be delivered to the wrong
// caller. A connection that is returned to the pool while it still has unread
// bytes on it — because a read timed out halfway through a reply, say — hands
// the *next* borrower the *previous* borrower's reply. In a limiter, that is
// one tenant receiving another tenant's admission decision: tenant A is told it
// has headroom because tenant B did, and the bound the whole project claims is
// silently void. It does not look like a bug; it looks like a slightly generous
// limiter.
//
// So this package treats connection desynchronization as the failure mode to
// design against, and makes it structurally impossible rather than unlikely:
// any error that is not a well-formed error *reply* poisons the connection, and
// a poisoned connection is closed instead of reused (see Conn.Poisoned and
// Pool.Put). Protocol errors and I/O errors are therefore not "retry on the
// same connection" situations, ever. Writing the codec is what makes that rule
// checkable in one place; wrapping a library would have left it as an
// assumption about the library's internals.
//
// WHAT IS AND IS NOT HERE. Commands are always sent as RESP arrays of bulk
// strings (never inline), which is binary-safe and what every real client does.
// The reader understands RESP2 in full and the RESP3 additions this project
// might encounter (null, double, boolean, big number, verbatim string, map,
// set, push), so pointing the limiter at a server in RESP3 mode does not
// silently misparse. There is no cluster support, no pub/sub, no sentinel
// discovery: see the project README's limitations section, which says so rather
// than implying otherwise.
package resp

import (
	"bufio"
	"errors"
	"fmt"
	"io"
	"strconv"
)

// Kind discriminates the reply types this package can decode.
type Kind uint8

// Reply kinds. KindInvalid is the zero value so that an accidentally-unset
// Value is detectably wrong rather than reading as a legitimate empty reply —
// the same reasoning applied to every "unset" sentinel in this codebase.
const (
	KindInvalid      Kind = iota
	KindSimpleString      // +OK
	KindError             // -ERR ...
	KindInteger           // :123
	KindBulkString        // $3\r\nfoo
	KindNull              // $-1 / *-1 (RESP2), _ (RESP3)
	KindArray             // *2 ...
	KindDouble            // ,3.14 (RESP3)
	KindBoolean           // #t / #f (RESP3)
	KindMap               // %2 ... (RESP3)
	KindSet               // ~2 ... (RESP3)
	KindPush              // >4 ... (RESP3)
	KindBigNumber         // (1234567... (RESP3)
	KindVerbatim          // =15\r\ntxt:... (RESP3)
)

// String names the kind for error messages.
func (k Kind) String() string {
	switch k {
	case KindSimpleString:
		return "simple-string"
	case KindError:
		return "error"
	case KindInteger:
		return "integer"
	case KindBulkString:
		return "bulk-string"
	case KindNull:
		return "null"
	case KindArray:
		return "array"
	case KindDouble:
		return "double"
	case KindBoolean:
		return "boolean"
	case KindMap:
		return "map"
	case KindSet:
		return "set"
	case KindPush:
		return "push"
	case KindBigNumber:
		return "big-number"
	case KindVerbatim:
		return "verbatim"
	default:
		return "invalid"
	}
}

// Value is a decoded Redis reply.
//
// It is a discriminated struct rather than an `any` holding one of several
// concrete types. The reason is not performance: it is that a type switch on
// `any` has a default branch that is easy to leave as a silent fallthrough,
// whereas a Kind that a caller does not handle shows up as an explicit
// "unexpected kind" error. In a limiter, a script reply misread as the wrong
// shape is an admission decision misread, so the parsing layer is built to
// make that loud.
type Value struct {
	Kind Kind

	// Str carries the payload of simple strings, errors, bulk strings, big
	// numbers, and verbatim strings, and the raw text of doubles.
	//
	// Big numbers and verbatim doubles are deliberately kept as text. Redis Lua
	// is Lua 5.1, whose only numeric type is a double, so any value a script
	// computes above 2^53 loses precision if it is round-tripped through a Lua
	// number — and this project's accounting relies on exact integers. Keeping
	// the text lets the Go side parse it into an int64 exactly. See the
	// limiter's package doc, where that constraint is load-bearing.
	Str []byte

	// Int carries integer replies. Redis sends these as decimal text and they
	// are parsed into an int64 here, so unlike a value that passed through Lua
	// they are exact across the whole int64 range.
	Int int64

	// Bool carries RESP3 boolean replies.
	Bool bool

	// Elems carries the members of arrays, sets, pushes, and maps. A map is
	// stored flattened as key, value, key, value, which is how Redis sends it.
	Elems []Value
}

// Protocol-level failures. These are distinct from an error *reply*: a
// -WRONGTYPE from Redis is a well-formed frame and a normal Go error, whereas
// these mean the byte stream itself could not be interpreted, which means the
// connection's position is no longer known and it must not be reused.
var (
	// ErrProtocol means the server sent bytes this codec could not interpret.
	ErrProtocol = errors.New("resp: protocol error")

	// ErrTooLarge means a declared length exceeded the sanity limits below. It
	// is a protocol error, not a resource error: a well-behaved Redis never
	// sends one, so the alternative to rejecting it is allocating whatever a
	// compromised or confused server asks for.
	ErrTooLarge = errors.New("resp: reply exceeds size limit")
)

// Size limits. These exist so that a corrupt or hostile length prefix cannot
// turn one reply into an out-of-memory kill.
const (
	// maxBulkLen matches Redis's own 512 MiB proto-max-bulk-len ceiling. A
	// larger declared length is a protocol error rather than a big allocation.
	maxBulkLen = 512 * 1024 * 1024

	// maxAggregateLen bounds the element count of an aggregate reply.
	maxAggregateLen = 16 * 1024 * 1024

	// maxDepth bounds nesting. Redis does not nest deeply, but a decoder that
	// recurses on attacker-influenced depth is a stack-overflow crash, which is
	// not a failure mode a limiter should have.
	maxDepth = 32

	// maxLineLen bounds a single protocol line (the length prefixes, simple
	// strings, and error messages). Without it, a stream that never sends CRLF
	// grows a buffer forever.
	maxLineLen = 64 * 1024
)

// Error reports the error reply carried by v, or nil if v is not an error.
func (v Value) Error() error {
	if v.Kind != KindError {
		return nil
	}
	return &ReplyError{Msg: string(v.Str)}
}

// ReplyError is a well-formed error reply from Redis. It is a normal error: the
// connection that produced it is still perfectly usable, which is exactly why
// it is a distinct type from ErrProtocol.
type ReplyError struct{ Msg string }

func (e *ReplyError) Error() string { return "redis: " + e.Msg }

// Prefix returns the leading upper-case word of the error message, which is how
// Redis names error classes ("NOSCRIPT", "WRONGTYPE", "LOADING", "READONLY").
// Callers switch on this instead of substring-matching the whole message; the
// prefix is the part Redis treats as stable.
func (e *ReplyError) Prefix() string {
	for i := 0; i < len(e.Msg); i++ {
		if e.Msg[i] == ' ' {
			return e.Msg[:i]
		}
		if e.Msg[i] < 'A' || e.Msg[i] > 'Z' {
			return ""
		}
	}
	return e.Msg
}

// IsPrefix reports whether err is a Redis error reply whose class is prefix.
func IsPrefix(err error, prefix string) bool {
	var re *ReplyError
	if errors.As(err, &re) {
		return re.Prefix() == prefix
	}
	return false
}

// Text returns the value as a string. Integers and doubles render in decimal so
// that a caller reading a field which Redis may send either as an integer or as
// a bulk string does not have to branch.
func (v Value) Text() string {
	switch v.Kind {
	case KindSimpleString, KindBulkString, KindBigNumber, KindVerbatim, KindError:
		return string(v.Str)
	case KindInteger:
		return strconv.FormatInt(v.Int, 10)
	case KindDouble:
		return string(v.Str)
	case KindBoolean:
		if v.Bool {
			return "1"
		}
		return "0"
	default:
		return ""
	}
}

// IsNull reports whether the reply was a null (RESP2 $-1/*-1 or RESP3 _).
func (v Value) IsNull() bool { return v.Kind == KindNull }

// Int64 returns the value as an int64.
//
// A bulk string is parsed as decimal text, which is the path that matters for
// this project: a Lua script that must return a value above 2^53 exactly
// returns it as a string (because Lua 5.1 would otherwise round it through a
// double), and this is where that string becomes an exact integer again.
func (v Value) Int64() (int64, error) {
	switch v.Kind {
	case KindInteger:
		return v.Int, nil
	case KindBulkString, KindSimpleString, KindBigNumber, KindVerbatim:
		n, err := strconv.ParseInt(string(v.Str), 10, 64)
		if err != nil {
			return 0, fmt.Errorf("resp: %q is not an int64: %w", v.Str, err)
		}
		return n, nil
	case KindBoolean:
		if v.Bool {
			return 1, nil
		}
		return 0, nil
	case KindNull:
		return 0, errors.New("resp: null reply is not an int64")
	default:
		return 0, fmt.Errorf("resp: %s reply is not an int64", v.Kind)
	}
}

// AppendCommand encodes args as a RESP array of bulk strings.
//
// Commands are always sent in this form, never as an inline command. Inline
// commands are whitespace-delimited, so any argument containing a space or a
// newline changes the command's arity — which for a limiter means an argument
// derived from a tenant identifier could inject a command. Bulk strings are
// length-prefixed and therefore binary-safe by construction.
func AppendCommand(dst []byte, args ...Arg) ([]byte, error) {
	if len(args) == 0 {
		return dst, errors.New("resp: command with no arguments")
	}
	dst = append(dst, '*')
	dst = strconv.AppendInt(dst, int64(len(args)), 10)
	dst = append(dst, '\r', '\n')
	for _, a := range args {
		b := a.bytes()
		dst = append(dst, '$')
		dst = strconv.AppendInt(dst, int64(len(b)), 10)
		dst = append(dst, '\r', '\n')
		dst = append(dst, b...)
		dst = append(dst, '\r', '\n')
	}
	return dst, nil
}

// Arg is one command argument.
//
// It is a concrete type rather than `any` so that "how does this Go value
// become Redis bytes?" is answered at the call site by a named constructor
// instead of by a reflective default deep inside the encoder. The specific
// thing being prevented: a float64 argument silently formatted in scientific
// notation. Every numeric argument this project sends is a count of tokens or a
// microsecond timestamp that a Lua script will read, and `1e+06` parses in Lua
// as a number but is not what a script comparing strings expects.
type Arg struct {
	s   string
	b   []byte
	raw bool // true when b holds the payload
}

func (a Arg) bytes() []byte {
	if a.raw {
		return a.b
	}
	return []byte(a.s)
}

// String makes a string argument.
func String(s string) Arg { return Arg{s: s} }

// Bytes makes a binary argument. The slice is not copied, so callers must not
// mutate it until the command has been written.
func Bytes(b []byte) Arg { return Arg{b: b, raw: true} }

// Int makes a decimal integer argument. Always base-10, never scientific
// notation, which is what the Lua side's tonumber and string comparisons need.
func Int(n int64) Arg { return Arg{s: strconv.FormatInt(n, 10)} }

// Reader decodes replies from a buffered stream.
//
// It is a distinct type from Conn so that the codec can be unit-tested and
// fuzzed against byte slices with no socket involved. Framing is the one layer
// here where a bug corrupts every subsequent reply rather than failing loudly,
// which is the same reasoning that put a fuzz target on it.
type Reader struct {
	br *bufio.Reader
}

// NewReader wraps br.
func NewReader(br *bufio.Reader) *Reader { return &Reader{br: br} }

// ReadValue decodes one reply.
//
// An error reply is returned as a Value of KindError with a nil error: it is a
// successful decode of a message that happens to convey failure. A non-nil
// error means the stream could not be decoded or could not be read, and in both
// cases the caller must assume the connection's position is unknown.
func (r *Reader) ReadValue() (Value, error) {
	return r.readValue(0)
}

func (r *Reader) readValue(depth int) (Value, error) {
	if depth > maxDepth {
		return Value{}, fmt.Errorf("%w: nesting deeper than %d", ErrProtocol, maxDepth)
	}
	prefix, err := r.br.ReadByte()
	if err != nil {
		return Value{}, err
	}
	line, err := r.readLine()
	if err != nil {
		return Value{}, err
	}
	switch prefix {
	case '+':
		return Value{Kind: KindSimpleString, Str: line}, nil
	case '-':
		return Value{Kind: KindError, Str: line}, nil
	case ':':
		n, err := parseInt(line)
		if err != nil {
			return Value{}, err
		}
		return Value{Kind: KindInteger, Int: n}, nil
	case '$':
		return r.readBulk(line, KindBulkString)
	case '=':
		return r.readBulk(line, KindVerbatim)
	case '*':
		return r.readAggregate(line, KindArray, 1, depth)
	case '~':
		return r.readAggregate(line, KindSet, 1, depth)
	case '>':
		return r.readAggregate(line, KindPush, 1, depth)
	case '%':
		// A map declares its length in pairs, so the element count is double.
		return r.readAggregate(line, KindMap, 2, depth)
	case '_':
		return Value{Kind: KindNull}, nil
	case ',':
		return Value{Kind: KindDouble, Str: line}, nil
	case '#':
		if len(line) != 1 || (line[0] != 't' && line[0] != 'f') {
			return Value{}, fmt.Errorf("%w: bad boolean %q", ErrProtocol, line)
		}
		return Value{Kind: KindBoolean, Bool: line[0] == 't'}, nil
	case '(':
		return Value{Kind: KindBigNumber, Str: line}, nil
	default:
		return Value{}, fmt.Errorf("%w: unknown type byte %q", ErrProtocol, prefix)
	}
}

// readBulk reads a length-prefixed payload. A negative length is RESP2's null.
func (r *Reader) readBulk(line []byte, kind Kind) (Value, error) {
	n, err := parseInt(line)
	if err != nil {
		return Value{}, err
	}
	if n < 0 {
		// RESP2 encodes null as $-1. Only exactly -1 is legal; anything else is
		// a malformed length rather than a null, and conflating the two would
		// let a corrupt frame read as a legitimate "missing key".
		if n == -1 {
			return Value{Kind: KindNull}, nil
		}
		return Value{}, fmt.Errorf("%w: negative bulk length %d", ErrProtocol, n)
	}
	if n > maxBulkLen {
		return Value{}, fmt.Errorf("%w: bulk length %d", ErrTooLarge, n)
	}
	buf := make([]byte, n+2) // payload plus the trailing CRLF
	if _, err := io.ReadFull(r.br, buf); err != nil {
		return Value{}, err
	}
	if buf[n] != '\r' || buf[n+1] != '\n' {
		return Value{}, fmt.Errorf("%w: bulk payload not CRLF-terminated", ErrProtocol)
	}
	return Value{Kind: kind, Str: buf[:n]}, nil
}

// readAggregate reads a container reply. perDecl is how many elements each unit
// of the declared length contributes: 1 for arrays, 2 for maps.
func (r *Reader) readAggregate(line []byte, kind Kind, perDecl int64, depth int) (Value, error) {
	n, err := parseInt(line)
	if err != nil {
		return Value{}, err
	}
	if n < 0 {
		if n == -1 {
			// RESP2's null array. Distinct from an empty array: a null array is
			// how Redis reports "no result" for some commands, and flattening it
			// to an empty array would erase that distinction.
			return Value{Kind: KindNull}, nil
		}
		return Value{}, fmt.Errorf("%w: negative aggregate length %d", ErrProtocol, n)
	}
	total := n * perDecl
	if n > maxAggregateLen || total > maxAggregateLen {
		return Value{}, fmt.Errorf("%w: aggregate length %d", ErrTooLarge, n)
	}
	// Preallocate a bounded amount and grow by appending. Trusting the declared
	// length for the initial allocation lets one bad frame ask for gigabytes.
	capHint := total
	if capHint > 1024 {
		capHint = 1024
	}
	out := Value{Kind: kind, Elems: make([]Value, 0, capHint)}
	for i := int64(0); i < total; i++ {
		el, err := r.readValue(depth + 1)
		if err != nil {
			return Value{}, err
		}
		out.Elems = append(out.Elems, el)
	}
	return out, nil
}

// readLine reads through the next CRLF and returns the content without it.
//
// It insists on CRLF rather than accepting a bare LF. A decoder that accepts
// either will, on a stream that has drifted by one byte, resynchronize onto a
// boundary that is not a real one and keep going — turning a loud framing error
// into silently wrong values.
func (r *Reader) readLine() ([]byte, error) {
	line, err := r.br.ReadSlice('\n')
	if err != nil {
		if errors.Is(err, bufio.ErrBufferFull) {
			return nil, fmt.Errorf("%w: protocol line longer than the read buffer", ErrTooLarge)
		}
		return nil, err
	}
	if len(line) > maxLineLen {
		return nil, fmt.Errorf("%w: protocol line of %d bytes", ErrTooLarge, len(line))
	}
	if len(line) < 2 || line[len(line)-2] != '\r' {
		return nil, fmt.Errorf("%w: line not CRLF-terminated", ErrProtocol)
	}
	// ReadSlice returns a view into the bufio buffer, which the next read will
	// overwrite. Copy before handing it to a caller that keeps it.
	out := make([]byte, len(line)-2)
	copy(out, line[:len(line)-2])
	return out, nil
}

// parseInt parses a decimal integer from a protocol line, reporting a protocol
// error (not a plain parse error) because a malformed length prefix means the
// stream position is lost.
func parseInt(line []byte) (int64, error) {
	n, err := strconv.ParseInt(string(line), 10, 64)
	if err != nil {
		return 0, fmt.Errorf("%w: %q is not an integer", ErrProtocol, line)
	}
	return n, nil
}
