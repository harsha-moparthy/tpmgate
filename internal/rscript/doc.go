// Package rscript holds the Lua scripts that make up the limiter's enforcement
// core, and the loader that runs them.
//
// WHY THE DECISION LIVES IN LUA. Admission is a read-modify-write: look at what
// a tenant has spent and holds, decide whether a new request fits, and if it
// does, take the room. Split across a network round trip, that sequence has a
// window in which two gateway nodes both read the same headroom and both admit
// into it — and the overshoot scales with the number of nodes exactly when a
// tenant is being hammered, which is when the limit matters. Redis evaluates a
// script atomically against its whole keyspace, so putting the decision in a
// script closes the window without a lock, a watch/retry loop, or a consensus
// protocol. That is the entire reason Redis is the conventional answer to
// distributed rate limiting, and it is the reason here.
//
// The rule this package follows without exception: every decision that reads
// state and then mutates it based on what it read happens inside one script.
// A Go-side "check then call" is the bug this design exists to prevent, so
// there is no exported function here that returns state for the caller to
// branch on before writing.
//
// # The Lua 5.1 numeric trap, which shapes every script here
//
// Redis embeds Lua 5.1. Lua 5.1 has exactly one numeric type: the IEEE-754
// double. It has no integers. Every arithmetic operation a script performs is
// therefore a floating-point operation, exact only while values stay within
// 2^53 (9007199254740992).
//
// Two consequences are load-bearing, and both were confirmed against the real
// server rather than assumed:
//
//  1. tostring(n) on a large number renders in scientific notation with 14
//     significant digits. A microsecond-resolution timestamp is 16 digits, so
//     tostring(1785415847549700) yields "1.7854158475497e+15". Written into a
//     Redis field, that string is a corrupted timestamp — and it round-trips
//     through tonumber() without error, so nothing detects it. Every script
//     here formats integers with string.format("%d", n), never tostring(n).
//
//  2. A value above 2^53 read out of Redis into a Lua number loses precision
//     silently. Confirmed: a counter holding 9007199254740993, read with GET
//     and passed through tonumber(), comes back 9007199254740992. It is off by
//     one with no error anywhere.
//
// Point 2 is why token counters here are bounded to a per-window magnitude that
// cannot approach 2^53 (a window's token total is at most limit × a small
// factor, and a limit large enough to matter is still ~1e9), and why any value
// that could exceed it is kept as a string and parsed on the Go side. The
// scripts state which of their fields are which. This is the kind of constraint
// that is invisible until an accounting total is wrong by one unit and no log
// line explains it, so it is written down here rather than discovered later.
//
// # Why EVALSHA with NOSCRIPT recovery, and not FUNCTION
//
// Scripts are loaded with SCRIPT LOAD and invoked by SHA-1 digest, which keeps
// the per-request payload at 40 bytes instead of several kilobytes of source.
// A Redis that has been restarted or had SCRIPT FLUSH called on it replies
// NOSCRIPT; the loader catches exactly that error class, reloads, and retries
// once. Without that recovery a Redis restart turns into a total limiter
// outage that only a redeploy fixes.
//
// Redis Functions (FUNCTION LOAD, Redis 7+) would be the more modern choice and
// would survive restarts when persisted. They are not used because a function
// library is registered state on the server: two versions of this project
// pointed at one Redis would fight over the library name, and the failure — an
// older node's semantics silently applied to a newer node's requests — is worse
// than the problem being solved. A digest is content-addressed, so two versions
// coexist by construction.
//
// # Key naming and why every script declares its keys
//
// All keys are passed as KEYS, never constructed from ARGV inside a script.
// Redis Cluster routes a script by its declared keys, so a script that builds
// key names internally works on a single node and breaks on a cluster — the
// kind of thing that is discovered during a migration under load. This project
// does not support cluster mode (the README says so), but the scripts are
// written so that constraint is not the reason.
package rscript
