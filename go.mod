module github.com/harsha-moparthy/tpmgate

go 1.26

// No dependencies, deliberately — including no Redis client.
//
// A rate limiter sits in front of every request an AI product serves, so its
// dependency tree is its attack surface and its p99 is its reputation. The
// subset of RESP this project needs (a pipelined request/response codec, a
// connection pool with strict desync detection, EVALSHA with NOSCRIPT
// recovery) is small enough to implement correctly and test properly — and
// implementing it is what makes the pool's failure semantics auditable, which
// matters here because a desynchronized connection returned to the pool hands
// one tenant's admission decision to another tenant.
