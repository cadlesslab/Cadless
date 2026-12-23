# Security Policy

Cadless executes code that a language model just wrote. Making that safe is the
core engineering problem of the project, not a side concern — so reports about
the execution boundary are the ones we care about most.

## Supported versions

There is no backport channel. Fixes land on `main` and ship in the next release
of the component they touch — the backend or the frontend — and the latest
release of each is the only supported version. If you are running an older
release, update before reporting.

## Reporting a vulnerability

**Do not open a public issue for a security report.**

Use GitHub's private vulnerability reporting: go to the
[Security tab](https://github.com/cadlesslab/Cadless/security) and click
**Report a vulnerability**. That opens a private advisory visible only to you
and the maintainers.

A useful report includes:

- what an attacker gains — arbitrary code on the host, a key, a file they
  should not reach;
- the exact input: the prompt, the generated or catalog step code, or the HTTP
  request;
- which layer you got past (see the scope table below);
- the release you tested — or the commit, if you built from `main` — and how
  you were running the stack (`docker compose` or a local process).

What to expect:

| Stage | Target |
|---|---|
| Acknowledgement | 5 business days |
| Initial assessment, with a scope decision | 10 business days |
| A release carrying the fix, and a published advisory | negotiated with you, based on severity |

This is a small project. If a deadline slips, the advisory thread is where we
say so.

## Scope

Cadless's isolation model is written down in
[ADR-0003](./docs/adr/0003-three-layer-sandbox.md) (three sandbox layers, no
kernel isolation) and [ADR-0004](./docs/adr/0004-local-first.md) (local-first,
loopback only, bring-your-own-key). Those ADRs decide what counts as a
vulnerability: breaking a boundary we claim is in scope, and exploiting a
limit we documented as absent is not.

### In scope

- **Static gate bypass** — any input that gets past `validate_code` in
  `cadless/validation.py`, the allow-list in `cadless/api_subset.py`, or the
  builtins and module views a script runs with (`cadless/script_runtime.py`)
  to run Python outside the permitted subset or reach a module, a frame or a
  builtin a script is not handed. The AST gate is a security boundary;
  loosening it is a security decision.
- **Execution escape** — breaking out of the worker subprocess or its
  container: reaching the network from a worker that is on none,
  writing outside the paths the worker is meant to write, escalating past the
  non-root container user, or defeating the CPU and wall-clock limits in a way
  that reaches the host.
- **Malicious catalog content** — a catalog item that achieves any of the
  above. Imported catalog step code is untrusted input and passes the same
  gate as generated code, each time it runs.
- **Secret exposure** — an API key from the settings store reaching logs,
  exported artifacts, the browser, or any destination other than the provider
  call it was entered for.
- **Path traversal or arbitrary read/write** through the HTTP API, the artifact
  exporters, or the catalog loader.
- **Proxy scope violation** — the frontend proxy serving or forwarding
  anything outside its own path prefix.

### Out of scope

These are documented design decisions. Reporting them tells us something we
already published, so they will be closed as out of scope:

- **Container escape that requires a host kernel vulnerability.** ADR-0003
  evaluated gVisor and microVM isolation and deliberately did not adopt them.
  There is no fourth layer, and the README says so.
- **The unauthenticated settings endpoint.** It stores API keys without auth
  because the published port binds `127.0.0.1` and the tool is single-user.
  Exposing the stack beyond loopback is what breaks this, and ADR-0004 states
  that anyone doing so must add authentication and kernel-level isolation
  first.
- **Multi-tenant or internet-facing deployment.** Cadless as shipped is not
  hardened for it, and single-user assumptions are baked into the settings
  store and the database.
- **Resource exhaustion contained by the worker's own cgroup limits** — a
  prompt that makes your own machine work hard is not a vulnerability.
- **Vulnerabilities in dependencies** such as build123d or OCCT. Report those
  upstream. We do want to hear about it if Cadless's usage turns an upstream
  issue into something worse, or if we can mitigate it here.
- **Bad CAD output.** Wrong geometry, failed repair loops, and unhelpful model
  responses are correctness bugs — open a normal issue.

## Disclosure

We work with you on a coordinated disclosure. Once a release carrying the fix is
published, we publish a GitHub Security Advisory describing the issue, the
affected releases and the release that fixes it. Reporters are credited by name
unless you ask us not to.

## If you are deploying Cadless for other people

The default configuration is not the one you want. Read ADR-0003 and ADR-0004
first: you need kernel-level isolation for the worker and authentication in
front of the settings endpoint before anyone but you can reach the stack.

The compose stack keeps the worker to the staging volume it shares with the API and stops
everything a build starts before the worker answers (ADR-0011 rule 1). That needs
`CADLESS_WORKER_STAGING_DIR` set, and the worker given that directory alone:
unset, staging sits under the data directory, and a worker that still mounts the
data directory keeps reaching all of it. The API warns at startup when a worker
is configured and the staging directory is not. Running
builds in process, with `CADLESS_WORKER_URL` empty, does not confine a build to
any directory: its child runs beside the database and the saved keys, which is for
local development only. On Linux it still stops what a build starts, unless the
build ends or lowers the limits of the process holding it, has a service manager
start one for it, or starts them faster, or more of them, than it can stop. A
build's child is held to a core limit of nought, so the core a signal would dump,
holding the process's environment and so any key set in it, is not written; a
host whose `core_pattern` pipes cores to a program is not held by that limit,
and hands that program the environment, so do not run builds in process on
one. The compose worker is also on no network at all: the API
reaches it through a socket on a volume only the two mount, so a build reaches
neither the API's port, whose routes take no credentials, nor anything outside.
A build still runs as the worker's own user, so it can make the worker
unavailable, by stopping it or filling staging; a worker whose socket a build
took ends itself and is started afresh.

Package import (`POST /packages/import`) must be reachable only by callers you
trust. It takes no credentials, and each import rebuilds every step of the
package on the build worker, unless a trusted signer signed it (below): for as
long as that takes — up to its 900-second
budget, and past it by about one step's clock — it holds the catalog's import
gate, one of the route's admission places and, on a worker that takes one build
at a time, the only build slot. Anyone who can reach the route can keep every
other import and build waiting for minutes at a time. The loopback-only stack
keeps it to this machine; anything that exposes the API further must put the
route behind authentication. The route answers before the rebuild, with the
id of a job that `GET /packages/import/{id}` reads, so a proxy's request
timeout does not cut an import short. A job is filed under the principal that
started it and read only by it. Without a principal resolver every caller is
the same principal, and then the id — 256 random bits, never listed — is the
only thing keeping one caller's import result from another: treat it as a
capability and do not share it. The server's access log records the path of
every request, so each `GET /packages/import/{id}` it logs holds a job id:
whoever reads that log can read those jobs, on such a build, for as long as
they are kept (30 minutes after settling).

The jobs held are bounded per principal — 8, running and settled together —
so one caller cannot fill the registry and have every other caller's import
refused: a principal at its bound has its own oldest settled job dropped. How
many run at once is bounded by the route's two admission places, which a
running job keeps until it settles: a third import is refused at admission,
whoever sends it, so a caller can keep everyone else's imports waiting as the
route already allows, but not push them out of the registry. What remains: with
no resolver every caller is one principal and shares those 8, so a caller
sending import after import pushes another caller's answers out of the
registry, an unread one only once every read one is gone; and a resolver
that hands out principals freely lets one caller hold 8 under each, until the
256 held in all push out the oldest settled answers of anyone's. A dropped
answer is a 404 to its reader, not a lost import: what was imported is in the
catalog.

`CADLESS_TRUSTED_SIGNERS` is a trust root. A package signed by one of the
Ed25519 keys it names is kept as signed, its files and stated measurements
taken without being rebuilt or measured again, and is imported even by an
engine with no build worker. Anyone holding a listed signer's private key can
therefore put any part files and any stated sizes into the catalog as if the
engine had built them. Keep those keys as you keep release-signing keys; when
one leaks, remove it from the setting or replace its key, which turns the
catalog items accepted on its signature back into unverified previews until
they are imported again and rebuilt. Copies and branches people already made
from those items are not recalled: retire them yourself. Then report it as
below.
