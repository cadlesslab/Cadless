# Cadless — PoC Runbook

How to build, run, and smoke-test the containerized stack.

## Prerequisites
- Docker + Docker Compose v2
- Credentials for your chosen LLM provider — the default is **Anthropic**
  (`ANTHROPIC_API_KEY`); OpenAI or AWS Bedrock work too (Bedrock needs AWS
  credentials with access in `us-east-1`). The **api** calls the configured
  provider; the **worker** never does.

## Configure
```bash
cp .env.example .env
# edit .env: pick CADLESS_LLM_PROVIDER (anthropic | openai | bedrock) and set
# that provider's credentials — ANTHROPIC_API_KEY / OPENAI_API_KEY, or for
# bedrock AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY (or the ~/.aws mount
# option documented in docker-compose.yml)
```

## Run
```bash
./start.sh start   # build (if needed) + up + wait for health   (or: make up)
./start.sh stop    # stop, keep data volume
./start.sh restart
```

The stack is served under **`/apps/cadless`** by a bundled Caddy. Only that proxy
is published, on `CADLESS_PROXY_PORT` (default **8800**). Override per-run if that
port is already in use:
```bash
CADLESS_PROXY_PORT=9000 ./start.sh start
```

## Access

**Public (the goal):** `https://<your-domain>/apps/cadless/` — once the platform
Caddy that owns `<your-domain>` is told to forward `/apps/cadless*` to this stack.
Add the one-time route to `/etc/caddy/Caddyfile` (single box → `localhost:8800`)
and reload Caddy; full block + safe apply/rollback in
[`infra/proxy/README.md`](infra/proxy/README.md).

**Local on the host:** `http://localhost:8800/apps/cadless/`

**From your laptop without the public route:**
- Tailscale (or any private-network address for the host): `http://<host-ip>:8800/apps/cadless/`
- SSH tunnel: `ssh -L 8800:localhost:8800 <user>@<host>` → `http://localhost:8800/apps/cadless/`

The app has **no authentication** (single-user PoC) — keep `:8800` off the public
internet; only the platform Caddy (TLS) should be public. The browser loads the
SPA from `/apps/cadless/` and calls `/apps/cadless/api/*`; the bundled Caddy strips
the prefix and routes to the api/frontend containers (none are published
directly).

```bash
make logs      # tail logs
make down      # stop + remove (incl. volumes)
```

## Smoke test (end to end)
```bash
make smoke     # brings the stack up, then runs scripts/smoke.sh
```
The smoke test creates a project, generates a part from a natural-language
prompt (configured provider → worker → STEP/GLB), and verifies both artifacts download.
Exits non-zero on any failure.

## Architecture / isolation
- `frontend` (nginx) serves the SPA; the bundled Caddy routes `/api/*` to `api`.
- `api` (FastAPI) orchestrates: calls the configured LLM provider for code-gen, delegates **execution**
  to the worker via `CADLESS_WORKER_URL`, persists projects/versions/artifacts.
- `worker` runs the LLM-generated build123d code. It is on **no network**
  (`network_mode: none`; the api reaches it over a Unix socket on the
  `worker-socket` volume), runs **non-root** with a **read-only** root FS
  (only `/staging`, `/run/cadless-worker` + `/tmp`), and is capped by cgroup limits (`mem_limit` 1 GB,
  `cpus`, `pids_limit`) — this is the real memory cap.
- `api` + `worker` share only the `staging` and `worker-socket` volumes: the
  worker writes a build's files to staging and the api copies them out. The `data` volume is the api's alone.

## PoC security posture
For a PoC, isolation is "good enough", not hardened: shared-kernel
containers, no gVisor/Firecracker. Do not expose this to untrusted users as-is.

## Importing packages
`POST /packages/import` runs every step of a package again on the build worker,
one at a time (a format-2 kit: every distinct solid of it, several side by side, see
"A kit is rebuilt a leaf at a time" below), and keeps only what that rebuild
writes and measures, unless the
package is signed by a signer `CADLESS_TRUSTED_SIGNERS` names
([docs/extending/catalog.md](docs/extending/catalog.md)): then it is kept as
signed, with no rebuild and no worker needed. That setting is a trust root: a
leaked signer key lets whoever holds it import any package unrebuilt, until the
signer is removed or its key replaced. That returns the signed catalog items
themselves to unverified previews; copies and branches already made from them
are not recalled, and the operator retires those.

- **Format 2.** A closure is kept by key under `imported-items/`, held by the
  principal that imported it (at most 1,250 keys and 128 MiB each, an eighth
  of the store; 413 past it; the store's caps count each holder's hold, so a key
  held by two callers counts twice), and its root opened as one catalog item whose step is the flattened
  script, rebuilt like any step. A format-2 package carrying a signature is
  refused. `GET /packages/items` lists the caller's keys and
  `DELETE /packages/items/{key}` lets go of one; files go once nobody holds it.
- **Answered at once, finished as a job.** The route makes every refusal it can
  without reading a line of the package's code in its request — type (415),
  size (413), arrival clock (408), archive and digest (400), the manifest, a
  code cap (413), a taken id (409) and, for a package no trusted signer signed,
  an engine with no build worker (503) — and answers `202` with
  `{"id", "state": "pending"}`. The code gate, and for a format-2 kit the
  reading and flattening of its recipes, run in the job: code the gate refuses
  or a kit that cannot be opened as one script is a `refused` job with the
  `status` (400) and the sentence the request answered with before.
  `GET /packages/import/{id}` reads the job: `pending`, `done` with `result` (the
  item, as the route answered before it ran as a job), or `refused` with the
  `status` and `detail` it would have answered, plus `retry_after` for a busy
  one; never cached (`Cache-Control: no-store`). A refusal listed below as
  "once a step is built" arrives this way. The job has the package's code read
  in a process of its own, one package at a time, held to 384 MiB of memory
  and 240 s of processor time and killed 1,800 s on: code past either is a
  `refused` job (413) saying it could not be read within the memory an import
  allows, or takes longer to read than an import is given. One job's reading
  runs at a time: a job whose turn does not come in 1,800 s, or whose reading
  is still running when it is killed, is refused as busy (503). A request's reading (a member's recipe, a node edit's script)
  runs beside it, in a process of its own. A host that cannot limit a process's memory (no `/proc`) reads
  no code unless `CADLESS_READ_CODE_UNLIMITED=1` is set, which only a machine
  that receives trusted code should; one with no process limits at all
  answers imports with 501. A job is readable only by the
  principal that started it; with no principal resolver every caller is the
  same principal, so the id itself, 256 random bits, is what keeps a job to
  whoever was given it. Unknown, dropped and someone else's ids all answer
  404, and so does every job after a restart: none outlives the process, so
  look in the catalog for the item of an import a restart may have cut off. A
  settled job is kept for 30 minutes. A running job keeps one of the route's
  two admission places until it settles, so at most two run at once, and a
  third import is refused (503, with a `Retry-After`) at admission, before its
  body is read. A caller holds at most 8 jobs, running and settled; past that
  its own oldest settled job is dropped for the new one, one it has already
  read first. 256 are held in all, past which the oldest settled job of
  anyone's is dropped the same way. A job that waits more than 1,800 s (900 s for each
  admission place) for its turn at the import gate, or is still waiting when
  the API shuts down, is refused (503) with nothing written; once it has its
  turn, the budget below bounds it, and shutting down waits for it.
- **Trusted callers only.** The route takes no credentials, and an import holds
  the import gate, an admission place and the worker's build slot for as long
  as its rebuild runs (see the budget below). A format-2 kit holds an admission
  place for up to its budget (`CADLESS_IMPORT_KIT_BUDGET_SECS`, 21,600 s by
  default) and the worker for one request of leaves at a time (up to 16
  leaves, built side by side), and the gate only once its leaves are built.
  One kit is rebuilt at a time, whoever sent it and by whichever way: a second
  kit, the same one sent again included, is answered 503 with `Retry-After`
  where it is sent and given no job, and the command line's `import` is
  refused in the same words while another process rebuilds one (a lock on
  `kit-rebuild.lock` in the data directory). So kits hold one of the two
  admission places between them and the other is left to packages that are
  no kit. A build sent while a request of leaves runs is not refused for it:
  it waits for that request to end and goes before the kit's next, so an
  import slows a build by at most one request (no further leaf is started
  once it is 30 s old; the bake clock, 300 s by default, at the worst) and
  the build's own clock starts once it has the worker. What one caller can
  still do with kits: hold the one kit place continuously by sending kit after
  kit, each for up to the budget, so nobody else's kit is taken meanwhile; add
  up to one request's wait to every build for as long; and leave solids no one
  holds in the store until its own limits collect them. It cannot refuse
  anyone's builds, nor keep a package that is no kit out. To give kits less,
  lower the budget; `CADLESS_IMPORT_KIT_BUDGET_SECS=0` rebuilds no kit a leaf
  at a time, and a kit is then built as its one script within the 900 s
  below, as before this release. The wait behind a leaf is held per API
  process: with several API processes on one worker, a build from another
  process still waits only its own clock. Keep the route reachable only by
  callers you trust.
- **Too large (413)**, refused before anything is built: more than 32 steps, a
  step whose code is past 512 KiB, or steps whose code comes to more than 2 MiB
  together, a file counted once for every step that names it; and a format-2
  kit with a recipe past 512 KiB or items whose recipes come to more than
  2 MiB together. (A kit whose script would be past 1.25 MiB with what its recipes
  repeat written once is refused as one that cannot be opened, a 400.) Refused once a
  step is built: a step kept in part files (a file of every part kind for each
  part) of more than 64 parts, a step kept in solids (a file per distinct solid
  and a placement per part, as a format-2 kit's opened root is) of more than
  2,000 parts, or a rebuild that, counted after each step, keeps more than
  128 MiB or 2,000 files across the import. The
  refusal names the step, or says "together" for the code of all of them.
- **Time budget (413).** Each step runs on the bake clock, cut to what is left of
  900 s for the whole import, and no step starts once the budget is spent. It is
  checked between steps, and a step's clock bounds its run but not waiting for a
  busy worker or taking its files back, so an import can end past 900 s by about
  one step's clock.
- **A kit is rebuilt a leaf at a time.** A format-2 kit's script is kept, gated
  and keyed as the item's step but not run: each distinct solid of the kit is
  built in a process of its own on the worker, on the bake clock and within
  `CADLESS_WORKER_LEAF_MEMORY_BYTES`, and stored under its key. Leaves go to
  the worker up to 16 a request, and the worker builds them side by side, as
  many as its memory has room for beside what else it runs: at a leaf's whole
  memory where two or more fit at it, otherwise at an equal share of the room
  (never under 512 MiB a leaf, else one at a time). A leaf that ended at its
  memory or its clock beside others, or held more than three quarters of a
  share, is built once more alone with a leaf's whole memory and clock, and
  only what it does alone refuses the import: a kit that could be imported one
  leaf at a time is not refused for being built side by side. The same holds
  where the leaves are measured to be stored: a request's solids share one
  clock, and one not measured in company is measured once more alone. A request's
  leaves are stored together when it answers, so a restart loses at most the
  leaves in flight. A leaf the store already holds is not built and starts no
  process: its mesh and STEP are kept beside the stored solid and copied (the
  stored STEP's header states no time of writing, so one solid stored twice is
  one file). (A
  stored solid that lacks them has them made once, by one measuring process,
  when a kit first uses it.) The whole kit has `CADLESS_IMPORT_KIT_BUDGET_SECS` (21,600 s, six
  hours, by default; set on the API) and may keep 1 GiB of files. The pending job's `progress` says the leaves had, built and
  being built (`leaves_in_flight`, each with its number and id), and the seconds gone. A refusal names the leaf (its number and
  its item's id) and, where the kernel killed it, the memory it had reached
  beside what a leaf may take and what the worker has. It comes when that
  leaf has failed alone, which for a kit too heavy for the worker is part of the
  way through the import (21 minutes in, 1,260 s at leaf 83 of 151, in the
  one measurement made: the smaller kit below on 1,024 MiB), not at its
  start. The leaves built are left stored, held by no one: they stay for as
  long as the store keeps a solid no one holds, which is while it was used
  within `CADLESS_SOLID_STORE_GRACE_SECS` (3,600 s) and, past that, while the
  unheld solids together are under `CADLESS_SOLID_STORE_UNHELD_MAX_BYTES`
  (1 GiB). So after raising the worker's memory, or after a restart or a
  spent budget, send the package again soon and only the missing leaves are
  built; sent later, some are built again. While an import runs its leaves are
  kept in use, so the store collects none of them under it. A kit of more
  than 64 parts keeps no measured motion, and the answer's `rebuilt.note`
  says so; its whole STEP file is written from its stored solids by a worker
  process that runs no code, for a kit of at most
  `CADLESS_IMPORT_KIT_WHOLE_MAX_PARTS` parts (2,000) whose solids come to at
  most `CADLESS_WORKER_WHOLE_MAX_BYTES` (16 MiB; set on the API and the worker
  alike). That process has `CADLESS_WORKER_WHOLE_MEMORY_BYTES` of memory
  (512 MiB) and writes no file past `CADLESS_WORKER_FILE_MAX_BYTES`: a kit
  whose whole needs more is imported without the file, and the note says
  which limit it met; raise the limit and send the package again, and only
  the whole is redone. To host a kit of about 550 parts, see "A kit of many
  parts keeps its whole STEP" under [Upgrading](#upgrading). A kit
  that places one part is still rebuilt whole, as its script, within the 900 s
  above. A kit authored in other units than millimetres is rebuilt leaf by
  leaf as any other; the store keeps its solids in their own units, so its
  files are written at its scale by a measuring process a leaf, side by side,
  on every import, stored leaves included. The command line's `import` and a
  caller of `import_package` that takes its kit through
  `importer.rebuilt_kit` rebuild a kit the same way, with the same refusals.
  The worker takes one request at a time and gives its turn to whoever has
  waited longest: another build waits behind the leaves in flight, which
  start no further leaf once the request is 30 s old, and goes before the
  kit's next request. One kit is rebuilt at a time.
- **Known limits of a kit's rebuild.** A leaf that takes one allocation past
  a share of the memory and handles the refusal itself is not seen to have
  been short of memory, and is kept as it built: a recipe that catches its own
  out-of-memory error can so build another solid beside other leaves than it
  builds alone, under the one key. A leaf
  whose solid is past `CADLESS_WORKER_MEASURE_MAX_BYTES` (16 MiB) cannot be
  stored or measured, and one of more than 16,384 faces cannot be placed in
  the kit's whole mesh: either refuses the import (413) at that leaf's turn,
  naming it. A part's own STEP from a kit rebuilt by leaf is a one-part
  assembly, and its STL stands in the leaf's authored frame; the placements
  carry the difference, so the viewer, the kept parts and the whole exports
  agree. A repeat import of a kit whose leaves are all stored builds nothing
  and starts no process for a leaf: each one's files are copied from the store
  (39 s and 83 s for the two kits measured below).
- **Refused (400):** a manifest that names no steps, so nothing in it could be
  rebuilt, and a package carrying code under `steps/` that no step of its
  manifest names, both refused before any code is read. A step that no longer
  builds, with each path in the build's error cut to its file name; the
  directories are in the server's log. That
  includes a step whose result is a sketch or anything else with no volume
  (`degenerate solid (volume <= 0)`). Also a rebuilt item that would not load as
  the catalog loads it (`the rebuilt item would not load: ...`), such as one
  whose motion does not play over the parts the rebuild drew.
- **Unavailable (503):** no `CADLESS_WORKER_URL`, refused in the request
  itself, or a worker whose answer was
  final — stopped, unreachable, a gateway answering for it — which asking again
  does not change; or a worker still busy with other builds when the step's wait
  ran out, answered with a `Retry-After`.
- **Leftovers.** An import is built under `$CADLESS_DATA_DIR/.importing/` and
  moved into place whole. One cut short — the process killed, the container
  restarted — leaves its directory there, and each start removes those older
  than an hour; a younger one may be another API process's import in progress.
- **Copies set aside.** A replacement moves the copy it replaces to
  `.importing/replaced-*` until the new one is placed and loaded, then renames
  it `removing-*` and deletes it, so what a failed delete leaves is removed by a
  later start like any leftover. The copy's records stay until the new one has
  loaded: where the new one is not placed or does not load (a reading that got
  no turn among them), the copy is put back as it was, the project it was,
  with its catalog details, and copies made from it still link back to it.
  Nothing is loaded or read again to put it back. While the new one loads, the
  old project is marked as set aside rather than deleted; a process killed in
  that moment leaves it so, and the next start gives it its id back where the
  new one never loaded and removes it where it did (the log says which). One
  still under `replaced-*` is from a replacement cut short; one it could not
  put back is moved to `.importing/unrestored-*`, and its records are cleared,
  since what stands in its place is not it. Either can be the only copy of its
  item, so no start removes them; each start logs those older than an hour.
  Move the item directory inside back under its domain's directory in
  `$CADLESS_DATA_DIR/imported-catalog/` (for a principal's item, in their
  folder under `$CADLESS_DATA_DIR/imported-by-principal/`) and restart, or
  delete it. A record
  of another id the replacement answered to that cannot be cleared once the
  new one is loaded is logged (`could not clear its record`), not refused.
- **A failed load left in place.** A package whose load fails after it is
  placed is taken back out. Where that fails too, the log says `could not take
  back the received files of <name>`, and that directory under
  `$CADLESS_DATA_DIR/imported-catalog/` (or a principal's folder) is in no
  listing: delete it and import the package again.
- **Whose catalog an item is in.** What this machine's own user imports (the
  catalog CLI, an unhosted build) is in the shared catalog,
  `$CADLESS_DATA_DIR/imported-catalog/`, with its details in
  `catalog-ledger.json` beside the database; every principal reads it. What a
  principal a build serving several people names receives is in their own,
  `$CADLESS_DATA_DIR/imported-by-principal/p-<digest>/`, the digest being of
  their key, which the folder's `owner.json` names; its details are in
  `catalog-ledgers/p-<digest>.json` beside the database, and only they read it.
  A folder whose `owner.json` does not name the key its name is the digest of
  is loaded by no start, which logs `passed over <folder>`.
- **An item of the shared catalog nobody may remove.** The app lets only
  whoever placed an item remove it, so on a build serving several people an
  item of the shared catalog that names nobody, or names someone gone, is
  removed by nobody there. With the app stopped,
  `python -m cadless.catalog remove --id <id>` removes it as this machine's own
  user: its files, project and details. A bundled item, and an id the shared
  catalog has no received item of, are refused, and it exits 1.

## Upgrading

### Each principal's received items are their own
From the release that gives every principal a catalog of their own:

- On a build serving several people, what a principal receives is theirs: it
  is listed, found and removed for them alone, and another principal may hold
  an item of the same id. What this machine's own user imports stays in the
  shared catalog, read by everyone, as before. An unhosted build is unchanged.
- The first start moves each received item an earlier release placed in the
  shared catalog for a principal, its `source.json` naming them as
  `installed_by`, into that principal's catalog: its folder, project and
  details. It logs `gave <n> received item(s) to the principals who placed
  them`, and a start stopped partway is finished by the next; an item a start
  could not give whole is put back in the shared catalogue, logged (`could not
  give <id> to the principal who placed it`), and tried again. An item naming
  this machine's own user, or nobody (one placed before installers were
  recorded), stays shared; `python -m cadless.catalog remove --id <id>`
  removes such an item.
- Nothing to set. Back up the data directory and the database first, as for
  any upgrade: an earlier release reads no principal's folder, so going back
  leaves their items unlisted until this one starts again.

### A kit of many parts keeps its whole STEP
From the release that writes a kit's whole STEP from its stored solids:

- A kit of more than 64 parts now has its `assembly.step` (see "A kit is
  rebuilt a leaf at a time" under [Importing packages](#importing-packages));
  it still has no measured motion, and `rebuilt.note` says so. A kit imported
  before this release gets the file when its package is sent again: its
  leaves are stored, so only the whole is made.
- The worker answers one more route for it, `POST /whole`; the API and the
  worker must be of one release, as before.
- Three settings bound it, all new: `CADLESS_IMPORT_KIT_WHOLE_MAX_PARTS` on
  the API (2,000; `0` writes no such file), `CADLESS_WORKER_WHOLE_MAX_BYTES`
  on the API and the worker alike (16 MiB of solids a request), and
  `CADLESS_WORKER_WHOLE_MEMORY_BYTES` on the worker (512 MiB). Both defaults
  are fixed numbers, the ones the measurement's settings have; neither
  follows `CADLESS_WORKER_MEASURE_MAX_BYTES` or
  `CADLESS_WORKER_MEASURE_MEMORY_BYTES` where those are changed. The second
  is the memory the process that writes the
  file may take, a setting of its own so that hosting a large kit gives no
  measurement a larger budget. That process also writes no file past
  `CADLESS_WORKER_FILE_MAX_BYTES`. A kit past any of them is imported
  without the file, its note naming the one it met.
- The worker runs one job at a time, so nothing runs beside that process. It
  is started only where the worker's memory cap has room for its kernel, its
  memory, the solids sent, the largest file a build may write and a holder;
  otherwise the kit is imported without the file, the note names the
  setting, and the worker's log says how much room it had and how much the
  process may take. The check is what keeps that process from taking the
  worker down with it: neither it nor a measuring process raises its own
  `oom_score_adj`, so under a cap the kernel is as likely to end the
  worker's service as the process past it. Where the worker's cgroup is of
  version 1, or its cap cannot be read, nothing is checked, and the cap on
  the worker's container is the only bound.
- A whole past its memory is usually said as that, naming
  `CADLESS_WORKER_WHOLE_MEMORY_BYTES`, whether its process says so itself or
  ends on a signal. A kernel with no memory left can also stay inside a call
  until the request's clock ends it; the note then says the whole STEP was
  not written within that clock.
- A worker of the release before this one has no `POST /whole`: an import
  of a kit of more than 64 parts stops there, once its leaves are built and
  stored, saying the worker is an earlier release without that route. Update
  both and send the package again; only the whole is then made.
- The whole's STEP states no time it was written at, as a stored solid's
  states none: the same kit imported twice keeps the same bytes. The whole
  STEP of a kit of at most 64 parts is written by the measuring process as
  before, and still states the time.
- Measured on a worker of two processors and 4,096 MiB, with two real kits.
  The kit of 151 solids and 204 parts keeps its whole STEP at the defaults:
  7.9 MB of solids sent, a file of 31.7 MB, written in 12 s by a process that
  reached 724 MiB resident. The kit of 291 solids and 549 parts does not: its
  solids come to 44 MB, past the 16 MiB a request carries by default, so it
  is imported without the file and nothing is sent.
- **To host a kit of about 550 parts**, set
  `CADLESS_WORKER_WHOLE_MEMORY_BYTES` to 2,304 MiB (`2415919104`) on the
  worker, and `CADLESS_WORKER_FILE_MAX_BYTES` to 320 MiB (`335544320`) and
  `CADLESS_WORKER_WHOLE_MAX_BYTES` to 64 MiB (`67108864`) on the API and the
  worker alike, on a worker of at least 4,096 MiB. Measured so: that kit's
  whole is a file of 269.2 MB, 0.8 MB past the default cap on one file; its
  process needs 2,176 MiB of memory (2,112 MiB is not enough), reaches
  2,571 MiB resident and takes 73 s on two processors; and while its 44 MB
  of solids are sent the API holds about 285 MiB more than before, and the
  worker's service about 160 MiB more.

### A node edit may answer 202
From backend 3.7.2:

- **A node edit may answer `202`.** Each route that changes a version's tree
  (`POST …/nodes/…/reparametrize`, `…/members`, `…/split`, `PATCH` and `DELETE`
  of `/versions/{id}/nodes/…`) and `POST /versions/{id}/rerun` of a version
  that records a tree waits 20 s for its change. Within the wait it answers
  `200` with the body it always did. Past it, it answers `202` with a job id,
  read from `GET /versions/jobs/{id}` until `done` (its `result` is that body)
  or `refused` (its `status` and `detail` are the answer the route would have
  given). **An API client that ignores `202` will think the edit is done when
  it is not**: it reads `{"id", "state": "pending"}` as a success with no
  `version` in it, the change goes on and its version becomes current, and a
  retry makes the change again: a second version, and for an added member a
  second member. The routes are in
  [docs/extending/README.md](docs/extending/README.md#changing-a-versions-tree-by-route).
- Upgrade the frontend with or before the API: frontend 2.4.2 reads the job,
  and an older one loads the versions again at the `202` and shows nothing new
  for a re-run still running.
- A proxy in front of the API may cut a request at 30 s or more without
  cutting a node edit: a changing route holds a request for the 20 s it waits
  for its change, the wait for a place among them, and little more.
- A re-run of a tree now takes one of the two places a node edit takes, and a
  third change is answered `503` with a `Retry-After`. On a build that tells
  its callers apart, one caller holds one of the two places at most: its
  second change at once waits 5 s and is then answered `503`, where it used to
  run beside the first, and its third is answered `503` without a wait. A
  build with one principal for everybody keeps both places and makes a burst
  of changes as it did, two at a time with the rest waiting up to 5 s each for a
  place, up to sixteen running or waiting; a seventeenth at once is answered
  `503` without a wait, where it too waited 5 s. A settled job is kept 30
  minutes, sixty-four at most, and none across a restart.
- A change that has not begun to write its version after its clocks add up,
  645 s as shipped, is stopped and its job `refused` with `504`: nothing was
  written. One that has begun to write is left to finish.
- **Stopping the API.** It waits 4 s for the changes still running, after the
  1 s its requests and the 4 s its chat turns are given, and then cancels
  them. A change that had written nothing when the stop began writes nothing.
  One cancelled, or killed with the process, between writing its version's row
  and its files leaves a version with no files that is not the project's
  current one; one cut after its files and before it is made current leaves a
  whole version that is not current. Both are seen in the project's versions,
  and neither is new: a node edit's request was cancelled 1 s into a stop
  before, at whichever write it had reached.
- A node edit's script is written on a clock of 150 s of processor time, where
  it had 60 (`flatten.MOST_FLATTEN_SECONDS`): a kit of 291 recipes took 31 s
  where it was measured and 54 s on a slower host, against the 60 it had. The
  child that writes it may now use 300 s of processor time and is killed at
  480 s by the wall.
- A version kept in solids alone lists its parts in `kept_parts`, on
  `GET /versions/{id}` and on a change's answer; `parts` is as it was. A
  client that draws a kit's parts reads `kept_parts` and fetches each by its
  `solid`. One answer lists 256 of them and counts them in `kept_parts_total`;
  the rest are read from `GET /versions/{id}/kept-parts?start=N`.
- A backend release carries a sixth file, `cadless-X.Y.Z-toolchain.json`:
  anything that pins a release by listing its assets expects it. Compare a
  host with it by `python -m cadless.catalog toolchain --expect <that file>`
  ([docs/extending/catalog.md](docs/extending/catalog.md#checking-an-installations-toolchain-against-a-release)).

### A package import answers with a job
From the release that runs `POST /packages/import` as a job:

- Upgrade the frontend with or before the API. The route now answers `202`
  with a job id, read from `GET /packages/import/{id}`, where it answered `200`
  with the item. An older frontend reads no item from that answer and says
  "Imported ." for an import still running; the new frontend also takes the
  older API's `200`.
- A script that posts packages reads the job until it is `done` or `refused`
  (see [Importing packages](#importing-packages)).

### A package's code is read in the import's job
From the release that reads a package's code in a confined process:

- `POST /packages/import` no longer answers `400` for code the gate refuses or
  for a kit that cannot be opened as one script: it answers `202`, and the job
  settles `refused` with that `400` and the same sentence. A script that
  treated a `202` as "the package is sound" reads the job instead. Type, size,
  archive, manifest, code-cap, taken-id and no-worker refusals still arrive
  on the `POST`.
- The API container needs room for the processes that read the code: at most
  450 MiB each while they run, one for jobs and one for requests. The bundled
  compose file's limit for
  `api` went from 2048m to 2560m; a deployment with its own limit sets it
  against the arithmetic in that file and in
  [docs/extending/catalog.md](docs/extending/catalog.md#what-the-code-caps-cost),
  which also says what a host of half a processor waits.
- A format-2 import's answer carries `opened_tree`: `false` where the item
  loaded is its one step alone, because the load could not find the stored
  script to be the closure's. Node edits answer `script_kept`, the reason a
  version's script was not rewritten, where it was not.
- At most two node edits run at once, everybody's, a chat turn's tree among
  them; a third waits 5 s and is then answered `503` with a `Retry-After`.
- One job's reading of a package's or tree's code runs at a time, and one
  request's beside it (see the next section). A reading asked for inside a
  request (a member's recipe, a node edit's script) waits 10 s for its turn
  and is then answered `503` with a `Retry-After`, with nothing written; an
  import's job waits 1,800 s and is then a `refused` job with that `503`. An
  API that stops does not wait for readings: an import that was reading or
  waiting to settles `refused` (503) with nothing kept, and is sent again
  once the API is back.
- The first reading that writes a script after the API starts takes about 5 s
  longer, once: a process loads the modelling library to read its names. A
  process is kept started for the next request's reading (about 65 MiB, idle),
  so a node edit of an assembly costs about 0.1 s over what it did; one that
  comes within half a second of the request's reading before it waits that
  half second.
- A host that cannot limit a process's memory (no `/proc`, as on macOS) reads
  no package code and says so, unless `CADLESS_READ_CODE_UNLIMITED=1` is set
  in the API's environment; a host with no process limits at all (Windows)
  answers imports with `501`.
- Known limits: a recipe that takes more than 2 s to parse once is refused,
  which one made of formatted strings alone reaches from about 300 KiB, and so
  is a kit whose whole script takes more than 5 s; an accepted kit's script
  can hold the API's process for up to that long each time it is parsed; a
  version whose
  script was kept says so in the code panel, and the reason is in the node
  edit's answer and the chat turn's reply, not stored with the version.

### A request's reading of code has a process of its own
From the release that reads for requests beside jobs:

- A node edit's script and a member's recipe are read by a process of their
  own, beside the one that reads for imports and loads, so a node edit asked
  for while an import reads is answered instead of waiting out its 10 s and
  getting a `503`. The API container can hold two reading processes at once,
  450 MiB each at their limit, where it held one: the worst case it is
  costed for went from 1,434 to 1,884 MiB. The bundled compose file's
  `mem_limit` for `api` stays 2560m, which leaves about 680 MiB beside that
  worst case; a deployment that gives the API 2048m should raise it to 2560m
  or more.
- A job's reading is killed 1,800 s after it starts, where it was 720 s, and
  an import's job waits as long for its turn: a host of a fraction of a
  processor now finishes a kit it used to be refused. A reading killed there
  having used less processor time than its own clock asks for is answered as
  busy (`503`, `Retry-After`): it was this host's load. One that had used its
  clock's worth is refused as code that takes too long, so a kit a host
  cannot read is not answered as busy for ever. The load that follows an
  import's write reads nothing again for a kit that import opened; where it
  must read a closure stored before, it waits 120 s for its reading, not
  1,800 s, since it holds the import gate.
- A member's recipe sent in a request is gated on 30 s of processor time and
  120 s by the wall, where it had 240 s and 720 s: it is one recipe of at
  most 512 KiB, gated in 6 s at its slowest shape. A node edit's script keeps
  its own, from the clock a script is written on.
- The library that keys a recipe parses it once where it parsed it several
  times, and its `DEFINITIONS_VERSION` stays 4.
- An import refuses an item id that holds a control character, a space other
  than a plain one, a line or paragraph separator, a mark or override of
  writing direction, an invisible operator, a tag, a private use character,
  or a plain space at either end, with a sentence naming the character. The
  joiners U+200C and U+200D are taken between two characters that are not
  ASCII, as Persian words and emoji of several parts have them, and refused
  anywhere else. The list is the engine's own
  (`cadless/catalog/importer.py`) and does not change with the interpreter.
  Items already in a store under such an id stay loaded and are loaded again
  at a start; they cannot be sent again or replaced under that id.
- While a replacement loads, the copy it replaces is in no catalog listing
  and no search by id finds it; a project copied from it still names the
  item.
- A kit filed under a catalog domain that an extension registered
  (`register_domain`, in the API process) is read. Since the release that
  reads code in a confined process, such a kit was refused with
  `unregistered catalog domain`: the reading process had the built-in domains
  alone. Nothing to set.
- `CADLESS_BAKE_EXEC_TIMEOUT_SECS`, the clock an imported package's step is
  rebuilt on, now reaches both services of the bundled compose file from the
  environment or `.env`. It defaults to 300 as before.
- `CADLESS_IMPORT_KIT_BUDGET_SECS`, new, on the API: the seconds one import
  may spend rebuilding a kit a leaf at a time, 21,600 by default; `0` builds
  every kit as its one script, as before this release. One kit is rebuilt at
  a time, and a second is answered 503: see "Trusted callers only" under
  [Importing packages](#importing-packages).
- A replaced item is no longer loaded again when its replacement fails: see
  "Copies set aside" under [Importing packages](#importing-packages).
- A format-2 kit is imported a leaf at a time (see "A kit is rebuilt a leaf
  at a time" under [Importing packages](#importing-packages)): the pending
  job carries `progress`, the answer carries `rebuilt`, a kit of more than 64
  parts has no `assembly.step` and no measured motion, and a kit's import may
  run for six hours (`CADLESS_IMPORT_KIT_BUDGET_SECS`) and keep 1 GiB of
  files where it had 900 s and 128 MiB.
  Nothing to set for a kit whose heaviest solid fits the worker.
- **Size the worker's memory for the heaviest solid.** Measured with two real
  kits, of 151 solids and 204 parts and of 291 solids and 549 parts: both are
  imported on a worker of two processors and 4,096 MiB with
  `CADLESS_WORKER_LEAF_MEMORY_BYTES` raised to 3,400 MiB (1 GiB by default),
  two leaves side by side: in 1,496 s and 3,072 s by the wall, 2,722 s and
  5,485 s of the worker's processor time, 1,522 MiB and 3,437 MiB at their
  peaks, with no process killed. Sent again with their leaves stored, 39 s
  and 83 s. On the bundled worker's 1,024 MiB the smaller is refused at its
  83rd leaf, 1,260 s in, with 85 stored; sent again once the worker has
  4,096 MiB, the import builds the other 66 in 583 s. A worker of 2,048 MiB
  cannot import the
  larger, and was not tried with the smaller, whose peak leaves it about
  520 MiB. Raise `mem_limit` of `worker` and the leaf memory together; the
  refusal says what the leaf had reached. Details:
  [docs/extending/catalog.md](docs/extending/catalog.md#what-the-code-caps-cost).

### A kit's leaves are built side by side

Past backend 3.7.2.

- **Every leaf key moves in this release: stored leaves are rebuilt on first
  use; operators who keep leaf keys must record them again.** One keyed file
  changed (`cadless/_worker_child.py`: one part written at a scale now has the
  shapes it holds scaled with it), so the toolchain every leaf and step key
  names is another. `DEFINITIONS_VERSION` stays 4, and no item key, package
  digest or package root moves: a package opens, verifies and imports as it
  did. Solids stored under the old keys are found by nothing and are collected
  as any solid no one holds is.
- A kit's leaves are built several at a time and a stored leaf is copied, not
  measured again (see "A kit is rebuilt a leaf at a time" under
  [Importing packages](#importing-packages)). Nothing to set:
  `CADLESS_WORKER_LEAF_MEMORY_BYTES` means what it meant, the most one leaf
  may take, and the worker builds side by side only what fits its memory.
- Measured on a worker of two processors and 4,096 MiB with
  `CADLESS_WORKER_LEAF_MEMORY_BYTES` at 3,400 MiB, builds of other users sent
  beside each cold import and all served: the kit of 151 solids is imported
  in 1,496 s where it took 2,783 s, and again with its leaves stored in 39 s
  where it took 755 s; the kit of 291 solids in 3,072 s where it took
  5,828 s, and again in 83 s where it took 1,826 s.
- A kit authored in other units than millimetres is rebuilt leaf by leaf, and
  the command line's `import` rebuilds a kit as the API does.
- An item whose id has no ASCII letter or digit (one written in Persian or
  Hangul alone) is imported, under a directory named `id-` and sixteen hex
  digits of the id's SHA-256. Every other id keeps the directory it had.
- The worker answers two more routes, `POST /leaves` and `POST /measures`;
  the API and the worker must be of one release, as before.

### The API and the worker built from one tree
From the release that holds a worker's toolchain to the API's own:

- Build the API and the worker from the same engine release and constraints,
  on the same Python and platform, as the compose stack's two images are. The
  API keys a stored solid, and an imported step, only with the toolchain the
  worker names where it is the API's own, and only from a worker that names
  the API's own engine release (its version and a digest of every module of
  the package). A worker built from another tree is not refused a build, but
  the store keeps no solid from it, a closure is unavailable, and an import's
  steps are rebuilt unkeyed, each naming the parts of the toolchain that
  differ, or that the worker runs another engine release.
- A release that changes only the API is an engine release all the same: until
  the worker is rebuilt from it, closures are unavailable and the store keeps
  no solid. Ship a hotfix to both images.

### Item key definitions 3
From the release that carries item key definitions 3:

- Every leaf and part key moves once, and so does every members key: the
  toolchain's `runtime` part covers the file that says how a build's child is
  started in place of the whole worker, and a members document names `3`.
  Solids stored under the old keys are not found again and are built anew as
  they are asked for. After it, a release that changes only the worker keeps
  every key, and one that changes the installed version of any package
  build123d runs on (numpy, scipy, sympy and the rest) moves them all.
- So a release that fixes how the worker carries a leaf's solid once the child
  has left it (reading it, sending it on, filing it under a leaf's number)
  moves no key, and the store keeps the first solid written under each. Such a
  release must say which entries the fault could have stored, and they are
  retired before it is relied on.

### A stored solid carries its coarser meshes
From backend 2.1.0:

- Upgrade the worker with or before the API. The API stores a solid only with
  the coarser meshes the worker writes beside it, and an older worker writes
  none. Until the worker is upgraded, builds and versions are saved as before
  but the store keeps no solid: no entry is added under
  `$CADLESS_DATA_DIR/solids`.
- From a release before 2.0.0, upgrade both together: 2.0.0 needs the API
  first ([Builds delegated to a worker](#builds-delegated-to-a-worker-staging-one-build-at-a-time)),
  and 2.1.0 the worker.

### Importing a package rebuilds it
An import runs every step of a package again on the build worker and keeps
only what that rebuild writes and measures, unless a signer
`CADLESS_TRUSTED_SIGNERS` names signed it ([Importing
packages](#importing-packages)). An engine with no `CADLESS_WORKER_URL`
refuses imports that would rebuild, and a package past the import's limits is refused where it
used to be imported. An item imported by an earlier release is an unverified
preview until it is removed and its package imported again: the catalog marks
it, the viewer draws it from `/versions/{id}/preview` after a format check,
and nothing downloads, prints, copies or branches it, or reports its size. A
copy or branch an earlier release made of one is a preview the same way,
version by version, and so is one whose original was already gone at the first
start of this release, since nothing is left to say it was not one. Each
version stays one until it is run again (`POST /versions/{id}/rerun`), which
rebuilds it at the scale its script was built at, as any version (below).
Where that cannot be worked out, one holding the code of one of its catalog
item's versions is rebuilt in the unit that item was written in; one holding
other code -- a model built since in a copy that kept no times, marked with
the rest -- goes by its files, as any other version does. A marked version is
refused where its item's unit cannot be read: for good once that item is
removed, imported again or reloaded, once a copy between it and the item is
deleted, or where it was already gone.
Building it again makes a new version, which is the engine's own, and leaves
the marked one as it is. The first start logs how many it marked. Where that
is every copy of every item, bundled ones included, the received catalog could
not be read at that start, and each needs a rerun. Any other version is rerun
at the scale its script was built at, as an edit is built (below), wherever
that can be worked out: a copy an earlier release's rerun rewrote at 1.0 gets
its catalog size back, and a copy filed before sizes were kept in millimetres
is rebuilt at its item's scale whatever meshes it still serves. Where it
cannot, the rerun goes by its files: the scale its STL, or failing that its
OBJ, shows against a rebuild in its line's unit, or its filed size does where
neither can be read; one serving no files goes by its filed size alone. One
that matches no unit's scale is refused with nothing written, and the log says
why; one with neither files nor a filed size is rerun at 1.0. A version
rebuilt at its item's scale, or at another scale than the files it served were
made at, files the sizes it measured, in millimetres.

An edit of a version -- new parameters, a chat turn's edit, a refinement -- is
built at the scale the version was made at, which each version now records.
One from before is read from its line: a catalog item's own and a version
copied from it at the item's unit, one built since at 1.0, a branch's seed at
its source's. Each start records that for every such version whose line is
still there, before the catalog is loaded again, and a copy or a branch
records it for what it copies as it is made, so deleting an original later
changes nothing -- wherever anything is recorded: nothing is while the catalog
ledger cannot be read, or while neither it nor the database names any item.
The first start of this release walks every version filed before, so it takes
longer the more there are.

Where the line cannot tell it -- the item's unit cannot be read, a copy kept
no times, or the version a copy or a branch came from is gone or shares its
time with another -- the version's own files tell it, as a rerun reads them,
beside a build of its code at 1.0, a model in pieces measured whole. What they
show is recorded, unless the catalog ledger cannot be read at the time, and
the log says so; the edit's own new version records the scale it was built at,
as every edit's does. A start that finds the ledger damaged sets it aside, and
an item the new ledger does not hold reads as removed, so its copies' files
tell their scale from then on. On a database from before items were marked on
their rows, that start records nothing, since nothing names any item yet, and
marks each item's earlier load it can; an item's project it cannot take -- one
a person changed, one loaded from an edition whose words have changed since,
one received rather than shipped, or one loaded twice -- stays a project of
one's own, and it and its copies are built in millimetres, as before this
release, and recorded so from the next start. Restore a damaged ledger before
the first start on it. A chat turn measures it at its first build from that
model's code, not when it starts. Where they cannot tell it -- the version is
marked unverified, whose files may be a package's and whose code may not be
its item's, it holds no mesh and no size, or its files fit no unit's scale --
or the recorded scale is no unit's, the edit is refused with nothing written,
and describing the model in the chat builds a new one. Where the build that
measures it fails, the edit is refused saying so, and is measured again when
next asked.

### Builds delegated to a worker: staging, one build at a time
From the release that gives the worker a staging directory of its own:

- Upgrade the API with or before the worker. A new worker refuses an export
  directory outside its staging directory, which is every directory an older
  API sends.
- Set `CADLESS_WORKER_STAGING_DIR` to the same path in both, and give the worker
  that directory alone. Left unset, staging sits under the data directory and a
  worker that mounts it is not confined; the API warns at startup.
- A worker runs one build at a time, where an older one ran several at once.
  It answers another as busy, and the API sends that build again until the
  build's own clock runs out, so no build is lost to a busy worker while it is
  within its clock, whatever `CADLESS_WORKER_MAX_BUILDS` says. That setting now
  defaults to 1.
- A deployment that sets `CADLESS_WORKER_MAX_BUILDS` above its number of
  workers -- 2 against one worker over http, say, sized by the worker's CPUs --
  keeps working, but its builds now run one after another, and a build that
  waits longer than its own clock is reported unavailable. To run two at once,
  run two workers behind the address; otherwise set the cap to 1 so builds
  queue in the API, where the wait is the same.
- A worker that could not stop everything a build started refuses every build
  until it is restarted, and says so on `/health` with a 503. Restart it on a
  failing health check.
- Give the worker the API's clock settings
  (`CADLESS_EXEC_TIMEOUT_SECS`, `CADLESS_ASSEMBLY_EXEC_TIMEOUT_SECS`,
  `CADLESS_BAKE_EXEC_TIMEOUT_SECS`) wherever one of them is raised: the worker
  holds a build to the longest of its own.

### The worker on no network, behind a socket
From the release that puts the compose worker on no network:

- The compose stack reaches the worker over `unix:/run/cadless-worker/worker.sock`
  on the `worker-socket` volume. A stack of its own needs the worker on uvicorn
  0.41 or later, run with `--uds`, and the API's `CADLESS_WORKER_URL` set to
  `unix:<path>`; over a socket the API hands the worker one build at a time
  whatever `CADLESS_WORKER_MAX_BUILDS` says.
- A worker that could not stop everything a build started now exits at once,
  over http as well, where it used to refuse every build until restarted. Run it
  where its exit restarts it whole -- a container with a restart policy, as the
  compose stack's is -- which ends what the build left. One that cannot hold
  what a build starts at all still refuses every build and says so on `/health`.
- A worker that finds its socket taken answers, then ends, and is restarted the
  same way.

### Past backend 1.5.1: every script runs inside the sandbox
From the release after 1.5.1, every path that runs a script holds it to the
code gate where it runs: a new build, re-running a saved version, a rebuild
with new parameters, catalog step code and the worker service's `/run`.
Scripts run with an allow-list of builtins and with views of the allowed
modules rather than the modules themselves.

Stored code that uses what the gate now refuses fails when it is run again or
rebuilt with new parameters, with no repair round: a class definition, `match`,
`.format()`, a builtin outside the allow-list, a build123d name outside its
public list, or setting an attribute other than a part's name, colour or
placement. Every bundled catalog step and few-shot example passes. Before
upgrading, run the step scripts of catalog items imported from elsewhere
through `cadless.validation.validate_code`; regenerate a saved version that
fails through the chat rather than re-running it.

## Cutting a release
The backend and the frontend are released separately, each by merging its own
release pull request ([ADR-0010](docs/adr/0010-release-pull-request.md)). A
change under `frontend/` releases the frontend; any other change releases the
backend; a change touching both releases both.

1. Once a change that releases has landed on `main` (see the table in
   [CONTRIBUTING.md](CONTRIBUTING.md#pull-request-titles)), the release workflow
   opens a pull request for each component it touched — titled
   `chore(main): release backend X.Y.Z` or `chore(main): release frontend X.Y.Z`
   — carrying that component's next version and its changelog since its last
   release, and rebuilds it from `main` on every run — so merging one
   component's release pull request never leaves the other's in conflict on the
   manifest.
2. A maintainer reads the changelog — it is built from the merged pull
   requests, whose text their authors can still edit — and squash-merges the
   pull request when that release should ship.
3. The run that merge starts tags `backend-vX.Y.Z` or `frontend-vX.Y.Z`,
   creates its GitHub Release as a draft with that changelog, attaches what the
   release carries (below), and only then publishes it.

### What a release carries

Every release is built from the commit its tag names: its files by the workflow
that builds both components as a dry run on every pull request, and the
backend's images while the release is still a draft. Nothing is attached or
pushed until the tag is a release tag on a commit of `main` and names the
version its tree carries, and nothing is attached until the leak guard's
patterns find nothing in it — every file read byte by byte, binary ones
included.

| Release | Attached to the GitHub Release | Pushed to the registry |
|---|---|---|
| `backend-vX.Y.Z` | `cadless-X.Y.Z-py3-none-any.whl`; `cadless-X.Y.Z.tar.gz`, the sdist the wheel is built from, carrying `tools/leak_guard.py`; `cadless-X.Y.Z-constraints.txt`, the exact resolution the images install; `cadless-catalog-X.Y.Z.tar.gz`, the bundled catalog; `cadless-X.Y.Z-images.txt`, each image by its digest; `cadless-X.Y.Z-toolchain.json`, what the worker image keys a leaf by, printed inside it, for a host to compare its own with | `ghcr.io/cadlesslab/cadless-api:X.Y.Z` and `ghcr.io/cadlesslab/cadless-worker:X.Y.Z`, labelled with their version, source and commit — pin them by the digests the release lists |
| `frontend-vX.Y.Z` | `cadless-frontend-X.Y.Z.tar.gz`, the `frontend/` source — everything its image is built from, its nginx config included — to be built with whatever panels its builder adds: unpack it and run `docker build -f frontend/Dockerfile --build-arg BASE_PATH=<prefix>/ .` where it was unpacked | — |

A release stays a draft, seen by maintainers alone, until it holds exactly what
it carries — every file, with the bytes that were built, and nothing else; only
then is it published, and with immutable releases on, neither it nor its assets
change after that. An image version is never pushed twice.

If a release run stopped partway, the release is still a draft: dispatch the
`release-backfill` workflow from `main` with its tag. It builds from that tag's
commit, adds only what is missing, and publishes the release once it holds
exactly what was built. It stops and leaves the draft as it is when no release
or more than one carries the tag, or when the draft holds an asset that differs
from what it built or that it did not build: find out where that came from
before removing it from the draft by hand and dispatching the backfill again. A
release whose tagged commit predates these workflows — `v1.0.0` among them —
carries nothing and cannot be backfilled.

`v1.0.0` is the one release cut before the components were split. Both count on
from it: its commit also carries `backend-v1.0.0` and `frontend-v1.0.0`, so that
each component's first changelog compares against a tag that exists, and
`bootstrap-sha` in `release-please-config.json` points at the same commit so
that the first release pull requests do not reach back past it.

Those two are the only tags made by hand, once, before the tag ruleset below.
Never create or push any other: a tag the workflow did not create is a release
nobody merged.

The workflow depends on repository settings that live outside this tree. Set
them up once, before the release workflow first runs — that is, before the
change that adds it is merged:

- **A GitHub App** for the release automation, installed on this repository
  only, with Contents and Pull requests set to read and write, and not listed
  as able to bypass the protection on `main`. Its bot signs the release commit
  off; `signoff` in `release-please-config.json` names it.
- **An environment named `release`** whose deployment branches are limited to
  `main`, holding the App's client ID as the variable `RELEASE_APP_CLIENT_ID`
  and its private key as the secret `RELEASE_APP_PRIVATE_KEY`. Kept out of the
  repository's own secrets, the key cannot be read by a workflow pushed on any
  other branch. Create it before the workflow runs: GitHub would otherwise
  create it on the first run, with no branch limit.
- **Merging**: squash merging only, with the pull request title as the squash
  commit title — otherwise a one-commit pull request lands under its commit's
  subject, which the title check never sees.
- **Required checks on `main`** include `pr-title`, so a title that fails the
  convention cannot be merged.
- **The two baseline tags**, before the tag ruleset exists:
  `git tag backend-v1.0.0 v1.0.0 && git tag frontend-v1.0.0 v1.0.0 &&
  git push origin backend-v1.0.0 frontend-v1.0.0`.
- **A tag ruleset** over every tag, `v1.0.0` included, that lets only the release
  App create, move or delete one — with no bypass for administrators — so the
  rule above is enforced rather than observed.
- **A branch ruleset** over `release*` and `release*/**/*` that lets only the
  release App create or update such a branch, so ordinary branch names must not
  start with `release`. The workflow tags a merged pull request from a branch
  named that way once it carries the release label, which anyone who can push
  may add. The ruleset keeps such branches out of this repository; one pushed to
  a fork is caught only by a reviewer reading the pull request's head branch
  before merging.
- **Immutable releases on.** A release is attached to while it is a draft and
  published after, so locking it at publication costs the run nothing and keeps
  a published release, its tag and its assets as they were published.
- **The write role kept to maintainers**, with contributors working from forks.
  The `release` environment keeps these workflows' publishing jobs to `main`,
  but GitHub lets any workflow on any branch ask for a token that changes
  releases and packages, so the write role decides who can change what a
  release carries.
- **Actions settings**: the default workflow token read-only, and approval
  required before a workflow from an outside contributor runs.

Two more settings can only be made once the first backend release has pushed
its images:

- **The two image packages made public**: GitHub creates `cadless-api` and
  `cadless-worker` private, and only their package settings can change that.
- **Their access**: Actions write access for this repository alone, and
  deleting a version kept to administrators.

## Troubleshooting
- **Generation fails with credential errors** → check your provider's credentials
  in `.env` (default `ANTHROPIC_API_KEY`; for Bedrock, AWS keys / region); the api
  container needs access to the configured provider.
- **Worker unreachable** → `docker compose logs worker`; ensure it is healthy.
- **A host builds what another already built, or finds none of a release's
  solids** → its toolchain is not the release's, most often because it was
  installed without the release's constraints file. In the worker:
  `python -m cadless.catalog toolchain --expect cadless-X.Y.Z-toolchain.json`
  names what differs.
- **First build is very slow** → the worker image installs OCCT/build123d
  (hundreds of MB); subsequent builds use the cached dependency layer.
