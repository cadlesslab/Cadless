# Architecture

## High-Level Mental Model & Boundaries

Cadless turns a natural-language part description into build123d Python, checks
that generated program, executes it under resource limits, and exports an exact
B-Rep model to browser and manufacturing formats.

```text
React client -> FastAPI API -> provider-neutral AI engine
                         |              |
                         |              +-> LLM provider adapters
                         +-> isolated worker -> build123d/OCCT -> artifacts
```

| Boundary | Responsibility |
| --- | --- |
| `frontend/` | Vite/React UI, REST and SSE client, three.js GLB viewport that also plays a checked assembly apart and back together |
| `backend/` | HTTP, persistence coordination, generation streaming, settings, and the jobs a route answers at once and finishes later (`jobs`: a package import), and the bounded wait for the import gate every catalog writer takes (`gate`) |
| `cadless/` | Framework-independent generation, validation, execution, export, provider, and catalog logic; `item_key.py`, the item key definitions (standard library only, with shared test vectors beside it, and the fonts a recipe's `Text` may draw in under `fonts/`, keyed by the toolchain); `find_item.py`, finding a stored node by its recorded interface (envelope, features) among those the caller can read, behind `GET /catalog/items`, reaching the catalog through the opaque node each catalog version holds (`catalog/catalog_node.py`: a format-2 root's declared interface with its offers resolved, else the box); `level_check.py`, a tree of items checked one members node at a time, each meeting of two keys measured once and kept by `pair_facts.py` under `{data_dir}/facts/` (only the engine's own measurements, filed under the solids' digests and the measuring code's; a supplied certificate can only make a check stricter), with the kernel's side in `level_measure.py`; not yet reached from a route |
| `worker/` | Thin service boundary around resource-limited generated-code execution |
| `catalog/` | Versioned executable catalog content and baked artifacts |
| `cadless/catalog/` | Catalog loading, the schema-1 manifest and the schema-2 item (`item`, read and stored, opened only through its closure), a schema-1 item read as a schema-2 solid item to be placed in one (`opaque`), a tree of them turned into the closure's items (`tree`) and written as one gated script with its motion (`flatten`); whose received catalogue a directory is, the shared one or a principal's own (`holders`); reading a `.cls` package (`pack`) and importing it: format 1 with every step rebuilt on the build worker (`rebuild`) unless a signer the operator trusts signed it (`signing`), format 2 (a closure by key) checked, stored under `imported-items/` and held per importer, its root opened as a format-1 item of one flattened step. A sender's code is parsed for an import, a load or a node edit by a child process limited in memory and time and killed at a deadline, one for jobs and one for requests at a time (`confined`), never first by the API; a thin one's items not carried are filled from the importer's holds or a registered resolver (`resolvers`). This build writes format 2 only; a build that publishes format 1 takes its definitions from `pack` |

`docker-compose.yml` connects the browser-facing proxy and frontend to the API,
and puts the worker on no network: the API reaches it through a Unix socket on
the `worker-socket` volume. Only the proxy publishes a host port, bound to
loopback. The worker mounts only that and the `staging` volume it shares with
the API; the database, artifacts, imported catalog and settings are on the
API's own `data` volume.

## Architectural Invariants (HARD CONSTRAINTS)

1. The interactive `Pipeline` MUST pass freshly generated or refined model code
   through `cadless.validation.validate_code` before `run_code`, and every script
   MUST run through `cadless.script_runtime.run_script`, which runs the same gate
   again before it executes anything. The validation tests enforce the import,
   name, attribute and statement policy. A script runs in the namespace
   `script_runtime.script_globals` builds: the helpers `cadless/joinery.py`'s
   `script_namespace` hands it, never imported, so the import allow-list stays
   build123d, `math` and `copy`; the allow-listed builtins; and views of those
   three modules in place of the modules. Whatever a handed-over name holds,
   generated code can reach, so handing a script another name or builtin is a
   security decision like widening the allow-list.
2. The public stack MUST remain loopback-only unless an authenticated settings
   boundary and stronger hostile-code isolation are added. The current settings
   endpoint stores provider credentials without authentication, and containers
   share the host kernel. Owner-scoping the rows (invariant 7) does not relax
   this: it decides who may read what, not who is allowed to reach the port, and
   `tests/test_loopback_bind.py` still holds the binding.
3. `cadless/` MUST NOT depend on `backend/` or `worker/`. Both services consume
   the engine as a library; the catalog CLI does the same.
4. Chat and embedding provider SDK integrations MUST stay behind
   `cadless/llm/providers/`. The code-generation pipeline and agent communicate
   through the neutral types and provider protocol under `cadless/llm/`.
5. build123d execution MUST stay behind the worker/subprocess boundary. The
   execution child enforces static validation itself, so `run_code` refuses
   what the gate refuses whoever called it; a caller that validates first does
   so to have the reasons sooner. Upstream orchestration treats programs as text
   rather than importing and running them in the API process. The child runs
   with a fixed string hash seed, in UTF-8 mode, and with no other `PYTHON*`
   setting from the environment beyond where Python, its packages and its
   bytecode live, so none of those changes what a script builds (a loop over a
   set of strings, an `assert`, the integer digit limit, the warning filters,
   the locale).

   The slicer is the one third-party parser that reads a *product* of that
   execution outside the boundary. `cadless/slicing.py` hands the exported mesh to a large
   third-party parser in the `api` container — which, unlike the worker, has
   egress and holds provider credentials — so the mesh is untrusted input where
   the sandbox does not reach. That is deliberate: the slicer has to reach the
   printer's network, which the worker container is denied. What bounds it is
   narrower than the sandbox and named here so it is not mistaken for it — a CPU
   rlimit like the code-execution child's, a file-size rlimit at `CADLESS_SLICER_MAX_BYTES`
   and a wall-clock timeout (each shared by all the plates of one print), one slice at a
   time through `app.state.slice_gate` (a bounded wait behind plates), and only a bounded
   head and tail of its output kept. Moving it behind the worker, with the G-code returned
   rather than the socket opened there, is the stronger shape and is not what this does.

   A build's meshes are also read in the `api` process by first-party code, with no
   rlimit or timeout: for the slicer, and for the critique and guide (data flow 7). Each
   reader opens only a plain file, never a link, without waiting on it (`cadless/plain_file.py`),
   and refuses a length its header disagrees with (`cadless/binary_stl.py`), so what it
   parses is a fixed-size record array. A version in parts reaches the slicer as plates
   (several only when the caller asks, up to `MOST_PLATES`) that `cadless/print_plate.py`
   reads and lays out, its triangles capped from file sizes before any read; a turned model is first
   copied centred in its file by `cadless/slicing.py`, a block at a time, so what it holds
   does not grow with the mesh. Each lives in a temporary directory, under the same gate.
   A version kept in solids reaches the slicer (gated) and the critique (not)
   as part STLs derived from its kept GLBs within triangle and point bounds
   counted first (`exporters.derive`); its guide, motion travel and a catalog
   step's thumbnail read those GLBs placed (`load_placed_meshes`).
   A scene's box reads a stored mesh's JSON alone; a merge (`cadless/scene_mesh.py`) sizes itself first.
6. What the unauthenticated settings endpoint can change MUST stay tiered.
   Runtime tuning is settable; anything that multiplies per-turn spend, or that
   turns on the request the model is least reliable at, is settable only when the
   launch environment opts in; and configuration that
   moves where code executes, relaxes a sandbox limit, or invalidates stored
   embeddings is never registered and is refused by the
   request model rather than accepted and discarded. Tuning values MUST NOT be
   exported to `os.environ`, because the worker spawns generated code with the
   parent environment inherited. Tests enforce each of these.

   The printer address is settable, and it is the one settable value that names
   somewhere the API process will connect to. It is allowed because it cannot
   widen reach: `cadless/printing.py` refuses anything that is not private,
   loopback or link-local, checking what a name resolved to rather than the name,
   and dialling the literal it checked. Read the two halves together — the stack
   is loopback-only by invariant 2, so the caller is already on this machine, and
   what the rule buys is that a mistyped or hostile value cannot turn this
   process into a way out to the internet. It is saved-only for the reason above:
   nothing reads it from the environment, so exporting it would hand a device
   address on the operator's network to generated code for nothing in return.

   **What the printer is** — its build volume, nozzle, filament, the two
   temperatures, what a full cartridge holds and the gap it holds on a printed
   joint — is settable on the same terms and saved-only for the same reason.
   Most of them reach an external process's *command line*:
   `cadless/printer_profile.py` turns them into slicer flags. That is why every
   one is checked twice against a single range table,
   `printer_profile.PRINTER_PROFILE_LIMITS` — refused at the input so the reader
   is told there, and fallen back to the default on the way out (a height an
   earlier release saved past the slicer's ceiling is held to it) so a
   hand-edited `settings.json` cannot put `1e-09` in an argv, a list and never a
   shell string: the risk is an unusable value, not an injected one. Two members
   reach no flag and are in the table anyway, because the input check is worth
   having wherever the value leaves this process: the cartridge's capacity is a
   number reported back, and the joint clearance is told to the model that
   writes the part, where a bad value is an assembly that does not go together
   rather than a print that leaves the bed. Unset stays unset: an installation
   that has saved nothing slices exactly as it did before the profile existed.

   A sliced job records which profile it was cut under, and `/gcode` and `/send`
   refuse one that disagrees with the profile configured now. While the profile
   was a constant, "the mesh has not changed" implied "this job suits this
   printer"; once it is the user's, the two questions come apart, and the answer
   to the second is a print whose moves leave the bed.

   Whether sending is on offer at all is `CADLESS_PRINTING`, and it is operator
   configuration rather than a setting: it is in none of the field maps, so the
   request model refuses it like the rest of that tier. It exists because the
   default answers the question by asking whether an address is configured, and
   an operator may want to say no even when one is. A build that admits more
   than one person and cannot switch identity on — the engine hosted somewhere
   the platform does not share an origin with — is the case it is for, because
   there a settings write is reachable by more than the person at the keyboard.
   The send route reads it itself rather than trusting the capability answer the
   UI drew its buttons from.

7. A request MUST reach persistence through the per-request scoped view, never
   through `Store` itself. The view carries the caller's principal into every
   query and cannot be widened back; `Store` stays unscoped for startup, the
   catalogue CLI and housekeeping, which act for the whole installation. A
   received catalogue item is its holder's: the shared catalogue's rows are the
   build's, read by everyone, and what a principal received is rows that
   principal owns, in a folder and a ledger of theirs
   (`cadless/catalog/holders.py`), which the loader alone reaches through the
   named widening (`system_view`, `catalogue_view`). Every
   public store method is therefore either scoped and exposed on that view, or
   exempt with a recorded reason — enforced by `tests/test_store_surface.py`,
   which also refuses the unscoped store to a route and to the modules a route
   hands its view to: the boundary follows the store, not the directory, so
   moving code out of `backend/routers/` is not a way to leave it. Filtering is
   applied in SQL rather than after it. The engine learns *who* is asking and
   never *how*: identity is supplied by a registered resolver, and a missing or
   failing one is a refusal rather than a fall back to the local user.
8. A catalog manifest's `code`, artifact and `thumbnail` paths MUST resolve
   inside their item directory, and the item directory MUST NOT be a symlink.
   `load_manifest` refuses a spelling a `.cls` entry could not carry and a path
   that leaves the item through a link, and the loader and the thumbnail
   renderer open files only through the accessors that repeat that check,
   because the loader copies what those paths name into the store and the API
   serves the copies — so a manifest under any catalog root would otherwise
   read and publish a file elsewhere in the container.
   `tests/test_catalog_manifest.py` and `tests/test_catalog_loader.py` hold each
   refusal.

8. An image the user attached MUST reach the model that writes the script, or
   the turn MUST be refused before it starts. It is never dropped in between.
   `Capabilities.supports_images` decides, and a provider that does not report
   the field at all is treated as unable to see, so an adapter written before
   vision existed refuses attachments rather than silently discarding one. The
   refusal happens at the request boundary because an exception raised inside a
   running turn settles it as failed and reverts the project to its last good
   version. `ChatProvider.complete()` stays text-only — code outside this tree
   implements that exact signature — and every codegen call of the turn takes
   the message-based path, `stream_turn`, with or without an image: it is the
   one path that carries the image blocks and the stop reason that tells a
   cut-off reply from a finished one. The bytes are scoped to the turn that
   carried them; later turns are given the written reading stored beside the
   block. Recorded in ADR-0009 and enforced by the seam, chat and prompt tests.

Decisions on the provider seam, sandbox layers, local-first posture, embeddings,
candidate judging, identity and images are in `docs/adr/`, guarded by tests. The
item store's trust rules (ADR-0011) bind every change that writes, imports into
or serves the store, and today's clearance shortcuts; how far each is held (the
import, its preview, the solid store, a closure built by key) is the ADR's status.

## Data & Execution Flow

1. The client submits an intent to the FastAPI API and receives progress over
   SSE. A chat turn may carry reference images alongside its text, or instead of
   it; they are gated at the request boundary — format, size, count, and whether
   the configured models can read one — and refused there when they cannot work.
   The turn belongs to the app (`backend/turns.py`): a client that goes away
   stops reading and the turn still settles; Stop (`POST /projects/{id}/chat/stop`)
   ends it at its next boundary as `stopped`; one the server's going away ends is
   settled `interrupted`, by the shutdown drain or the next start (`docs/pipeline.md`).
2. The engine assembles the prompt and asks the selected provider for build123d
   source through the provider-neutral interface. An attached image travels with
   that prompt to every code-generating call of the turn: the fresh run, a
   refinement, each repair round, and each best-of-N candidate. On a turn that
   asked for an assembly the printer's build volume and joint clearance reach
   every one of those calls as well, framed in the same place and the same order.
   A turn asks either by opting in — which the chat, where it offers the option,
   starts on for a model recorded as an assembly — or by editing such a model:
   the record lives on the version, so an edit sent with the opt-in off is still
   briefed as an assembly. A fresh build starts a new model and inherits
   nothing, with one exception: a
   build the orchestrator generates after an edit or a parameter change in the
   same turn regenerates the model being edited, so it keeps that model's spec and
   is recorded as what that model was, until the user sends another message into
   the running turn. What
   the record does *not* hold is the machine: which bed and which clearance apply
   are read from the settings saved now, so changing printer changes what an edit
   must satisfy rather than pinning it to the one it was first built for. Where
   the user gave an overall size — one, two or all three sides — that reaches
   every call too and every build is held to it: the orchestrator states it with
   the build call, and the engine keeps only the sides the user's own words give
   — the turn's messages and the user's earlier ones since the current model was
   built, by when each was written, a copy keeping the times of what it copies
   (not one sent into an earlier running turn), read from what the user
   typed rather than from the replayed history, which carries model-written
   readings and synopses — since the orchestrator otherwise fills in sides of
   its own and a build would be refused for a number nobody asked for. The first
   size kept in a turn holds for the rest of it — until the user sends another
   message into the running turn — so a call that restates the request smaller
   after a refusal, or a parameter change made to the same end, is still judged
   against the request. A later turn starts with nothing pinned, so a resize the
   user asks for then is free. A resize that keeps the current model's
   proportions is stated the same way, its three sides the model's measured size
   times one factor, and all three are kept although the user gave one — for an
   edit of that model or a regeneration of it, never for a new model: the
   context the orchestrator edits from states the size the
   model was measured at when the turn began, and a build later in the turn
   reports its own, because a constant in the script measures one feature rather
   than the whole model. That size is stated only where the project's scripts
   are written in millimetres: a copy or branch of a catalog item authored in
   another unit may keep a size an earlier release filed in that unit, which
   cannot be read as millimetres.
   What the assembly framing says differs by round, and deliberately: a fresh run is
   entitled to decide the split, so it carries the whole brief — how few parts, along which
   axes, where the seams fall, each made with `split_and_join` so the joint is
   built from the cut rather than written by the model; an edit is not, because the
   split already exists and asking for it again argues with that same message's
   instruction to edit in place rather than redesign, so an edit carries the
   constraints alone: the bed each part fits along every axis at once, the
   clearance a joint keeps, and that the model keeps its size rather than
   shrinking to fit, unless the request itself resizes it.
   A repair holds no entitlement of its own and inherits the one belonging to the
   turn it is repairing — the whole brief beneath a fresh run, the constraints
   alone beneath an edit — with one exception: a repair forced by the assembly
   check carries the whole brief whatever the turn, because there the split is
   what failed and cutting the model differently is the answer. Without that
   exception an edit that broke its assembly could only keep re-offering the same
   split until the repair budget ran out. Every later repair in the same run
   keeps the whole brief: a reply cut off at the output limit, a script that does
   not run and a render the reviewer rejects are all faults in that redesign, and
   framed by the edit's constraints a repair could only patch half a split.
   A call handed neither is closed by the
   same `result` rule the system prompt states — one solid, or a Compound of
   separate parts, each placed where it sits assembled and labelled — and
   whatever parts it returns are held only to the check for a build nobody asked
   to split, never to the bed, so one oversized part passes every gate there:
   that is the case the option exists for.
3. Static validation rejects disallowed syntax, names, attributes and imports
   before any execution, and the worker child runs it again before the script.
4. `cadless.worker.run_code` sends the program to the worker service when
   `CADLESS_WORKER_URL` is configured; local development and tests use a
   resource-limited subprocess fallback. A caller may hand it what it asks of
   the assembly check (`CheckRequest` in `cadless/assembly_check.py`): an order
   to confirm in place of the search, a heading per part, `poses` per step, and
   budgets. It reaches the child on either path and is read before the script.
   A caller may also name the export kinds the run writes, which travel and are
   read the same way; a run that names none writes every kind.
5. The worker executes build123d and writes the export kinds the run asked for
   (STEP, GLB, STL, and OBJ, all four unless the caller named fewer) into a
   staging directory the API made for that build, which the API copies out once
   into its own run directory, held open by descriptor (`backend/run_dir.py`),
   before anything reads them. It reads the result as build123d's tree
   (`cadless/assembly_tree.py`): parts are its solids in `solids()` order, each
   named from its leaf's label or `part<i>`. A build of one part writes one file
   per kind, its placement baked in under a holder that takes the glTF writer's
   Z-up turn. A build of several parts groups its parts by the solid each places
   — one shape placed again, the same way round, by a location that only moves
   and turns it — meshes each distinct solid once, and gets its whole as one GLB
   and one STEP naming each part and labelled group, a solid placed by several
   parts held once under each part's placement. Where it is its solids alone and
   a GLB was asked, it is kept in its solids: each distinct solid once at its
   own origin (`solid_<n>.glb`, `.step`), held to the run's caps a file at a
   time, each part naming it in `solid` and `location`, and no part file in the
   world frame; its STL, OBJ and 3MF are written on request
   (`exporters.derive`). Any other build of several parts writes a file per part
   per kind; a version without placements reads those. The API persists metadata
   — the part names with the version, checked and bounded where they are stored,
   and returned only where they number the files the version holds — and serves
   the artifacts, copying a build's files only from the route's own staging
   directory, never from a directory a worker's report names. The viewport draws
   a version in parts from its one GLB where it has it, each part found by its
   place among the file's mesh-carrying nodes, depth first; otherwise from each
   part's kept solid placed by its location, else from the part files.
   A stored tree is also a scene (`cadless/scene.py`): each item once, each
   placement a node relative to its parent; meshes by key, served only where a
   readable version holds the key, and a members node's merged coarse mesh. A
   version with no motion whose scene places its parts is drawn from it,
   instanced (`InstancedScene.tsx`). A distinct part downloads once, at its
   solid's own origin (`backend/routers/items.py`); the export panel lists a
   version kept in solids as its distinct parts, each with its count.
   A thumbnail, a guide's drawings and the motion an assembly is played from are
   made *about* a build, and the whole-assembly files are one per build: all are
   served by media type alone (`_MEDIA`, `backend/routers/artifacts.py`) and
   MUST stay out of the exporter registry (`EXPORTERS`, `cadless/exporters.py`),
   whose per-part naming they do not meet — a kind added there is written and
   never found. A mirror test holds those declarations against each other.
6. An execution failure can return to the provider as a repair prompt, and so
   can a post-build check that ran on a program which executed perfectly well:
   the render critique, the geometry assertions, and — on any build of several
   parts — whether those parts go together, or, on a turn that asked for an
   assembly, whether a build of one part fits the bed at all and whether the
   whole build is the overall size the request gave. A turn that asked for an
   assembly is held to every check against its printer; any other build only to
   whether two parts share volume — the bed, a printer's clearance, parts that
   stand apart (noted, not ruled) and a part that cannot come out being no
   fault in a model nobody asked to split or join. That check on an assembly
   turn is the one that can end a turn rather than only prolong it: a build
   whose parts overlap, do not fit the bed, do not mate, or admit no
   collision-free assembly order, or that is not the size the request gave, is
   refused once the repair budget is gone, so a successful execution is not by
   itself a stored version. Any other build is handed over with the verdict on
   it, and one whose check could not be established is not repaired at all.
   Everything else that succeeds is stored as a project version whose source
   remains available for parameter changes and rebuilds, which are deterministic
   unless the script depends on object identity (a function's `repr()`, the
   order of a set of shapes). Edits build at the version's scale, else the files',
   or refuse; a re-run too, but a marked version of item code at its item's. A
   version in several pieces, or one that rebuilds into them (shown only after a
   rebuild, which runs into staging), is not re-run from its code: no one file
   matches its pieces. One at a known scale that records its tree (a root key),
   or any `from_tree` one, is rebuilt from it into a new version. A parameter
   change, from the chat or the parameter panel, is a new version rather than a
   re-run: rebuilt once with no model and judged as a build's last attempt is —
   held to every check when the turn asked for an assembly or the model was
   built as one, and to an overall size pinned earlier in the same turn, and
   refused when its parts fail or cannot be checked; any other is kept with the
   verdict on it — and its findings go back to where the edit was made.
   The nodes router (`routers/nodes.py`, via `node_edits.py`) reads a version's
   tree by path (`nacelle[2]/fan`) and changes it as a closure at its scale:
   stored leaves read, a touched leaf built; `split` halves a leaf (`keep=`). A
   lone leaf is its version's script, a members tree its flattened one (a
   multi-solid recipe's part taken from the whole by its recorded place; with
   none recorded, or off scale 1, the parent's, `from_tree`); steps are the
   version's, keying nothing. A change past 20 s answers 202, a job (`node_jobs.py`). Chat: `CADLESS_AGENT_NODE_TOOLS`.
7. After the checks accept a multi-part build, and only then, the turn describes
   it: named parts, the order the check established, and drawings of the parts
   coming apart. Like the render critique, it runs in the API process rather than
   the worker, reading exported meshes through a first-party parser and needing no
   geometry kernel. It is the one post-build step that NEVER ends a turn — the
   parts are built and accepted by the time it starts, so what can go wrong is
   graded rather than fatal: a model that declines costs only the names, a render
   that fails costs only the pictures, and the build stands either way. The order
   and the joints it states are the ones the check measured; it re-derives
   neither. The parts are called what their build named them, and a model is
   asked, for a generated build on a turn that asked for an assembly, only what
   to call the ones it left unnamed — never for a build that named them all, nor
   for a parameter change, which numbers them — so a bad answer costs
   vocabulary and cannot cost the sequence. The same order, with the
   heading each part was released along, is handed on unchanged as the
   `assembly` artifact the viewport plays the parts apart and back together
   from, together with how far each part goes — measured from the exported
   meshes as the length the part is engaged plus a spacing, so it clears every
   part placed before it both at rest and once that part is out too. The spacing
   adds up down a chain of parts leaving the same way, so where the parts out,
   each by its own travel, would spread further than a bound it is cut to fit,
   never below a gap a reader can see; what each part has to clear is never cut.
   The guide's drawings move the parts by the same travels, so the two agree on
   what "apart" is and the viewport never decides on its own how far is clear. The
   usual spacing, with a count per part for pieces leaving the same way, is
   still written beside it for a viewer that predates the measure, and alone,
   cut to the same spread, when the meshes could not be measured. It is written
   before the description and stands without it; a version without it is drawn
   with no player rather than one that guesses. A catalog version takes its
   motion from its item instead, optionally grouped into runs and sub-assemblies
   that come off whole and then apart; an import and `load_manifest` refuse one
   the viewport could not play, by the one Python statement of what it plays
   (`cadless/assembly_motion.py`, held to the viewport's parser by a shared case
   file). Its geometry is the author's word: the engine checks the file's shape
   over the step's parts (one a `placements` entry where the step keeps solids),
   never re-measures them. A sub-assembly's members are spaced against its own
   size, and the viewport takes it off whole before taking it apart. A flattened
   tree that places a sub-assembly whole writes motion version 2 beside the flat
   keys (`chapter_problems`): each distinct sub-assembly a chapter over one
   copy's parts, then the root, and an imported closure keeps it over the measured
   one; the viewport plays the chosen chapter alone, an older one the flat keys.

Catalog rebuilds enter at the validation/execution boundary without an LLM. The
catalog authoring runs in a private pipeline; runtime containers mount
catalog content read-only.

## Anti-Patterns (DOs & DON'Ts)

- **DO** add provider behavior behind the provider protocol and registry.
  **DON'T** import a vendor SDK into pipeline, agent, or prompt modules.
- **DO** validate untrusted model or package source at its ingress, where the
  reasons reach whoever can act on them, and run scripts through `run_code`,
  whose child runs them with `script_runtime.run_script`. **DON'T** `exec` a
  script elsewhere, or call build123d or the worker child directly from a router.
- **DO** keep HTTP validation and transport in `backend/` and geometry logic in
  `cadless/`. **DON'T** move reusable engine behavior into a router.
- **DO** persist source alongside geometry. **DON'T** treat a baked mesh as the
  canonical representation of a catalog item or project version.
- **DO** use `docs/extending/` for established extension seams. **DON'T** infer a
  new provider, exporter, validation, or worker procedure from a module listing.

## Gotchas & Non-Obvious Context

- `TestClient` never closes a stream from the client's side: a test that stops
  reading lets the turn run to its end. What a closed page does is tested on a
  real server with a closed socket (`tests/live_server.py`).
- The startup sweep that settles replies left `pending` assumes one process writes
  the store: turn it off (`settle_interrupted_on_start`) where more than one does.
- A copy of a catalog item counts its last authored step's prompt among the
  user's words since the current model was built: the catalog writes a step's
  messages after that step's model. Its figures can only back sides a build
  call states.
- A requested size is backed only by lengths written in English units (mm,
  cm, m, in, ft) or as bare figures, read as millimetres; a size written in
  another language's unit words backs no side, which holds the build to less
  and never refuses it.
- The API and the worker share only the staging volume, and in the compose
  stack the socket volume the API reaches the worker through
  ([ADR-0011](./adr/0011-item-store-trust.md) rule 1). `run_code` gives each
  delegated build a staging directory of its own and takes its files out once
  (`cadless/staging.py`): without following a link, only the names a build
  writes, only plain files with one link, and within the caps on one file and on
  a run; anything else fails the build, in-process too, and a path the reply
  names not taken is dropped. On either path a failed build leaves only a
  closure's leaves. The catalog mount is separate and read-only at runtime.
- The worker service runs one build at a time and, as a child subreaper, kills
  every process a build started before it answers, so nothing a build left
  running writes staging after its files are taken. Runs are kept apart by that
  alone, so one staging volume serves one worker. A busy worker answers 503 with
  `Retry-After`, and the API sends the build again within its own wait, so a cap
  above the number of workers queues builds rather than losing them.
- The compose worker is on no network, so a build cannot reach the API's port,
  whose routes take no credentials, or anything outside; the API reaches it at a
  `unix:<path>` address. The worker image still listens on port 9000 by default,
  giving a build the worker's network. A build that takes the socket ends the
  worker after its answer, and compose clears the path before restarting it.
- The worker also takes `POST /measure`, `/items` and `/toolchain`, sent by
  `measure_solids` (ADR-0011 rule 3), `cadless/closure.py`, the solid store; `/leaves`, `/measures` and `/whole` by a kit's import (`cadless/catalog/leafwise.py`: leaves side by side, and the whole STEP of a kit past 64 parts written from its stored solids by `cadless/_whole_child.py`, which runs no code).
  A kit (`cadless.solid_bytes`) is put together, measured and exported by the
  build child running no code, under its own memory limit and `/run`'s guards; a
  body past `CADLESS_WORKER_MEASURE_MAX_BYTES` is refused unparsed. A closure's
  leaf the store lacks goes as a recipe, gated by `validate_recipe`, a held child
  a leaf side by side (cgroup slots, `CADLESS_WORKER_LEAF_MEMORY_BYTES`) on the closure's
  clock, back through staging as `leaf_<n>.brep`. `/toolchain` names the key's toolchain
  where it is the API's own, and its build must name. Their 404 reads as no worker.
- `CADLESS_WORKER_URL` changes the process boundary, not the pipeline contract.
  Empty, it selects the path tests use: the child runs as a subprocess of the
  API, in its container, with the whole data directory and its environment, so
  it holds no part of ADR-0011 rule 1, and an import that rebuilds refuses to run there.
  On Linux a holder (`cadless/_held.py`) stops what the child starts, within limits.
- `CADLESS_WORKER_MAX_BUILDS` caps how many builds each API process hands that
  worker at once (one unless set, `0` for no cap). A `unix:` address is held to
  one whatever it says, in the one API process compose runs, and a second longer
  after a build that brought nothing back, so the next is not sent while a
  worker that exited unanswered is still ending. A build that gets no result
  back is never repaired and ends the turn; `docs/pipeline.md` has the sequence.
- A build on a turn that asked for an assembly runs on its own clock,
  `assembly_exec_timeout_secs`, and the CPU limit follows it; every other build
  keeps `exec_timeout_secs`. The pipeline measures every build, so it is the
  turn's ask that earns the longer clock, never the measurement: the order
  search takes a share of what the build leaves of the clock, and a split into
  many parts with running fits needs more than the plain clock leaves it. Like
  the plain clock it is operator-only: the settings endpoint refuses it.
- The API and the worker can run different releases, and a worker that takes no
  request for the assembly check ignores one and searches. `run_code` reads a
  binding order whose result carries no record of it as not established, and
  does not hand on the order or the trapped parts that worker's search found.
  A worker that takes no export kinds writes every kind; `run_code` removes
  none of them, and the paths in the result say what was written.
- SSE must stay unbuffered through the proxy, or progress shows only once a turn ends.
- Catalog items hold executable source: third-party content crosses the trust
  boundary generated source does, though it rebuilds without an API key.
- The gate runs where a script runs, not only where it enters: re-running a
  version and rebuilding with new numbers run stored code without validating it
  first, and the child holds each to the gate all the same. Stored code that a
  later, stricter gate refuses fails there, with no repair round to fix it.
- A restricted namespace is not a boundary on its own: a frame a script reaches
  by attribute carries the real builtins. The gate's frame and private-attribute
  rules are what keep frames out of reach, which is why `run_script` runs the
  gate and the namespace in one call and leaves neither to its caller.
- What a script reaches moves with build123d as well as with this repository.
  The view hands over the names reviewed for scripts, never a name a later
  release adds, and `tests/test_script_reach.py` fails when the installed
  build123d's public names differ from the reviewed ones, and walks what the
  reviewed ones lead to by attribute reads.
- A build is reported from the objects it made, never from values a script
  planted: everything that measures a build reads it through its objects' own
  methods and attributes, some of them through lookup tables build123d's
  classes hold. So a script sets no attribute but a part's name, colour and
  placement; a script that changed one of build123d's classes -- a writable
  name set on a class, or a table changed in place -- is refused after it runs,
  with the change put back; and the child measures only a `result` that is a
  build123d shape. `tests/test_script_reach.py` fails when a shared table a
  script can reach sits where that check does not look.
- The worker child keeps stdout for its result line alone: a script's `print`
  writes to stderr, and run as a program the child points everything else
  written to stdout at stderr, because the kernel writes its own messages there
  and one can carry text a script chose. `run_code` still reads every field of
  the line as untrusted, as it reads a remote worker's reply, which may come
  from another engine build: a value that is not what its field holds reads as
  not measured, a line that is no result object fails the build, as does a
  success with no volume and box that can be read, and so does a success from a
  child that did not exit cleanly.
- Environment settings take precedence over settings persisted by the UI. A
  saved value may therefore be present without being the effective value.
- The launch gate over the settings behind it is read from the launch
  environment once at process start, so it is a deployment decision rather than
  a UI affordance — an interface that hides a control is still one request away
  from it. It blocks raising spend rather than lowering it, so whoever turned
  something on can always turn it off, and closing the gate also stops a raise
  saved while it was open from being replayed at the next boot. Spend is the
  usual reason to sit behind it but not the only one: the switch that turns on
  the bed-split brief is gated on the same terms, because a part split badly is
  a wrong answer rather than a bill.
- A `Pipeline` copies the settings it was built with, so a turn stays
  attributable to one configuration even though applying a setting mutates the
  shared singleton in place. Grounding retrieval runs outside the pipeline and
  is handed that same snapshot rather than re-reading the live values.
- The optional `VlmCritic` is no longer an exception to ADR-0001's vendor SDK
  wording: it sends its renders through the `ChatProvider` seam like every other
  model call, so the selected provider is what it reaches. It is handed a slug
  and lets the adapter resolve it, as every other caller of the seam does.
- Routes, panels and model backends can arrive from outside this tree.
  `backend/app.py` includes any router advertised under the `cadless.routers`
  entry-point group, so an installed distribution adds API routes — and its own
  startup work — to the running app. `cadless/llm/registry.py` reads
  `cadless.llm_providers` the same way, so a build can generate through an
  adapter this tree has never heard of; the seam carries no identity and no
  accounting, and a provider needing a per-caller credential reads it at
  construction from a context it owns ([ADR-0008](./adr/0008-provider-entry-point.md)).
  A name this tree already ships is refused rather than displaced, and a
  provider selected this way is env-only — `user_settings.PROVIDERS` stays
  closed, so a private name never reaches an API response. Built-in routers register first, so an add-on cannot shadow a path
  this tree already serves, and a failure while loading or starting one is
  contained to that router rather than taken as a reason to stop booting. The
  frontend reaches the same end by different means, and the difference is not
  cosmetic: a bundle is assembled from source, so it can discover nothing at
  runtime. A panel is registered through `frontend/src/panels/registry.ts` and
  reaches the build by being placed under `frontend/src/plugins/`, which
  `frontend/src/panels/plugins.ts` globs while the bundle is built. What such a
  panel may import is `frontend/src/plugin.ts` and nothing else — that file is
  the frontend's public contract, and everything outside it is internal. That
  contract also carries `registerRequestHeaders`, which lets such a build put a
  header on the API calls *this tree* makes rather than only on its own. It
  merges its own default, then contributed headers, then whatever a call spelled
  out, so a contributor adds to a request and never re-describes one — and it
  reaches the `fetch` calls in `frontend/src/api.ts` and nothing else, because
  the progress streams are opened with `EventSource`, which carries no custom
  header in any browser. **A deployment that gates a route on such a header is
  choosing a trust boundary the engine does not police**: nothing here inspects
  a contributed name or value, and the streams, the artifact download and the
  viewport's model fetch are outside it. The same contract carries
  `registerRailControl`, for a whole control at the rail's foot that holds its
  own state so one build's control cannot disturb another's, and
  `registerChatRemedy`, for a button opening a registered panel from a chat turn
  the build's server refused. The procedures are in `docs/extending/README.md`.
- What such a build may *record* is a seam too, and for the same reason: it
  cannot add a column or a branch from outside. How an item arrived is a
  registry (`cadless/catalog/origins.py`), where an entry brings the reader that
  recognises its own records — so the vocabulary a fetch writes and the code
  that reads it back stay together, outside this engine. What a build remembers
  about a project is a row keyed by that build (`project_plugin_data`), which
  the engine stores and never reads. An item recorded by a build that is not
  installed reads as `unknown` rather than being assigned one of the arrivals
  this build does implement.
- A build's GLB is in metres, glTF's unit, written from millimetres, a domain
  authored in metres being scaled to them at export; a stored solid's meshes are
  cut at its own units, so one authored in metres is a thousand times short
  until whatever serves it scales it. The measure tool converts a length
  measured in the scene before labelling it in millimetres. A version files its
  size and volume in millimetres and records the scale its files were made at;
  an edit is built at it, else its line's, else its files', or refused. The
  loader converts an item's sizes from its domain's units, in place where an
  earlier engine filed them unconverted; an item whose ledger entry predates
  content hashing, any copy of it, and a copy made before then keep the item's
  unit until a re-run tells their scale. Writing a version's back into an item
  converts them again (`StepGeometry.in_authoring_units`). The grid and axes size from the model.
- `docs/pipeline.md` is the detailed source for repair, progress, thread, and
  process sequencing; this document intentionally does not duplicate it.

## Known Unknowns

- TODO(needs confirmation): a critique served by the selected provider rather than by one vendor / evidence so far: `VlmCritic` now builds `image` blocks and calls `stream_turn` on the `ChatProvider` it was given or the one the registry builds, with no vendor SDK left in the module and the model named by slug so the adapter resolves it; a scripted provider covers the request shape and the refusal for a model that cannot see / resolved when: a real turn on a non-default provider is observed answering the critique with that provider's own model
