# The generation pipeline

The heart of the engine is one loop: **generate → validate → execute →
repair**. This document walks that loop end to end — entry points, the module
responsible for each stage, the progress-event vocabulary, how repair decides
to keep going, where processes and threads split, and the two SSE paths that
stream it all to the browser. File references are to the modules mapped in
[architecture.md](./architecture.md).

## Entry points

All in `cadless/pipeline.py`:

```python
Pipeline.run(intent, export_dir=None, on_progress=None, prior_code=None,
             assertions=None, grounding=None, temperature=None,
             export_scale=1.0) -> GenerationResult
```

- `prior_code=None` → **fresh generation** from the intent alone.
- `prior_code` given → **refinement**: the model surgically edits the prior
  code to satisfy the change request. The validate → execute → repair loop is
  identical in both modes.
- `generate_cad(...)` is the convenience wrapper that builds a default
  `Pipeline`; `Pipeline.run_candidates(intent, n, ...)` runs N fresh
  generations in parallel for best-of-N
  ([ADR-0005](./adr/0005-best-of-n-judge.md)).
- `rebuild(code, export_dir=None, assembly=None, describe=True, config=None,
  export_scale=1.0, motion=None) -> Rebuild` runs code that is not the model's to repair —
  a parameter edit, or a step of a package being imported — once, and judges
  its parts as the loop judges its last attempt, with no model call: the guide
  it writes names unnamed parts by number. `config` and `export_scale` are the
  run's own clock and authoring units, for a caller rebuilding code it
  received. `motion` is the motion file stored with the version the code came
  from, as its bytes, whose order and headings go to the assembly check as a
  hint (below).

## Stages and owners

| Stage | Owner | What happens |
|---|---|---|
| interpret | `pipeline.py` | Pre-loop intent processing; emitted as attempt 0. |
| generate / refine | `prompts.py` `CodeGenerator.generate` / `.refine` | Prompt assembly (system prompt + few-shot from `few_shot.py` + optional retrieval `grounding`) and the provider call; `extract_code` pulls the fenced code out of the reply. On a turn that asked for an assembly, every seam is to be made with `split_and_join` (`joinery.py`), which each script is handed in its namespace: the model picks where a seam falls and the axis its part goes in along, and the helper builds the joint from the cut — dovetails or pegs, with the printer's clearance — or raises saying what to change. The brief states the joint's own sizes, from `joint_sizes.py`, which the api imports without the geometry kernel: the half behind a seam carries tabs or pegs standing past the cut, so the pieces along an axis are counted with each seam's joint in them, and a joint needs a band or spot of solid material whose least width, at the printer's clearance, the brief and the helper's refusal both give. |
| validate | `validation.py` `validate_code` | The AST static gate — sandbox layer 1 ([ADR-0003](./adr/0003-three-layer-sandbox.md)). No execution happens for code that fails here. Beside the gate, not in it — the gate is copied as it is where the rest of the package is not — the stage also refuses a `params` literal a version cannot record, could not give back as it was written, or not every process could read back: a set, bytes, a complex number, an integer of more than 640 digits, a string holding a lone surrogate, a number that is not finite, two keys that are one once written as text (`1` and `"1"`), or a key that is not a string, a number, a boolean or `None`. It names the entry, so the repair is told why rather than the build failing to be recorded once it has run. An import asks the same of each step, and a catalog load, which runs no gate, refuses such a step itself before it writes anything. |
| build + mesh | `worker.py` `run_code` | Sandboxed execution and artifact export. Meshing happens inside the worker alongside the build; `mesh` is reported ok once artifacts exist. |
| critique *(optional)* | `vlm_critique.py` | Renders the build — every part it exported, drawn together in the positions they hold in the assembled model, so a split is reviewed as the thing it is rather than as its first piece — from several named views at one shared scale, `vlm_critique_view_size` pixels a side and with the creases of its surfaces drawn as lines, which the catalog's thumbnails leave out, and asks a vision model, through the `ChatProvider` seam, whether the shape matches the intent: it names, for each feature the request names, the view that would show it — a hole or an edge treatment in the outline of a view that looks along it, never from the iso view alone — and a feature whose view shows something else is missing, which makes a mismatch and forces a repair; a feature none of the views can show is not grounds for one. Every attempt is reviewed, the last one included — with no budget left the finding is reported and the part is delivered with it attached, so "ran out of budget" is distinguishable from "was never checked". On by default, but only where a critic was injected: a pipeline built without one never critiques, whatever the setting says. The best-of-N fan-out opts out — it has no progress sink, so a candidate's captures would be thrown away as they were produced while the cost multiplied by the candidate count — so the fan-out's own attempts are not reviewed here. A forge turn gets that signal from the judge's vision rung instead — handed this pipeline's reviewer and gated on the same setting — whenever more than one candidate survives the hard filter, a race settled before then having no tie to break. So an installation with the review switched off pays nothing on the path that runs N candidates, and one with it on pays for a review of the field rather than of each attempt. A critique that cannot be taken is reported and skipped, never fatal to a build that already succeeded; so is one of a build whose meshes are past any bound the guide row gives, which is not reviewed, and in a forge race a candidate whose critique cannot be taken is no match. |
| assembly | `assembly_check.py` + `assembly_measure.py` | Whether a multi-part build actually goes together. Runs once the model produced more than one part, whatever the turn asked; a one-part build is never measured and pays nothing, unless a caller declared an order for it (below), except that on a turn that asked for an assembly it is still held to the bed, in a part's own words, and refused when it does not fit: the model giving up on the split is the one answer the per-part checks never see. A turn that asked and whose request gave an overall size, or a proportional resize the orchestrator stated as one (`requested_mm` below), has every build held to that size too, whatever came back — one part, a measured split, or parts nothing could measure: each side the request gave must be a different side of the whole box, in millimetres and in any orientation, within a millimetre or one percent, whichever is larger, and the build is refused otherwise, since a model shrunk until its parts fit passes every check of the parts. A side the request left open holds nothing. A parameter change in the same turn is held to it as well, until the user sends another message into the running turn, so a size refused for a build cannot come back through the parameters; a later turn starts with nothing pinned. A turn that asked for an assembly — by opting in, or by editing a model the store records as one — is held to every check against its printer: every part inside the build volume, no two parts sharing interior volume, the parts mating into one connected assembly, and an order in which each can be placed without collision. Any other build is held to the second alone. Parts that stand apart are no fault there, but are noted: a part measured more than 1 mm clear of every other part — the same distance for every printer — is named in the verdict's `notes`, which no verdict, repair, guide or motion turns on and which the chat shows under a heading of its own; a part with a distance nobody measured is not called apart, and nothing is said as not established there, nor is a part the order search showed trapped, which is held by what it cannot come out of — a link of a chain, a ball in a cage. A caller of `evaluate_assembly` that names the `contact` check has the same finding as a failure. The bed is `print_fit`'s question for a model nobody asked to split, parts are not held to a printer's clearance or to forming one connected whole in a model nobody asked to join, and a part that cannot come out is not wrong in one printed in place. Runs on **every** attempt including the last, like the critique and unlike `assert`. On an assembly turn it then refuses the build, where the critique hands it over: two parts in the same space is a measurement, not an opinion, and a check that could not be established refuses too, the opposite of `assert`'s skip-rather-than-fail policy and deliberate. Any other build is repaired while attempts remain and handed over on the last with the verdict on it, and a check that could not be established there is reported and not repaired — it found no fault for a repair to fix; the orchestrator is told the verdict, and the chat shows the findings whether the build was kept or refused, saying which. The measurement itself happens in the worker child, on the scaled solids, because that is the only place the parts exist (a lone part's fit is read from the worker's whole-shape box, brought to millimetres by the turn's export scale), and it takes a share of the time left on the worker's clock rather than of the whole of it. A pair of parts whose boxes sit farther apart than two parts can and still count as mating is settled by those boxes without measuring the pair: its gap is recorded as the distance between them, which is never more than the parts' own and is past any tolerance the check reads, so no verdict turns on it, and a build of hundreds of parts does not spend its budget on pairs that cannot meet. Only a box built from what bounds each face outright settles a pair that way; the pairs of a part with a surface that has no such bound, and every nearer pair, are measured exactly — a nearer pair whose boxes do not meet asked only how far apart it is, since such boxes leave the two no volume to share — and past 500 parts nothing is measured between them, which the report says. The order search ends a check early only on the same boxes — a heading no part's sphere about its box lies across, a part whose box the moving part's box never meets along the heading (off to the side of its path, or behind it), which costs it neither a sweep nor the bore test's probes, a piece of a sweep whose box misses the other part's, the stretch of a bore those boxes span — so a box short of a face never frees a part; a build with a part no such box holds has its order reported as not established, naming the part, rather than searched for or, where declared, ruled. A part the moving one runs into through its middle — at the slide that brings the moving part's middle level with the other's along the heading, the other's middle inside both parts a hundredth of a millimetre from either surface — is ruled in the way without a sweep, since the two then share a ball's volume. Where two parts share volume it also records the box around what they share, in the script's own coordinates, so the refusal says where to look; and where the order search traps parts while parts overlap, it searches again on what is left of the same budget with each overlapping pair let pass through the other, so a refusal can send the repair to the overlaps first. Both readings travel apart from the tables a verdict is read from, so an api and a worker of different releases lose a sentence's detail, never a verdict. The order is searched for unless the caller declares one: `run_code(check=CheckRequest(order=..., releases=...))` hands the measurement the order the parts go together in, each named by its ordinal in the build's part order, and the heading each comes off along, `[]` for a part with none. The parts are then ruled in that order, each against the parts placed before it — once along its declared heading, or along the search's own candidates where it has none — and nothing is searched for, so a part that goes on along a heading the search never tries is confirmed where the search would refuse it. An order that binds, the default, is the answer however it comes out: where it does not hold, the build is refused in a sentence of its own at the first part that cannot go on — naming that part and the parts in its way, with the heading where one was declared and ruled, or naming the parts it shares volume with where it cannot move at all — and never as parts that cannot be brought into place, which only a search that ran can say; where it could not be ruled — a contact the check cannot see past, an order that is not this build's parts, a spent budget — it is reported as not established. With `binds=False` the order is a hint, and the search runs after one that does not hold, on probes of its own, as many as the hint was tried on, so a stale hint never costs a verdict through its probes: with a hint the order takes at most twice the probes it takes without. The clock is not lengthened — the search keeps the measurement's deadline — so at the edge of the clock the time a stale hint spent can still leave the order not established. A parameter change — in the chat or on the version's own route — hands the check the motion stored with the version it edits as such a hint, so the same model with other numbers has its order confirmed, a ruling a part, rather than searched for; a motion that cannot be read as an order is no hint, and an edit that comes back in one part is judged as a lone part, as without one. `AssemblyMeasurements.declared` records which of these happened. `AssemblyMeasurements.search`, and `AssemblyReport.search` once the order is judged, say how the order check ended, searched or declared, as one of a closed set: `ruled` (an order found or confirmed, or parts shown trapped or blocked), `out_of_budget`, or `error` with its `kind` — `pairs_unmeasured`, `no_size`, `unmeasured`, `contact`, `unbounded`, `mismatch`, `no_request`, `unreadable`, `other` or `no_result` — beside what the measurement `spent` of what it was `allowed`, each as `probes` and `seconds`; an ending that is no ruling is always said in a line beginning `assembly order:` as well, and one out of budget ends that line with the same figures. A payload of a worker that sends no such record has its ending read off its tables and reasons, so a measurement that stopped at the pairs reads as an order not looked for rather than as one with no reason given. The same request may carry budgets of the caller's own: a probe count in place of the default, and a time that is kept where it is less than the measurement's share of the clock and never lengthens it, since the export comes after the measurement on the same clock. The check's sentences and the guide call a part what its build named it. Only a generated build on a turn that asked has the parts it left unnamed named by the guide writer's model; any other build, a parameter change included, numbers them. |
| assert *(optional)* | `assertions.py` | Deterministic geometry post-conditions (`GeometryAssertions`); a failure forces a repair. |
| guide *(optional)* | `assembly_guide.py` + `guide_writer.py` | Describes a multi-part build once the checks have accepted it: the order and the joints come from the assembly check, the names from the build where it labelled its parts, from a model for the parts a generated build left unnamed on a turn that asked for an assembly, and part numbers otherwise, and the drawings from the exported meshes — one exploded view of a small assembly, a frame per step of a larger one. Runs last, and alone among the post-build stages it can never end a turn: the parts are built and accepted by the time it starts, so what can go wrong is graded rather than fatal — a model that declines costs only the names, a render that fails costs only the pictures, and only a writer that raises costs the description. The build stands in every case. A model is asked only what to call the parts, so a bad answer costs vocabulary and cannot cost the sequence. Before the description it writes the measured order, each part's release heading and how far each part travels beside the exports (`assembly.json`, the motion the viewport plays): the length the part is engaged with the parts placed before it plus a spacing, measured from the exported meshes, which the drawings use too. Meshes that cannot be read cost only that travel, and the file still carries the plain spacing. The meshes are read in the API's own process, so on every route they are weighed first: more than 64 part files, or more bytes between them than a binary STL of 200,000 triangles, are not read, which costs the travel and the drawings: a kit of hundreds of parts is written with the plain spacing alone, for an order of up to 500 parts, cut so its furthest part goes no more than two and a half times the model but never below 0.02 of the model per spacing, so a chain of more than 125 parts leaving the same way goes further (183 reach 3.64 times the model). They are drawn there too, so the critic's views, the guide's frames and an imported item's thumbnail each draw from no more than 200,000 triangles — the model's own, however many views or frames draw them again, as that is what a drawing holds in memory, and the guide builds, paints and lets go of one frame before the next, so its memory goes with its largest frame — counted as the meshes are read for the critic and the thumbnail, since a few bytes of text can make a triangle, and for the guide once its meshes are read, before any frame is built, and paint for no more than 20 CPU seconds across them, since a triangle made to fill the frame costs what the frame does; past either nothing more is drawn, which costs the critique, the drawings or the picture (a guide drawn a step at a time stops its step frames early only where they cannot fit — each holds every triangle of the one before, so the frames left cost at least as many times the cheapest one painted — and otherwise leaves the end to the clock; stopped with time left, it draws its exploded view instead on the same clock, as the guide's one picture); and the mesh reader refuses a link where a part file belongs, and names a file it cannot read by its name alone. The motion file stands without the description, and a build that writes none sweeps the last build's away. The motion and the frames are each swept and then written as a file made new, in the export directory opened without following a link, so neither is ever written through one: a link a build left at either name goes with the sweep, one there by the time of the write is refused, and a directory that is a link has nothing swept or written. The pipeline writes one part per step; the same file can also group parts into steps and sub-assemblies, which a catalog item's own motion does ([catalog.md](extending/catalog.md#a-kits-assembly-motion)). |
| repair | `prompts.py` `CodeGenerator.repair` | The error (as a structured `RepairContext` for build failures) goes back to the model with the failing code; the loop retries with the repaired code. |

## The repair loop, precisely

```python
max_tries = max(1, settings.repair_max_attempts)   # default 3
for n in range(1, max_tries + 1):
    validate → (fail → repair, continue)
    build    → (no result back → record, stop;
                fail → repair with RepairContext, continue)
    critique → (mismatch → forced repair)      # only when enabled
    assembly → (fail → forced repair, or on the last attempt refuse
                on an assembly turn, hand over otherwise)
                                               # only once there are several parts
    assert   → (fail → forced repair)          # only when assertions given
    guide    → (writer or render fails → skipped, never fatal)
                                               # only on an accepted assembly
    success  → return GenerationResult(ok=True, ...)
```

- `max_tries` counts **total attempts including the first**, not just
  repairs. The default budget is therefore: one generation plus up to two
  repairs.
- A reply the provider stopped at its output-token limit fails validation as
  "cut off", with the limit named, rather than as the syntax error the cut
  left. A cut generation's repair is asked for a shorter script; a cut refine
  or repair is asked for the whole script again, since a shorter edit drops
  what the request did not ask to change; one cut at `edit_max_tokens`, with
  no larger cap left to ask for, is asked to write it whole but more
  compactly. A generation on an assembly turn
  asks for `assembly_max_tokens` (default 6000) in place of
  `bedrock_max_tokens` (default 2000), because the script the brief asks for
  does not fit the smaller cap.
- Refine and repair hand back the whole script they were shown, so they size
  their cap from it: its characters / 3 rounded up, x 1.25 rounded up, + 1,024
  tokens, raised no further than `edit_max_tokens` (default 16000). A repair
  after a cut reply asks for twice the cap that reply was cut at, under the
  same ceiling. Where the result is no larger than the cap generation would
  ask for (`bedrock_max_tokens` standing in for a provider's own default), the
  request is generation's, unchanged, so a ceiling set below that changes
  nothing.
- With `edit_patches_enabled` (off by default), refine and repair ask for
  only the lines they change, as `<<<<<<< SEARCH` / `=======` /
  `>>>>>>> REPLACE` blocks, or the whole script where most of it changes. The
  generator applies the blocks in the order written, each to the script as the
  blocks before it left it, and each search text must match there exactly
  once, starting a line;
  every caller still receives a whole script. A reply cut while writing blocks
  fails as cut off, and blocks that do not apply, a block written otherwise
  than the markers say, or a reply that is neither blocks the parser reads nor
  a script that parses but holds lines written like a block's, fail validation
  with the reason; all carry the unchanged script, so patch text is not taken
  for code and part of an edit is never taken for the whole of it. A repair whose blocks fail or are cut names the
  fault it was fixing as well, since the script carried on still has it. A
  repair of a cut-off fragment still asks for the whole script.
- `_repair()` returns `None` (ending the loop) when the budget is exhausted —
  unless the repair is *forced* (critique/assert), and those paths only fire
  while `n < max_tries`, so a forced repair always has an attempt left to
  use.
- A `GenerationResult` carries the final code, per-attempt history, and the
  exported artifact paths on success.

## Progress events

`on_progress(event)` receives a small, stable vocabulary (defined at the top
of `pipeline.py`):

| Event | Payload | Meaning |
|---|---|---|
| `start` | — | The run began. |
| `stage` | `phase`, `status: begin\|ok\|error`, `attempt`, `error?` | Granular lifecycle. `attempt` is the 1-based try; 0 for the pre-loop interpret/generate phases. |
| `attempt` | `n` | A new try of the validate→build cycle began. |
| `codegen` | `text` | Live token deltas while fresh code streams from the provider. |

`phase` is one of `STAGE_PHASES`:

```python
("interpret", "generate", "refine", "validate", "build", "mesh",
 "critique", "assembly", "guide", "assert", "repair")
```

The flow reads: `interpret → generate|refine → (validate → build → mesh
[→ critique] [→ assembly] [→ assert] [→ guide])*` with `repair` between
failed attempts.

A phase reaches the progress display only if `STEP_DEFS` in
`frontend/src/panels/progress.ts` maps it: the lookup there drops an unknown
phase silently, so one added here and not mirrored renders as nothing at all.
`tests/test_stage_phase_mirror.py` fails when the two sides disagree, and a
phase deliberately not shown is written down in its `_NOT_DISPLAYED` map.

## Execution

`worker.py:run_code` has two paths, switched by `settings.worker_url`:

**In-process subprocess** (`worker_url=""` — local dev, tests, offline
runs). A fresh child is spawned per run, on Linux under a holder:

```
subprocess.run([sys.executable, "-m", "cadless._held", str(wall),  # Linux only
                sys.executable, "-m", "cadless._worker_child", ...],
               timeout=wall + slack,  # slack: the reaper's grace and a margin
               preexec_fn=_limit_resources(cpu, file_bytes))
```

- On Linux the child runs under `cadless._held`, a child subreaper of its own
  (`cadless/reaper.py`, as the worker service is): it kills the child at the
  build's clock and, once the child has ended, every process the build started
  however it detached. It ends as the child did, or with 124 where the clock
  ran out, 125 where something could not be stopped, which fails the build, and
  126 where nothing could be held or started, read as unavailable, not
  repaired; the clock over it only ends a holder that cannot end. It cannot hold
  a build that kills it, a process a service manager starts for the build, or
  processes started faster than they can be stopped, or more than it may hold
  open where its open-file limit cannot be raised, which a build can lower
  itself: those need a namespace or a container. Elsewhere the child runs unheld, on the wall clock itself.

- `_limit_resources` sets POSIX `RLIMIT_CPU`, and `RLIMIT_FSIZE` one byte past
  `CADLESS_WORKER_FILE_MAX_BYTES`; the child lowers the latter before each
  export to what `CADLESS_WORKER_RUN_MAX_BYTES` leaves, so a build that writes
  too much fails as it writes rather than once it has. The wall-clock timeout is
  `settings.exec_timeout_secs` (default 30 s) and also drives the CPU limit:
  that clock and a second, on each processor the worker is given. A child's CPU
  time counts all of its threads, so a limit set as if it ran one ended a child
  running on several processors before its clock did; the clock is what ends a
  build, and the CPU limit only backs it. The slicer's limit is set the same
  way. A build on a turn that asked for an assembly
  (`run_code(assembly_turn=True)`, which the pipeline sets whenever it builds
  against an assembly spec) runs on `settings.assembly_exec_timeout_secs`
  instead: its order search gets a share of what the build leaves of the clock,
  and a split into many parts needs more than the plain clock leaves it. The
  measurement flag does not choose the clock — the pipeline measures every
  build. On the remote path the api sends the clock it chose, and the worker
  runs on it.
- `RLIMIT_AS` is **deliberately not set**: OCCT reserves a very large virtual
  address range up front, so an address-space cap causes thrashing rather
  than safety. Real memory limits come from the container cgroup
  ([ADR-0003](./adr/0003-three-layer-sandbox.md)).
- The child runs the code through `script_runtime.run_script` — the static
  gate again, whoever validated it before, then the script with allow-listed
  builtins and views of build123d, `math` and `copy` — exports artifacts, and
  reports back over a one-line protocol on stdout: `__VTRESULT__ {json}`. A
  script the gate refuses comes back as a `validation:` failure, as the loop's
  own refusals do.
- Stdout carries that line and nothing else: the script's `print` goes to
  stderr, and the child points everything else written to stdout at stderr,
  the kernel's own messages included. The parent still reads every field of
  the line as untrusted, as it reads the remote worker's reply: a value that is
  not what its field holds reads as not measured, never as a reading, and a
  line that is no result object fails the build, as does a success with no
  volume and box that can be read, or a success from a child that did not exit
  cleanly. The child refuses an export scale that is no positive finite number
  before the code runs, and a request for the assembly check it cannot use; a
  script that changed one of build123d's classes, and a
  `result` that is not a build123d shape, since everything after reads the
  result through its own methods; and a result whose volume is no positive
  finite number or whose box is not finite before anything reads it: a part
  placed where a coordinate is NaN or infinite leaves the whole a finite
  volume.

**Remote worker** (`worker_url=unix:/run/cadless-worker/worker.sock` in the
compose stack, where the worker is on no network; an `http://` address reaches
one over a network). The
API delegates with `POST /run` to `worker/service.py`, which calls the same
`run_code` locally inside the worker container. Its reply to a build that
succeeded names the toolchain the worker built on, `toolchain_identity` of the
script's helpers computed there, read only in the form that function writes: an
import keys each rebuilt step with it, and a version's solid is stored only
where it is the toolchain the solid store keys with, which `POST /toolchain`
names; each is taken only where it is the API's own toolchain for the
script. The worker forces `worker_url=""` for its own runs, so it can never
delegate to itself.

The worker is never sent the run directory. `run_code` makes a fresh directory
for the build under `settings.worker_staging_root`, the one part of storage the
API and the worker share, and sends that. Once the worker answers with a result,
it copies the build's files out once into the run directory
(`cadless/staging.py`): the directory opened without following a link, each file
relative to it, only the names a build writes, only plain files with one link
and at most `worker_file_max_bytes`. Anything else under such a name fails the
build. The reply's paths are moved onto the copy and any that was not taken is
dropped, then staging is removed; a worker that gave no result has nothing
taken, and a result that failed has nothing taken but a closure's leaves. The
worker service in turn refuses, with 503 since the build never
started, an export directory that is not a run's own directory directly in its
staging root once links are resolved, or that already holds anything; holds the clock it is sent to the longest of its
own plain, assembly and bake clocks; runs one build at a time, answering another
with a 503 that asks to be sent again, which the API does within the build's own
wait; and, as a child subreaper, kills every process a build started before
it answers, however the process detached. A worker that could not stop
everything exits at once, answering nothing, so its container is started afresh
and what the build left ends with it. The in-process path above runs the child as a subprocess of the
API, in its container and with the whole data directory, so it does not hold
[ADR-0011](./adr/0011-item-store-trust.md) rule 1. What such a build leaves is
held, once it ends, to the checks staging makes of a worker's files before
taking any, and refused in the same words; a path it reports is kept only for
a file those checks passed, directly in its export directory, and its files are
then filed without following a link.

**Measured again** (`measure_solids` → `POST /measure`). The seam through which a
verdict that is to be stored is measured from its solids rather than taken from
the build. The API sends the build's kit: each solid once as bytes, and each
part's name, groups, colour and placement. The worker's child decodes them in a
mode that runs no code, refuses a solid that is not closed and valid or a
placement that does more than turn and move, and puts the parts together as the
build had them, sharing a solid between the parts that place it; a kit that
does not read back as the tree it was sent as is refused. It then measures and exports them through the same steps a
build's result takes, so the files written are the build's model, though not
its bytes: a bare solid comes back a compound of one; the solid store also asks
for a solid's two coarser meshes beside its glb. The files come back
through staging as a build's do, and the request is held to its order as a
build's is. It runs only on a worker; with no worker address, or a worker of a
release without the route, it answers unavailable. Solids past
`worker_measure_max_bytes` are refused before they are sent, and the worker
refuses a request that large having read no more of it than the cap allows, as
base64 with a margin for the rest, and refuses one whose lists run past what a
build's may hold before reading their entries. The child holds itself to
`worker_measure_memory_bytes` past what the kernel holds once loaded and its
threads started -- as many as the processors the worker is given, not the
machine's -- so bytes that ask the kernel for more end the measurement, not the
worker.

A closure's leaves the store lacks are built on the worker side by side, a child
a leaf, as many at once as the worker's own cgroup (version 2) has processors,
processes and memory for -- each slot a leaf's kernel, `worker_leaf_memory_bytes`
past it, two of the largest file a build may write, and its holder -- each
handed over as a slot comes free.
They are built one at a time where no holder runs the child (off Linux), where
the cgroup's memory cap cannot be read, and where the kernel lets a process
trace another of its user (Yama `ptrace_scope` 0 or absent). The room is the
least left under the memory cap of its cgroup or any above it, or the host's
available memory where none has a cap.
Each leaf's child asks the OOM killer to take it first and is made undumpable
as it starts, before its own module loads; reads its recipe from a sealed
memory file; holds itself, once its kernel is loaded, to
`worker_leaf_memory_bytes` of private data past it, alone or beside others, so
how many share the worker never changes what a recipe builds; and sends its result and its solid, sealed, on a
socket whose messages carry their sender's credentials. No leaf can change
what another is built from, leaves or reports. From the start of a leaf's
holder until the leaf is undumpable and the holder has taken charge, another
can read its recipe or write on its output, a file read once the holder ends,
so holding it stalls nothing; and memory a leaf shares is outside its budget, so a
hostile leaf can take the container past its cap, which then ends a sibling or
the worker (which restarts) -- the OOM score helps leaves that are not
hostile, and is no guarantee. Off Linux the leaf runs as a build does, with no
limit of its own, its solid a file read once it is settled. Each child runs on what is left of the closure's clock when
its turn comes; a leaf that fails, runs out of time or memory, or is killed is
named alone and the others are still built and stored. The build's stop of
everything it started runs only while no leaf's child does.

Each API process holds at most `worker_max_builds` builds with the worker at
once (one unless set, `0` for no cap; a `unix:` worker address is held to
one whatever is set): a build past the cap waits for a slot before the request is
made, at most its own wall clock, and one that gets none never starts. A build
that gets no result back — no slot, a worker still busy once the wait is spent,
one that refused the build's directory, an unreachable one, a gateway's error or a reply that is not
a result — is recorded at stage `unavailable`, never
repaired, and ends the chat turn. Only the first two are marked `busy` on the
result, as worth asking again later; the rest are final. Any other error the
worker answers with is an ordinary build failure and is repaired.

Over a `unix:` address anything at the socket's path can answer, and a build
runs as the worker's user, so the exchange is held tighter than over a network.
No proxy named in the environment is consulted and no redirect is followed; the
whole exchange, status line and headers included, ends at the build's clock and
its grace. The cap of one holds per API process, so a second process on the same
socket could reach a build that took it while it ran; the compose stack runs
one. And a build that brought nothing back holds the slot a second longer: a
worker that could not stop what a build started exits without answering, and
until its container has ended what was left, that could hold the path and
answer the next build in the worker's place.

**What a caller asks of the assembly check** (`run_code(check=...)`) travels
with the run on both paths and only where it was asked: as a file beside the
script, named in an argument of the child's, and as the `check` field of the
posted body, which the worker service hands to its own `run_code`. `run_code`
reads it before anything is started and the child reads it again before the
code runs, so a request that cannot be used fails the run and never a build.
An api and a worker can be of different releases, and a worker that takes no
request ignores the field and searches; `run_code` therefore reads a binding
order whose result carries no record of it as not established, and does not
hand on the order that worker found.

**The export kinds a caller asks for** (`run_code(kinds=...)`) travel the same
way and under the same rule: an argument of the child's after the request
file's place, which is left empty where there is no request, and the `kinds`
field of the posted body; read by `run_code` before anything is started and by
the child before the code runs; and absent for a run that asks for none, which
writes every kind. A build that finishes has cleared what an earlier build left
of every kind and written the kinds asked for. A worker that takes no kinds
ignores the field and writes them all; `run_code` removes nothing afterwards,
and the paths in the result say what was written.

## Threads, processes, async

- **Backend routers are async** (FastAPI). The agent loop itself is
  synchronous; the chat router drives it in a worker thread
  (`run_in_threadpool`) and bridges events back to the SSE response through
  an `asyncio.Queue` with `loop.call_soon_threadsafe`.
- **A chat turn belongs to the app, not to its response.** The router launches
  the turn's task into the app's `TurnRegistry` (`backend/turns.py`), and the
  SSE response only reads the queue. A client that goes away cancels the
  response and nothing else: the turn runs on and settles, and its reply is
  there when the page is opened again. Whichever of the task and its thread
  finishes second removes the staging directory. A write the thread hands the
  loop after the reply has settled is dropped, and a settle waits for one
  already running, so the reply and the project's current model agree. Once the
  task is gone, the thread hands the loop nothing more and sends no more events.
- **Retrieval, distillation and compaction are async** (`rag.py`,
  `distill.py`, `compaction.py` — the store is `aiosqlite`). The chat router
  runs retrieval first, then hands the resulting grounding string down into
  the synchronous pipeline.
- **Best-of-N runs candidates in a thread pool**
  (`ThreadPoolExecutor(max_workers=count)`): provider calls are IO-bound and
  execution is a subprocess, so candidates genuinely overlap — up to
  `worker_max_builds` at once, one by default and always one over a `unix:`
  worker address. The rest wait for a slot, and
  one that waits past its clock comes back unavailable and ranks after every
  candidate that ran.
- **Steering is cross-thread**: `SessionSteerRegistry` (in `agent.py`) holds
  a lock-protected queue per session so another request thread can inject a
  user message into an in-flight turn.

## Two SSE paths

**Chat (the agent path)** — `POST /projects/{id}/chat`
(`backend/routers/chat.py`) drives `Agent.stream_turn` (`agent.py`) and
translates its events into a neutral SSE vocabulary: `turn_start`, `steer`
(a mid-turn user message injected into the running turn — see steering
below), `text_delta`, `thinking_delta`, `tool_start`, `tool_progress` (the
pipeline `stage` events, nested), `tool_result`, `plan`, `clarification`,
`turn_end`. The router adds three events of its own: `codegen_delta` (live
code tokens, from the pipeline's `on_codegen` hook), `critique` (each render
critique round — the verdict and the views the reviewer was shown — relayed
live from the agent's `on_critique` hook) and `error` (a failure detail when
the turn raises). A `tool_result` carries `assembly_findings`
— the assembly check's failures and the lines it could not establish, as the
check worded them — whenever the verdict has any, and the chat shows them,
saying whether the build was kept, since the assembly stage above both refuses
builds and hands them over with findings. The stored tool result holds the same
verdict, so a reloaded transcript shows them too.

The agent exposes five tools to the model (`build_tools()`):

| Tool | Effect |
|---|---|
| `generate_model(spec, requested_mm)` | Fresh pipeline run. After an `edit_model` or `set_parameters` call in the same turn it regenerates the model being edited instead: it is held to that model's assembly spec and recorded as an assembly when the model was one, until the user sends another message into the running turn. `requested_mm`, optional, gives the overall sides the user asked for — one, two or all three — in millimetres, or, for a resize that keeps the current model's proportions, the model's measured size times one factor — passed only where the context states that size. A build is held only to the sides the user's own words state — the turn's messages and the user's earlier ones since the current model was built, not one sent into an earlier running turn, read from what the user typed — at the user's figure, whatever else the call passes; a proportional resize of the measured model, by an edit or a regeneration of the model being edited, keeps all three, since two of them are that model's times the factor. On a turn that asked for an assembly the first one kept holds for every build after it until the user sends another message into the running turn, so a later call that restates the request smaller is still judged against the request. |
| `edit_model(change, requested_mm)` | Refinement run on the current version's code, with the same optional size. |
| `set_parameters(params)` | Deterministic `params`-block override + rebuild (`params.py`, `pipeline.rebuild`) — no LLM in the loop. Its parts are measured and judged as a generated build's last attempt is, held as well to an overall size a build call pinned earlier in the same turn, and its files land in the turn's export directory. |
| `ask_clarification(questions)` | Ends the turn and asks the user (max 3 questions), each with the `options` offered for it and the one of them `recommended`, where the model gives either. |
| `submit_plan(steps)` | Streams a brief plan (max 8 steps); does **not** end the turn. |

A clarification is **answered as one form**. The chat shows the questions
together, each with its options as a group and the recommended one marked, a
line for anything else, and one submit; "Decide for me" answers every question
with its recommended option (else the first offered, else that the choice is
the model's). The answers go out on the chat request as `answers`, a list of
`{question, answer}` beside `message` — the question as it was asked — and the
route files the turn's message from them: each answer on a line numbered as
its question was, a question left unanswered keeping its number, then whatever
was typed beside them; one answer to the one question asked is the bare reply.
The questions are not repeated in that message, which is read as what the user
said — a size in a question would otherwise stand as one the user gave. Nor is
the numbering read as the user's: the lengths the user is taken to have given
are read from the answers and what was typed beside them, on that turn and on
later ones, so the 1, 2 and 3 of a form back no side of a build.
Instead the stored clarification replays to later turns as the assistant's own
words ("I asked: 1. … (options: …; recommended: …)"), so the history holds each
question with its answer and a provider need not repeat the questions as prose.
Answers to a question the last reply did not ask, or sent when the transcript
does not end on a clarification, are refused before the turn starts. The
question pending is the last reply's own, however that reply's turn ended: a
turn that failed after asking still asked. A turn filed from a form's answers
is stored marked as one, and where it failed, stopped or was interrupted the
same form can be sent again, to the questions those answers were to; a message
typed since ends that, whether or not its turn failed. An answer that is blank
is refused at the boundary. A client that answers in `message` alone keeps
working. The answer keeps each of the `assembly` and `forge` opt-ins of the
turn that asked — they are stored with the clarification — only where its own
request does not name that flag, as a tapped option of another client does
not; a flag the request names, on or off, is the turn's own. The chat names
both on every turn: when questions become answerable it sets its toggles to
the options of the turn that asked, and an answer goes out with what the
toggles then show, so the user can switch either off first.

A turn may carry **reference images** alongside (or instead of) its text. They
are gated at the request boundary — format, per-image and per-turn size, count,
and whether the configured models can read one at all — because a refusal raised
inside a running turn would revert the project's version. Past that gate they
ride the neutral seam to *every* codegen call of the turn: the fresh run, a
refinement, each repair round, and each best-of-N candidate. The bytes are scoped
to that turn; what later turns are given instead is a written reading of the
picture, extracted from the codegen reply and stored beside the block
([ADR-0009](adr/0009-images-are-additive.md)).

Turn hard caps (all in `config.py`): `agent_max_tool_iters=6` tool
round-trips, `agent_token_budget=200_000` cumulative tokens,
`agent_time_budget_secs=120` wall clock, or `assembly_agent_time_budget_secs=300`
on a turn that carries an assembly spec, asked for or inherited (each build
there writes a multi-part script, runs the repair loop on it and then measures
every part, so the plain budget leaves no room to retry a refused build), plus
a duplicate-tool-call debounce and a same-stage escalation counter
(`agent_same_stage_escalation=2`) that nudges the model toward
`ask_clarification` when it keeps failing at the same stage. A turn a cap stops
ends with a line naming the cap, in the transcript and in the stream, as a reply
the provider cut at its output limit does. The time caps are read between steps,
not during one, and one step can be a whole generation — every repair attempt,
each on the build clock (the assembly clock on an assembly turn), and the model
calls between them — so a turn that starts one just inside its budget can
overrun it by that whole run.

A chat reply is `pending` while its turn runs, and settles as one of these:

| Status | When |
|---|---|
| `ok` | the turn ran to its end, and its last build did not fail |
| `error` | the turn's last build failed, or the turn raised |
| `stopped` | a stop reached the turn at a boundary before it ended |
| `interrupted` | the server stopped before the turn finished |

**Stop** is `POST /projects/{id}/chat/stop`, with an empty JSON object as its
body. It answers at once with `{"stopping": bool}`; the value is false when no
turn was left to stop. The turn ends at its next boundary: before its next model
call or tool in the agent, and before a repair, the render review or the guide
writer's names in the pipeline. A model call or build already running finishes
first, so the worst case is one model call plus one build, except in a Forge
race: the candidates already racing each finish their draft and build, and the
judge still compares them. A stop that lands during the turn's last model call,
which asks for nothing more, reaches no boundary, and the turn settles as it
would have. A stopped turn keeps what it built, ends on a line saying so, and is
not distilled. The flag belongs to the turn from the moment its reply exists, so
a stop also reaches a turn still in its lead-up, and it is not queued per session
like a steer message, so it cannot carry over to the next turn.

**Restarts.** On shutdown the app lets its running turns finish for up to
`chat_shutdown_grace_secs`. It then cancels the rest, which settle `interrupted`
through a shielded write, tells their threads to start nothing more, and waits
up to the same grace again for those settles. A reply settled this way links the
last build its turn kept and leaves the project's current version where it is,
since a turn only ever makes a successful build current. On startup it settles as
`interrupted` any reply an earlier process left `pending`
(`settle_interrupted_on_start`): what a crash leaves, and what the drain leaves
when the process is killed before it finishes. Such a reply links no version and
moves none, since nothing records which version was the dead turn's. That holds
only while one process writes the store: a reply another live process is working
on is just as old.

**Direct generation** — `POST /projects/{id}/generate` +
`GET /projects/{id}/generate/stream` (`backend/routers/generation.py`) runs
`generate_cad` and forwards the pipeline's `on_progress` events as SSE
without the agent in between.

Both paths rely on the bundled Caddy proxy passing SSE through unbuffered
(`flush_interval -1` on the API arm — see `infra/proxy/README.md`).

## Measuring the loop

`cadless/evalkit/` quantifies pipeline behaviour:

- `harness.py` runs a benchmark prompt set through a generator+executor pair
  and reports compile and success rates.
- `pipeline_eval.py` runs the *full* pipeline per prompt and adds
  `first_try_rate` and `repair_lift` — the extra successes the repair loop
  bought — plus average attempts and degenerate-solid counts.
- Two benchmark **tiers** ship with the package under `cadless/evalkit/tiers/`
  and are version-controlled, because engine-quality work quotes numbers
  against them and a set that can change without a diff cannot anchor a
  regression claim. `load_tier("easy")` is each catalog item's step-1
  instruction, which states every dimension; `load_tier("hard")` is the item's
  own one-line description, which leaves them to be inferred. The hard tier is
  where failure headroom lives — a benchmark everything passes cannot show that
  a quality feature helped. `easy` covers every catalog item, `hard` only the
  complex ones that carry a description (18 of 39 today). Both are generated by
  `tools/build_eval_tiers.py`, which names every exclusion as it runs.
- Larger prompt sets stay data: `prompts.jsonl` under the catalog root
  (`CADLESS_CATALOG_ROOT`), one `{id, prompt}` object per line, read by
  `load_benchmark()`.
- Run a tier with `python -m cadless.evalkit --tier hard`. Evals call a live
  provider with your key and are never part of `make test`. Generation is not
  deterministic, so a single run is one sample — repeat and read the spread
  before quoting a number.
- `--forge-n N` races N candidates per prompt instead of generating one, through
  the same `forge.race_and_judge` the live agent turn uses. Sharing that one
  function is deliberate: an A/B against a second implementation measures the
  copy, and the copy is the thing that drifts.
- **A race is judged, so what the judge can see decides what the numbers mean.**
  The report carries a `rung_distribution` saying which rung settled each
  selection. `input-order` means no rung settled it at all and the "winner" was
  whichever candidate came back first — N times the spend for an arbitrary pick,
  and a run to discard rather than quote. A rung that merely narrowed the field
  is not counted as having decided, so the distribution answers "how much of the
  ladder is alive" rather than "how far down it did we get". `assertions` and
  `vlm` appear once the geometry and render rungs have something to work with;
  until then `llm` is the only rung that can break a tie, and it ranks code
  rather than geometry.
- **A judge that cannot be reached does not fail the run**, by design: one dead
  judge must not sink a turn that generated fine. It logs a warning per failed
  scoring and the selection falls through to `input-order`, so an all
  `input-order` distribution on a run you expected to be judged is the signal to
  check the provider and its credentials. Constructing the provider validates
  only its *name* — the adapters build their client lazily, so a missing key
  surfaces on the first scoring call rather than before the first paid prompt.
- **Weigh a lift against `candidate_attempts`, not against the prompt count.**
  The rate metrics stay winner-based so they compare directly with a single-run
  baseline, which means the race's cost is deliberately *not* folded into them —
  it is reported beside them instead. A lift that does not clear N times the
  spend is not a win.
