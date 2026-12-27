# Changing validation, the worker and the exporters

These three modules form the path that turns model output into a solid. What
they run is code a language model wrote, so each layer has a job it is trusted
to do and the layer above assumes it did it. Change them with that in mind —
the reasoning behind the sandbox, and the deliberate absence of a kernel
boundary, is in [ADR-0003](../adr/0003-three-layer-sandbox.md); the loop that
drives them is in [pipeline.md](../pipeline.md).

| Layer | Module | Guarantee it provides |
| --- | --- | --- |
| Static gate | `cadless/validation.py` | Rejects disallowed code **without executing anything** |
| Script runtime | `cadless/script_runtime.py` | Runs a script only after the gate passes it, with allow-listed builtins and views of the allowed modules |
| Execution | `cadless/worker.py` | Runs code in a separate process under a CPU rlimit, a cap on each file it writes and a wall-clock timeout |
| Child launch | `cadless/child_launch.py` | Supplies the environment and command that process is started with and the script it runs, which, unlike the worker, are hashed into every leaf key |
| Export | `cadless/exporters.py` | Turns a built shape into artifact files |

One layering rule spans all of them and is worth stating plainly: **build123d is
imported only inside the execution child and the exporters**, and even there
only inside functions. Nothing else in the package may import it at module
level, with two exceptions that live on the child's side:
`cadless/script_runtime.py`, which builds the view of build123d a script gets,
and `cadless/joinery.py`, the helpers a script is handed, which it imports. Both
import build123d at the top; the execution child and evalkit's in-process runner
import `script_runtime` only inside functions, so importing the api loads none
of them. See the layering rules in [architecture.md](../architecture.md).

## Changing the validator

```python
validate_code(code: str) -> ValidationResult   # .ok, .reasons; truthy when ok
```

It walks the AST and executes nothing: allow-listed imports only, by exact
name, and only names reviewed for scripts taken from build123d or `copy`; no
banned, dunder or withheld name anywhere a name is written; no builtin outside
the allow-list the script does not define itself; no dunder or private
attribute, none of the interpreter's frame, generator, coroutine, traceback or
code attributes, and none of the methods that look attributes up from text; no
attribute set but the few that name, colour and place a part; no class
definitions and no `match`; and the script must assign `result`.
[ADR-0003](../adr/0003-three-layer-sandbox.md) covers why, and why the gate and
the namespace a script runs in are one layer.

**The policy is data, and it does not live here.** It lives in
`cadless/api_subset.py`. `ALLOWED_IMPORT_MODULES`, `BANNED_NAMES`,
`INTERNALS_ATTRIBUTE_PREFIXES`, `STRING_LOOKUP_ATTRIBUTES`, `REFUSED_ATTRIBUTES`,
`WRITABLE_ATTRIBUTES`, `BUILD123D_REVIEWED`, `BUILD123D_WITHHELD`, `COPY_NAMES`,
`SCRIPT_BUILTINS` and `RESULT_VARIABLE` drive the gate, and `BUILD123D_REVIEWED`,
`BUILD123D_WITHHELD`, `COPY_NAMES`, `SCRIPT_BUILTINS` and `WRITABLE_ATTRIBUTES`
also decide what the namespace hands a script and what it checks after the
script runs; `BANNED_IMPORT_MODULES` only names, for the policy snapshot, the
modules that most need refusing. Allowing a new import is one entry in a
frozenset — you should almost never need to touch the walker. The file and
`validation.py` are copied into the server as they are, so `validation.py`
takes the policy in its one `from cadless.api_subset import (` statement and
nothing else from the package, and `api_subset.py` imports nothing at all.

**The words for the model live beside the policy, in
`cadless/api_subset_doc.py`.** `API_SUBSET_DOC` is the prose the system prompt
embeds and `RESULT_SHAPE` what the prompts say `result` may be.
(`ALLOWED_EXAMPLE` and `REJECTED_EXAMPLE` are test fixtures, not prompt
content.) They are apart because a leaf key covers the whole bytes of
`api_subset.py` ([item-keys.md](./item-keys.md#the-toolchain)): in that file,
a reworded sentence moved every key and rebuilt every stored solid, and here
it moves none. A copy of `api_subset.py` kept elsewhere that reads any of
those four names takes `api_subset_doc.py` as well.

Two cautions. Every relaxation is a security decision rather than a convenience
patch, for the reasons ADR-0003 gives.

And **the gate and the prompt are only partly wired together.** The builtins
line of `API_SUBSET_DOC` is built from `SCRIPT_BUILTINS` and its fonts from
`SHIPPED_FONTS`, but the rest is hand-written prose. Adding `numpy` to `ALLOWED_IMPORT_MODULES` widens what the
validator accepts while the prompt still tells the model that only build123d,
`math` and `copy` are available — so the capability exists and nothing ever uses
it. Change both in the same commit.

**Not every capability is an import.** A script starts with the names
`cadless.joinery.script_namespace()` returns — today `split_and_join`, which cuts
a part at a plane and joins the halves — and calls them without importing
anything, so the allow-list stays as it is. That keeps the allow-list from
widening; it puts no wall around what is handed over. Whatever a handed-over
name holds, generated code can reach, so adding a name there is a security
decision like widening the allow-list. The worker child, evalkit's in-process
runner and the few-shot tests all start a script from
`cadless.script_runtime.script_globals()`, which adds the allow-listed builtins
and the module views to that function's names, so a name added there reaches
each of them; the prompt still has to mention it, as with an import.

**The views are the other half of the allow-list.** `import build123d` hands a
script a fresh module object holding the names in `BUILD123D_REVIEWED` that the
installed build123d has, less `BUILD123D_WITHHELD` and anything that is itself a
module; `import math` gets math's public names, and `import copy` gets
`COPY_NAMES` alone, with a `deepcopy` that takes no memo. A name a build123d
upgrade adds is therefore not handed out until someone reviews it:
`tests/test_script_reach.py` fails when the installed public names differ from
the reviewed ones, and walks what the reviewed ones lead to by attribute reads,
looking for a module, a frame or a real builtin. Review every new name, add it
to `BUILD123D_REVIEWED`, and add it to `BUILD123D_WITHHELD` as well where
scripts must not get it.

`validate_code` is called from three production sites, and they guard different
things. `script_runtime.run_script` checks every script just before it runs, in
the worker child and in evalkit's runner, whoever asked for the run. The repair
loop in `Pipeline.run` checks code this tool is about to run from a model that
just wrote it, so the reasons reach the model's next attempt.
`catalog.pack.verify_steps` checks code that arrived from somewhere else, inside
a `.cls` package, before an import writes it where the catalog loader would find
it and rebuilds it — an upload gate elsewhere may have run the same check once,
and a package delivered any other way was never seen by anyone. All three call
it as the one-argument pure function it is; a change to that signature has to
be carried into the server's vendored copy as well.

## Changing the worker

```python
run_code(code, *, export_dir=None, export_scale=1.0, check_assembly=False,
         assembly_turn=False, config=None, check=None, kinds=None) -> ExecResult
```

`check_assembly` asks the child to measure how a multi-part result's parts
relate; `assembly_turn` puts the build on the assembly clock. They are separate
on purpose: the pipeline measures every build, and only a turn that asked for an
assembly earns the longer clock.

`check` is what a caller asks of that measurement beyond taking it, as a
`CheckRequest` from `cadless/assembly_check.py`, and giving one asks for the
measurement:

```python
CheckRequest(order=[0, 1, 2], releases=[[], [0, 0, 1], [1, 0, 0]],
             binds=True, time_budget=None, probe_budget=None, poses=None)
```

`order` is the order the parts go together in and `releases` the heading each
comes off along, both by a part's ordinal in the build's part order — the shape
`ExecResult.assembly` hands a measured order back in, so the `order` and
`releases` of one run can be declared to the next as they stand. A motion file's
two lists look the same and are not always a request: there `[]` is a part that
stays where it is, and here it is a part with no heading declared, which the
check tries its own headings for — except the part that goes on first, which
is ruled along none. With an order the measurement rules the parts
in it and searches for none, unless `binds=False` and the order does not hold;
`assembly.declared` says how it came out, and an order that binds and does not
hold fails the check at the first part that cannot go on. `poses` is for an
order no single pose holds — a crank turned between two of its pistons: in a
part's slot, an entry for each part that stands elsewhere than it was built
while that part goes on, the part's ordinal and then twelve numbers, the three
rows of a turn and a move in millimetres that take it from where it was built
to where it stands (`[]` for a step with every part as built). The part is then
ruled against the parts placed before it as they stand at that pose, and a part
blocked there is reported with the heading and the parts it met, its record
saying `posed`; the pairs are still measured where the parts were built, and a
search, where one runs, is of the parts as built. A turn is taken where its
rows are a turn's to within a millionth, as one kept in single precision or
written to seven decimals is, and is made exact before it is used; a scale, a
shear or a mirror is refused, and so are a move of more than 1,000,000 mm along
an axis, more than 10,000 entries between the slots, and an entry in a part's
own slot for that part, which is ruled where it was built. A pose the kernel
cannot stand the parts at leaves the order not established. An order
confirmed with a pose at any step says `posed` in its record too. A worker of a
release that takes no poses rules every step as built and says no `posed`:
where poses were sent and it calls a part blocked at a step that has one, or
the order confirmed, the order is read as not established.

What comes back says where the parts stand as well as how big they are:
`assembly.part_bboxes` holds each part's size — the three sides of the box
around it where the build placed it, in millimetres — and
`assembly.placed_boxes` that box itself, `[x0, y0, z0, x1, y1, z1]` in the
frame the part files are written in (`[]` for a part with no finite box). No
check reads the placed boxes.

A caller that rules the measurements itself can give a pair of parts a
clearance of its own: `evaluate_assembly(measurements, spec, clearances=[[0, 1,
0.5]])` reads that pair as mating within the tolerance 0.5 mm gives, and every
other pair within the spec's. An entry that cannot be read is reported as a gap
that could not be established, never passed over. It is the
worked example of an input on this path: one reader
(`read_check_request`) checks it in `run_code`, and again in the child before
the script runs; it reaches the child as a file named in an argument of its own
and the worker service as a field of the body; and neither is there for a run
that asks nothing, so what a run without one starts is unchanged.

`kinds` names the export kinds a run writes, by their names in `EXPORTERS`;
`None` writes every kind:

```python
run_code(code, export_dir=out, kinds=["glb", "step"])
```

Only those kinds are written, and the result's path for any other is `None`.
A run that finishes leaves in the directory none of the files an earlier run
wrote there, of any kind, asked for or not; a run that fails can leave them
beside what it wrote. The whole-assembly files follow their kind:
`assembly.glb` is written where `glb` is asked for, `assembly.step` where `step`
is. An empty list, an entry that is not text, a name the registry does not hold,
the name of a whole-assembly file, and anything that is neither `None` nor a
list or a tuple itself are refused before anything is started; a list or a tuple
of a caller's own kind, a named tuple for one, is refused with them.

It travels as `check` does: one reader (`read_kinds` in `cadless/exporters.py`)
in `run_code` and again in the child before the script runs, an argument of the
child's and a field of the worker service's body, and neither there for a run
that asks nothing. A worker that predates it ignores the field and writes every
kind; nothing is removed afterwards, and the result's paths say what was
written.

No caller inside the engine asks for fewer kinds, because the engine reads them
itself: the render review, the guide drawings, the motion's travel and printing
read STL, and the viewport and the chat's way to a turn's files read GLB. A
caller that asks for fewer is one that reads the files on its own, and
[what a catalog step without a kind cannot do](catalog.md#what-an-item-looks-like)
is what it gives up.

`ExecResult` carries `ok` / `error` / `timed_out`, the geometry summary
(`volume`, `bbox`, `part_count`, `manifold`, `valid`, `min_wall_thickness`),
the four artifact paths, and a `repair_context` the loop feeds back to the model.
`error`, and each leaf's in `solids`, is cut where the result is made, whoever
makes it: shortened past a bound, then each path in it that can be the server's
cut to its last part, one written with escaped slashes too, and each key named
as one -- one the server holds in an environment variable named as a
credential, whatever its shape, one in a shape a provider's takes, whole or
masked, a bearer token, a URL's password, and one a URL's query or fragment
gives under a name a key usually goes by -- since it reaches the person who
asked; the first few paths cut are logged for whoever runs the server, once its
keys are named. `told` and
`told_logged` in `cadless/server_paths.py` make that cut, and a failure's words
go through one of them where they become a person's to read: a turn's and a
generation's, streamed and stored; a tool's exception, which the model reads
too; a forge candidate's; a critique's or a guide's that could not be made; the
slicer's; and an import's, where the item it rebuilt would not load from where
it was staged. A stored `error`, and the `error` of a failed tool's stored
result, are cut again where a transcript or a version is served, so one kept
before the cut existed is read without the server's directories. A build's
result names the GLB it wrote by its file's name alone, to the model and where
it is served; the rest of that result, and every other stored block's text, is
served as kept.
`valid` says whether every solid of the result would be read back to be measured
again -- valid to the kernel's checker and enclosing a volume, the test
`solid_bytes.decode` holds a solid to -- and is `None` where the result holds no
solid or the worker did not say. A build's only: a measurement, whose solids
were read back already, reports `None`. A build keeps its own verdict; a catalog
import refuses a step that is `False`.
`volume` is every part's own, summed however deep its groups nest, and read
from the same list of solids as the parts and the kit: parts that overlap count
in each, not the space they fill together, and a solid put in twice counts
once, as the kit carries it. A part is a solid, so a shell counts nothing -- a
measurement made again from the build's kit has none to count -- and a build of
shells alone is refused as no solid. build123d's own volume of a compound reads
no deeper than the compounds directly in it, so it left out parts under groups,
and a build and its measurement made again, which nest the same parts
otherwise, disagreed. A closure's build (below) also fills `solids`, each
distinct leaf by key, and `instances`, each place one is put; both are `None`
for any other build. A measurement asked for levels fills `levels`, `None`
otherwise.

`timed_out` is set only where the run ran out of time: on the clock, or on the
CPU limit, which ends a child on SIGXCPU. A child ended by SIGKILL, which is
how a container's memory limit ends one, did not, and its error says it was
killed, past its memory limit or from outside. A child that ended on any other
signal crashed, and its error names the signal; a measurement holds itself to a
memory limit, past which the kernel can end on a crash's signal, so there the
error says it may have been that limit. A run that failed leaves none of the
files it wrote, save the leaves of a closure, each of which is whole and stored
for itself.

There are **two execution paths behind that one function**, selected by
`config.worker_url`:

- empty → run locally as `python -m cadless._worker_child` in a subprocess —
  on Linux under `python -m cadless._held`, which stops what the build
  started once it ends, within the limits [pipeline.md](../pipeline.md#execution) lists;
- set → POST the job to `<worker_url>/run` and let the worker container run it;
  a `unix:<path>` address is reached over that socket.

Anything you add has to work on both, and the remote path means your change
crosses a process boundary as JSON. Three constraints follow from that:

1. **The child talks to the parent through a sentinel line.** It prints
   `__VTRESULT__ ` followed by a JSON payload on stdout, and the parent takes
   the **last** line beginning with that sentinel. Ordinary output after it is
   harmless; two things are not. Never emit a second sentinel-prefixed line — it
   wins, and if it is malformed JSON the parse returns nothing even though a
   good payload came earlier. And never write partial output without a trailing
   newline just before the sentinel, or the payload no longer starts its own
   line and is missed entirely. New fields go in that JSON payload and must be
   JSON-serialisable. The child keeps stdout for that line alone — a script's
   `print` goes to stderr, and run as a program the child points everything else
   written to stdout at stderr, kernel messages included — and writes it through
   `_emit`; write nothing to stdout any other way. Both paths read the result
   back through one reader (`_read_result` in `cadless/worker.py`) that checks
   every field against what it holds, because a remote worker can be another
   engine build: a field it does not read is dropped, a value that is not what
   its field holds reads as not measured, and a success without a volume and box
   it can read is a failed build — as is a success from a child that did not
   exit cleanly.
2. **A build runs under `RLIMIT_CPU` and a cap on each file it writes, and the
   absent address-space cap is deliberate** — see
   [ADR-0003](../adr/0003-three-layer-sandbox.md). Do not
   "fix" it by adding `RLIMIT_AS`; a build's memory is bounded at the container
   level instead. A measurement (below) also holds itself to a data limit, set
   in the child once the kernel is loaded and its threads started; keep that
   in measure mode, and start anything else the kernel keeps before it. The
   limit is set from the memory the child holds, read from `/proc`, so off
   Linux a measurement refuses rather than run without it.
3. **The worker service must never delegate to itself.** `worker/service.py`
   constructs `Settings(worker_url="")` explicitly before calling `run_code`, so
   a worker container that happens to inherit a `worker_url` from its
   environment still executes locally rather than forwarding in a loop.

`export_scale` applies to exported artifacts only. The returned `volume` and
`bbox` always stay in the item's authoring units — keep that split if you touch
the summary, because the catalog goldens depend on it.

```python
measure_solids(kit, *, export_dir=None, scale=1.0, check=None, kinds=None,
               config=None, levels=False) -> ExecResult
```

**The child's second mode measures a build again with no script**
([ADR-0011](../adr/0011-item-store-trust.md) rule 3), only ever on a worker.
`kit` is what `cadless.solid_bytes.encode_kit` writes from a build's tree:
each solid once, in millimetres and at no location, and per part its name,
groups, colour and placement. The child decodes the solids and refuses one that
is not closed and valid, or a placement that does more than turn and move. It
puts the parts together as the build's result held them -- the solid itself, a
leaf of several, or the parts under their groups as the whole assembly file
does (`assembly_compound`) -- so parts that place one solid share it again, and
refuses a kit whose tree does not read back as the one sent. The result then
goes through the same `_finish` a build's does. `scale` divides
what is reported back into the build's units, so it comes from the engine's own
record of the build, never from a package. Builds and measurements share
`_finish`: a check that belongs to measuring alone goes in `measure` or in the
decode, not there. With `levels`, which the solid store asks for, a kit of one
part written as a glb also gets `lod1.glb` and `lod2.glb` beside it, cut from
the same solid by `exporters.export_levels`, and `levels` describes all three by
file name rather than path: a coarser level that came out larger is written as
the finer one. Asked of more than one part, or with no glb or no directory to
write, the measurement is refused.
The solid store holds a solid to `worker_measure_max_bytes` as it takes it,
before copying it, so it keeps none it could not send to be measured again; its
meshes are held to `worker_file_max_bytes`. It sends the solid as read through
the copy it holds, and has the meshes taken into a directory it holds open,
given as `export_dir` by its descriptor -- the files are then reported by name
alone -- so neither a directory above the copy nor the meshes' directory itself,
swapped for a link, leads what is measured or what is written anywhere else.
The solid store names each mesh of a solid by its key, a leaf's or a part's,
its level, its linear deflection (relative to each edge's size) and angular
deflection (in radians), and `exporters.mesher()`: the kernel parts of the
toolchain and the digest of the exporters' own file. Two meshes of one key cut differently are two
meshes, and a mesher's name never holds the semicolon that parts a stored mesh's
name. The key itself names the solid alone (a leaf's or a part's, `item-keys.md`),
so a mesh depends on its mesher as well, and is named with it.

```python
run_items(build, *, export_dir, check=None, kinds=None, config=None,
          wall=None) -> ExecResult
```

**A closure's kit is built on the worker, leaf by leaf**, at `/items`.
`build` is a kit whose solids are each either a stored leaf's bytes or a leaf's
recipe and typed params, named by key; `cadless/closure.py` writes it and is
what a caller uses. The worker gates each recipe with `validate_recipe`, builds
each in a child of its own, one at a time on `wall` for the whole closure,
stopping whatever each left running before its solid is read or the next
starts, and refuses a leaf that is not exactly one solid, or whose solid would
take the kit past what a measurement may send. With every leaf had, it puts the
kit together as a measurement does, at scale 1, and writes each leaf it built
into the run as `leaf_<n>.brep`, which staging takes outside the file count.
Like `measure_solids` it answers unavailable with no worker, and so does a
worker of a release without the route. Both refuse a request larger than the
worker reads (`solids_request_cap`) before sending it: sent, the worker would
cut it off, which reads as no worker. What it reports of a leaf is cut short.

```python
named_toolchain(helpers, cfg=None) -> str
```

**The worker names the toolchain it builds on**, at `/toolchain`, building
nothing: `toolchain_identity` of the helpers sent, refusing with 422 a helper it
does not hold. A store set up for a worker keys every solid with it, where it is
the API's own (below), and stores one only where the build that made it names
the same toolchain: `/run`'s reply for a build, and each leaf of the `/items`
report for a closure. Where the worker has no such route or names none,
`named_toolchain` raises `ToolchainUnnamed` and nothing is keyed or stored, so a
changed worker keeps the route, and both replies naming its toolchain.

```python
accepted_toolchain(named, helpers) -> str
```

**A worker's toolchain is taken only where it is the API's own.** The store
keys, and an import keys a rebuilt step, with what the worker names only where
it equals this process's `toolchain_identity` for the recipe's helpers;
`accepted_toolchain` raises `ToolchainUnnamed`, naming the parts that differ,
for any other. The form alone would let a worker of another tree, or one that
lies, choose the key a solid is filed under, so the API and the worker are built
from one tree for anything to be keyed.

**The closed-recipe rules a leaf is held to.** The worker applies
`validate_recipe` (`cadless/validation.py`) to the code a leaf's child runs, with
its params written in, before the child starts: the code gate, one canonical
params literal, no `global` or `nonlocal`, and nothing that depends on object
identity -- no `repr`, no `!r` or `!a` conversion, no `%r` or `%a` in any text or
bytes a recipe writes, and no set by name, display or comprehension. It does not
refuse text made from an object by `str`, `format`, `%s` or a plain f-string
field, a format a recipe puts together as it runs, a set made by an operator on
a dict's keys or items, or a `%r` or `%a` flagged with a space, which it cannot
tell from prose such as "50% and"; a leaf built from such text can still build
differently under one key, and the store logs a second build of a key that gives
another solid, and keeps the first. A leaf also has to leave exactly one solid,
which the worker checks once it has run. A closure hands the worker each leaf's
params as `typed_params` returns them, which `apply_param_overrides` writes into
the literal exactly. These are what the engine enforces of the closed recipes
that the item key definitions (`item-keys.md`) assume; enforcing them changes
none of the definitions.

## Adding an export format

This is the smallest seam in the engine. An exporter is one function with a
fixed shape:

```python
def export_amf(result, out_dir: str, name: str = "model") -> str:
    from build123d import ...          # import inside the function

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{name}.amf")
    ...
    return path
```

Then add one entry to the `EXPORTERS` registry in `cadless/exporters.py`:

```python
EXPORTERS = {"step": export_step, "glb": export_glb, "stl": export_stl,
             "obj": export_obj, "amf": export_amf}
```

That makes the child *produce* the file — it iterates `EXPORTERS` — but it is
not the whole change. Five places still name the four kinds explicitly. The first
four silently drop a fifth; a test holds the last to `EXPORTERS`:

| Site | What it does |
| --- | --- |
| `ExecResult` in `cadless/worker.py` | declares `step_path` / `glb_path` / `stl_path` / `obj_path` — add yours |
| `run_code` and `_run_remote` | copy exactly those keys out of the child's payload |
| `GenerationResult` in `cadless/pipeline.py` | repeats the same four fields |
| `PART_KINDS` in `cadless/artifact_kinds.py` | the formats a catalog step's parts are counted by, kept apart so that reading a manifest imports no exporter — add yours, or `tests/test_artifact_kind_mirror.py` fails |

**A kind written from a mesh has one more place it may be named**:
`MESHED_KINDS`, beside the registry. For a build of several parts the child
groups the parts by the solid each places and meshes each distinct solid once
(`exporters.prepare`). A kind listed in `MESHED_KINDS` is handed each part as a
shape that already carries that mesh; every other kind is handed the part as the
tree baked it, with no mesh the run put on it. A listed kind reads the mesh it
is handed — `_mesh_of` gives its points and triangles — and calls neither
`Shape.tessellate` nor `Shape.mesh`: both start the mesher again wherever they
judge a mesh too coarse, which they do by a length, so every mesh of a large
part is, and a mesh cut again for one file is no longer the one the part's
other files were written from. It also leaves that mesh on the part, for the
kinds written after it: the whole GLB refuses a preparation any of whose parts
has lost its mesh. `test_no_writer_starts_the_mesher_on_a_part_that_carries_its_mesh`
holds every listed kind to those two: no mesher started, and the mesh left as
it was. Where a kind takes a fineness of its own it cuts that on a copy
(`_to_cut_anew`), which the two tests of a fineness asked of a prepared part
hold for the kinds they name, so a new kind that takes one is added to them. A
kind left out of the list still works,
handed a bare part it meshes for itself, once per part rather than once per
distinct solid; it should take that mesh off again, as the GLB writer does for
a shape handed bare, because the tree's parts are what the kinds after it are
handed. A one-part build is exported as the shape the code made, which carries
no such mesh, so an exporter of a listed kind keeps both ways of writing and
asks `_carries_its_mesh` which one a shape takes.

The first three rows hold for any new *field*, not only a new export kind. `assembly` is the worked example: it is declared on `ExecResult`, read out in **both** `run_code` and `_run_remote`, and mirrored on `GenerationResult`. `parts` (the build's parts as its tree names them) takes the same three places; being a list of plain dicts already, it is passed through as received rather than rebuilt. Two further constraints come with a field the remote path carries — `worker/service.py` returns `asdict(result)` straight to FastAPI, so the value must be a dataclass of JSON primitives or the response 500s; and it is rebuilt key by key rather than with `Type(**payload)`, because an api and a worker on different engine builds disagree about the field set and unpacking turns that into a `TypeError` that fails the whole call.

Every route that persists a build reads its artifacts off the export directory
rather than off the result. Three of them do it through
`backend/artifact_io.copy_and_register`; re-running a version reads the same
directory through `exporters.exported_parts` and refiles each through
`artifact_io.refile`, because it registers only kinds that are not already
recorded. So a new kind is picked up from
disk on all of them, and an artifact is no longer generated and then dropped at
the process boundary when `ExecResult` is missing its field. Declare the field
anyway: it is what a caller holding a result rather than a directory reads.
A path a build reports is kept only where it names a file of the build's that
passed the checks on its files, directly in its export directory, on either
path; any other reads `None`.
Both routes read each file through the held directory, as staging takes a
worker's (`staging.copy_file`), so a link a build left is refused rather than
filed as what it points at.

A build with more than one solid writes one file per solid, named
`model_p{i}.{kind}` instead of `model.{kind}`. `cadless/exporters.part_name`
decides which and `exported_parts` in that same module reads it back — they are a
pair, kept side by side so the two spellings cannot drift apart, and the number
in the name is parsed rather than sorted, because that order is the part ordinal
each file is filed under. `backend/artifact_io` re-exports the reader for the
callers that have always reached it through there; everything that asks what a
build wrote — the copy path, the render review, the assembly guide — asks that
one function, so they cannot disagree about which files exist.

**Not every artifact kind is an export format, and the difference decides where
it is declared.** `thumbnail`, `guide` and `assembly` — two pictures and the
motion an assembly is played from, an accepted build's or the one a catalog
item carries — are things the engine made *about*
a build rather than formats the build was converted *to*: they get a `_MEDIA`
entry so the download route can serve them, and they stay out of `EXPORTERS`,
out of the frontend `ArtifactKind`, and out of the export menu. Putting one in
`EXPORTERS` would also put it on the `model_p{i}` naming path above, where
`exported_parts` finds nothing and the file is written, ignored, and never
served — with nothing raising. Such a kind is registered by name in
`copy_and_register` instead, which is what keeps the ordinal-by-write-order rule
intact for it. `assembly_glb` and `assembly_step` (`artifact_kinds.ASSEMBLY_FILES`)
are kept out the same way for the second reason alone: each is one file for the
whole build, written by `export_assembly` beside the parts of a build that has
several, where the run writes the kind it is written with, so the per-part
naming does not describe it either. They are served on
fixed addresses of their own, and the numbered route refuses them.
`tests/test_artifact_kind_mirror.py` holds the declarations together and states
which of them are containments rather than equalities.

Re-running refuses such a version, and `backend/routers/versions.py` has two
separate guards for it because they catch different populations. The first reads
the recorded rows and declines before executing anything: more rows than kinds
means the version is already held in pieces. The second catches the one the row
count cannot see — a version recorded before a build could hold several files of
a kind has exactly one row per kind whatever its geometry, so a model that was
always several solids only declares itself after rebuilding. That rebuild runs
into a staging directory, never the version's own, which is what makes the second
guard safe to reach: it discards a rebuild rather than having already overwritten
what the version was serving.

Per-part formats always go through the registry; the individual `export_*`
functions are called directly only by tests. `export_assembly`, which writes the
whole-build files, is the one exporter production calls by name. The child hands
it the preparation the part files were written from (`prepared=`), so the whole
files cut no mesh of their own and hold a solid several parts place once; called
with a tree alone, it makes a preparation for itself.

If build123d has no writer for your format, follow `export_obj` — it is written
by hand, from the mesh a part carries or from `Shape.tessellate` for any other
shape, rather than pulling in a dependency. Watch the indexing if you do: OBJ
face indices are 1-based.

## Test conventions

The suite is flat: every `test_*.py` sits directly under `tests/`, named after
the module it covers. **`tests/conftest.py` is the only shared fixture layer**,
and it stays thin: a data directory of each test's own, a short socket
directory, a guard against waiting, an app started with no catalog to load,
and a build clock a busy machine cannot run out. Everything else a module needs
it builds itself, and that shapes everything below.

**Markers** are declared in `pyproject.toml` and applied at module level, not
per test:

```python
pytestmark = pytest.mark.build123d
```

`bedrock`, `anthropic` and `openai` mean "calls that vendor's live API".
`build123d` means "executes real OCCT geometry" — note that `make test`
**does** run those; it excludes only the live-model markers, which is why a full
run takes minutes.

**Monkeypatch at the import site, not the definition site.** Modules bind
`run_code` at import, so patching `cadless.worker.run_code` after the fact
changes nothing for a module that already imported it. Patch where it was
imported *to*:

```python
monkeypatch.setattr("backend.routers.versions.run_code", fake_run_code)
```

The same applies to `EXPORTERS`: tests substitute the registry object on the
module that reads it.

Each test module defines its own local fake rather than importing one from a
neighbour — the one shared exception is `FakeChatProvider`, which is a
production module (see [llm-provider.md](./llm-provider.md)). Tests that need
data which is not bundled guard with `skipif` on the file's existence rather
than failing.

## Checklist

- [ ] Policy changes made in `api_subset.py`, not in the AST walker
- [ ] Any widened allow-list, builtin or handed-over name justified as a
      security decision, not convenience
- [ ] `API_SUBSET_DOC` (in `api_subset_doc.py`) updated in the same commit as any
      allow-list change
- [ ] No prompt wording added to `api_subset.py`: it is keyed, and
      `tests/test_keyed_files.py` fails a change to it until its pin is moved
- [ ] Scripts run only through `script_runtime.run_script`, never another
      `exec` (`tests/test_script_reach.py` holds `cadless/`, `backend/` and
      `worker/` to that one)
- [ ] A build123d upgrade's new public names reviewed and added to
      `BUILD123D_REVIEWED`, and to `BUILD123D_WITHHELD` too where scripts must
      not get them
- [ ] Worker changes work on **both** the local subprocess and the remote path
- [ ] New result fields are JSON-serialisable and inside the sentinel payload
- [ ] Exactly one sentinel line, and it starts its own line
- [ ] build123d imported inside functions only, in the child or the exporters
- [ ] New export format: the `EXPORTERS` entry **plus** `ExecResult`,
      both `run_code` payload copies, and `GenerationResult`, and
      `MESHED_KINDS` where it is written from a mesh
- [ ] Tests marked at module level; geometry tests marked `build123d`
- [ ] Monkeypatch applied at the import site
- [ ] `make test` and `make lint` green; commits signed off (`git commit -s`)
