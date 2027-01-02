# Catalog items and domains

Two different things are called "catalog" and it helps to separate them early:

- **`cadless/catalog/`** is code — the CLI, the loader, the manifest schema, the
  packer and the domain registry.
- **`catalog/`** on disk is content — the items themselves. It lives at
  `CADLESS_CATALOG_ROOT` (default `./catalog`), outside the package, and is
  bind-mounted into the containers.

**Authoring is not in this repository.** Turning source material into an item —
parsing floor plans or CAD records, generating step code, executing it into
baked artifacts, scoring the result against goldens — runs in a private
pipeline. What is here reads items and loads them. This page describes the shape
an item has to have, and how to add a domain.

## Where content lives

Each domain gets its own subdirectory of the catalog root, named
`{domain-key}-catalog` by default. The `mechanical` domain is the one exception:
it overrides the name to `mech-catalog` because history diverged.

```
catalog/                 # CADLESS_CATALOG_ROOT
  house-catalog/         # domain "house"
  mech-catalog/          # domain "mechanical" (overridden name)
    l-bracket/
```

An item is simply a directory containing `manifest.json`. Discovery scans one
level down for exactly that, so adding an item is adding a directory.

Items that arrived as `.cls` packages do not go here. That root ships with the
image and the deployment mounts it read-only, which is right — it is a product
asset, not somewhere downloads accumulate. An import lands under the data
directory instead, beside the settings and the store, in the same
`{domain-key}-catalog` layout: in the shared catalog, which every principal
reads, where this machine's own user imports it, and in a folder of the
principal's own, which only they read, where a build serving several people
names the caller:

```
$CADLESS_DATA_DIR/
  imported-catalog/
    mech-catalog/
      l-bracket/
  imported-by-principal/
    p-<digest of the principal's key>/
      owner.json
      mech-catalog/
        l-bracket/
```

What lands is the engine's own rebuild: every step's code is run again on the
build worker, and the item keeps the files and sizes that run produced, never
the ones the package carried (ADR-0011 rule 2), unless a signer this deployment
trusts signed the package ([below](#a-trusted-signers-signature)). A step whose
rebuilt solid the kernel's checker finds not valid, or that encloses no volume,
is refused where the worker reports it, since measuring it again would refuse
it; a worker of an earlier release reports nothing of it, and the step is kept.
Its thumbnail is drawn by the engine from the rebuild, or left out where there
is nothing it can draw: no mesh, one too large to draw, or one the drawing fails
on. The package's code and text are kept as they came. An engine with no build
worker refuses imports that would rebuild, and an import rebuilds at most 32
steps of at most 512 KiB of code each and 2 MiB together, a file counted once
for every step that names it, each step on the bake clock or on what is left of
900 s for the whole import, whichever is less (a format-2 kit is not rebuilt as
a step: see [Schema 2 items and package format 2](#schema-2-items-and-package-format-2)).
Those caps are checked off the
manifest and the entries' lengths before any code is checked or built, and so
are a manifest that names no steps and code under `steps/` that no step names,
either of which refuses the package. A step kept in part files (a file of every
part kind for each part) of more than 64 parts, a step kept in solids (a file of
each kind for each distinct solid, and a placement for each part, as a format-2
kit's opened root is) of more than 2,000 parts, or a rebuild that comes to more
than a package may carry unpacked (128 MiB, or 2,000 files) counted after each
step, refuses the package.

### A trusted signer's signature

A package signed by a signer this deployment trusts is kept as signed instead of
rebuilt: its part files, the volume, box and part names its manifest states and
its assembly motion are kept, not measured again, its code is not run, and the
engine still draws its thumbnail. The signature is the
package's top-level `signature` entry, which the package digest leaves out so it
can be added after signing. It is UTF-8 JSON:

```json
{"format": 1, "signer": "<name>", "algorithm": "ed25519",
 "signed": {"purpose": "cadless.package/1", "signer": "<name>",
            "algorithm": "ed25519", "digest": "<the package digest>",
            "files": {"artifacts/01/model.stl":
                      {"sha256": "...", "key": "<leaf key>", "toolchain": "..."}}},
 "value": "<base64 Ed25519 signature>"}
```

`value` signs the bytes of `json.dumps(signed, sort_keys=True,
separators=(",", ":"), ensure_ascii=False)`, and `files` lists every file a step's
`artifacts` names, with that step's leaf key and toolchain. The purpose, signer
and algorithm inside `signed` must equal `cadless.package/1` and the entry's own
`signer` and `algorithm`: signed as well as labelled, a signature cannot be
relabelled to another name the same key is configured under, nor be one made
with that key for anything else.
`cadless.catalog.signing` makes one (`signed_content`, `signature_entry`,
`with_signature`).

The signers are the operator's: `CADLESS_TRUSTED_SIGNERS`, a JSON object mapping
a signer's name to the base64 of its raw 32-byte Ed25519 public key. A key that
is not one, a point of small order (under which signatures can be forged), and
one key under two names stop the engine starting, and the refusal does not
repeat the key. It is in none of the settings endpoint's
fields, and with none set a signature is not read at all. What an import does
with a signature:

| The signature | The import |
|---|---|
| absent, naming no signer that can be read, or from a signer not configured, whatever else it holds | rebuilds, as for any package |
| for a step whose code has no leaf key or that names no part file, or made on another toolchain than this engine's | rebuilds |
| from a configured signer, and it holds | keeps the files as signed, records the signer, its key's sha256 and each step's key under `signed` in `source.json` |
| from a configured signer, but of another format or algorithm, not verifying, for another purpose, signed under another signer or algorithm than its label, over another digest, leaving out a part file, or giving one other bytes or another key than the engine computes, or naming no toolchain as text | refuses the package |

A signature that names a trusted signer and fails is refused rather than
rebuilt: it is tampering or a signer's mistake, and a rebuild would hide both.
Removing a signer from the setting, or giving its name another key (each item
records the sha256 of the key it was accepted on), makes the catalog items
accepted on its signature unverified previews again, as an item imported before
imports rebuilt is, until their package is imported again and rebuilt. Copies
and branches people already made from those items are not recalled; the
operator retires them.

Startup walks both roots. There is no watcher and no scan loop, so a root left
out of that walk is a root whose items are gone at the next restart.

A build that publishes may need a third place an item briefly exists, and it
should not be a root: a scratch copy for a packer to read is not content, and
anywhere outside both walked roots keeps it from being loaded. Nothing in this
tree writes one.

## What an item looks like

```
l-bracket/
  manifest.json          # metadata + the ordered steps
  source.json            # provenance (where the design came from)
  steps/01.py            # one build123d script per step
  artifacts/01/model.step   .glb  .stl  .obj    # produced when the item was authored
  artifacts/thumbnail.png
```

Everything under `artifacts/` is generated — never hand-edit it. So is
`manifest.json`'s `geometry`, `artifacts` and `parts` data, which the authoring
pipeline measures and fills in, and which an import replaces with its rebuild's.

A build that publishes produces this same shape from a project without running
any of that: it reads the ladder out of the store, copies the exports each step
already has, and renders the thumbnail from the final step's mesh — its first
part, for a step built as several parts; a step kept in solids is drawn whole,
however many parts place its solids. A caller that bounds what is read of the
solids, the triangles drawn and the time, as an import does (the bytes of a
binary STL of 200,000 triangles, 200,000 triangles over every placement, and 20
CPU seconds for reading, placing and painting together), draws a kit of any
number of distinct solids within those bounds; one that leaves any of the three
open is held to 64 distinct solids. An item past a bound is listed without a picture
(`catalog/thumbnail.py`). Nothing is
re-run and nothing is re-baked, so the only things it has to ask for are the
ones a project does not carry — an address, a licence and a domain. A version's
size and volume are filed in millimetres while `geometry` is in the domain's
authoring units, so each step's go through `StepGeometry.in_authoring_units`
with the domain's `export_scale`; copied as they are, an item in metres would
come back a thousand times too large. A version copied from an item in metres
before items were filed in millimetres, or from an item whose ledger entry
predates content hashing, still carries the item's own units until a re-run
tells its scale from its line or its files, and converting it before then would
make it a thousand times too small.

A step's script is in those units too, so each version records the scale its
files were made at, the loader recording each step's, and an edit of its code —
new parameters, a chat turn's edit, a refinement — is built at that scale again.
A version filed before the record began was built at 1.0, unless it is a catalog
item's own, which the loader filed at its domain's scale, or a copy or a branch
wrote it. A copy keeps the time of each version it copies, so a copied version
is followed back to the one row of that time in its source, as far as the item,
whose steps are at its unit's scale, or the copy it was built in; a branch's
seed is followed back to the version it was branched from. That line is read
while it is there: at start-up for every version with no scale recorded, and as
a copy or a branch is made for what it copies, unless the ledger cannot be read
then or neither it nor the database names any item. Where it cannot tell the
scale, the version's own files tell it, as a rerun reads them, unless it is
marked unverified; where they cannot, the edit is refused rather than built a
thousand times too large or too small.

`source.json` also carries `derived_from` when the project it was written from
is a copy of something fetched from a listing: the `catalog_id`, `version_id`
and `digest` of the listing the line began at, and `unchanged` where the copy
still builds that listing's code verbatim. A packer copies it into `cls.json`,
where it is inside the digest and so cannot be edited off afterwards, and a
receiver keeps it only after checking it against its own records. A project that began here writes no such key — an absent one and one
holding nothing are different claims.

An imported item's `source.json` also carries `rebuilt`: `{"steps": [...]}`,
each with its `index` and the leaf `key` its rebuild was given, or `"key": null`
and `unkeyed`, the key library's reason. The engine writes it; an arrival cannot
set it. A received item without it, or whose record does not name each of its
manifest's steps in order, was not rebuilt as it stands, and its files are taken
as the package's own: it is served only as an unverified preview, for
viewing, from `/versions/{id}/preview` (`cadless.catalog.importer.preview_items`
says which items are). Its version payloads carry `unverified: true` and no size,
and the artifact, print, copy and branch routes refuse it. A plugin route that
serves or reads a version's files refuses a preview the same way, by asking
`backend.catalog_state.is_preview_version` first.

An imported item records `derived_from` too when the package it arrived in stated
one. Nothing reads that back today: a copy made from a received item names
*that* item's listing, which is the honest answer. It is kept because the
package is not retained after the import, so this file is the only place the
publisher's own claim survives.

`manifest.json` requires `id`, `name` and `steps`. Everything else is optional:
`domain` (defaults to `house`), `slug`, `verified`, `source`, `category`,
`tags`, `description`, `thumbnail` and the house-specific `storey_height`. Each
entry in `steps` has:

| Field | Meaning |
| --- | --- |
| `index` | 1-based position in the ladder |
| `instruction` | the natural-language instruction for this step |
| `code` | path to the step's script, relative to the item directory and inside it: no absolute path, no `..`, nothing that leaves the item through a link |
| `geometry` | `volume` / `bbox`, measured when the item was authored, or by its rebuild when it was imported, in the domain's authoring units; the loader files them on the version in millimetres |
| `artifacts` | key → relative path, likewise inside the item. The key is the kind (`glb`, `stl`, …) for a step's first file of that kind and `<kind>:<part>` for each later one (`glb:1`, `glb:2`), so a step built as several parts carries one file per part in each of `step`, `glb`, `stl` and `obj` it carries; a step whose part formats hold files for unequal numbers of parts is refused, and its item with it. A step of several parts may also carry its whole build as one file of each, under `assembly_glb` and `assembly_step` — keyed once, and filed as `assembly.glb` / `assembly.step` as a build writes them — and the motion the viewport plays its parts apart and back together from, under `assembly`: keyed once, filed as `assembly.json`, and described in [A kit's assembly motion](#a-kits-assembly-motion). A step need not carry every kind, and gives up what reads the kind it lacks: without `stl` its version is not printed; without `glb` it is not drawn, and is refused where it carries an `assembly` motion, which is read against the parts its `glb` files draw; and an item whose last step carries neither `stl` nor `obj` leaves `render_item_thumbnail` nothing to draw a thumbnail from |
| `assertions` | optional post-conditions, e.g. `{"volume_tol": 0.05}` |
| `expected_bodies` | how many disjoint solids the step deliberately produces; absent means 1 |
| `parts` | optional names of the step's parts, in part order, as its build labelled them: one per part, each at most 128 characters, showing something other than spaces and invisible format characters, and free of control characters, line separators, bidi embeddings, overrides and isolates, tag characters and lone surrogates. Stored with the version and returned in its API `parts` list wherever they number its part files; absent, the parts are numbered as before |
| `transcript` | optional `user_prompt` / `assistant_message` pair |

Loading validates these, so get them right or you will see the error before
anything runs: step indices must start at 1 and be contiguous, every `code` path
must exist, every `code`, artifact and `thumbnail` path must stay inside the item
directory (spelled as a `.cls` entry would be, and the item directory must not be
a symlink), every artifact key must be a kind shaped like a file extension
(letters, digits, `_` and `-`, at most 32 characters) or such a kind followed by
`:` and a part number from 1 with no leading zero, with no part number of a kind
skipped, `assembly_glb`, `assembly_step` and `assembly` at most once each, a
step's `assembly` motion, where its file is there, must be one the viewport can
play for that step's parts (below), a step's `parts`
must name each of its parts once with names of at most 128 characters that show
something and hold no control character, line separator, bidi embedding,
override or isolate, tag character or lone surrogate, and `domain` must name a
registered domain. A kind with one of its part files missing is loaded without
that kind rather than with its parts renumbered.
The containment rule is what keeps a catalog root from making the API read or
serve a file elsewhere on the machine: the loader copies what those paths name
into the store, and the artifacts route serves the copies.

Each step's script is ordinary build123d that assigns its output to `result` —
the same contract generated code obeys, enforced by the validator and by the
namespace every script runs in, and described in
[core-modules.md](./core-modules.md#changing-the-validator).

## A kit's assembly motion

A build checked as an assembly gets its motion from that check
([pipeline.md](../pipeline.md)). A catalog item can carry its own: whoever bakes
it writes the motion from the order and the headings their own tooling verified,
and lists it, under the key `assembly`, on any step of two or more `glb` parts it
wants played. The engine checks the file's shape when the item is loaded, and
when a package carrying it is imported — before anything is written — and
refuses the item, with the reason, if it is not a motion the viewport can play
for that step's parts. For an item in the catalog root it does not measure the
parts again: the author vouches that they clear one another along the headings
given. An imported item keeps no motion of its package's: the package's file is
checked before anything is built and then dropped, and the item plays the motion
its rebuild measured, a part at a time, or none where that rebuild established
no order. The one exception is a format-2 kit's opened root, which plays the
motion the engine flattens from the kit itself (see [Schema 2 items and package format 2](#schema-2-items-and-package-format-2)).
The motion is measured in the API process from what the package's
code built, so a step whose part meshes hold more than a 200,000-triangle
binary STL between them keeps its motion without `travel`.

The file is one JSON object. A part is named by its ordinal, the number of its
`glb` file in the step (`glb` is 0, `glb:1` is 1, …). Every list indexed by part
has one entry per part, and every distance is a fraction of the assembled
model's largest dimension, at most 2.732 times the part count:

| Field | Meaning |
| --- | --- |
| `order` | the ordinals in the order the parts go together, each once |
| `releases` | per part, the heading it comes off along — three numbers in the build's frame, Z up — or `[]` for a part that stays where it is; at least one part has a heading |
| `stretch` | per part, how many spacings it goes out when no travel is given: an integer from 1 to the part count |
| `explode_fraction` | that spacing: above 0 and at most 1 |
| `travel` | optional: per part, how far it goes out; above 0 for every part with a heading |
| `steps` | optional: `order` cut into runs, in order; a run's parts move at once. Absent, every part is a run of its own |
| `subassemblies` | optional, and only beside `steps`: groups of two or more parts inside one run, no part in two of them. A group comes off whole, along the heading its members share in `releases` — or not at all, when none of them has one — and then comes apart: `splits` gives each member's heading off the group, `[]` for a member that stays with it, and `split_travel` how far it goes, above 0 along a split and 0 for a member that stays |

```json
{"order": [0, 1, 2, 3, 4], "releases": [[], [0, 0, 1], [1, 0, 0], [1, 0, 0], [0, -1, 0]],
 "stretch": [1, 1, 1, 2, 1], "explode_fraction": 0.35, "travel": [0, 0.4, 0.5, 0.5, 0.3],
 "steps": [[0], [1], [2, 3, 4]],
 "subassemblies": [{"parts": [2, 3], "splits": [[], [0, 1, 0]], "split_travel": [0, 0.2]}]}
```

The viewport takes the parts apart a run at a time, the last run first: every
part of the run that has a heading moves at once, a sub-assembly by the largest
travel among its members, and then the run's sub-assemblies come apart, as a
move of their own. The toolbar's "Step N of K" counts those moves, not the
file's runs: each run is at most two of them — its parts leaving the model, then
its sub-assemblies coming apart — and a move with nothing in it is not played.
Putting the parts back plays the same moves in reverse. Keys it does not know are ignored, and the first five fields keep their
meaning whatever else a file carries, so a viewer that predates `steps` and
`subassemblies` plays the same file a part at a time.

`cadless.assembly_guide.motion_payload` returns the motion to write, from an
order, the headings and the parts' meshes, measuring the travels as a checked
build's are measured, and raises rather than return a grouped motion the
viewport would not play. `cadless.assembly_motion.read_motion` reads and judges
one file against a step's part ordinals, and `load_manifest` and an import run
the same judgement on every step through `cadless.catalog.manifest.check_motions`,
each file once.

## Schema 2 items and package format 2

A manifest above is **schema 1**: one item and a ladder of whole scripts. A
**schema-2** item (`cadless/catalog/item.py`) is one node of a tree: its body is
either one solid built by a recipe, or members, each another item placed by
reference to its key. The engine reads, checks and stores schema-2 items, and
opens one as a project only through the format-2 package carrying its closure
(**Opening one**, below): `load_house` and `python -m cadless.catalog load` refuse
a bare schema-2 item directory with that reason, and schema-1 items are untouched.

```json
{"schema": 2, "id": "kit", "name": "Kit", "domain": "mechanical", "units": "mm",
 "params": {"w": {"type": "float", "value": 10}},
 "interface": {"envelope": null, "origin": null, "features": [], "offers": [
   {"path": ["bracket", "plate"], "feature": "seat"}]},
 "body": {"kind": "members", "joints": [], "steps": [], "members": [
   {"name": "bracket", "display_name": "Bracket", "use": "unit", "release": null,
    "ref": {"id": "bracket", "params": {}, "key": "<item key>"},
    "at": [0, 0, 0, 0, 0, 0, 1], "pattern": null}]},
 "key": "<item key>"}
```

A schema-1 item can be a member of a schema-2 one without being rewritten:
`cadless.catalog.opaque.opaque_item` reads it as the schema-2 item whose body is
one solid built by its last step's script, with that script's `params` literal as
its declared params and its last step's box as its envelope. It is keyed by the
item key like any solid item, which a parent names it by, not by the content hash
the ledger keeps, which moves with the manifest's record of its baked files. Its
box is in its document, so a box measured again moves its key. It is placed as a
unit and never opened. It is refused, saying why, where it cannot be one solid in
millimetres: a last step declaring more than one body, a domain authored in
another unit, or a `params` literal holding a list or a mapping.
`cadless.catalog.tree.closure_of` turns a tree of schema-2 items into the items
`cadless/closure.py` keys and builds, each pattern copy placed under its own name;
it refuses a tree that builds more parts than a build may have, counting parts
(not groups) over the items without expanding the tree.

`cadless.catalog.flatten.flatten` writes a tree of schema-2 items as one standalone
script, for a reader that knows only scripts. The script passes the recipe gate and
builds what the closure builds: the same parts, under the same names and paths, at the
same places, each built from its recipe with its own params (a solid item's one part
reads back as `part0`, the name a build gives a part it did not label, where the
closure names it by its key). Each recipe becomes a
function of its params, called once for each distinct leaf; the one `params` literal
holds every leaf's params as `<leaf path>:<name>`, so two placements of one recipe
that differ only in params build as two solids. Beside the script it returns an
`assembly.json` motion (version 1, over the parts' ordinals, played flat), or none
where no placement states a release. It refuses a recipe that would build otherwise
inside one script than alone: one that yields anywhere (a generator suspended inside
a `with` would hold that build context open for every later leaf), returns or awaits
at its top level, imports `*` inside a block, binds a name the runtime provides (a
builtin) where a use of it may come first, changes, by name, anything it imports
(every leaf of the script shares those), or uses an imported module other than by
reading an attribute of it. The script is held to a ceiling of its own, 1.25 MiB
(`rebuild.MOST_SCRIPT_BYTES`), above the 512 KiB one step or one recipe may hold: a
kit of hundreds of small recipes holds more than any one of them may. It is counted
before any recipe is read and again before any line of it is written.

A kit's recipes tend to open with the same helper functions, and written each in
its own function those alone come to several times what the kit builds. So where
the script would be past 256 KiB (`flatten.WHOLE_WITHIN_BYTES`), a top-level function that two or more recipes define alike (the same text once
comments and layout are gone) is written once, as a function that defines it and
returns it, and each recipe calls that where its definition stood, handing it the
names of its own the definition reads. Each recipe still gets a function object of
its own, made from its own values where its definition made one; only the text is
shared. A definition is shared only where each name of the recipe's it reads is
bound once, before it, by an import, a definition or a plain assignment; any other
stays where it stands, as does one holding more scopes and names than
`flatten.MOST_SCOPE_WORK` allows their product, which Python's symbol table would
take long to read. A script within 256 KiB without this is written without it,
byte for byte as before; that line is where the script's cap stood when sharing was
first written, and it does not move with the ceiling, since which way a script is
written is a stored format (below). What is read to do this is bounded as an
import's code is: each recipe by 512 KiB and the distinct recipes together by 2 MiB
(`flatten.MOST_RECIPE_BYTES`, which is `rebuild.MOST_PACKAGE_CODE_BYTES`), refused
before any recipe is read, as is a tree whose params and largest recipe are past
the script's ceiling by themselves. The script that results is the item's one step:
the package the engine opens a closure with is the only one whose step may be past
512 KiB, and it is marked so in the engine's own process, never by anything a
package says of itself.

A flatten is also held to seconds of its thread's processor time, given by whoever
calls it, looked at between recipes and definitions and once more after the whole
script is gated, and refused past them as needing fewer or smaller recipes. A node
edit has 150 (`flatten.MOST_FLATTEN_SECONDS`), as an import opening a closure has
(`flatten.MOST_OPENING_SECONDS`): an edit writes again the script of a kit an import
opened, so on a shorter clock a kit that was let in could not be changed. The load
that flattens it again to check its stored script has 300
(`flatten.MOST_LOAD_SECONDS`). The
clock is read between pieces of work and stops none: the longest are one recipe's
gate and the gate of the script written. So that the second stays seconds long, a
script past 256 KiB is also refused where it is too dense in formatted strings
(`flatten.MOST_FIELD_WORK`); what each of these costs at its value is under "What
the code caps cost" below.

What is shared, and how it is written, is a stored format. An item opened from a
closure keeps its tree only while flattening that closure again gives its stored
script byte for byte, so a change to the sharing rules would drop the tree of every
kit opened shared before it. `tests/test_catalog_flatten_shared.py` pins the hash of
two shared scripts for each Python it has been run on, and fails in CI on one it has
none for; move one only on purpose, and say so in the release notes. It runs every
leaf under one build's time and memory limits, where the closure gives each leaf its
own, so a tree the closure builds can run out of either flattened.

`load_manifest` reads `manifest.json`, or `item.json` where there is none. A
`manifest.json` is dispatched on `schema`: absent or `1` is a schema-1 manifest,
as before, `2` a schema-2 item, anything else is refused. An `item.json` is only
ever a schema-2 item and must say `"schema": 2`; it is read as strictly as a
package's documents (below). A schema-2 item is refused unless:

| Rule | What is checked |
| --- | --- |
| Key | `key` is `cadless.item_key.item_key` of the document without it ([item-keys.md](./item-keys.md)); a member's key is in its parent's document, so an edit below moves every key above. A solid's key covers its recipe **as written**, not the canonical recipe and not the toolchain: a kernel upgrade does not move it, and an edit to a comment does |
| Units | `units` is `mm`. Keys are in millimetres, so an item in any other unit is refused. Nothing converts one, whatever its domain's authoring unit |
| Domain | `domain` is registered |
| Body | `{"kind": "solid", "recipe": <source>}`: the recipe's source text itself, so the key covers it, with exactly one module-level `params` literal; or `{"kind": "members", "members", "joints", "steps"}`. `motion` is reserved and must be `null` |
| Params | each `{"type": "float" \| "int" \| "str" \| "bool", "value": ...}`, the value fitting its type by the key library's rules; for a solid, the declared names are exactly the literal's names and each literal value fits its declared type |
| Placements | `name` path-safe (letters, digits, `_`, `-`, `.`; no `..`, at most 128) and unique within the body; `display_name` is kept apart from it; `at` (a pose) or `pattern` (poses), not both; `use` is `unit` or `opened` |
| Poses | every pose (`at`, a pattern's, a step's, an origin, a feature's frame) is written exactly as `canonical_pose` gives it, so one placement has one key; a quaternion more than 1e-6 off unit is refused |
| Pattern copies | named `<name>[<n>]` from 0, which no member name can spell |
| Offers | `{"path": [...], "feature": ...}`, never `"member/feature"`; the path's first name is a member or a copy of this body. A solid offers nothing |
| Joints | `{"ends": [{"path", "feature"}, {"path", "feature"}], "fit"}`, each path starting at a member of this body |
| Steps and features | a step names members of the body; feature names are unique |
| Sizes | at most 1,024 members, 1,024 copies a pattern, 1,024 joints, 256 steps, 256 features, 256 offers, 256 params (declared or placed), 64 sizes a feature, 2,048 names a step and 64 names a path; every envelope, size and release heading finite |
| Nothing else | a field the schema does not define is refused: it would be keyed, and so trusted, unread. A value of the wrong JSON type is refused, not converted |

**Package format 2 is a closure.** `pack_closure` in `cadless/catalog/pack.py`
writes one, and `read_cls` reads it beside format 1:

```
cls.json                      # format_version 2, root: <key>, items: [{id, key, deps, bytes}]
items/<key>/item.json         # the schema-2 document
items/<key>/steps/recipe.py   # a solid's recipe, byte for byte the document's
items/<key>/artifacts/...     # optional; carried, never kept
```

`cls.json` still states `content_version` and `license`. `deps` is the keys of
the items an item places, `bytes` what its own entries hold. `cls.json` is read
first, and at most 8 MiB of it, so the rest is refused by its names before any of
it is decompressed when it is anything the format does not allow: in format 2
nothing at the top but `cls.json` and `checksums`, and under `items/<key>/` only
the three places above; in format 1 no `items/` at all. Opening then refuses an
entry under no listed key, more than 1,024 items or 1,024 deps an item, a listed
item with no document, stated bytes that are not its own, a dependency the
package does not carry, a cycle, an item the root does not reach, a recipe that
is not UTF-8, and a path that climbs out (the entry-name rule of format 1).

`import_closure` (`cadless/catalog/importer.py`) then reads every document
strictly: UTF-8 with no byte order mark, no name twice in one object, no `NaN` or
`Infinity`. Readers disagree on each of those, so a document that held one could
key as one thing and be read later as another. It then reads it as above and
refuses, before writing anything, an item filed or listed under
another key or id, deps that are not what it places, a recipe file that is not
its recipe, a members item carrying one, a reference whose id is not its item's,
placed params its item does not declare or that do not fit their types, an
offer or a joint end the member it goes through does not offer, and a recipe the code gate
refuses (`verify_steps`, as for steps). Limits count an item's own files: a
recipe of at most 512 KiB, a document of at most 1 MiB, and each recipe once
toward the 2 MiB of code a package holds, however often it is placed; the caps
are checked off the entries' lengths before any recipe is parsed. Each item is
then written whole, flushed to disk and moved into
`$CADLESS_DATA_DIR/imported-items/<key>/` (`item.json`, `steps/recipe.py`). What
is written is the import's own: the checked document in one form (compact UTF-8,
keys sorted) and the recipe exactly as checked, never the bytes the package
carried. A key is held only by a directory holding exactly those files, with no
link anywhere, whose document reads back as that key; it is skipped, the first
write being the one kept. Anything else under the key (a damaged or foreign
item, a stray file, a link, dangling or not) is replaced. Two imports of one key
at once both succeed and keep one copy: each tries its move first, and moves
what is in the way aside only once it is found not to hold the key. No artifact is kept, since a part file is kept only from
a rebuild. `import_closure` alone opens nothing: its result says the items are
stored and why they cannot be opened on their own, and `stage_package` refuses a
format-2 package, which is opened through its root instead.

**Opening one.** `POST /packages/import`, `python -m cadless.catalog import` and
`place_package` (the seam a build that fetches packages calls,
[README](./README.md#recording-what-your-build-knows)) take a format-2 package
whole, through one set of checks. The route answers with its job once it has
refused what the archive's shape and sizes already show; the job, like the
other two, has the package's code read in a process of its own
(`cadless.catalog.confined`), held in memory and time and killed at a deadline
([What the code caps cost](#what-the-code-caps-cost)). There `closure_as_item` reads and gates the closure as
above, flattens its root (`flatten`) and writes the root as a format-1 package
of one step, whose code is the flattened script and whose `cls.json` records the
closure it opens (`closure`: the root key and the format-2 digest). That package
then goes the format-1 way: checked, rebuilt, placed and loaded, so the item's
one version's code is the flattened script, at its domain's scale, and that
version holds the root's node (its declared interface, offers resolved) for a
search to find.

**A kit's script is not run by the import.** Run whole, it builds every recipe
in one process and keeps nothing until it ends. The route builds what the
script would instead (`cadless.catalog.leafwise`): each distinct leaf of the
closure, under the key the solid store gives it, in a process of its own on the
build worker, one after another, each stored as soon as it is built and before
the next is started. A leaf the store already holds is not built, so a package
sent again after a refusal, a restart or a spent budget goes on from the leaf
it stopped at. The script is still written, gated, keyed and stored as the
item's one step, under the same step key as before, and it is what a version
runs when the item is edited; the answer says so in `rebuilt`:
`{"by": "leaf", "script_run": false, "leaves", "leaves_built", "parts",
"assembly_step", "seconds", "note"}`. What says that building the leaves is
building the script is the suite, which builds each shape of kit both ways and
holds the two to the same solids, places and measurements; an import does not
check it again.

What is kept is laid out as a script run lays it out: `solid_<n>.glb` and
`solid_<n>.step` for each distinct solid, numbered as the script's parts first
place them, a placement for each part, and the whole as `assembly.glb`. Three
things differ from a run of the script. Each solid stands in its leaf's own
frame, as the solid store keeps it, and each part's `location` differs by
exactly that, so every part stands where the script puts it. A solid's STEP
holds the solid as the one part of a product, as a stored solid's file does. And
the whole GLB is put together from the solids' meshes with no kernel, a node
for each part. The motion measured between the parts needs every part in one
process, which holds a copy of each and writes a file of each on its way to the
whole STEP, so it is measured only for a kit of at most 64 parts
(`leafwise.WHOLE_MOST_PARTS`) whose solids one measurement carries
(`CADLESS_WORKER_MEASURE_MAX_BYTES`). A larger kit keeps the motion it was
authored with, or none, and `rebuilt.note` says which limit left it without a
measured one. Its `assembly.step` is written all the same, from its stored
solids: one request to the worker (`POST /whole`) carries each distinct solid
once and every part's placement, and a process there that runs no code and
measures nothing writes the file as an assembly of instances, a solid's
geometry in it once however many parts place it, in millimetres. That process
has a memory of its own (`CADLESS_WORKER_WHOLE_MEMORY_BYTES`, 512 MiB: a
default of its own, equal to a measurement's and not following
`CADLESS_WORKER_MEASURE_MEMORY_BYTES` where that is changed; started only
where the worker's memory cap
has room for it; the worker runs no other job beside it), the bake
clock or what is left of the kit's budget, and the cap on one file
(`CADLESS_WORKER_FILE_MAX_BYTES`); the request is one of the kit's, so another
build waits it out and goes before the kit's next. It is sent only for a kit of
at most `CADLESS_IMPORT_KIT_WHOLE_MAX_PARTS` parts (2,000, every part a kit may
place; `0` writes none) whose solids come to at most
`CADLESS_WORKER_WHOLE_MAX_BYTES` (16 MiB: a default of its own, equal to
`CADLESS_WORKER_MEASURE_MAX_BYTES`'s and not following it, and about what the
default memory writes a whole of; set on the API and the worker
alike: each holds a request of that size while it is sent and read). A kit past either,
one whose whole STEP the process did not finish, or one the file would take past
what an import keeps of a kit, is imported without `assembly.step`, with
`rebuilt.assembly_step` false and the reason in `rebuilt.note`. The volume is the sum of the
solids' volumes, a part at a time; the box is the kernel's, of the whole where
it is put together and otherwise the union of each part's box, measured by the
kernel for a part turned off the axes.

A leaf has the bake clock (`CADLESS_BAKE_EXEC_TIMEOUT_SECS`) and the memory the
worker gives one leaf (`CADLESS_WORKER_LEAF_MEMORY_BYTES`). Leaves are sent up
to 16 a request (`leafwise.ROUND_MOST`) and built side by side, as many as the
worker's memory has room for: at the whole of a leaf's memory where two or more
fit at it, otherwise at an equal share of the room, never under 512 MiB a leaf.
A leaf that ended at its memory or clock in company, or reached three quarters
of a share, is built once more alone at the whole of both, and only that run
refuses the import. A request's leaves are stored together, measured side by
side in processes that run no code, once every leaf's process has ended: a
file is written to the store only while no leaf's code runs. A leaf the store
holds is copied from it (`model.glb` and `model.step` beside the solid, each
checked against the digest recorded for it) and starts no process; the kit has
`CADLESS_IMPORT_KIT_BUDGET_SECS`, six hours by default, in place of an import's
900 s (set to `0`, no kit is rebuilt a leaf at a time and each is built as its
script), and may
keep 1 GiB of files (`rebuild.MOST_KIT_KEPT_BYTES`) where a package's steps
keep 128 MiB. A leaf that does not build refuses the import at that leaf,
naming its number and its item's id; one the kernel killed is reported with the
memory it had reached, what a leaf may take and what the worker is given. That
refusal comes when the leaf's turn comes, not when the import starts: nothing
knows what a leaf takes before it is built, so a kit too heavy for the worker
is refused part of the way through, minutes or hours in. So is a leaf whose
solid is past `CADLESS_WORKER_MEASURE_MAX_BYTES`, which could be neither stored
nor measured, and one of more faces than the whole's mesh places (16,384): at
that leaf's turn, naming it and the limit. The leaves built before it are left
stored, held by no one: for as long as the store keeps a solid no one holds
(used within `CADLESS_SOLID_STORE_GRACE_SECS`, or the unheld solids together
under `CADLESS_SOLID_STORE_UNHELD_MAX_BYTES`). While the import runs, every
leaf of the kit is recorded as used several times within that grace, so none
is collected under it; one found gone all the same when the whole is put
together is built again. The job reads `progress` while it is
pending: `phase`, `leaves`, `leaves_done` (the leaves kept so far, built or
found in the store, for a kit in any units; one in other units than
millimetres then has each one's files written at its scale, phase
`writing files`), `leaves_built`, `elapsed_secs` and
the `leaf` being built (`index`, `id`), with `leaves_in_flight` naming every leaf
of the request in flight. The leaves are built before the import
gate is asked for, so a kit of hours keeps no other import or removal waiting;
each request of leaves is one job of the worker, which serves whoever has
waited longest, so another build waits behind the leaves in flight, not the
kit: a request starts no further leaf once it is 30 s old
(`leafwise.ROUND_SECS`), and a build that finds leaves ahead of it waits for
them however short its own clock, which starts once it has the worker. One kit is rebuilt at a time, whoever sent it and
whether over the API or at the command line: a second is answered 503 where it
is sent, and the processes sharing a data directory take the turn by a lock on
`kit-rebuild.lock` in it. A worker of an earlier release than the API, which
has no route for a kit's leaves, is named as that in the refusal: the two are
updated together. A root that is one solid, and a kit that places one
part (kept as a run keeps one part, its whole STEP included), run the script
as before, on one clock and within 900 s. A kit filed under a domain authored
in other units than millimetres is rebuilt leaf by leaf: the store keeps each
solid in its own units, since no key names a scale, so the kit's files are
written of each stored solid at the kit's scale by a measuring process, on
every import. The CLI's `import` takes the same path through
`importer.rebuilt_kit`, which a caller of `import_package` uses to hand it
the kit's rebuild; called without one, `import_package` runs the script. Where some part comes off along a
release (a part inside a whole-placed member, along that member's own), the
opened item keeps the flattened motion, chapters included, in place of the one
its rebuild measured. It is handed to the import by the entrance holding the
opening, never carried in a package, and settled before anything is held or
built: a root of one part, which is drawn whole, or a motion past the 1 MiB a
motion may take (every step's instruction is copied into it), keeps the
measured motion instead. A closure in which nothing comes off keeps the measured
motion too.

The store holds at most 10,000 items and 1 GiB, counted by holds: each
holder's hold counts, so a key held by two callers counts twice. Every item of
a closure is charged against that, held already or not, so a refusal says
nothing of what anyone else imported. Each key it keeps is held by whoever imported it
(`imported_holds`), and one source (the importing principal) holds at most an
eighth of the store (1,250 keys, 128 MiB), counted on keys new to it. Both are
checked before anything is written, under the import gate, and the holds are
recorded before any item is kept. A refused import
lets go of the holds it added and removes the keys nobody holds then; a start
removes any key nobody holds, which only a process stopped in between leaves. `GET /packages/items` lists the caller's own keys and
`DELETE /packages/items/{key}` lets go of one, removing its files once nobody
holds it; another caller's key is a 404 either way, and the import's answer
names the closure's keys, never which ones the store held before. Removing a
key leaves the catalog item opened from it, which is its own copy.

**Signatures.** Format 1 is unchanged: its `signature` entry stays outside the
digest. A format-2 package carrying `signature` is **refused**, not read as
unsigned: a signature is defined over a format-1 package's step files, and a
reader that honours one must never be handed a closure it would vouch for.

### What the code caps cost

The caps are fixed numbers. What reading code costs is bounded apart from them,
by the process that reads it: every parse of a sender's code that an import, a
load or a node edit asks for is done by a child process
(`cadless.catalog.confined`), one for jobs and one for requests at a time on a
machine, and the API process parses nothing a child has not passed.

| What | Was | Is |
|---|---|---|
| One recipe, or one step a package brings (`rebuild.MOST_CODE_BYTES`) | 256 KiB | 512 KiB |
| A kit's script (`rebuild.MOST_SCRIPT_BYTES`) | 256 KiB | 1.25 MiB |
| A package's code together, and what one flatten reads (`rebuild.MOST_PACKAGE_CODE_BYTES`) | 1 MiB | 2 MiB |
| A flatten's clock, of processor time: a node edit (`flatten.MOST_FLATTEN_SECONDS`) | 60 s | 150 s |
| The same for an import's opening, from where it starts reading the recipes (`flatten.MOST_OPENING_SECONDS`) | 60 s, from the flatten | 150 s |
| The same for a load checking an opened item against its closure (`flatten.MOST_LOAD_SECONDS`) | 60 s | 300 s |
| Memory the reading child may map, over what it starts with (`confined.MOST_READ_MEMORY_BYTES`) | unbounded, in the API process | 384 MiB |
| Processor time the child may use for one package, once started (`confined.MOST_READ_CPU_SECONDS`; twice a script's clock for a node edit or a load) | unbounded | 240 s |
| When a job's child is killed, by the wall (`confined.MOST_READ_WALL_SECONDS`), a load's writing of a script among them | never | 1,800 s |
| Processor time a request's child may use to gate a member's recipe (`confined.MOST_REQUEST_READ_CPU_SECONDS`) | unbounded | 30 s |
| When a request's child is killed, by the wall (`confined.MOST_REQUEST_READ_WALL_SECONDS` for a member's recipe; for a node edit, three times the clock a script is written on, `flatten.MOST_FLATTEN_SECONDS`, and 30 s) | never | 120 s for a recipe; three times the flatten clock and 30 s for a script |
| How long a load that has to read a closure waits for its reading with the import gate held (`packages.MOST_WAIT_AT_THE_GATE`); the load of a kit the same import opened reads nothing | no wait: the request read it | 120 s |
| One parse of one recipe or step (`confined.MOST_PARSE_SECONDS`) | unbounded | 2 s |
| One parse of the script a kit is written as (`confined.MOST_SCRIPT_PARSE_SECONDS`) | unbounded | 5 s, and 7.5 s where a load writes it again |
| A reading's wait for its turn: in a request, and in a job (`confined.MOST_WAIT_IN_A_REQUEST`, `MOST_WAIT_IN_A_JOB`) | none | 10 s, 1,800 s |
| Keyword arguments in one call, in a script past 256 KiB (`validation.MOST_KEYWORDS`) | unbounded | 255 |

The kits the ceilings were set for hold 151 recipes and 291 recipes; the larger
flattens to a script of 771,174 bytes from recipes of 1,294,833, so the script's
ceiling is 1.7 times its script and the package's 1.6 times its recipes. Kits
generated to those shapes, a little heavier, are opened by
`tests/test_kit_code_caps.py` (marked `slow`: left out of `make test`, run by
CI), which also holds the larger to at least 1.3 times under each ceiling.

Measured on Python 3.12 through `POST /packages/import`, on a machine busy
with other work, with no build worker (the rebuild is not counted), and with
the limits as they are. Processor time is the child's, over its one or two
runs; the child starts at about 65 MiB and the API at 90 MiB. The child does
not load the modelling library: it is handed the library's names, which one
child reads for the process the first time any are needed (about 5 s and
450 MiB, with nothing of a sender's in it):

| Kit | Answer | Child, processor time | Child, peak | API, processor time | API, peak |
|---|---|---|---|---|---|
| The smaller shape: 151 recipes, 0.8 MiB | imported | 57 s | 164 MiB | 30 s | 190 MiB |
| The larger shape: 291 recipes, 1.3 MiB | imported | 81 s | 271 MiB | 54 s | 295 MiB |
| Ordinary code near the script's ceiling: 3 recipes of 300 KiB | imported | 94 s | 385 MiB | 56 s | 416 MiB |
| 2 recipes of 500 KiB of two-byte statements | refused: could not be read within the memory allowed | 7 s | 447 MiB | 1 s | 95 MiB |
| 4 recipes of 250 KiB of the same | refused: could not be read within the memory allowed | 117 s | 419 MiB | 27 s | 96 MiB |
| 4 recipes of 250 KiB of formatted strings | refused: could not be read within the memory allowed | 147 s | 449 MiB | 29 s | 95 MiB |
| 2 recipes of 500 KiB of formatted strings | refused: a recipe takes more than 2 s to parse once | 3 s | 211 MiB | 1 s | 96 MiB |

The `POST` itself answered each of these in 0.1 to 0.2 s: it reads no code.

Two real kits were then imported the same way, against a build worker, on
eight processors busy with other work (a load of 14 to 30). A kit of 151
recipes and 204 placed parts (0.71 MiB of recipes, a script of 383,189 bytes)
was opened by the child in 17 to 31 s of processor time at a peak of 152 MiB;
one of 291 recipes and 549 placed parts (1.26 MiB, a script of 771,174 bytes)
in 34 to 58 s at 244 MiB. The API held 94 to 108 MiB while it did, and keyed
their items in 3 to 10 s of a worker thread's processor time, no piece of it
longer than 0.2 s. A load's writing of each script again, to find the item's
tree, took 26 s and 40 s at 145 and 233 MiB. With the API and its children
held to half a processor, the larger kit's opening took 83 s by the wall for
40 s of processor time. Every one of these is under half its limit. What
such a kit asks of the build worker is under "What a host needs".

"Could not be read within the memory an import allows" is what is known of
such a refusal: one made with the child at its limit is told so whatever the
reader that failed said of it. A recipe or script of formatted strings is
refused from about 300 KiB, after one parse of it; one of 470 KiB of deeply
nested operators is refused for memory after 10 s.

What the limits come to for one import, whatever its code:

- **A child** holds at most 384 MiB over its start, about 450 MiB, uses at
  most 240 s of processor time after it has started, and is killed 1,800 s
  after it was started where it reads for a job. A request's child gating a
  member's recipe has 30 s of processor time and 120 s by the wall. The
  opening's own clock, 150 s, is read between recipes and
  before the script's last gate, so a kit of ordinary code is refused by it
  with a sentence about its recipes; the other two stop what that clock cannot
  interrupt, a gate over code made to be slow or large.
- **The API process** parses a kit's code only after the child has, to key,
  store and load it, one recipe or one script at a time. Each of those parses
  holds no more than the child was allowed, and holds the process for about as
  long as one parse of it takes, since code slower to parse once is refused
  by the child: at most 2 s of processor time for a recipe, where 2.2 s was
  the longest a sleeping thread waited while a recipe of formatted strings
  just inside that bound was imported, and at most 5 s for the kit's whole
  script, which the API parses four times to key its rebuild and read its
  params (`tests/test_import_parses.py` holds the count; it was eight). The
  script's bound is its ceiling's share of a recipe's: a kit
  of ordinary code with a formatted string every five lines, its script
  1.11 MiB, parses in 2.3 s and imports, where one bound of 2 s for both
  refused it; the kits of the two shapes parse in 0.4 s. A load writes the
  script again to find the item's tree, with half as much again, so a busier
  machine does not refuse there what the import took. What it
  spends in all grows with the code, in a worker thread: the table's 58 s for
  ordinary code near the ceilings, 70 s for that one recipe, and 200 s for a
  kit of four 300 KiB recipes of deeply nested operators (which the child read
  in 230 s): the API parses each recipe again for each of
  its keys and its params, and writes it back out for one of them.
- **Taking turns.** Two children run at most, one reading for a job (an
  import's opening and gate, a load's writing of a script) and one for a
  request (a member's recipe, a node edit's script), each at a lowered
  priority, started with none of the API's environment and in no directory of
  its own. Never two of a kind: within each kind, first come first served.
  A request's reading does not wait for a job's, which reads for minutes:
  with two imports reading one after the other, a gate asked for every second
  was answered twice in fifteen where the two kinds shared one turn, and is
  answered every time now. Each child answers one request and ends. One more
  is kept started for the next request's reading (about 65 MiB, idle, never
  beside a request's child that is reading), so a node edit does not wait half
  a second for its readers to load: a change to one node of a three-part
  assembly has its script written in 0.14 s, 0.03 s of it the writing. A job's
  reading starts its own child. A request's reading waits 10 s for its turn
  and is then answered as busy (503, `Retry-After`) with nothing written; a
  job's waits 1,800 s, as long as the job's reading ahead of it can take, and
  is then a busy job. An import reads before it asks for the import gate, so a
  removal or another import's write does not wait behind code being read. An
  API that stops tells every waiting reading of either kind so at once and
  kills both that are running: each is answered as busy, and nothing a
  reading does is written but its answer.

  | Reading | Kind | Waits for its turn | Processor time | Killed, by the wall |
  |---|---|---|---|---|
  | An import's opening of a kit, or gate of a package's steps | job | 1,800 s | 240 s | 1,800 s |
  | A load's writing of a kit's script, to find its tree: at a start, and in an import for a closure an earlier import stored, never for the kit the import itself opened | job | 1,800 s at a start, 120 s in an import, which holds the import gate | 600 s (twice its 300 s clock) | 1,800 s at a start; three times its clock and 30 s, 930 s, in an import |
  | The runtime's names, once for the process | the asker's | the asker's | 60 s | 180 s |
  | A member's recipe gated (`POST .../nodes/members`) | request | 10 s | 30 s | 120 s |
  | A node edit's script written | request | 10 s | twice the flatten clock (`flatten.MOST_FLATTEN_SECONDS`) | three times the flatten clock and 30 s |

  A job's wall is seven and a half times its processor time because a small
  host gives a niced process a fraction of a processor: on one processor
  beside a process that never rests, one reading of a kit of 291 recipes took
  785 s, which the 720 s this wall used to be killed. A load's writing has the
  same wall, so the host that just imported a kit does not drop its tree at
  the load that follows. A reading killed by the wall is told apart by the
  processor time it had used, read from the system as it is killed: one that
  had less than its own clock asks for was given too little of a processor,
  which says nothing of the package, and is answered as busy (503,
  `Retry-After`); one that had its clock's worth and was still running is
  refused as code that takes too long, as its clock would have refused it,
  so a kit this host cannot read is not sent again for ever.

  A request's gate reads one recipe of at most 512 KiB, gated in 6 s of
  processor time at its slowest shape, so it has 30 s where a package's
  reading has 240. Within the request lane the owners waiting are served in
  turn, the one served longest ago first, where the caller names the owner
  (`gated(..., owner=)`, `flatten_closure(..., owner=)`): one account's
  readings are one place in the lane to another's, and an account with a
  reading running or waiting is answered as busy for the next while another
  account waits. A node edit names its caller's account for both of its
  readings. One node edit's script may hold that lane for twice the flatten
  clock of processor time, 300 s, and is killed three times the clock and
  30 s on, 480 s, while another request waits 10 s for its turn there and is
  then answered as busy: what bounds how often that happens is that one
  account's readings are one place in the lane, so a second account's is
  read next whatever the first has queued, and that an account holds only
  its share of the places at changing a tree (`node_edits.edit_place`), so
  it cannot have more scripts being written than that. A long script does
  make the next caller wait it out or be told to ask again; it does not
  starve it. The readings that name no owner are one owner's among
  them: served in the order they came, none ahead of an account that has
  been served, and none refused for another's being there.

  An import's load does not read the kit again: the item is the root of the
  closure the import itself opened, on the import's word, so a busy lane
  cannot take back an import whose rebuild has finished. Only a package that
  names a closure an earlier import stored has it read at its load, with the
  import gate held and every other import's write and every removal waiting
  behind it: that reading waits 120 s for its turn, not a job's 1,800 s, is
  killed three times its clock and 30 s on, and is then answered as busy
  with what it placed taken back.
- **A system that cannot limit a process.** The child sets its memory limit
  from what the system says it holds (`/proc`). Where there is none, it reads
  no code and the import says so, unless the operator sets
  `CADLESS_READ_CODE_UNLIMITED=1`; where there are no process limits at all,
  imports answer 501.
- **Before**, the request itself read, gated and flattened a kit in the API
  process, before answering: 75 s for a kit of the larger shape, and for code
  made for it over 130 s and 920 MiB, with gates of 40 to 65 s that nothing
  could interrupt. Two of those could run at once.

**What a host needs.** Memory: the API container holds two packages in flight
(255 MiB each while read, for archives that unpack to the ceiling), two reading
children, a job's and a request's (450 MiB each at the limit; the child that
reads the runtime's names, 464 MiB measured, runs in place of one of them),
and its own parse of code already passed (at most 384 MiB, 354 MiB measured),
which is 1,884 MiB with the 90 it starts at, and whatever else the service is
doing at that moment, a build's meshes read for a drawing among them. Before
a request's reading had a child of its own this was 1,434 MiB. Only a package's code is sent to the child, so what else it
carries is held once, by the package in flight. The bundled compose file gives
the API 2,560 MiB; see the note beside `mem_limit` there before changing
`packages.MAX_CONCURRENT_IMPORTS`, `confined.MOST_READ_MEMORY_BYTES` or the
limit. That limit still holds the worst case, with about 680 MiB for
everything else where there were 1,130; a container of 2,048 MiB is left
about 160 MiB, which is too little. For a host that serves chat and builds
beside imports, give the API 4 GiB and a whole processor.
A kit of the larger shape alone needs about 570 MiB at its peak, the child's
271 MiB beside the API's 295; a node edit of the same kit asked for while
another import reads adds a second child of about the same size.
Processor: every limit above but the kill is
of processor time, so a host with less of a processor waits longer for the
same answer. A kit of the larger shape costs about 140 s of processor time
before its rebuild, the child's and the API's together: nearly five minutes
on half a processor, where the child's 1,800 s by the wall still leaves a kit
at the opening's 150 s clock room to finish. Below an eighth of a processor,
that kill comes before the limits do.
The build worker: a kit is rebuilt leaf by leaf (above), so what a worker
must hold is the kit's heaviest leaf, and what an import takes is the sum of
its leaves over the leaves it builds side by side. Both real kits above were
imported on a worker of two processors and 4,096 MiB whose
`CADLESS_WORKER_LEAF_MEMORY_BYTES` was raised to 3,400 MiB, which builds two
leaves side by side there, each on a share of the memory, with fifteen builds
of other users sent beside each import and all served (the longest waited
72 s; alone, one takes 5 s). The smaller, of 151 solids and 204 parts:
1,496 s by the wall, 2,722 s of the worker's processor time, 1,522 MiB at its
peak. The larger, of 291 solids and 549 parts: 3,072 s, 5,485 s of processor
time, 3,437 MiB at its peak. No process was killed in either. One leaf at a
time, the release before took 2,783 s and 5,828 s. Sent again with every leaf
stored, they took 39 s and 83 s and built nothing, where each leaf's files
were written again by a process that loads the kernel and the two took 755 s
and 1,826 s. Run as its script on that worker, with an hour allowed, the
smaller took 27 minutes and 2,180 s of processor time and the larger was
killed for memory 46 minutes in. On a worker of 1,024 MiB with the default
leaf memory the smaller kit was refused at its 83rd leaf, 1,260 s in, once
that leaf had failed alone, the refusal naming the leaf and saying it had
reached 1,159 MiB; the 85 leaves built by then were stored, and sent again to
a worker of 4,096 MiB on the same store, the import built the other 66 in
583 s. Size the
worker's memory, and its leaf memory with it, for the heaviest solid of the
kits a host is to take: nothing in the reading above decides it.

The script is parsed whole every time it is gated, keyed or run: by the child
as the flatten ends and as it is timed, by the API to key it and to record its
parameters, by the child again at the load that checks it against its closure,
and on the worker before it runs. A kit whose recipes share nothing is read in
full before its script is found past the ceiling: nothing short of reading the
recipes says what they repeat. A recipe slower to parse than the bound is
refused before the rest are read.

Not bounded here: a chat turn on an opened kit sends the model the whole script,
so a script of several hundred kilobytes is past what a model reads in one
turn and the turn fails with the provider's error; and a listing of a
project's versions carries every version's whole script.

## The CLI

Everything goes through one entry point; there is no console script.

```
python -m cadless.catalog <verb> [flags]
```

| Verb | Does |
| --- | --- |
| `list` | show discoverable items and whether each is loaded |
| `load` / `reload` | load items into the running store |
| `clear` | drop loaded items |
| `import FILE [--digest D]` | import a `.cls` as the import route does, held by this machine's principal; run it with no import arriving through the app |
| `toolchain [--expect FILE-OR-URL]` | print what this installation keys a leaf by, as JSON; with `--expect`, compare it with a release's `cadless-X.Y.Z-toolchain.json` |

None of them needs a model or a key, and none writes to the catalog root — they
read content and write to the live database (`import` also writes the imported
catalog and the format-2 store under the data directory; `toolchain` reads
package metadata and the engine's own files, and writes nothing). Which is why they run inside the
api container while the root stays mounted read-only; see
[`cadless/catalog/README.md`](../../cadless/catalog/README.md).

`--catalog-dir` defaults to the *house* directory for `load`, `reload` and
`list`, so loading a mechanical part needs it passed explicitly or the command
looks in the wrong place and finds nothing. (`clear` takes no `--catalog-dir` at
all — it works off what is already loaded.)

`--house` and `--part` are aliases selecting the same id; `--part` simply reads
better for mechanical items. Both are repeatable and may be combined.

### Checking an installation's toolchain against a release

A leaf's key covers the toolchain that builds it ([item-keys.md](./item-keys.md)):
two installations of one engine version whose packages differ compute different
keys for the same recipe, and neither finds what the other built. Nothing says
so until a build misses. `toolchain` prints what an installation computes:

```
python -m cadless.catalog toolchain
```

| Field | Is |
| --- | --- |
| `engine` | the engine's version |
| `toolchain` | the text a leaf key covers, for a recipe that calls no helper |
| `digests.requirements` | the versions of every package build123d runs on |
| `digests.files` | the engine's run-and-bake files, each listed under `run_and_bake_files` |
| `digests.fonts` | the fonts shipped with the engine |

Every backend release from 3.7.2 carries `cadless-X.Y.Z-toolchain.json`, the same
report printed inside its worker image. Run it where leaves are built (the worker)
with `--expect` and that file, or its `https` address:

```
python -m cadless.catalog toolchain --expect cadless-X.Y.Z-toolchain.json
```

It exits 0 where they agree, 1 where they differ, naming each part that does
and its usual cause on standard error, and 2 where the release's report cannot
be read. The usual cause of `requirements` differing is an install that did not
use the release's constraints file (`pip install -c
cadless-X.Y.Z-constraints.txt`). A platform other than the images'
(`linux-x86_64`) differs by design: its leaves are keyed apart from theirs.

The report is read from wherever `--expect` points, so it is held to its form
before any of it is printed: a version, the toolchain's text, three sha256
digests and each run-and-bake file by a plain name and a sha256, and nothing
else; what is printed of it has its control characters spelled out. An address
is fetched over `https` alone, a redirect to anything else is refused, at most
64 KiB is read, and the whole fetch is given 30 s.

## Measuring generation quality

Whole-pipeline eval measures the generate → validate → execute → repair loop and
reports success rate, first-try rate, repair lift, average attempts and
degenerate solids. Run it from the command line:

```bash
python -m cadless.evalkit --tier hard
python -m cadless.evalkit --tier easy --out runs/easy.json --format json
```

or from Python, which is what you want when supplying your own prompts:

```python
from cadless.evalkit import load_tier, run_pipeline_eval

report = run_pipeline_eval(prompts=load_tier("hard"))
print(report.success_rate, report.repair_lift)
```

**Two tiers ship with the package**, generated from this catalog by
`tools/build_eval_tiers.py` and version-controlled under `cadless/evalkit/tiers/`:

| Tier | Prompt source | What it measures |
|------|---------------|------------------|
| `easy` | each item's step-1 `instruction` | near-transcription — every dimension is stated. A regression floor. |
| `hard` | the item's own `description` | one line for a whole part, dimensions inferred. This is where failure headroom lives. |

`easy` covers every item; `hard` is a subset (18 of 39 today). An item joins `hard`
only if it has a `description` **and** is complex — 150+ total lines across its
step scripts, or more than one expected body. So adding a small item puts it in
`easy` alone, and an item with no `description` cannot appear in `hard` at all;
the generator prints both exclusions on every run.

Step 1 only for `easy`, because the step scripts are cumulative: a later step's
instruction describes one feature while its code re-emits everything before it.

Larger prompt sets are still data — `load_benchmark()` reads `prompts.jsonl`
under the catalog root, and **that file is not bundled with the repo**.

Before you run it: it drives the real `Pipeline`, so it burns real tokens, it is
not part of `make test`, and generation is not deterministic — one run is a
sample, not a measurement. Repeat a tier and read the spread. Note also that
`success_rate` means "built a valid solid", not "built the *right* solid";
nothing here compares the result against the item's stored geometry.

Scoring individual catalog items against their goldens is a different tool and
lives with the authoring pipeline, not here.

## Adding a domain

Domains are pure data. A new one is a `Domain` instance handed to
`register_domain`:

```python
from cadless.catalog.domains import BASE_METRICS, MESH_METRICS, Domain, register_domain

register_domain(Domain(
    key="jewellery", label="Jewellery", authoring_units="mm", sort_order=40,
    eval_metrics=BASE_METRICS | MESH_METRICS))
```

| Field | Meaning |
| --- | --- |
| `key` | the value items put in `manifest.json`'s `domain` |
| `label` | display name for UI grouping |
| `authoring_units` | units the step scripts are written in; drives `export_scale` |
| `sort_order` | UI group order, lower first |
| `eval_metrics` | which metric set per-item scoring applies |
| `content_dir` | subdirectory name; defaults to `{key}-catalog` |

`authoring_units` matters more than it looks: it becomes the authoring-units →
millimetre `export_scale` applied to exported artifacts, and the factor the
loader applies to each step's recorded size and volume, so declaring it wrong
leaves both the files and the sizes shown off by that factor. The house domain
authors in metres; the mechanical, furniture and fixture domains author in
millimetres.

`eval_metrics` is declared here but read elsewhere — per-item scoring runs in the
authoring pipeline. Registering a domain without it is not an error; it means
that pipeline has nothing to score the domain by.

`register_domain` refuses to overwrite an existing key unless you pass
`replace=True`. Tests that register synthetic domains clean up with
`unregister_domain`.

Metric sets compose: `BASE_METRICS` (volume, bbox) applies everywhere,
`MESH_METRICS` compares a generated mesh against the baked golden, and
`IR_METRICS` covers the static house checks.

## Checklist

- [ ] Item directory contains `manifest.json`, under the right domain's content dir
- [ ] A schema-2 item states `units: mm`, keys as its `key`, and names its members path-safe and once
- [ ] `domain` names a registered domain
- [ ] Step indices start at 1 and are contiguous; every `code` path exists; no `code`, artifact or `thumbnail` path leaves the item directory
- [ ] Each artifact key is a kind (`glb`) or a kind and a part number from 1 (`glb:1`), with no part number skipped, and every part format holds a file for each part; `assembly_glb` / `assembly_step` / `assembly` at most once each
- [ ] An `assembly` motion, if given, sits on a step of two or more `glb` parts and passes `cadless.assembly_motion.read_motion` against their ordinals, 0 up to one fewer than their count — `load_manifest` checks it so
- [ ] `parts`, if given, names each part once, in part order
- [ ] Each step script assigns its output to `result`
- [ ] `list` shows the item before you try to `load` it
- [ ] New domain, if any, declares the correct `authoring_units`
