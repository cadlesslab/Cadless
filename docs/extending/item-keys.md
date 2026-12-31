# Item keys

An item key names a part or an assembly by what it is, so that the same item gets
the same key wherever it is built and a changed item gets a new one. There are
three kinds:

- a **leaf key** names one solid built by a recipe: a build123d script with its
  editable dimensions in one `params = {...}` literal;
- a **part key** names one of the distinct solids of a recipe that builds several;
- an **item key** names an item with members: other items placed by a pose, each
  named by its own key, to any depth.

**There is one implementation: `cadless/item_key.py`.** It imports nothing but the
standard library, so code without the geometry kernel installed can compute and
check keys, and it can be copied into another codebase as it is, on Python 3.12
or later (only `toolchain_identity` needs more: the engine files beside it, and
build123d and OCP installed). Call it rather than writing your own. The rules
below are what it does, written down so that they can be reviewed, and pinned by
the shared vectors in `cadless/item_key_vectors.json`, which hold leaf cases for
Python 3.12, 3.13 and 3.14.

These are **definitions version 4** (`DEFINITIONS_VERSION`).

| Version | What it changed |
| --- | --- |
| 1 | leaf and item keys |
| 2 | added part keys, locations and the members document; every key version 1 gave is unchanged |
| 3 | the `runtime` part covers `child_launch.py` in place of `worker.py`, so a release that changes only the worker keeps every key; a members document is written with `3`; `runtime_digest` and the `runtime` vectors |
| 4 | a seam `split_and_join` makes is two leaves, each its part's recipe closed by a call that keeps one half (`keep=`), so each half is keyed and rebuilt on its own; fonts ship for recipes: the `fonts` part is `fonts_digest()` rather than `-`, and a leaf that draws text with `Text` naming a shipped font is keyed; a members document is written with `4`; every leaf vector re-keyed under the new toolchain form, with cases for half of a seam and for text |

## What each key covers

| Key | The sha256, as lowercase hex, of |
| --- | --- |
| Leaf | the canonical recipe, a 0x00 byte, the canonical params, a 0x00 byte, the toolchain |
| Part | the leaf key as its 64 hex digits, a 0x00 byte, the solid's place in decimal |
| Item | the canonical JSON of the item document, its own top-level `key` field left out |

None of the three parts of a leaf key holds a 0x00 byte (a recipe or toolchain
that would is refused), so no two different inputs share a preimage. A leaf
preimage always holds two 0x00 bytes, a part preimage one and canonical JSON none,
so no two kinds of key share one either.

## Canonical JSON

Every structured input is written as RFC 8785 canonical JSON (the JSON
Canonicalization Scheme), implemented in the module rather than taken from a
dependency, so that no third-party release can change a key.

- Numbers take their shortest ECMAScript form: `2.0` is written `2`, `1e21` is
  `1e+21`, `1e-7` is `1e-7`, and `-0.0` is `0`. A JSON number is a double, so an
  integer past +/-(2**53 - 1) is accepted only when a double holds it exactly, and
  is written as that double is (`2**60` as `1152921504606847000`).
- An instance of a number or string subclass (an `IntEnum` member, a numpy
  `float64`, a `str` subclass) is written as the plain value it stands for,
  whatever its own `repr` says. Other numpy types are not numbers here.
- Object members are sorted by the UTF-16 code units of their keys, which differs
  from code point order above U+FFFF.
- Strings escape only what JSON requires; nothing is written between tokens.
- Refused: NaN and infinities, an integer no double holds exactly, a non-string
  key, two keys that are the same string, a string holding a lone surrogate,
  nesting deeper than 100 levels (a container that holds itself among them), and
  any other type.

## Params

Every parameter declares one of four types: `float` (lengths and angles), `int`
(counts), `str` or `bool`. Each value is converted to its declared type before it
is keyed, and `typed_params` returns the converted values: the ones a recipe must
run with, which whatever runs a keyed leaf hands to the engine.

- The names in `params` must be exactly the declared names.
- An `int` is accepted where a `float` is declared. An integral float such as
  `2.0` is accepted where an `int` is declared; `2.5` is refused.
- A `bool` is never taken for a number, and a number never for a `bool`.
- NaN and infinities are refused, as is an `int` too large for a float where a
  float is declared.
- A float negative zero becomes zero. Canonical JSON writes both as `0`, and a
  recipe must run with the value its key holds: `atan2(-0.0, -1)` is not
  `atan2(0.0, -1)`.
- Each value comes back as a plain `float`, `int`, `str` or `bool`.
- Strings are keyed as given. They are not Unicode-normalised, so a precomposed
  and a decomposed letter give different keys.

The canonical params are the canonical JSON of each name mapped to its declared
type and its value: `{"a":{"type":"float","value":1.5},"b":{"type":"int","value":2}}`.
The type is written beside the value because canonical JSON writes `4` and `4.0`
alike.

## Poses

A pose is seven numbers: a translation in millimetres and a quaternion,
`(x, y, z, qx, qy, qz, qw)`. `canonical_pose` gives its one form:

1. A quaternion further than 1e-6 from unit length is refused; one within it is
   normalised. Its length is taken with `math.fsum`, which is exactly rounded, so
   it is the same on every interpreter.
2. Every number is rounded to six decimal places, half to even on the exact
   double (Python's `round`). This matters only at exact ties: `0.0078125` rounds
   to `0.007812`, where a half-up rounding gives `0.007813`.
3. The sign is fixed on the rounded quaternion: `qw` positive, or, where `qw`
   rounds to zero, the first non-zero of `qx`, `qy`, `qz`. So `q` and `-q` give one
   pose however close `qw` lies to zero.
4. Negative zero is written as zero.

A quaternion already on the six-decimal grid and within 2e-6 of unit length is
kept as it is, apart from the sign. Rounding a unit quaternion moves its length by
at most 1e-6, and normalising the rounded one again could move its last digit, so
without this rule about one canonical pose in a hundred would change when
canonicalised a second time. With it, a canonical pose is its own canonical form,
and so is its negation.

### Locations

A build places each of its parts by a **location**: twelve numbers, the three rows
of a turn, each followed by one number of the move. `location_pose` gives the pose
a location is:

1. A location is refused unless the product of each row of its turn with itself
   is within 1e-6 of one, and with each other row within 1e-6 of nought, and
   the turn does not mirror (its determinant is positive). Anything else scales,
   shears or mirrors what it places, which no pose can. A location with any
   number of its turn past two is refused before anything is multiplied.
2. The turn, rows `(a b c)`, `(d e f)` and `(g h i)`, with trace `t = a + e + i`,
   is read as its quaternion `(x, y, z, w)` from the largest of `a`, `e`, `i`
   and `t`, the earlier of them in that order on a tie:

   | Largest | `(x, y, z, w)` |
   | --- | --- |
   | `a` | `(1 - t + 2a, d + b, g + c, h - f)` |
   | `e` | `(b + d, 1 - t + 2e, h + f, c - g)` |
   | `i` | `(c + g, f + h, 1 - t + 2i, d - b)` |
   | `t` | `(h - f, c - g, d - b, 1 + t)` |

   Then it is divided by its length, taken with `math.fsum`. So the largest part
   of the quaternion is never the difference of two numbers near each other.
3. The move and that quaternion are put through `canonical_pose`.

Two readings of a turn that is a little off one can round to different poses,
so a reader keying locations follows this rule exactly. It is the rule
`scipy.spatial.transform.Rotation.from_matrix` follows when it is told the turn
is one (`assume_valid=True`); by default it first makes the turn exactly one,
which can move the last place kept. Each location vector was checked against it
so called when it was written.

A turn worked out in doubles is near a turn rather than exactly one, so a location
the engine writes reads back as the pose it was written from.

## Recipes

`canonical_recipe` parses the recipe and writes it back with Python's
`ast.unparse`, so comments and layout drop out. Every docstring is dropped too
(module, class and function), and a body left empty keeps a `pass`. A
docstring cannot change what a recipe builds, since the code gate refuses
`__doc__` and every other dunder name.

A recipe binds `params` exactly once, as a plain dict literal at module level
from distinct string names to numbers, strings or booleans, and binds it nowhere
else: no second assignment, `|=`, loop or `with` target, walrus, `del`, argument,
`global` or `nonlocal` declaration, `def`, `class`, import, `except` or `match`
capture, or type parameter of that name, in any scope. A later change through the
literal, such as `params['w'] = 2`, is not a binding and stays in the text. That
literal stays where it stands, its names in their order and each value written as
`...`:

```python
params = {'width': ..., 'height': ..., 'label': ...}
```

The values are keyed through the params, so two items sharing a recipe share its
canonical text. The literal's place and the order of its names stay in the text
because they can change what a recipe does: a statement above the literal runs
before `params` exists, and a recipe can loop over `params`.

Refused: a recipe with no `params` literal, or with two; one inside a block; an
annotated, unpacked, starred or chained `params`, or any other binding of it; a
literal that unpacks another mapping, names one parameter twice, has a name that
is not a string, or a value that is not a number, string or boolean (a list or a
tuple is refused, so write `hole_offset_1` and `hole_offset_2` rather than one
list); a source Python cannot parse; syntax nested deeper than 100 levels; an
integer literal of more than 640 digits (the lowest limit a process can set on
how many digits the interpreter writes, so below it the text cannot depend on
that setting); and a recipe whose canonical text would not read back as the same
program. `ast.unparse` writes a few constructs so that they read back as others (a
`}` in an f-string format spec reads back as an empty spec and a literal brace; a
0x00 byte there is written as it is and does not read back at all), and two
recipes must never share a text while doing different things, so the canonical
text is parsed again and compared.

How deep a recipe or a value may nest is a fixed limit rather than the
interpreter's, so a caller a few hundred calls deep gets the same answer as one at
the top. A caller deeper still is refused, and only one at the interpreter's very
limit, with no call left to make, gets the interpreter's own RecursionError.

A syntax warning (an unknown escape such as `'\d'`, for one) changes nothing: it is
ignored, so a process that turns warnings into errors gets the same text.

`ast.unparse` belongs to the interpreter, so the canonical text is defined per
Python minor version, which is why that version is part of the toolchain and why
a leaf key is computed on the Python its toolchain names.

### Helpers

A recipe is handed engine helpers rather than importing them; today the only one
is `split_and_join`. Its `keep` argument, `"behind"` or `"ahead"`, returns one half
of the seam rather than the pair: a seam made as a change to a tree of nodes
(`node_tree.split`) is two leaves, each the part's recipe closed by one call
that keeps its own half, so each half has a leaf key of its own and a change to
one half rebuilds it alone. `helpers_called` names the helpers a recipe loads by their
bare name. A load counts even where the recipe binds that name itself: telling a
recipe's own function from the engine's is not worth the risk of leaving a
helper's source out of its key. `HELPER_SOURCES` lists, for each helper, the files
whose bytes key a leaf that calls it: the helper's module and every engine module
it imports.

## The toolchain

`toolchain_identity(helpers)` names what builds a leaf on this machine:

```text
build123d=build123d==0.11.1;ocp=cadquery-ocp-novtk==7.9.3.1.1;python=3.12;
platform=linux-x86_64;runtime=<sha256>;helpers=<sha256 or ->;fonts=<sha256>
```

(on one line). The parts:

| Part | What it holds |
| --- | --- |
| `build123d`, `ocp` | the one installed distribution providing each kernel module, and its version, read from package metadata without importing the kernel; refused unless the file Python would import the module from is one that distribution installed |
| `python` | major.minor |
| `platform` | `sys.platform` and the machine |
| `runtime` | `runtime_digest` of each of `RUN_AND_BAKE_FILES` mapped to the sha256 of its bytes, that is the sha256 of that mapping's canonical JSON: the whole engine files that run a recipe and bake its solid (the runtime and its allow-list, the code that writes the declared values into the recipe, what a build's child is started with, the child that bakes it, the tree that places and scales a build's parts and keeps each as the build placed it, and the code that decides which parts share a solid and what each is at no location, and encodes it), read from beside the module as imported; and beside them, under `build123d requirements` (`REQUIREMENTS_ENTRY`), `requirements_digest()`: the sha256 of the canonical JSON mapping each distribution build123d runs on -- its requirements and theirs in turn, as installed, by normalised name -- to its version, those only an extra asks for left out |
| `helpers` | the same over the `HELPER_SOURCES` files of the helpers named, or `-` for none |
| `fonts` | `fonts_digest()`: `runtime_digest` of each family of `SHIPPED_FONTS` (DejaVu Sans and DejaVu Sans Mono, regular faces, in `cadless/fonts/` with their licence) mapped to the sha256 of its file, so which file a family names is keyed too. The same for every recipe, whether it draws text or not: a font is changed as rarely as a kernel. See [Text](#text) |

`is_toolchain(text)` says whether text is in that form: the seven parts in that
order, joined by `;`, with nothing before or after. Each kernel part is a
distribution name, `==` and its version, each 1 to 128 characters starting with
a letter or digit, the name drawn from `A-Z a-z 0-9 . _ -` and the version from
those and `+ !`; `python` is 1 to 4 digits, a dot and 1 to 4 digits; `platform`
1 to 128 of `A-Z a-z 0-9 . _ -`; `runtime` 64 lowercase hex digits; `helpers`
the same or `-`; `fonts` 64 lowercase hex digits. `leaf_key` refuses a toolchain in any other form,
so one another process names, such as a build worker, is keyed with only in it.

There is no engine version number. A change to the engine's own code that can
alter a shape changes a hashed file, and a kernel upgrade changes a kernel part,
giving every leaf a new key. A test fails when a hashed file starts importing an
engine module that is neither hashed nor known to leave solids alone.

The worker that starts a build (`worker.py`) is not hashed. It runs no recipe,
but what it hands the child decides the solid: the script written out (for a
leaf, the recipe with its params written into its literal), the environment,
the interpreter and module, and a leaf build's arguments. All of those are made
in `child_launch.py`, which is hashed, but for what the worker still adds and
no stored solid depends on today: the end of the child's arguments (its clock,
the empty place of a check request, the kinds asked for), the holder's command,
what a holder and a leaf's channel name in the environment (only the names on
`child_launch.TRANSPORT`, added by `with_transport`), and the CPU and
file-size limits. A leaf's script is made in `child_launch.py` whole
(`leaf_script`), and the worker only hands it on, written to a file or sealed
into a memory file there (`sealed_script`); a leaf's memory budget is set there
too. The child refuses to run where it was started otherwise than by `-m` as
its module or by `-c` with `_worker_child.LEAF_START`
(`_worker_child.started_otherwise`, read from `sys.orig_argv`), under other
interpreter settings than the launch sets
(`_worker_child.interpreter_unsettled`), or from a copy of the engine whose
run-and-bake or helper files differ from the ones the parent keys with (it is
handed their digest and works out its own), so a worker that overrode either
would fail its builds rather than build another solid under the same key (one
started without the digest says so, apart from one whose files differ); and a
source test, a policy lock that sees only what is written plainly, fails if
`worker.py` starts writing an interpreter setting, the child's module, a leaf's
params or an environment of its own. So a release that
changes only the worker's clocks, caps, messages, staging or transport keeps
every key; until version 3, every such release moved them all.

What the worker does with a solid once the child has left it -- reading it,
sending it on, filing it under a leaf's number -- is not keyed either. A fault
there stores a wrong solid under a right key, and the first write wins, so the
release that fixes it must retire the entries the fault stored. And since a
worker and its API that differ only there name the same toolchain, the API keys
nothing a worker builds unless it names the API's own engine release
(`worker.engine_release`: the version and a digest of every module of the
package, read as the worker module is imported), which is no part of any key:
at `/toolchain`, and beside the
toolchain in the reply of the build that made the solid (`/run`, `/items`). A
package that cannot be read names no release, so nothing is stored.

The other packages build123d builds geometry with (numpy, scipy, sympy,
trianglesolver and the others it requires) are in the `runtime` part by their
installed versions, so a release that changes only one of them moves every key,
as one could change a solid. Outside the toolchain, on purpose: the
code gate, which refuses a recipe or lets it run but never shapes it. The
exporters' module is in it whole, as the code there decides which parts share a
solid and so what each part's solid is: a change to any format writer beside that
code moves every key as well, a single part's included. A key names the solid, so a
file exported from it in some format depends on that format's exporter as well,
and is keyed with it by whatever stores it.

### What moves the keyed files, and their pin

A leaf key covers whole files, so any byte of one moves every key, whether or
not it changes a build. Two kinds of change did that for nothing and are now
kept out of them:

- **The words for the model.** The prompt's account of the allow-list
  (`API_SUBSET_DOC`, `RESULT_SHAPE`) and its two examples are in
  `cadless/api_subset_doc.py`, which no key covers. `api_subset.py` holds only
  what the gate and the runtime read, and imports nothing.
- **What is asked of the check of a finished build.** Reading a check request,
  the share of the clock the measurement gets, and the call that hands the
  measurement the parts already built are in `cadless/_child_check.py`, which
  no key covers; the measurement and the check it calls never were keyed. The
  child hands it the parts as a tuple, so nothing there can add to, drop from
  or reorder what the child exports and keeps afterwards.
  Everything else stays in `_worker_child.py`, keyed whole: its `--measure`
  mode and the export run through the same function that bakes a build's
  solid and report through the child's own state, so there is no clean line to
  cut them along. A change to how a finished build is exported, or to how the
  child reports, still moves every key.

`tests/test_keyed_files.py` pins the sha256 of every keyed engine file (the
run-and-bake files, the helpers' sources, the fonts' digest). A commit that
changes one fails there until the pin is moved on purpose, with a row here
saying what moved the keys and why. The digest below is `runtime_digest` of
the run-and-bake files alone, without `build123d requirements`, so it is the
same on every machine: `.gitattributes` checks the package's Python files out
with one line ending everywhere.

| Engine | Run-and-bake files | What moved them |
| --- | --- | --- |
| 3.3.0, 3.4.0 | `3afb72eb1f95028218e33fb7ab67ff25a74a4c2390b759a3679995812a702886` | |
| 3.5.0 | `f976b993bdf5e8c155dac47a11088c14b331492889be2edfa379d3b4480c322b` | prompt wording in `api_subset.py`, and two lines of `_worker_child.py` handing a declared pose to the check; no build changed |
| after 3.5.0 | `9c603412f03560a8e3597b504352c65ddb5bc70c2b6c0c1d90b0f1f91b1ade50` | the prompt text and the asking of the check moved out of the keyed files, as above, and the child hands the check its parts as a tuple: every leaf key moves once more, for the last time for either reason; no build changed |
| after 3.7.2 | `da6506561d7a26bda2298bf439c7203e6fa64b2c83ecc4f15bf4288fb018974c` | `_worker_child.py`: one part written at a scale has every shape it holds scaled with it, each kept where the shape that holds it places it. One stored solid put together in other units than millimetres had its STEP written unscaled beside an STL and measurements at the scale, and so did a build of one named part, its GLB too; a build in millimetres is written as it was. Every leaf key moves |

## Leaf keys

`leaf_key(source, params, types, toolchain)` takes the toolchain as text, so a key
can be computed or checked on another machine with the same Python minor version
as the one that built the leaf. Pass the string
`toolchain_identity(helpers_called(source))` returned where the leaf was built.
Beyond the refusals of its parts, it refuses:

- declared names that are not the names in the recipe's `params` literal: an
  undeclared name would run with the literal's value, which no part of the key
  holds;
- a toolchain whose `helpers` part disagrees with whether the recipe calls a
  helper, so that one leaf has one key;
- a toolchain naming another Python than the one running, whose `ast.unparse`
  could write the recipe otherwise;
- a toolchain not in the form `toolchain_identity` writes;
- a recipe that draws text otherwise than [Text](#text) allows.

### Text

A recipe draws text only by calling `Text`, by that name or as an attribute
(`build123d.Text`), naming one of `SHIPPED_FONTS` as a string literal, by `font=`
or as its third argument, and giving no `font_path` or `font_style`. `leaf_key`
refuses, with a sentence saying which: a font not shipped (naming it and the
shipped ones), none named, one not written as a literal, arguments unpacked
(`*args`, `**kwargs`), and `Text` used any other way (stored, passed, imported
under another name), since it could then be called with any font. It refuses
`DimensionLine`, `ExtensionLine`, `TechnicalDrawing`, and a `make_text`,
`make_triad` or `symbol` attribute, as before: each takes its font from
elsewhere (the machine, or the font build123d bundles, which an installed font
of that family overrides). The script gate withholds `make_text` and the
`font_path` keyword from every script, keyed or not; a script that is not a
leaf (a chat build, which is not keyed) may still draw a dimension line, in a
font the machine finds by its name.

What a recipe is handed as `Text` (`script_runtime.py`, which the `runtime`
part covers) draws the named family from its shipped file, registered over any
installed font of that family, in its regular face, and refuses a character the
file does not draw, which the kernel would otherwise fill in from whatever font
the machine has. So a text leaf's solid depends on the shipped file's bytes,
which the `fonts` part keys, and on nothing the machine has installed.

### What a keyed build relies on

A key holds the recipe, the declared values and the toolchain, so a build is
sound only if nothing else reaches the solid. Whatever runs a leaf must:

- run the recipe with the values `typed_params` returns written into its params
  literal, exactly there and nowhere else;
- run it with a fixed string hash seed and none of the interpreter settings that
  can change what a script does: a recipe may iterate a set of strings, whose
  order follows the seed, hold an `assert` (`-O` strips it), take `str()` of a
  large integer (the digit limit decides whether that raises), or hold a syntax
  warning (a warning filter can make it an error).

The engine provides the means for both: `child_launch.leaf_script` writes the
values it is handed exactly into the literal (`apply_param_overrides`, finding
it by the lines and columns Python itself counts), so handing it the values
`typed_params` returns is the caller's part; and every build's child is started
(`child_launch.child_environment`) with `PYTHONHASHSEED=0`, in UTF-8 mode, and
with no other `PYTHON*` setting from its environment beyond where Python, its
packages and its bytecode live, and refuses to run under any other.
The files that do this are among `RUN_AND_BAKE_FILES`, so a change to any of
them changes every key.

A recipe must also not depend on object identity, which differs from one run to
the next whatever the hash seed: `repr()` of a function shows its address, and a
set of shapes, which hash by identity, orders them differently each time. The
closed-recipe rules are to refuse that; until they do, such a recipe is a way
for a leaf to build differently under one key.

## Part keys

`part_key(leaf, solid)` keys one solid of a recipe that builds several. `leaf` is
the recipe's leaf key and `solid` its place among the recipe's distinct solids:
each solid once, in the order the build's parts first place it. A solid that
several parts place is one solid, with one key, placed by each of them.

The preimage holds no recipe, so a part key is the same on every interpreter that
gives the leaf the same key. `part_key` refuses a `leaf` that is not 64 lowercase
hex digits and a `solid` that is not an integer from 0 to 2^53 - 1.

## Item keys

`item_key(document)` keys an item document as canonical JSON, without its own
top-level `key` field, so a document can carry its key. List each member with its
key and its pose as `canonical_pose` gives it: the item's key then changes
whenever a member's does, to any depth, while a member's own `key` field stays in.

### The members document

The engine stores a build of several parts as one item with members, written as a
**members document**:

```json
{"definitions": 4, "kind": "members", "members": [
  {"name": "wheel", "key": "<part key>", "pose": [60, 0, 0, 0, 0, 0, 1], "color": [0.2, 0.2, 0.2, 1]},
  {"name": "body", "key": "<members key>", "pose": [0, 0, 0, 0, 0, 0, 1]}
]}
```

- `members` follow the build's own order.
- A member is a part, keyed by its part key, or a named group of the build,
  keyed by a members document of its own. A group stands where its first part
  stands in the build's order, and is placed at the identity pose; each part
  carries its whole location as a pose.
- `name` is the part's or group's name in the build. Names can repeat, so a
  member is told apart by its place in `members`.
- `color` is the part's colour, as red, green, blue and alpha, where it has one.
- `definitions` is the version the document was written under, so the same build
  keyed under another version has another key.
- A members node's assembly steps are not in it: they say how the item is put
  together, not what it is, and are recorded with the version, so they key nothing.

## Closed recipes

The closed-recipe rules are the allow-list a recipe will have to pass before it
is keyed; apart from the text rule, which `leaf_key` applies now, they are not
enforced yet. Keys assume what they will require:

- leaves are in millimetres; an item from a metre domain is converted where it
  enters;
- `math` is allowed beside build123d;
- a leaf draws text only in fonts the engine ships ([Text](#text)), which
  `leaf_key` applies now;
- nothing depends on object identity (`repr()` of a function or an object, `id`,
  the order of a set of shapes).

## The API

| Name | What it gives |
| --- | --- |
| `DEFINITIONS_VERSION` | the version of these definitions |
| `ItemKeyError` | what every refusal raises (a `ValueError`) |
| `jcs(value)` | canonical JSON, as UTF-8 bytes |
| `typed_params(params, types)` | the values converted to their declared types |
| `canonical_params(params, types)` | the canonical params, as bytes |
| `canonical_pose(pose)` | the seven numbers in canonical form |
| `location_pose(location)` | a location's pose, in canonical form |
| `canonical_recipe(source)` | the canonical recipe text, as UTF-8 bytes |
| `helpers_called(source)` | the helpers a recipe loads |
| `read_recipe(source)` | a `Recipe`: the source parsed once, taken wherever a source is by `canonical_recipe`, `helpers_called` and `leaf_key`, which answer as they do for its text |
| `toolchain_identity(helpers)` | the toolchain text for this machine |
| `is_toolchain(text)` | whether text is in the form `toolchain_identity` writes |
| `runtime_digest(digests)` | the `runtime` or `helpers` part, from each file's sha256 |
| `leaf_key(source, params, types, toolchain)` | a leaf's key |
| `part_key(leaf, solid)` | the key of one solid of a leaf that builds several |
| `item_key(document)` | an item's key |
| `fonts_digest()` | the `fonts` part, from the shipped fonts' files |
| `PARAM_TYPES`, `HELPER_SOURCES`, `RUN_AND_BAKE_FILES`, `SHIPPED_FONTS`, `FONTS_DIR` | the constants above |

## The vectors

`cadless/item_key_vectors.json` ships inside the package, so it arrives with the
wheel. It records `definitions`, from version 3 `run_and_bake_files` (the files
the `runtime` part covers, in order), then cases in nine sections (`jcs`,
`params`, `pose`, `recipe`, `leaf`, `item`, from version 2 `part` and
`location`, and from version 3 `runtime`).
Each case gives its input and either its outcome or `"refused": true`; numbers
given as `bits` are IEEE 754 doubles in hex. Leaf cases name their toolchain as
text, so their keys do not depend on the rest of the machine; a leaf case with a
`python` field applies on that Python minor version only, and every supported
version has its own. `tests/test_item_key.py` runs every case for the Python
running it; code that calls this module can run them too:

```python
import json, sys
from importlib import resources

from cadless import item_key

vectors = json.loads(resources.files("cadless").joinpath("item_key_vectors.json").read_text())
assert vectors["definitions"] == item_key.DEFINITIONS_VERSION
running = f"{sys.version_info.major}.{sys.version_info.minor}"
for case in vectors["leaf"]:
    if not case.get("refused") and case.get("python", running) == running:
        args = (case["source"], case["params"], case["types"], case["toolchain"])
        assert item_key.leaf_key(*args) == case["key"]
```

## Changing the definitions

Any change to a canonical form, a toolchain part, the files a toolchain part
covers or a key's preimage changes keys, so it ships as a new definitions
version, never inside the current one. Each such change raises the version,
with a line in the table at the top. No key holds the version number itself
(only a members document does), so a release that carries several raises moves
each key it reaches once.

- [ ] Raise `DEFINITIONS_VERSION` and the vector file's `definitions` together.
- [ ] Change the rules here and in the module in the same pull request.
- [ ] Update the outcomes the change moves, and check them against an
      independent implementation of canonical JSON and sha256.
- [ ] Say in the release notes which keys of the old version are not comparable
      with the new ones, so stored items need re-keying.

A version that only adds a kind of key, leaving every preimage the old one had as
it was, is still a new version, so that a reader can tell which kinds it can
check. Its release notes say that each old kind is computed as it was: a key
still moves where its toolchain text does, as with any change to a hashed file.
Version 2 is one. A members key is the exception: the version is in a members
document, so every new version moves every members key, even one that only adds
a kind.

Adding a helper is not a definitions change, and neither is an engine module that
a helper's source starts to import: each needs its place in `HELPER_SOURCES`, and
the tests fail until it has one. A file that joins a helper's sources moves the
keys it reaches, as a change to a hashed file's bytes does: what moves is the
toolchain text a leaf is built under, which `leaf_key` and the vectors take as
given. A file that joins or leaves `RUN_AND_BAKE_FILES` is a definitions change,
since the vectors' `run_and_bake_files` names them. A new
helper does change one outcome for a stored key: a recipe that already loads the
helper's bare name, as a name of its own, counts from then on as calling it, so
one that called no helper before is refused by `leaf_key` under the toolchain
text it was keyed with, whose `helpers` part is `-`.
