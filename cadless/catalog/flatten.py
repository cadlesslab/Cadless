"""A schema-2 item as one standalone script: nested labelled compounds, a params literal, a motion.

A reader that knows only scripts -- a version's ``code``, an older client --
gets a nested item as one script that passes the gate as a generated script
does, and builds what the item's closure builds: the same leaves, each built
from its recipe with its own params, placed where the closure places it, named
and grouped as the closure names and groups it. So the script is written from
the closure rather than from the items: :func:`~cadless.catalog.tree.closure_of`
and :func:`~cadless.closure.resolve` decide what is placed where, and refuse
what they refuse, and nothing here decides it again. A solid item is the one
exception: it is its own recipe, so its one part reads back under the name a
build gives a part it did not label, where the closure names it by its key.

The script:

- **One function for each distinct recipe**, its body the recipe's own, called
  once for each distinct leaf with a dict of its own holding that leaf's params.
  Two placements of one recipe that differ only in params are two calls, and
  two solids.
- **A function several recipes repeat written once**, where the script would
  hold more than :data:`WHOLE_WITHIN_BYTES` otherwise. A kit's recipes tend to
  open with the same helper functions, and a script of a hundred of them is
  mostly those. A top-level function that
  two or more recipes define alike -- the same text once comments and layout
  are gone -- is written once, as a function that defines it and returns it,
  taking the names of the recipe's own that it reads; each recipe calls that
  where its definition stood. So each recipe still gets a function object of
  its own, made where and when its own definition made one, from the values
  its own names held there: only the text is shared, and nothing a leaf does
  to its helper reaches another leaf. Shared only where every such name is
  bound once, before the definition, by a statement that always binds it; any
  other definition stays where it stands. A script within that line without
  this is written without it, byte for byte as it always was.
- **Each recipe's imports in its own function**, a ``*`` written out as the
  names the recipe reads from that module. Hoisted to the top, one recipe's
  ``from math import *`` would put ``math.pow`` in place of the builtin every
  other recipe calls.
- **No recipe changes, by name, what it imports.** The closure builds each leaf
  in a run of its own; one script runs every leaf in one, handing each the same
  objects. So a recipe that writes into, augments or deletes from anything an
  imported name reaches is refused, and so is one that uses an imported mutable
  value -- a dict, list or set -- other than by reading an entry of it, or an
  imported module other than by reading an attribute of it. The check follows
  names only; the runtime's own check on build123d's classes stands behind it.
- **No recipe yields**, in a function of its own or anywhere else. A generator
  suspended inside a ``with`` keeps that context open after the recipe's call
  returns, and every leaf built after it would be built inside it: moved,
  turned or multiplied.
- **One params literal**, every leaf's params under ``<leaf>:<name>``, the leaf
  named by the path of the first part it builds. Each name is written once a
  leaf: a call names its leaf, and its recipe's names are written once.
- **Each part placed at its world placement**, as the closure's kit places it,
  inside a ``Compound`` labelled for each member it sits in. The root is not
  labelled: the closure's paths start below it.

Rejected: placing each group relative to its parent, as the item does. The
script would read closer to the item, but its placements would be composed a
second time, by the kernel, apart from the closure's, and could differ from them
in the last digits.

Bounded by :data:`~cadless.catalog.rebuild.MOST_SCRIPT_BYTES`, a ceiling of its
own above what one step's code or one recipe may hold
(:data:`~cadless.catalog.rebuild.MOST_CODE_BYTES`): a kit of hundreds of small
recipes holds more than any one of them may. Every leaf's params are in the
script, so a tree of a few small documents can ask for a script many times
their size; what it must hold whatever is shared -- every param, and its
largest recipe -- is counted from the closure before any recipe is read, and a
tree past the ceiling is refused then.

What is read to write it is bounded too, since recipes that repeat their
helpers hold more than the script they share them into: each recipe by
``MOST_CODE_BYTES``, so no one parse costs more than a step's does, and the
distinct recipes together by :data:`MOST_RECIPE_BYTES`, which is
:data:`~cadless.catalog.rebuild.MOST_PACKAGE_CODE_BYTES`, the most code an
import reads from one package already. So sharing lets a tree bring no more
code than a package could before, and what is gated, stored and run is one
script within its ceiling.

And how long it takes is bounded, by seconds of its thread's processor time
that its caller gives: :data:`MOST_FLATTEN_SECONDS` unless told otherwise, which
is what a node edit is held to, and
:data:`MOST_OPENING_SECONDS` for an import opening a closure, counted from
where it starts reading the package, and :data:`MOST_LOAD_SECONDS` for a load
checking that an opened item is still its closure's. The worst case is that clock and two stretches more: the clock is
looked at between recipes and between a recipe's definitions, reading one
recipe at the cap -- keying it, gating it, turning it into a function -- is
seconds of processor time, and so is gating the script written, the last of
the work. A recipe is walked a fixed number of times
however many names it binds, a definition is left unshared where its symbol
table would take long to read (:data:`MOST_SCOPE_WORK`), and each
statement of a recipe is read once for what it binds, however many
definitions read a name of it, so no recipe within the cap costs its size
squared to share.

What is shared and how it is written is a stored format: a load keeps an
opened item's tree only where flattening its closure again gives the stored
script byte for byte (``catalog.loader``), so a change to these rules is a
change to every kit opened shared before it, and is made on purpose.

One script runs every leaf under one build's time and memory limits, where the
closure builds each leaf in a child of its own under limits of its own; so a
tree the closure builds could run out of either flattened. Accepted: the
script is a reader's copy of the item, which the closure builds, and a limit
per leaf would need a run per leaf, which a script cannot ask for.

The motion is version 1, over the parts' ordinals, played flat: each part comes
off along the release of the outermost placement on its path that puts what it
places on whole (``use: "unit"``), or, where every placement on its path is
opened, along the nearest release stated on it; each turned into the world, in
the order the root's steps put its members on.

Beside those keys it is version 2 where the tree places a sub-assembly whole:
each distinct one is a chapter, played once over its first copy's parts, its
own steps putting its members on, before the parent that places it; the root's
chapter last, every part a sub-assembly holds riding with it. Each distinct
assembly item also carries its own record over its members' slots.
"""

from __future__ import annotations

import ast
import functools
import hashlib
import json
import math
import symtable
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from cadless.api_subset import ALLOWED_IMPORT_MODULES
from cadless.assembly_guide import motion_payload
from cadless.assembly_motion import CHAPTERED, HEADING_EPSILON, require_chapters, require_motion
from cadless.assembly_tree import NAME_MAX, readable
from cadless.catalog.item import ItemV2, Placement, SolidBody
from cadless.catalog.rebuild import MOST_CODE_BYTES, MOST_PACKAGE_CODE_BYTES, MOST_SCRIPT_BYTES
from cadless.catalog.tree import closure_of
from cadless.closure import (
    HERE,
    ClosureRefused,
    Leaf,
    Members,
    PartOf,
    ResolvedLeaf,
    Stored,
    composed,
    resolve,
    turn_rows,
)
from cadless.item_key import canonical_params, canonical_recipe, typed_params
from cadless.param_types import literal_types
from cadless.params import PARAMS_VARIABLE, apply_param_overrides, extract_params
from cadless.validation import validate_recipe

#: What separates a leaf's name from a param's in the script's literal.
PARAM_SEPARATOR = ":"

#: What a leaf's name joins the names on its path with.
PATH_SEPARATOR = "/"

#: The most bytes the distinct recipes of one tree may hold together, each as
#: written: what is read, parsed and compared to write one script. The script
#: itself is held to ``MOST_SCRIPT_BYTES``; recipes that repeat their helpers hold
#: more than the script that shares them, and this is what bounds that -- by the
#: most code an import reads from one package, so no more than is read already.
MOST_RECIPE_BYTES = MOST_PACKAGE_CODE_BYTES

#: The most bytes a script is written in with every recipe whole, each holding
#: its own helpers: past it, what the recipes repeat is written once. It is
#: where the script's cap stood when sharing was first written, and it stays
#: there whatever the ceiling becomes: which way a script is written is a
#: stored format (a load keeps an opened item's tree only where its closure
#: flattens to its stored script byte for byte), so moving this line would
#: rewrite every script between the old line and the new.
WHOLE_WITHIN_BYTES = 256 * 1024

#: The most seconds of its thread's processor time one flatten may take unless
#: its caller gives another: what a node edit's flatten is held to. Reading
#: recipes is what a flatten costs -- each is parsed to be keyed, gated, and
#: turned into a function. As long as an opening has, since a node edit writes
#: again the script of a kit an import opened: on a shorter clock a kit that
#: was let in could then not be changed, its edits refused as needing fewer
#: recipes. Processor time rather than the wall's, so a busy machine
#: refuses nothing it would write when idle. Looked at between recipes and
#: between a recipe's definitions, so a flatten runs past it by at most what one
#: recipe within ``MOST_CODE_BYTES`` costs to read once, and what gating the
#: script written costs.
MOST_FLATTEN_SECONDS = 150.0

#: The same for opening a closure, counted from where the opening starts reading
#: the package's recipes rather than from the flatten: one budget for all of it.
#: Sized for a kit of ordinary code at the code caps, with room for a busy
#: machine; code made to be slow to read is cut off by it.
MOST_OPENING_SECONDS = 150.0

#: The same for a load checking that an opened item's stored script is still its
#: closure's. Twice the opening's: a kit an import took just inside its clock
#: must not lose its tree to the same clock at its next load.
MOST_LOAD_SECONDS = 2 * MOST_OPENING_SECONDS

#: What a recipe may not hold at its top level: each is refused outside a
#: function, and inside the one it is wrapped in would end it or turn it into
#: something else than a build.
_ONLY_IN_A_FUNCTION = {
    ast.Return: "return",
    ast.Await: "await",
}

#: What a recipe may not hold anywhere: a generator suspended inside a ``with``
#: holds that context open past the recipe's call, for every leaf after it.
_YIELDS = {ast.YieldFrom: "yield from", ast.Yield: "yield"}

#: The kinds of value a module hands every script alike and a script can change.
_MUTABLE = (dict, list, set, bytearray)


class FlattenRefused(ValueError):
    """The item cannot be written as one script; the message says why."""


@dataclass(frozen=True)
class FlatLeaf:
    """A distinct leaf of the script: its recipe, the typed params it is built with,
    and the entry of the script's literal each param is read from."""

    name: str
    recipe: str
    params: dict[str, object]
    types: dict[str, str]
    keys: dict[str, str]
    #: For one solid of a recipe that builds several: the whole build it is taken
    #: from, by its place in the script's builds, and where in that build it is
    #: (:class:`~cadless.closure.PartOf`'s place and location).
    part: tuple[int, int, tuple[float, ...]] | None = None


@dataclass(frozen=True)
class Flattened:
    """An item as one script.

    ``params`` is the script's params literal; ``parts`` the leaf, by its place in
    ``leaves``, each part of the build is made from, by the part's ordinal; and
    ``motion`` the motion over those ordinals, or ``None`` where no part has a
    heading and so nothing would move.
    """

    code: str
    params: dict[str, object]
    leaves: tuple[FlatLeaf, ...]
    parts: tuple[int, ...]
    motion: dict | None

    def assembly_json(self) -> bytes | None:
        """The motion as the file a build writes it to, or ``None`` where there is none."""
        if self.motion is None:
            return None
        # Unescaped, as the motion's reader takes it: escaped, every character
        # past ASCII in a step's instruction would take six bytes of the file.
        return json.dumps(self.motion, ensure_ascii=False).encode("utf-8")


def flatten(
    items: Mapping[str, ItemV2], root: str, *, seconds: float | None = None, spent: float = 0.0
) -> Flattened:
    """The item ``root`` heads in ``items``, by key, as one script, written in at
    most ``seconds`` of this thread's processor time: :data:`MOST_FLATTEN_SECONDS`
    unless given. ``spent`` is how many of them the caller has used already,
    reading what it hands over: one budget then covers both.

    Raises :class:`FlattenRefused` for whatever the closure refuses; for a
    script past ``MOST_SCRIPT_BYTES`` even with what its recipes repeat written
    once, for a recipe past ``MOST_CODE_BYTES``, and for recipes past
    :data:`MOST_RECIPE_BYTES` together, each counted
    from the closure before any recipe is read; for a recipe, or the script,
    that does not pass the recipe gate;
    and for a recipe that would build otherwise as the body of a function --
    one that yields anywhere, returns or awaits at its top level, imports ``*``
    inside a block, binds a name the runtime also provides where a use of it may
    come first, or changes by name what it imports; and for a tree that takes
    more than ``seconds`` of processor time to write.
    """
    clock = _Clock(seconds, spent)
    try:
        closure = closure_of(items, root)
        _readable(closure.values())
        item = items[root]
        if isinstance(item.body, SolidBody):
            return _solid(item)
        resolved = resolve(closure, root, _identity(clock))
        leaves, ordinals = _leaves(resolved.leaves, resolved.parts)
        code = _written(leaves, resolved.parts, clock)
    except ClosureRefused as refused:
        raise FlattenRefused(str(refused)) from None
    except _PastTheClock:
        raise FlattenRefused(_past_the_clock(clock.seconds)) from None
    return Flattened(
        code=code,
        params=_literal(leaves),
        leaves=tuple(leaves),
        parts=ordinals,
        motion=_motion(items, root, resolved.parts),
    )


def flatten_closure(
    items: Mapping[str, Leaf | Members | Stored],
    root: str,
    parts: Mapping[str, PartOf] | None = None,
    *,
    seconds: float | None = None,
) -> Flattened:
    """The closure ``root`` heads in ``items``, a tree of members already resolved
    to leaves and placements, as one script, with no motion.

    For a version's tree of nodes, whose closure is built from the tree rather
    than from items, so there is no item to read a release or a step from.

    A leaf held by its key alone (a :class:`~cadless.closure.Stored` leaf, one
    solid of a recipe that builds several) is written as ``parts`` says it is
    built: the whole recipe run once for each set of params its parts share,
    and the solid at the part's place taken from it, moved back by where that
    build placed it, so it stands at its own origin as the store keeps it.
    Refused as :func:`flatten` refuses, its clock of ``seconds`` included, and for
    a stored leaf ``parts`` does not name: no recipe builds it alone, so no
    script can hold it.
    """
    parts = parts or {}
    if any(isinstance(item, Stored) and label not in parts for label, item in items.items()):
        raise FlattenRefused(
            "a member is one solid of a recipe that builds several, which no script builds alone"
        )
    if isinstance(items.get(root), Leaf):
        raise FlattenRefused("a tree that is one leaf is its own recipe, not a flattened script")
    clock = _Clock(seconds)
    try:
        # Each build once, as the script writes it, not once for each part
        # placed from it: a build's params are written once.
        builds = {(part.recipe, _params_key(part.params)): part for part in parts.values()}
        recipes = [Leaf(part.recipe, part.params) for part in builds.values()]
        _readable([*items.values(), *recipes])  # type: ignore[list-item]
        resolved = resolve(items, root, _identity(clock))
        whole = _parts_of(resolved.leaves, parts)
        leaves, ordinals = _leaves(whole, resolved.parts)
        code = _written(leaves, resolved.parts, clock)
    except ClosureRefused as refused:
        raise FlattenRefused(str(refused)) from None
    except _PastTheClock:
        raise FlattenRefused(_past_the_clock(clock.seconds)) from None
    return Flattened(
        code=code, params=_literal(leaves), leaves=tuple(leaves), parts=ordinals, motion=None
    )


def _params_key(params: Mapping[str, object]) -> tuple[tuple[str, str], ...]:
    """``params`` as one build's, before they are typed: what tells two builds
    apart in a first count, where two that are one once typed count twice."""
    return tuple(sorted((name, repr(value)) for name, value in params.items()))


def _parts_of(
    resolved: Sequence[ResolvedLeaf], parts: Mapping[str, PartOf]
) -> list[ResolvedLeaf | tuple[ResolvedLeaf, PartOf]]:
    """``resolved``, each stored leaf beside what builds it, its params typed as a
    leaf's are. Raises :class:`ClosureRefused` for params its recipe cannot take."""
    found: list[ResolvedLeaf | tuple[ResolvedLeaf, PartOf]] = []
    for leaf in resolved:
        if not leaf.stored:
            found.append(leaf)
            continue
        part = parts[leaf.label]
        try:
            literal = extract_params(part.recipe)
            types = dict(part.types) if part.types is not None else literal_types(literal)
            params = typed_params({**literal, **part.params}, types)
        except (ValueError, TypeError) as refused:
            raise ClosureRefused(f"the part {leaf.label!r} cannot be built: {refused}") from None
        if not _readable_place(part):
            raise ClosureRefused(f"where the part {leaf.label!r} is built cannot be read")
        found.append((ResolvedLeaf(leaf.key, leaf.label, part.recipe, params, types), part))
    return found


def _readable_place(part: PartOf) -> bool:
    """Whether ``part`` is placed at a place and by twelve finite numbers, an
    integer too large for a float among them not."""
    try:
        return (
            isinstance(part.place, int)
            and not isinstance(part.place, bool)
            and part.place >= 0
            and len(part.location) == 12
            and all(isinstance(v, (int, float)) and math.isfinite(v) for v in part.location)
        )
    except OverflowError:
        return False


class _PastTheClock(Exception):
    """A flatten has taken more seconds than it was given. Not a refusal itself,
    so nothing between here and the flatten takes it for one of its own."""


def _past_the_clock(seconds: float) -> str:
    return (
        f"it took more than {seconds:g} seconds to read its recipes, the most "
        "this script is written in: it needs fewer or smaller recipes"
    )


class _Clock:
    """The processor time one flatten has taken, from where it was started, against
    the ``seconds`` it is given: :data:`MOST_FLATTEN_SECONDS` unless told."""

    def __init__(self, seconds: float | None = None, spent: float = 0.0) -> None:
        self.started = time.thread_time() - spent
        self.seconds = MOST_FLATTEN_SECONDS if seconds is None else seconds

    def check(self) -> None:
        """Raise :class:`_PastTheClock` once the seconds given have gone."""
        if time.thread_time() - self.started >= self.seconds:
            raise _PastTheClock


def _identity(
    clock: _Clock | None = None,
) -> Callable[[str, Mapping[str, object], Mapping[str, str]], tuple[str, str]]:
    """What tells two leaves apart for the closure, for one call of :func:`flatten`.

    A recipe as a leaf key reads it, and its typed params: so two recipes that
    differ only in a comment are one leaf, as they are to the closure. Not a leaf
    key, which needs a toolchain to name, and nothing here stores or builds. Each
    recipe is read once, however many params it is placed with.
    """
    canonical: dict[str, bytes] = {}
    clock = clock or _Clock()

    def identity(recipe: str, params: Mapping[str, object], types: Mapping[str, str]):
        text = canonical.get(recipe)
        if text is None:
            clock.check()
            text = canonical[recipe] = canonical_recipe(recipe)
        return hashlib.sha256(text + b"\0" + canonical_params(params, types)).hexdigest(), ""

    return identity


def _solid(item: ItemV2) -> Flattened:
    recipe = item.body.recipe
    types = item.declared_types()
    params = typed_params({name: p.value for name, p in item.params.items()}, types)
    code = apply_param_overrides(recipe, params) if params else recipe
    _recipe_bounded(_size(code))
    _gated(code, f"the recipe of {item.id!r}")
    leaf = FlatLeaf(item.id, recipe, params, types, {name: name for name in params})
    return Flattened(code, dict(params), (leaf,), (0,), None)


def _gated(code: str, what: str) -> None:
    reasons = validate_recipe(code).reasons
    if reasons:
        raise FlattenRefused(f"{what} does not pass the recipe gate: " + "; ".join(reasons))


def _bounded(size: int) -> None:
    if size > MOST_SCRIPT_BYTES:
        raise FlattenRefused(
            f"the script would hold more than {MOST_SCRIPT_BYTES} bytes, the most a kit's "
            "script may"
        )


def _recipe_bounded(size: int) -> None:
    if size > MOST_CODE_BYTES:
        raise FlattenRefused(
            f"a recipe would hold more than {MOST_CODE_BYTES} bytes, the most one recipe may"
        )


def _size(text: str) -> int:
    return len(text.encode("utf-8", "surrogatepass"))


def _readable(closure: Iterable[Leaf | Members]) -> None:
    """Refuse ``closure`` for what it brings, before anything is resolved or read.

    Each recipe is held to ``MOST_CODE_BYTES``, so no one parse costs more than a
    step's; what no sharing takes out of a script -- the name and value of each
    param of each leaf, and the largest recipe -- to ``MOST_SCRIPT_BYTES``; and
    the distinct recipes together to :data:`MOST_RECIPE_BYTES`. Recipes are
    counted as written, comments and all, so each is a cap on what the recipes
    bring rather than a bound below the script."""
    recipes = set()
    params = 0
    for item in closure:
        if isinstance(item, Leaf):
            recipes.add(item.recipe)
            params += sum(_size(name) + _size(str(v)) for name, v in item.params.items())
    sizes = [_size(recipe) for recipe in recipes]
    _recipe_bounded(max(sizes, default=0))
    _bounded(params + max(sizes, default=0))
    if sum(sizes) > MOST_RECIPE_BYTES:
        raise FlattenRefused(
            f"its recipes hold more than {MOST_RECIPE_BYTES} bytes together, the most that "
            "are read to write one script"
        )


def _written(leaves: list[FlatLeaf], parts: Sequence[dict], clock: _Clock) -> str:
    """The script of ``leaves`` placing ``parts``, gated: as it always was where that
    is within :data:`WHOLE_WITHIN_BYTES`, and otherwise with what its recipes
    repeat written once.

    Counted before a line is written, and refused then where even its lines and
    its largest recipe are past the ceiling: sharing takes neither out. Each
    recipe is read and gated once, whichever way the script is written, and both
    ways where it is written twice. Raises :class:`FlattenRefused` for a script
    past ``MOST_SCRIPT_BYTES`` with what its recipes repeat written once."""
    prefix = _prefix({leaf.recipe for leaf in leaves})
    lines = _lines_size(leaves, parts, prefix)
    recipes = [_size(recipe) for recipe in {leaf.recipe for leaf in leaves}]
    _bounded(lines + max(recipes, default=0))
    whole = lines + sum(recipes) <= WHOLE_WITHIN_BYTES
    script = _Script(leaves, prefix, clock=clock)
    code = script.write(parts) if whole else None
    if code is None or _size(code) > WHOLE_WITHIN_BYTES:
        code = script.write(parts, share=True)
    _bounded(_size(code))
    # Before the script is parsed whole: what each recipe was read into is held
    # by the writer, and a parse holds far more than the text weighs.
    del script
    clock.check()
    _gated(code, "the script written")
    # Gating the whole script is the last of the work, and counted with the rest.
    clock.check()
    return code


#: What the script writes on a part's line, on a group's own lines and on a leaf's
#: call line, besides the depth a part or group is indented to, its names, its
#: numbers past their shortest and each use of the prefix: the least each takes.
_PART_LINE = 71
_GROUP_LINES = 49
_CALL_LINE = 39

#: How far each level of groups indents the lines inside it, and how many of a
#: group's own lines are indented at its depth.
_INDENT = 8
_GROUP_OWN_LINES = 5

#: How many times each line uses the prefix: a call, a part's line, a group's lines.
_PREFIX_IN_CALL = 4
_PREFIX_IN_PART = 2
_PREFIX_IN_GROUP = 1


def _lines_size(leaves: Sequence[FlatLeaf], parts: Sequence[dict], prefix: str) -> int:
    """A measure of the script of ``leaves`` placing ``parts`` apart from its recipes,
    taken before a line is written: every entry of the literal, and each call,
    part and group line at the least it takes -- its fixed text, its names, its
    indentation and the prefix as often as it is written there.

    With every recipe as written beside it, a cap on what the tree brings rather
    than a bound below the text: recipes are counted with their comments, and
    numbers at their shortest. What passes it can still be past the cap once the
    text is written and measured."""
    p = _size(prefix)
    size = 0
    for leaf in leaves:
        size += _CALL_LINE + _PREFIX_IN_CALL * p + _size(leaf.name)
        size += sum(_size(repr(k)) + _size(repr(leaf.params[n])) for n, k in leaf.keys.items())
    groups: set[tuple[int, ...]] = set()
    for part in parts:
        ids = tuple(part["group_ids"])
        indent = _INDENT * (1 + len(ids))
        size += _PART_LINE + _PREFIX_IN_PART * p + _size(part["name"]) + indent
        for depth in range(len(ids)):
            if ids[: depth + 1] not in groups:
                groups.add(ids[: depth + 1])
                own = _GROUP_OWN_LINES * _INDENT * (1 + depth)
                size += _GROUP_LINES + _PREFIX_IN_GROUP * p + _size(part["path"][depth]) + own
    return size


#: The most digits a prefix's count is read with: past any count of names a
#: recipe within the cap can hold.
_MOST_PREFIX_DIGITS = 9


def _prefix(recipes: Iterable[str]) -> str:
    """What every name the script binds starts with: ``_flat_``, or ``_flat<n>_`` for
    the least ``n`` from 1 that no name of ``recipes`` starts with.

    One pass over the names, and only digits are added, so a recipe cannot make
    the prefix -- written on every line -- any longer than its count of names."""
    taken: set[int] = set()
    for recipe in recipes:
        for name in _identifiers(ast.parse(recipe)):
            if not name.startswith("_flat"):
                continue
            rest = name[len("_flat") :]
            digits = rest[: len(rest) - len(rest.lstrip("0123456789"))]
            if rest[len(digits) : len(digits) + 1] != "_":
                continue
            if digits == "":
                taken.add(0)
            # Only a count no longer than the names could reach is read: a longer
            # run of digits blocks no prefix this could choose.
            elif len(digits) <= _MOST_PREFIX_DIGITS and not digits.startswith("0"):
                taken.add(int(digits))
    n = 0
    while n in taken:
        n += 1
    return "_flat_" if n == 0 else f"_flat{n}_"


def _leaves(
    resolved: Sequence[ResolvedLeaf | tuple[ResolvedLeaf, PartOf]], parts: Sequence[dict]
) -> tuple[list[FlatLeaf], tuple[int, ...]]:
    """Each distinct leaf, named by the first part it builds, and each part's leaf.

    A part of a recipe that builds several reads its params from the first part
    of its build -- the recipe with the same params -- which alone holds entries
    in the literal: the build runs once for all of them."""
    names: dict[int, str] = {}
    for part in parts:
        names.setdefault(part["solid"], PATH_SEPARATOR.join([*part["path"], part["name"]]))
    # Each recipe's literal read once, however many leaves it builds.
    orders: dict[str, list[str]] = {}
    builds: dict[tuple[str, bytes], int] = {}
    leaves = []
    for n, entry in enumerate(resolved):
        leaf, of = entry if isinstance(entry, tuple) else (entry, None)
        order = orders.get(leaf.recipe)
        if order is None:
            order = orders[leaf.recipe] = list(extract_params(leaf.recipe))
        keys = {name: f"{names[n]}{PARAM_SEPARATOR}{name}" for name in order}
        params = {name: leaf.params[name] for name in order}
        part = None
        if of is not None:
            build = (leaf.recipe, canonical_params(leaf.params, leaf.types))
            if build in builds:
                keys = {}
            else:
                builds[build] = len(builds)
            part = (builds[build], of.place, tuple(float(v) for v in of.location))
        leaves.append(FlatLeaf(names[n], leaf.recipe, params, dict(leaf.types), keys, part))
    # Leaf names are part paths, each a part's own, and hold no separator
    # unless a member name does; checked rather than taken on trust, since two
    # leaves reading one entry would build with one another's params. A
    # defence: no member name the closure takes holds either separator, so no
    # tree reaches it.
    if len({key for leaf in leaves for key in leaf.keys.values()}) != sum(
        len(leaf.keys) for leaf in leaves
    ):
        raise FlattenRefused("two leaves' params would share an entry of the script's literal")
    return leaves, tuple(part["solid"] for part in parts)


def _literal(leaves: Sequence[FlatLeaf]) -> dict[str, object]:
    """The script's params literal: each leaf's params, under the entries it reads them from."""
    return {key: leaf.params[name] for leaf in leaves for name, key in leaf.keys.items()}


# --- the script ---------------------------------------------------------------------


class _Script:
    """The script's text, from its leaves and the parts the closure places."""

    def __init__(
        self,
        leaves: list[FlatLeaf],
        prefix: str,
        *,
        share: bool = False,
        clock: _Clock | None = None,
    ):
        self.leaves = leaves
        self.share = share
        self.clock = clock or _Clock()
        # Each recipe once, numbered, and named by the first leaf built from it.
        self.number: dict[str, int] = {}
        first: dict[str, str] = {}
        for leaf in leaves:
            self.number.setdefault(leaf.recipe, len(self.number))
            first.setdefault(leaf.recipe, leaf.name)
        for recipe, leaf_name in first.items():
            self.clock.check()
            _gated(recipe, f"the recipe of {leaf_name!r}")
        # Every name the script binds starts with a prefix no recipe's name does,
        # so no recipe reads one of them in place of a name of its own.
        self.prefix = prefix
        self.argument = f"{prefix}params"
        # Each recipe read once, however often the script is written.
        self.bodies = []
        for recipe, name in first.items():
            self.clock.check()
            self.bodies.append(_body(recipe, self.argument, name))
        orders = {leaf.recipe: tuple(leaf.params) for leaf in leaves}
        self.names = [
            f"{prefix}names_{self.number[recipe]} = {_text(orders[recipe])}" for recipe in first
        ]

    def _build(self, leaf: FlatLeaf) -> str:
        """The call that runs ``leaf``'s recipe with the params it reads."""
        p, n = self.prefix, self.number[leaf.recipe]
        return f"{p}recipe_{n}({p}given({_text(leaf.name)}, {p}names_{n}))"

    def write(self, parts: Sequence[dict], *, share: bool | None = None) -> str:
        """The script's text. With ``share``, what several recipes repeat is written
        once: asked for only where the script would not fit with each recipe
        holding its own."""
        p = self.prefix
        share = self.share if share is None else share
        # A list of its own for each recipe where definitions are taken out of
        # it, so the recipes as read stay whole for the next writing.
        bodies = [list(body) for body in self.bodies] if share else self.bodies
        shared = _share(bodies, p, self.argument, self.clock) if share else []
        functions = [
            _function(body, f"{p}recipe_{number}", self.argument)
            for number, body in enumerate(bodies)
        ]
        # Each whole build a part is taken from, once, by the leaf holding its params.
        builds = [
            f"    {self._build(leaf)},"
            for leaf in self.leaves
            if leaf.part is not None and leaf.keys
        ]
        calls = []
        for leaf in self.leaves:
            if leaf.part is None:
                calls.append(f"    {p}one({self._build(leaf)}),")
                continue
            build, place, r = leaf.part
            origin, x_dir, z_dir = (r[3], r[7], r[11]), (r[0], r[4], r[8]), (r[2], r[6], r[10])
            calls.append(
                f"    {p}nth({p}builds[{build}], {place}, "
                f"{_text(origin)}, {_text(x_dir)}, {_text(z_dir)}),"
            )
        # Taken out of a whole build: the solid at its place, moved back by where
        # that build placed it, so it stands at its own origin as it was kept.
        nth = [
            f"def {p}nth(shape, place, origin, x_dir, z_dir):",
            "    solids = shape.solids()",
            "    if place >= len(solids):",
            "        raise ValueError('a recipe builds fewer solids than a part is taken from')",
            f"    at = {p}Location({p}Plane(origin=origin, x_dir=x_dir, z_dir=z_dir))",
            "    return at.inverse() * solids[place]",
            "",
            "",
            f"{p}builds = [",
            *builds,
            "]",
        ]
        # A part's colour, where its member gives one, as a node edit can: written
        # only then, so a script of parts with none reads as it always has.
        painted = any(part.get("color") is not None for part in parts)
        paint = [
            f"from build123d import Color as {p}Color",
        ]
        painter = [
            f"def {p}painted(part, rgba):",
            f"    part.color = {p}Color(*rgba)",
            "    return part",
            "",
            "",
        ]
        text = "\n".join(
            [
                *(paint if painted else []),
                f"from build123d import Compound as {p}Compound",
                f"from build123d import Location as {p}Location",
                f"from build123d import Plane as {p}Plane",
                "",
                f"{PARAMS_VARIABLE} = {_text(_literal(self.leaves))}",
                *self.names,
                "",
                *(f"\n{function}\n" for function in shared),
                *(f"\n{function}\n" for function in functions),
                "",
                f"def {p}given(leaf, names):",
                f"    return {{name: {PARAMS_VARIABLE}[leaf + {_text(PARAM_SEPARATOR)} + name]"
                " for name in names}",
                "",
                "",
                f"def {p}one(shape):",
                "    solids = shape.solids()",
                "    if len(solids) != 1:",
                "        raise ValueError('a leaf builds exactly one solid')",
                "    return solids[0]",
                "",
                "",
                f"def {p}part(solid, origin, x_dir, z_dir, name):",
                f"    plane = {p}Plane(origin=origin, x_dir=x_dir, z_dir=z_dir)",
                f"    part = {p}Location(plane) * solid",
                "    part.label = name",
                "    return part",
                "",
                "",
                *(painter if painted else []),
                *(nth if builds else []),
                f"{p}solids = [",
                *calls,
                "]",
                f"result = {p}Compound(",
                "    children=[",
                *self._children(_gather(list(enumerate(parts)), 0), parts, 2),
                "    ],",
                ")",
                "",
            ]
        )
        return text

    def _children(self, nodes: list, parts: Sequence[dict], depth: int) -> list[str]:
        p = self.prefix
        pad = "    " * depth
        lines = []
        for node in nodes:
            if node[0] == "part":
                part = parts[node[1]]
                r = part["location"]
                origin, x_dir, z_dir = (r[3], r[7], r[11]), (r[0], r[4], r[8]), (r[2], r[6], r[10])
                call = (
                    f"{p}part({p}solids[{part['solid']}], "
                    f"{_text(origin)}, {_text(x_dir)}, {_text(z_dir)}, {_text(part['name'])})"
                )
                if part.get("color") is not None:
                    rgba = tuple(float(c) for c in part["color"])
                    call = f"{p}painted({call}, {_text(rgba)})"
                lines.append(f"{pad}{call},")
                continue
            _, label, inner = node
            lines += [
                f"{pad}{p}Compound(",
                f"{pad}    children=[",
                *self._children(inner, parts, depth + 2),
                f"{pad}    ],",
                f"{pad}    label={_text(label)},",
                f"{pad}),",
            ]
        return lines


def _gather(parts: list[tuple[int, dict]], depth: int) -> list:
    """``parts`` from ``depth`` down: each a ``("part", ordinal)``, or a ``("group",
    label, members)`` for the parts that share a group at ``depth``, in order."""
    found: list = []
    start = 0
    while start < len(parts):
        ordinal, part = parts[start]
        if len(part["group_ids"]) == depth:
            found.append(("part", ordinal))
            start += 1
            continue
        group = part["group_ids"][depth]
        end = start
        while (
            end < len(parts)
            and len(parts[end][1]["group_ids"]) > depth
            and parts[end][1]["group_ids"][depth] == group
        ):
            end += 1
        found.append(("group", part["path"][depth], _gather(parts[start:end], depth + 1)))
        start = end
    return found


def _text(value: object) -> str:
    """``value``, a literal of numbers, strings, tuples and dicts, as Python source.

    A tuple of numbers is written as floats, a tuple of strings as strings.
    """
    if isinstance(value, dict):
        node: ast.expr = ast.Dict(
            keys=[ast.Constant(k) for k in value], values=[ast.Constant(v) for v in value.values()]
        )
    elif isinstance(value, tuple):
        node = ast.Tuple(
            elts=[ast.Constant(v if isinstance(v, str) else float(v) + 0.0) for v in value],
            ctx=ast.Load(),
        )
    else:
        node = ast.Constant(value)
    return ast.unparse(node)


# --- a recipe as a function -----------------------------------------------------------


def _body(recipe: str, argument: str, leaf_name: str) -> list[ast.stmt]:
    """``recipe``'s statements as the body of a function of its params, ``argument``.

    Its params literal goes, and every read of ``params`` reads ``argument``.
    Raises :class:`FlattenRefused` for a recipe that would build otherwise there.
    """
    module = ast.parse(recipe)
    used = _uses(module)
    body: list[ast.stmt] = []
    for statement in module.body:
        if _binds_params(statement):
            continue
        if _star_import(statement):
            names = sorted(used & set(_exports(statement.module)))
            if not names:
                continue
            statement = ast.ImportFrom(
                module=statement.module, names=[ast.alias(name=n) for n in names], level=0
            )
        body.append(statement)
    refusal = (
        _yields(body)
        or _only_in_a_function(body)
        or _star_in_a_block(body)
        or _shadows_the_runtime(body, used)
        or _changes_an_import(body)
    )
    if refusal is not None:
        raise FlattenRefused(f"the recipe of {leaf_name!r} {refusal}, so it cannot be one leaf")
    for node in ast.walk(ast.Module(body=body, type_ignores=[])):
        if isinstance(node, ast.Name) and node.id == PARAMS_VARIABLE:
            node.id = argument
    return body


def _function(body: list[ast.stmt], name: str, argument: str) -> str:
    """``body`` as the function ``name`` of its params, ``argument``, returning its ``result``."""
    function = ast.parse(f"def {name}({argument}):\n    return result\n").body[0]
    function.body[:0] = body
    return ast.unparse(ast.fix_missing_locations(function))


# --- what several recipes repeat, written once ------------------------------------------


#: What a definition takes in its recipe's function besides its own text: the
#: indent of each of its lines, and the line end after its last.
_DEFINITION_INDENT = 4
_DEFINITION_END = 1

#: The blank lines a shared function is set off by in the script.
_SHARED_SPACING = 3


def _share(
    bodies: Sequence[list[ast.stmt]], prefix: str, argument: str, clock: _Clock | None = None
) -> list[str]:
    """Write once each function two or more of ``bodies`` define alike, and have each
    call it where its definition stood; the functions written, in the order met.

    A definition is one to share where :func:`_sharable` says a recipe's is, and
    two are alike where their text is, comments and layout gone, and they take
    the same names of their recipes' own. Each is written as a function of
    those names that defines it and returns it, so a recipe calling it gets a
    function object of its own made from its own values, as its definition
    made one. Left where it stands: a definition whose sharing would write
    more than it saves.
    """
    found = [_sharable(body, argument, clock) for body in bodies]
    holders: dict[tuple[str, tuple[str, ...]], int] = {}
    for definitions in found:
        for _, text, takes in definitions:
            holders[text, takes] = holders.get((text, takes), 0) + 1
    written: dict[tuple[str, tuple[str, ...]], str] = {}
    shared = []
    for body, definitions in zip(bodies, found, strict=True):
        for index, text, takes in definitions:
            name = written.get((text, takes))
            if name is None:
                if holders[text, takes] < 2:
                    continue
                name = f"{prefix}shared_{len(shared)}"
                made = ast.parse(f"def {name}({', '.join(takes)}):\n    return x\n").body[0]
                made.body[0].value.id = body[index].name
                made.body.insert(0, body[index])
                once = ast.unparse(ast.fix_missing_locations(made))
                call = f"    {body[index].name} = {name}({', '.join(takes)})\n"
                held = text.count("\n") + 1
                each = _size(text) + _DEFINITION_INDENT * held + _DEFINITION_END
                if _size(once) + _SHARED_SPACING + holders[text, takes] * _size(call) >= (
                    holders[text, takes] * each
                ):
                    holders[text, takes] = 0
                    continue
                written[text, takes] = name
                shared.append(once)
            call = f"{body[index].name} = {name}({', '.join(takes)})"
            body[index] = ast.parse(call).body[0]
    return shared


def _sharable(
    body: list[ast.stmt], argument: str, clock: _Clock | None = None
) -> list[tuple[int, str, tuple[str, ...]]]:
    """Each top-level function of ``body`` that builds alike written elsewhere: where it
    stands, its text, and the names of the recipe's own it reads, in order.

    Inside the recipe's function a definition reads the recipe's names as they
    are when it is called; written elsewhere it is handed them as they are where
    it is defined. The two are one where each such name is bound once in the
    recipe, before the definition, by a statement that binds it whatever
    happens -- an import, a definition, a plain assignment -- and never again:
    it then holds one value from the definition on. ``argument``, the recipe's
    params, is such a name where the recipe never binds it again. A name the
    recipe never binds is the runtime's or nobody's, found when the function is
    called wherever it was defined, and is not handed on. The definition's own
    name must be bound by it alone, since it finds itself by that name; and it
    must bind nothing else, since a name bound by a ``:=`` in its defaults or its
    decorators would be bound where it is written, and not in its recipe.

    Each statement is read for what it always binds once, however many
    definitions read a name of it.

    None of a recipe holding ``global`` or ``nonlocal``: the gate refuses one,
    and nothing here reasons about a name bound from another scope.
    """
    if any(
        isinstance(node, (ast.Global, ast.Nonlocal))
        for node in ast.walk(ast.Module(body=body, type_ignores=[]))
    ):
        return []
    binders: dict[str, list[int]] = {}
    for index, statement in enumerate(body):
        for name in _bound([statement]):
            binders.setdefault(name, []).append(index)
    clock = clock or _Clock()
    always: dict[int, frozenset[str]] = {}
    found = []
    for index, statement in enumerate(body):
        if not isinstance(statement, ast.FunctionDef) or getattr(statement, "type_params", None):
            continue
        if binders.get(statement.name) != [index] or _binds_outside_its_body(statement):
            continue
        clock.check()
        if _scope_work(statement) > MOST_SCOPE_WORK:
            continue
        text = ast.unparse(statement)
        reads = _reads_from_outside(text)
        if reads is None:
            continue
        takes = []
        for name in sorted(reads - {statement.name}):
            where = binders.get(name)
            if where is None:
                if name == argument:
                    takes.append(name)
                continue
            if len(where) != 1 or where[0] >= index:
                break
            if where[0] not in always:
                always[where[0]] = _always_bound(body[where[0]])
            if name not in always[where[0]]:
                break
            takes.append(name)
        else:
            found.append((index, text, tuple(takes)))
    return found


def _always_bound(statement: ast.stmt) -> frozenset[str]:
    """The names ``statement`` has bound once it has run, whatever happened in it.

    An import's names, a definition's own name, and the names a plain assignment
    assigns to: its targets, and those inside a tuple, a list or a star of them.
    Nothing reached through a subscript or an attribute, and nothing a ``:=``
    binds anywhere in the statement -- in a default, a decorator, an index --
    which is bound only where that expression runs.
    """
    if isinstance(statement, (ast.Import, ast.ImportFrom)):
        return frozenset(a.asname or a.name.partition(".")[0] for a in statement.names)
    if isinstance(statement, ast.FunctionDef):
        return frozenset({statement.name})
    if isinstance(statement, ast.Assign):
        ahead = list(statement.targets)
    elif isinstance(statement, ast.AnnAssign) and statement.value is not None:
        ahead = [statement.target]
    else:
        return frozenset()
    names = set()
    while ahead:
        target = ahead.pop()
        if isinstance(target, ast.Name):
            names.add(target.id)
        elif isinstance(target, (ast.Tuple, ast.List)):
            ahead.extend(target.elts)
        elif isinstance(target, ast.Starred):
            ahead.append(target.value)
    return frozenset(names)


def _binds_outside_its_body(definition: ast.FunctionDef) -> bool:
    """Whether ``definition`` binds a name where it stands besides its own: by a
    ``:=`` in a decorator or a default, each run where it is defined. One in an
    annotation is looked for too, though no function may hold a definition with
    one, so the script of such a recipe is refused once written."""
    return any(
        isinstance(node, ast.NamedExpr)
        for part in (*definition.decorator_list, definition.args, definition.returns)
        if part is not None
        for node in ast.walk(part)
    )


#: The most scopes times names one definition is read for sharing with. Python's
#: symbol table looks each name of a scope up in every scope under it, in one
#: stretch nothing interrupts; a definition past this stays where it stands,
#: which is always what its recipe wrote.
MOST_SCOPE_WORK = 250_000

_SCOPES = (
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.ClassDef,
    ast.Lambda,
    ast.ListComp,
    ast.SetComp,
    ast.DictComp,
    ast.GeneratorExp,
)


def _scope_work(definition: ast.FunctionDef) -> int:
    """A bound on what reading ``definition``'s symbol table takes: the scopes it
    holds, itself among them, times the names written anywhere in it."""
    scopes = 0
    names: set[str] = set()
    for node in ast.walk(definition):
        if isinstance(node, _SCOPES):
            scopes += 1
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.arg):
            names.add(node.arg)
        elif isinstance(node, ast.alias):
            names.update((node.name, node.asname or ""))
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            names.update(node.names)
        else:
            for field in ("name", "rest"):
                named = getattr(node, field, None)
                if isinstance(named, str):
                    names.add(named)
    return scopes * len(names)


def _reads_from_outside(definition: str) -> set[str] | None:
    """Every name the function ``definition`` writes reads from outside itself: in its
    defaults, decorators and annotations, and in its body and every scope under
    it, as Python's own symbol table resolves them. ``None`` where that cannot
    be told: a class under it, or text the table cannot be made of."""
    try:
        table = symtable.symtable(definition, "<recipe>", "exec")
    except (SyntaxError, ValueError, RecursionError):
        return None
    names = {symbol.get_name() for symbol in table.get_symbols() if symbol.is_referenced()}
    ahead = list(table.get_children())
    while ahead:
        scope = ahead.pop()
        if scope.get_type() == "class":
            return None
        names.update(symbol.get_name() for symbol in scope.get_symbols() if symbol.is_global())
        ahead.extend(scope.get_children())
    return names


#: The runtime's names as :func:`runtime_names` gives them, where this process was
#: handed them rather than left to load the runtime, which loads the kernel.
_handed: Mapping[str, Any] | None = None

#: What stands for an export every leaf shares and one that none can change,
#: where the names were handed over and the exports themselves are not here.
_SHARED: object = {}
_FIXED: object = object()


def runtime_names() -> dict[str, Any]:
    """What a flatten reads of the script runtime, as plain values: every name a
    script is handed (``names``), and for each module one may import, what it
    exports by name and whether that is an object every leaf would share
    (``exports``). Loads the runtime, and the kernel with it."""
    from cadless.script_runtime import script_globals  # noqa: PLC0415 - imports the kernel

    namespace = script_globals()
    importing = namespace["__builtins__"]["__import__"]
    exports: dict[str, dict[str, bool]] = {}
    for module in sorted(ALLOWED_IMPORT_MODULES):
        view = importing(module)
        exports[module] = {
            name: isinstance(getattr(view, name), _MUTABLE) for name in sorted(view.__all__)
        }
    return {
        "names": sorted(set(namespace) | set(namespace["__builtins__"])),
        "exports": exports,
    }


def hand_runtime_names(names: Mapping[str, Any]) -> None:
    """Have this process flatten on ``names``, as :func:`runtime_names` gave them
    in a process that loaded the runtime, in place of loading it here.

    For a process that only writes scripts: the kernel is seconds to load and
    hundreds of megabytes to hold, and a flatten reads its names, no more.
    """
    global _handed  # noqa: PLW0603 - set once, as the process starts
    _handed = names
    _exports.cache_clear()
    _runtime_names.cache_clear()


@functools.cache
def _exports(module: str | None) -> dict[str, object]:
    """What a script importing ``module`` is handed, by name: none for a module it is not."""
    if _handed is not None:
        shared = _handed["exports"].get(module or "", {})
        return {name: _SHARED if mutable else _FIXED for name, mutable in shared.items()}
    # The runtime's own import, so a written-out ``*`` names what the ``*`` would
    # have bound, no more. Imported here: the runtime imports the kernel.
    from cadless.script_runtime import script_globals  # noqa: PLC0415

    try:
        view = script_globals()["__builtins__"]["__import__"](module or "")
    except ImportError:
        return {}
    return {name: getattr(view, name) for name in view.__all__}


def _identifiers(module: ast.Module) -> Iterator[str]:
    """Every name ``module`` reads or binds, in any scope: a ``match`` capture aside,
    which the gate refuses."""
    for node in ast.walk(module):
        if isinstance(node, ast.Name):
            yield node.id
        elif isinstance(node, ast.arg):
            yield node.arg
        elif isinstance(
            node,
            (
                ast.FunctionDef,
                ast.AsyncFunctionDef,
                ast.ClassDef,
                ast.TypeVar,
                ast.ParamSpec,
                ast.TypeVarTuple,
            ),
        ):
            yield node.name
        elif isinstance(node, ast.alias):
            yield node.asname or node.name.partition(".")[0]
        elif isinstance(node, ast.ExceptHandler) and node.name:
            yield node.name


def _star_import(statement: ast.stmt) -> bool:
    return isinstance(statement, ast.ImportFrom) and any(a.name == "*" for a in statement.names)


def _binds_params(statement: ast.stmt) -> bool:
    return isinstance(statement, ast.Assign) and any(
        isinstance(target, ast.Name) and target.id == PARAMS_VARIABLE
        for target in statement.targets
    )


def _yields(body: list[ast.stmt]) -> str | None:
    """Why ``body`` cannot be one leaf among others: a ``yield`` or ``yield from``
    anywhere in it, in a function or a lambda it defines too."""
    for node in ast.walk(ast.Module(body=body, type_ignores=[])):
        for kind, word in _YIELDS.items():
            if isinstance(node, kind):
                return f"holds a {word}, which could hold a build open for the leaves after it"
    return None


def _only_in_a_function(body: list[ast.stmt]) -> str | None:
    """Why ``body`` cannot be a function's: a ``return``, ``yield`` or ``await`` of its own."""
    stack: list[ast.AST] = list(body)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            continue
        for kind, word in _ONLY_IN_A_FUNCTION.items():
            if isinstance(node, kind):
                return f"holds a {word} outside a function"
        stack.extend(ast.iter_child_nodes(node))
    return None


def _star_in_a_block(body: list[ast.stmt]) -> str | None:
    """Why ``body`` cannot be a function's: a ``*`` imported inside a block of its own.

    One at the top level is written out where it stands; inside an ``if`` or a
    loop, it is one a function may not hold.
    """
    for node in ast.walk(ast.Module(body=body, type_ignores=[])):
        if isinstance(node, ast.ImportFrom) and _star_import(node):
            return "imports * inside a block"
    return None


def _shadows_the_runtime(body: list[ast.stmt], used: set[str]) -> str | None:
    """Why ``body`` uses a name otherwise inside a function than alone, or ``None``.

    Each import keeps its place, so the only names a use finds otherwise in a
    function are the ones the runtime hands every script: a builtin, or a
    helper of its own. Used before the recipe binds it, such a name finds the
    runtime's at the top level and nothing in a function, where binding it
    anywhere makes it the function's own. So a recipe that binds one and uses it
    is refused unless :class:`_Bindings` shows every use comes after it is bound
    for good.
    """
    binds = [_bound([statement]) for statement in body]
    names = set().union(*binds) & _runtime_names() & used
    if not names:
        return None
    read = _Bindings(body, binds, names)
    for name in sorted(names):
        if not read.bound_before_use(name):
            return f"binds {name!r}, which the runtime provides, where a use may come first"
    return None


class _Bindings:
    """Where ``body`` binds and uses each of ``names``, read once for all of them:
    the recipe is walked a fixed number of times, however many names it binds."""

    def __init__(self, body: list[ast.stmt], binds: Sequence[set[str]], names: set[str]):
        self.body = body
        # The first top-level statement binding each name, and the first using it
        # of those before the last such statement.
        self.first: dict[str, int] = {}
        for index, bound in enumerate(binds):
            for name in bound & names:
                self.first.setdefault(name, index)
        self.used_first: dict[str, int] = {}
        for index, statement in enumerate(body[: max(self.first.values())]):
            for name in _uses(statement) & names:
                self.used_first.setdefault(name, index)
        self.unbound: set[str] = set()
        self.uses: dict[str, list[ast.AST]] = {name: [] for name in names}
        for node in ast.walk(ast.Module(body=body, type_ignores=[])):
            if isinstance(node, ast.Name) and node.id in names:
                if isinstance(node.ctx, ast.Del):
                    self.unbound.add(node.id)
                if isinstance(node.ctx, (ast.Load, ast.Del)):
                    self.uses[node.id].append(node)
            elif isinstance(node, ast.ExceptHandler) and node.name in names:
                self.unbound.add(node.name)
            elif (
                isinstance(node, ast.AugAssign)
                and isinstance(node.target, ast.Name)
                and node.target.id in names
            ):
                self.uses[node.target.id].append(node)
        self._assigned: dict[int, tuple[set[str], set[str], frozenset[str]]] = {}
        self._inside: dict[int, set[int]] = {}

    def bound_before_use(self, name: str) -> bool:
        """Whether every use of ``name`` comes once it is bound, and it stays so.

        It does when nothing unbinds it -- no ``del``, no ``except ... as`` -- and
        nothing uses it before the first top-level statement that binds it (a
        function counts as using what it uses where it is defined), and that
        statement either binds it whatever happens -- an import, or an assignment
        whose value does not touch it -- or is a ``for`` binding it whose body holds
        every use of it. Anything else -- a binding inside an ``if`` or a ``try``,
        one by a ``:=`` that may not run, an annotation alone -- cannot be told from
        the text to come first.
        """
        if name in self.unbound:
            return False
        first = self.first[name]
        if self.used_first.get(name, first) < first:
            return False
        statement = self.body[first]
        if isinstance(statement, (ast.Import, ast.ImportFrom)):
            return True
        if isinstance(statement, (ast.Assign, ast.AnnAssign)) and statement.value is not None:
            touched, read_in_targets, bound = self._assignment(first)
            # Assigned to, or bound by a ``:=`` its targets always run: not by
            # one that runs or not as the expression around it goes.
            return name not in touched and name not in read_in_targets and name in bound
        if isinstance(statement, ast.For):
            # A use in what it loops over is not in its body, so it is refused here too.
            if first not in self._inside:
                self._inside[first] = {id(n) for part in statement.body for n in ast.walk(part)}
            return all(id(n) in self._inside[first] for n in self.uses[name])
        return False

    def _assignment(self, index: int) -> tuple[set[str], set[str], frozenset[str]]:
        """Of the assignment at ``index``: every name its value holds, every name its
        targets read, and the names it has bound once it has run."""
        if index not in self._assigned:
            statement = self.body[index]
            targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
            touched = {n.id for n in ast.walk(statement.value) if isinstance(n, ast.Name)}
            read_in_targets = {
                n.id
                for target in targets
                for n in ast.walk(target)
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
            }
            bound = _always_bound(statement) | _bound_in_passing(targets)
            self._assigned[index] = touched, read_in_targets, bound
        return self._assigned[index]


#: The expressions that run every expression written directly under them, each
#: time they run themselves: no ``and``, ``or``, conditional, chained comparison,
#: comprehension or ``lambda``, each of which may leave one out.
_RUNS_ALL_OF_ITSELF = (
    ast.Subscript,
    ast.Attribute,
    ast.Tuple,
    ast.List,
    ast.Set,
    ast.Dict,
    ast.Starred,
    ast.Slice,
    ast.Call,
    ast.keyword,
    ast.BinOp,
    ast.UnaryOp,
    ast.NamedExpr,
    ast.JoinedStr,
    ast.FormattedValue,
)


def _bound_in_passing(targets: Sequence[ast.expr]) -> frozenset[str]:
    """The names a ``:=`` inside ``targets`` binds whenever they are assigned to: one
    in an index or under an attribute, reached only through expressions that
    run all of themselves."""
    names = set()
    ahead: list[ast.AST] = list(targets)
    while ahead:
        node = ahead.pop()
        if not isinstance(node, _RUNS_ALL_OF_ITSELF):
            continue
        if isinstance(node, ast.NamedExpr):
            names.add(node.target.id)
            ahead.append(node.value)
        else:
            ahead.extend(ast.iter_child_nodes(node))
    return frozenset(names)


def _uses(node: ast.AST) -> set[str]:
    """Every name ``node`` uses: each it reads, augments or deletes, anywhere under it."""
    found = set()
    for found_node in ast.walk(node):
        if isinstance(found_node, ast.Name) and isinstance(found_node.ctx, (ast.Load, ast.Del)):
            found.add(found_node.id)
        elif isinstance(found_node, ast.AugAssign) and isinstance(found_node.target, ast.Name):
            found.add(found_node.target.id)
    return found


@functools.cache
def _runtime_names() -> frozenset[str]:
    """The names every script is handed: its builtins and the runtime's helpers."""
    if _handed is not None:
        return frozenset(_handed["names"])
    from cadless.script_runtime import script_globals  # noqa: PLC0415 - imports the kernel

    namespace = script_globals()
    return frozenset(namespace) | frozenset(namespace["__builtins__"])


def _bound(body: list[ast.stmt]) -> set[str]:
    """Every name ``body`` binds in its own scope: by assignment, by a ``for``, ``with``
    or ``except`` target, by a ``def``, an import or a match, or by ``:=`` -- not inside a
    function it defines, nor a comprehension's own targets."""
    found: set[str] = set()
    stack: list[ast.AST] = list(body)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            found.add(node.name)
            stack += node.decorator_list
            if not isinstance(node, ast.ClassDef):
                stack += [*node.args.defaults, *(d for d in node.args.kw_defaults if d)]
            continue
        if isinstance(node, ast.Lambda):
            stack += [*node.args.defaults, *(d for d in node.args.kw_defaults if d)]
            continue
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            found.update(
                n.target.id
                for n in ast.walk(node)
                if isinstance(n, ast.NamedExpr) and isinstance(n.target, ast.Name)
            )
            stack.append(node.generators[0].iter)
            continue
        if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
            found.add(node.id)
        elif isinstance(node, ast.alias):
            found.add(node.asname or node.name.partition(".")[0])
        elif isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and node.name:
            found.add(node.name)
        elif isinstance(node, ast.MatchMapping) and node.rest:
            found.add(node.rest)
        stack.extend(ast.iter_child_nodes(node))
    return found


def _changes_an_import(body: list[ast.stmt]) -> str | None:
    """Why ``body`` could change what it imports for whatever runs beside it, or ``None``.

    It writes into, deletes from or augments anything an imported name reaches,
    deletes an imported name, uses an imported mutable value other than by
    reading an entry of it, or uses an imported module other than by reading an
    attribute of it: a module bound to a name of the recipe's own, or handed on,
    would take everything reached through it past this check.

    By name, so not complete: a value reached through an attribute of an import
    and kept under a name of the recipe's own is not followed. Nor are scopes, so
    it also refuses some recipes that change nothing: a name an ``import`` binds
    to a module is taken for that module wherever it is used, even as a
    function's own parameter or once a later import binds it again --
    ``import math`` with ``def f(math): return math + 1``, or ``import copy`` with
    ``from copy import copy``. What stands behind
    it is the runtime's own check, which refuses a script that changed a class
    build123d hands it, or a table such a class holds.
    """
    module = ast.Module(body=body, type_ignores=[])
    imported: dict[str, object] = {}
    modules: dict[str, str] = {}
    for node in ast.walk(module):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                imported[alias.asname or alias.name] = _exports(node.module).get(alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                bound = alias.asname or alias.name.partition(".")[0]
                imported[bound] = None
                modules[bound] = alias.name
    parents = {child: node for node in ast.walk(module) for child in ast.iter_child_nodes(node)}
    for node in ast.walk(module):
        if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
            if node.target.id in imported:
                return f"augments {node.target.id!r}, which it imports"
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Del) and node.id in imported:
            return f"deletes {node.id!r}, which it imports"
        if isinstance(node, (ast.Subscript, ast.Attribute)) and not isinstance(node.ctx, ast.Load):
            root = node
            while isinstance(root, (ast.Subscript, ast.Attribute)):
                root = root.value
            if isinstance(root, ast.Name) and root.id in imported:
                return f"writes into {root.id!r}, which it imports"
        if isinstance(node, ast.Name) and node.id in modules and isinstance(node.ctx, ast.Load):
            parent = parents.get(node)
            # A name under an attribute is always the value it is read from.
            if not isinstance(parent, ast.Attribute):
                return f"uses the module {node.id!r} other than to read an attribute of it"
        mutable = None
        if isinstance(node, ast.Name) and isinstance(_value(node, imported), _MUTABLE):
            mutable = node.id
        elif (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id in modules
            and isinstance(_exports(modules[node.value.id]).get(node.attr), _MUTABLE)
        ):
            mutable = f"{node.value.id}.{node.attr}"
        if mutable is not None:
            parent = parents.get(node)
            # A write into the entry returned above, so this is a read.
            read_entry = isinstance(parent, ast.Subscript) and parent.value is node
            if not read_entry:
                return f"uses {mutable!r}, which every leaf shares, other than to read an entry"
    return None


def _value(node: ast.Name, imported: Mapping[str, object]) -> object:
    return imported.get(node.id) if isinstance(node.ctx, ast.Load) else None


# --- the motion ---------------------------------------------------------------------

#: Where the world's frame is: no move and no turn.
_ORIGIN = (HERE[:3], HERE[3:])


def _motion(items: Mapping[str, ItemV2], root: str, parts: Sequence[dict]) -> dict | None:
    """The motion v1 of the parts, or ``None`` where no part has a heading."""
    chains = list(_chains(items, root, _ORIGIN, ()))
    if [[name for name, _, _ in chain] for chain in chains] != [
        [*p["path"], p["name"]] for p in parts
    ]:
        # Walked as the closure walks a tree, so a difference is a fault here: a
        # defence no tree reaches.
        raise FlattenRefused("the item's leaves are not the closure's parts")
    releases = [_heading(chain) for chain in chains]
    if not any(releases):
        return None
    runs = _runs(items[root], [chain[0] for chain in chains])
    order = [ordinal for run in runs for ordinal in run] if runs else list(range(len(chains)))
    try:
        flat = require_motion(
            motion_payload(order, releases, steps=runs or None), range(len(chains))
        )
        chapters = _chapters(items, root, chains)
        if not chapters:
            return flat
        return require_chapters(
            {
                **flat,
                "motion": CHAPTERED,
                "chapters": chapters,
                "items": _records(items, root),
            },
            range(len(chains)),
        )
    except ValueError as refused:
        raise FlattenRefused(f"the item's motion would not play: {refused}") from None


def _chapters(items: Mapping[str, ItemV2], root: str, chains: Sequence) -> list[dict]:
    """Each distinct sub-assembly placed whole, once, then the root; none where the
    tree places no sub-assembly whole, and is played flat alone.

    A sub-assembly's chapter shows its first whole copy, a deeper one before the
    one holding it, siblings in the order they come. An opened member is
    restated by its parent's steps, and has no chapter of its own; nor has one
    of a single part, which has nothing to take apart, nor one none of whose
    members comes off along anything.
    """
    copies: dict[tuple[str, ...], tuple[Placement, int, list[int]]] = {}
    for ordinal, chain in enumerate(chains):
        for depth, (_, placed, _) in enumerate(chain[:-1]):
            path = tuple(link[0] for link in chain[: depth + 1])
            copies.setdefault(path, (placed, depth, []))[2].append(ordinal)
    counts: dict[str, int] = {}
    for placed, _, _ in copies.values():
        counts[placed.ref.key] = counts.get(placed.ref.key, 0) + 1
    first: dict[str, tuple[Placement, int, list[int]]] = {}
    for placed, depth, leaves in copies.values():
        if placed.use == "unit" and len(leaves) > 1 and placed.ref.key not in first:
            first[placed.ref.key] = (placed, depth, leaves)
    if not first:
        return []
    chapters = []
    # A copy's leaves run unbroken, so the one ending first comes first, and of two
    # ending on one leaf the deeper, which the other holds.
    ahead = sorted(first.items(), key=lambda kept: (kept[1][2][-1], -kept[1][1]))
    for key, (placed, depth, leaves) in ahead:
        below = [chains[ordinal][depth + 1 :] for ordinal in leaves]
        motion = _played(items[key], below)
        if motion is not None:
            chapters.append(
                {
                    "item": key,
                    "name": _shown(items[key].name, placed.name),
                    "count": counts[key],
                    "parts": leaves,
                    "motion": motion,
                }
            )
    whole = _played(items[root], list(chains))
    if not chapters or whole is None:
        return []
    everything = list(range(len(chains)))
    return [
        *chapters,
        {
            "item": root,
            "name": _shown(items[root].name, _WHOLE_NAME),
            "count": 1,
            "parts": everything,
            "motion": whole,
        },
    ]


#: What the whole is called where its item's name shows nothing.
_WHOLE_NAME = "assembly"


def _shown(name: str, otherwise: str) -> str:
    """``name``, where it is one a name may be; ``otherwise`` where it shows nothing or
    runs past a name. An item's name is the author's, checked nowhere else."""
    return name if len(name) <= NAME_MAX and readable(name) else otherwise


def _played(item: ItemV2, chains: Sequence[Sequence]) -> dict | None:
    """The version-1 motion of ``item`` over the leaves ``chains`` lead to, each from
    ``item``'s member down, numbered from 0; ``None`` where none comes off.

    Every leaf a member placed whole holds goes out as far as the furthest of
    them, so the member comes off as one: the same heading and the same
    stretch for all of it.
    """
    releases = [_heading(chain) for chain in chains]
    if not any(releases):
        return None
    runs = _runs(item, [chain[0] for chain in chains])
    order = [ordinal for run in runs for ordinal in run] if runs else list(range(len(chains)))
    motion = motion_payload(order, releases, steps=runs or None)
    groups: dict[tuple[str, ...], list[int]] = {}
    for ordinal, chain in enumerate(chains):
        unit = next((depth for depth, link in enumerate(chain[:-1]) if link[1].use == "unit"), None)
        held = tuple(link[0] for link in chain[: unit + 1]) if unit is not None else (ordinal,)
        groups.setdefault(held, []).append(ordinal)
    stretch = list(motion["stretch"])
    for members in groups.values():
        furthest = max(stretch[member] for member in members)
        for member in members:
            stretch[member] = furthest
    motion["stretch"] = stretch
    return motion


def _records(items: Mapping[str, ItemV2], root: str) -> dict[str, dict]:
    """Each distinct assembly item under ``root``, by key, as its own version-2 record:
    its members by slot, a copy of a pattern each, in its own frame."""
    records: dict[str, dict] = {}
    ahead = [root]
    while ahead:
        key = ahead.pop()
        item = items[key]
        if key in records or isinstance(item.body, SolidBody):
            continue
        slots = [
            (copy, placed)
            for placed in item.body.members
            for copy in (placed.copy_names() if placed.pattern is not None else [placed.name])
        ]
        taken: set[int] = set()
        runs = []
        for step in item.body.steps:
            named = set(step.members)
            run = [
                slot
                for slot, (copy, placed) in enumerate(slots)
                if slot not in taken and (copy in named or placed.name in named)
            ]
            taken.update(run)
            if run:
                runs.append(run)
        rest = [slot for slot in range(len(slots)) if slot not in taken]
        if rest:
            runs.append(rest)
        records[key] = {
            "motion": CHAPTERED,
            "item": key,
            "order": [slot for run in runs for slot in run],
            "releases": [list(placed.release or ()) for _, placed in slots],
            "steps": runs,
            "use": [placed.use for _, placed in slots],
            "text": [step.instruction for step in item.body.steps],
        }
        ahead.extend(placed.ref.key for placed in item.body.members)
    return records


def _heading(chain: Sequence[tuple[str, Placement, tuple]]) -> list[float]:
    """The heading a part comes off along, in the world; ``[]`` for none.

    A placement put on whole carries everything under it, so the outermost such
    placement on the path is the one whose release counts; where every placement
    is opened, the nearest release stated.
    """
    unit = next((link for link in chain if link[1].use == "unit"), None)
    if unit is not None:
        source = unit if unit[1].release is not None else None
    else:
        source = next((link for link in reversed(chain) if link[1].release is not None), None)
    if source is None:
        return []
    _, placed, turn = source
    rows = turn_rows(turn)
    heading = [math.fsum(row[i] * placed.release[i] for i in range(3)) for row in rows]
    return heading if math.sqrt(math.fsum(v * v for v in heading)) > HEADING_EPSILON else []


def _chains(items, key, world, above) -> Iterator[tuple]:
    """For each leaf under ``key``, in the closure's order: each placement down to it,
    as (the name it places, the placement, the world turn of the item holding it)."""
    for placed in items[key].body.members:
        if placed.pattern is not None:
            copies = zip(placed.copy_names(), placed.pattern, strict=True)
        else:
            copies = [(placed.name, placed.at if placed.at is not None else HERE)]
        child = items[placed.ref.key]
        for name, pose in copies:
            chain = (*above, (name, placed, world[1]))
            if isinstance(child.body, SolidBody):
                yield chain
            else:
                yield from _chains(items, child.key, composed(world, tuple(pose)), chain)


def _runs(root: ItemV2, heads: list[tuple[str, Placement, tuple]]) -> list[list[int]]:
    """The root's steps as runs of ordinals, then a run of every part they name none of;
    none where the root has no steps that name a part."""
    taken: set[int] = set()
    runs = []
    for step in root.body.steps:
        named = set(step.members)
        run = [
            ordinal
            for ordinal, (name, placed, _) in enumerate(heads)
            if ordinal not in taken and (name in named or placed.name in named)
        ]
        if run:
            taken.update(run)
            runs.append(run)
    if not runs:
        return []
    rest = [ordinal for ordinal in range(len(heads)) if ordinal not in taken]
    return [*runs, rest] if rest else runs
