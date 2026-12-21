"""A closure of items, built by key: each leaf read from the solid store or built on the worker.

A closure names its items by labels of its own: each is a :class:`Leaf`, a
recipe and the params it is built with, or :class:`Members`, placing others by
label. No label is ever taken for a key. Every leaf is keyed here, by the engine
(ADR-0011 rule 2); the store is read here, since the worker mounts only staging
(rule 1); and a leaf the store does not hold is built on the worker, in a child
of its own, and stored as the worker measured it (rule 3).

The closure is sent flattened, as a kit is: each distinct leaf once, and one
part for each place a leaf is put, at the world placement the poses down the
tree compose to, under the members it sits in. A leaf placed twice is built
once.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import math
import os
import re
import shutil
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path

from cadless.artifact_kinds import SOLID_FILE, earlier_leaf, leaf_file
from cadless.assembly_tree import FARTHEST, MAX_DEPTH, MAX_PARTS, NAME_MAX, readable
from cadless.config import Settings, settings
from cadless.item_key import ItemKeyError, canonical_params, canonical_pose, typed_params
from cadless.param_types import literal_types
from cadless.params import extract_params
from cadless.solid_store import Measured, SolidRefused, SolidStore, store_solid
from cadless.store import Store
from cadless.worker import ExecResult, run_items

logger = logging.getLogger(__name__)

#: A pose, (x, y, z, qx, qy, qz, qw), that leaves what it places where it is.
HERE = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)


@dataclass(frozen=True)
class Leaf:
    """A solid ``recipe`` builds with ``params`` written over its literal's.

    ``types`` declares each param's type; ``None`` types each as the recipe's
    literal writes it, which is what such a recipe runs with.
    """

    recipe: str
    params: Mapping[str, object] = field(default_factory=dict)
    types: Mapping[str, str] | None = None


@dataclass(frozen=True)
class Stored:
    """A solid the store holds under ``key``, sent as it is read and never built.

    For a solid that has no recipe of its own to be built from: one part of a
    recipe that builds several is keyed with the whole recipe, which builds
    them all. The key is the store's, which the engine keyed when it stored it.
    """

    key: str


@dataclass(frozen=True)
class PartOf:
    """What builds a :class:`Stored` part of a recipe that builds several: the recipe
    with its params, and where the build of the whole first places the part.

    ``place`` is the part's place among the solids the whole build makes, in the
    order ``result.solids()`` gives them, and ``location`` that place's twelve
    numbers (three rows of a turn and a move), as the build's layout records it.
    The stored part is the solid at ``place`` moved back by ``location``: never
    sent to a worker, only written out by a script that builds the whole.
    """

    recipe: str
    params: Mapping[str, object]
    types: Mapping[str, str] | None
    place: int
    location: tuple[float, ...]


@dataclass(frozen=True)
class Placement:
    """The item labelled ``ref``, named ``name`` where it is placed, at the pose ``at``.

    ``at`` is relative to the members item that holds the placement. ``color``
    colours every part under it that no nearer placement colours.
    """

    name: str
    ref: str
    at: tuple[float, ...] = HERE
    color: tuple[float, float, float, float] | None = None


@dataclass(frozen=True)
class Members:
    """An item made of others, each where its placement puts it."""

    placements: tuple[Placement, ...]


class ClosureRefused(ValueError):
    """The closure cannot be built as given. Nothing was read or sent for it."""


@dataclass(frozen=True)
class ResolvedLeaf:
    """A leaf keyed: its params as it is built with them, every one typed."""

    key: str
    label: str
    recipe: str
    params: dict[str, object]
    types: dict[str, str]
    #: Sent only from the store, as a :class:`Stored` leaf is: it has no recipe.
    stored: bool = False


@dataclass(frozen=True)
class Resolved:
    """A closure keyed and flattened.

    ``leaves`` are distinct by key, in the order the kit's solids are sent;
    ``parts`` are the kit's, and ``instances`` the same parts as
    :attr:`~cadless.worker.ExecResult.instances` reports them.
    """

    leaves: tuple[ResolvedLeaf, ...]
    parts: tuple[dict, ...]
    instances: tuple[dict, ...]


#: The key and toolchain a recipe built with typed params is stored under, as
#: :meth:`SolidStore.key_of` gives them.
KeyOf = Callable[[str, Mapping[str, object], Mapping[str, str]], tuple[str, str]]


def resolve(
    items: Mapping[str, Leaf | Members | Stored],
    root: str,
    key_of: KeyOf,
    *,
    deadline: float | None = None,
) -> Resolved:
    """Key every leaf ``root`` reaches in ``items``, and flatten it into a kit's parts.

    Each leaf is keyed once, by its recipe and typed params, however many
    labels name it: labels are the closure's own, and keying is the costly part.
    ``deadline``, a :func:`time.monotonic` reading, is the clock the keying
    runs on: it is looked at before each label's leaf is keyed, so a leaf
    already being keyed is finished, and past it ``TimeoutError`` is raised.

    Raises :class:`ClosureRefused`, naming what cannot be used: a root or a
    placement naming no item; a members item reaching itself, placing nothing,
    or placing two members under one name; an item the root does not reach; a
    name a part would not read back under -- blank, past ``NAME_MAX``
    characters, holding a character no name may, or spaced otherwise than one
    space between words; a colour that is not four numbers from 0 to 1; a pose
    ``canonical_pose`` refuses, or one placing a part, or the origin of a
    members item, past ``FARTHEST`` from the origin; more than ``MAX_PARTS``
    parts or ``MAX_DEPTH`` levels of members; and a leaf that cannot be keyed,
    by its label. So no name, colour or placement the worker reads a kit by is
    sent for it to refuse.
    """
    if root not in items:
        raise ClosureRefused(f"the root {root!r} is no item of the closure")
    walk = _Walk(items, key_of, deadline)
    walk.reached.add(root)
    item = items[root]
    if isinstance(item, Members):
        walk.members(root, item, path=(), ids=(), color=None, world=_HERE, within=(root,))
    elif isinstance(item, (Leaf, Stored)):
        check_name(root, "the root")
        walk.leaf(root, item, name=root, path=(), ids=(), color=None, world=_HERE)
    else:
        raise ClosureRefused(f"{root!r} is neither a leaf nor a members item")
    unreached = sorted(set(items) - walk.reached)
    if unreached:
        shown = ", ".join(map(repr, unreached[:3]))
        more = f" and {len(unreached) - 3} more" if len(unreached) > 3 else ""
        raise ClosureRefused(f"the root does not reach {shown}{more}")
    return Resolved(tuple(walk.leaves), tuple(walk.parts), tuple(walk.instances))


#: A world placement: a move, then a unit quaternion (x, y, z, w).
_World = tuple[tuple[float, float, float], tuple[float, float, float, float]]

_HERE: _World = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))


class _Walk:
    """One depth-first walk of a closure from its root, gathering what it places."""

    def __init__(self, items: Mapping[str, Leaf | Members], key_of: KeyOf, deadline: float | None):
        self.items, self.key_of, self.deadline = items, key_of, deadline
        self.reached: set[str] = set()
        self.keyed: dict[str, ResolvedLeaf] = {}
        #: Each recipe's params literal, and each key by the recipe and the
        #: canonical params it was taken with.
        self.literals: dict[str, dict] = {}
        self.keys: dict[tuple[str, bytes], str] = {}
        self.index: dict[str, int] = {}
        self.leaves: list[ResolvedLeaf] = []
        self.parts: list[dict] = []
        self.instances: list[dict] = []
        self.groups = 0

    def members(self, label, item, *, path, ids, color, world, within) -> None:
        if not item.placements:
            raise ClosureRefused(f"the members item {label!r} places nothing")
        # Each places a part at least, so more could never be sent.
        if len(item.placements) > MAX_PARTS:
            raise ClosureRefused(f"the closure places more than {MAX_PARTS} parts")
        for placement in item.placements:
            check_name(placement.name, f"a member of {label!r}")
        twice = sorted(
            name for name, n in Counter(p.name for p in item.placements).items() if n > 1
        )
        if twice:
            # Read back, two of one name would be one member.
            raise ClosureRefused(f"{label!r} places more than one member named {twice[0]!r}")
        for placement in item.placements:
            ref = placement.ref
            if not isinstance(ref, str) or ref not in self.items:
                raise ClosureRefused(f"{placement.name!r} in {label!r} places no item: {ref!r}")
            try:
                pose = canonical_pose(placement.at)
            except ItemKeyError as refused:
                raise ClosureRefused(f"{placement.name!r} in {label!r}: {refused}") from None
            try:
                placed = composed(world, pose)
            except OverflowError:  # a move past any float, so past FARTHEST too
                placed = None
            if placed is None or not all(abs(at) <= FARTHEST for at in placed[0]):
                raise ClosureRefused(
                    f"{placement.name!r} in {label!r} is placed past {FARTHEST:g} mm from the origin"
                )
            if placement.color is not None and not _is_colour(placement.color):
                raise ClosureRefused(
                    f"{placement.name!r} in {label!r}: a colour is four numbers from 0 to 1"
                )
            tint = placement.color if placement.color is not None else color
            self.reached.add(ref)
            child = self.items[ref]
            if isinstance(child, Members):
                if ref in within:
                    raise ClosureRefused(f"{ref!r} holds itself, through {label!r}")
                if len(path) >= MAX_DEPTH:
                    raise ClosureRefused(f"the closure is more than {MAX_DEPTH} members deep")
                self.groups += 1
                self.members(
                    ref,
                    child,
                    path=(*path, placement.name),
                    ids=(*ids, self.groups),
                    color=tint,
                    world=placed,
                    within=(*within, ref),
                )
            elif isinstance(child, (Leaf, Stored)):
                self.leaf(
                    ref, child, name=placement.name, path=path, ids=ids, color=tint, world=placed
                )
            else:
                raise ClosureRefused(f"{ref!r} is neither a leaf nor a members item")

    def leaf(self, label, item, *, name, path, ids, color, world) -> None:
        if len(self.parts) >= MAX_PARTS:
            raise ClosureRefused(f"the closure places more than {MAX_PARTS} parts")
        keyed = self.keyed.get(label)
        if keyed is None:
            keyed = self.keyed[label] = self._key(label, item)
        if keyed.key not in self.index:
            self.index[keyed.key] = len(self.leaves)
            self.leaves.append(keyed)
        move, turn = world
        self.parts.append(
            {
                "name": name,
                "path": list(path),
                "group_ids": list(ids),
                "color": None if color is None else [float(c) for c in color],
                "solid": self.index[keyed.key],
                "location": _rows(world),
            }
        )
        self.instances.append(
            {
                "index": len(self.instances),
                "name": name,
                "path": list(path),
                "solid": keyed.key,
                "pose": list(canonical_pose((*move, *turn))),
            }
        )

    def _key(self, label: str, item: Leaf | Stored) -> ResolvedLeaf:
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise TimeoutError("the closure's clock ran out before its leaves were keyed")
        if isinstance(item, Stored):
            # Checked as a key is written, since it names an entry in the store.
            if not isinstance(item.key, str) or _KEY.fullmatch(item.key) is None:
                raise ClosureRefused(f"the stored leaf {label!r} is named by no key")
            return ResolvedLeaf(item.key, label, "", {}, {}, stored=True)
        if not isinstance(item.recipe, str):
            raise ClosureRefused(f"the leaf {label!r} has no recipe")
        try:
            literal = self.literals.get(item.recipe)
            if literal is None:
                literal = self.literals[item.recipe] = extract_params(item.recipe)
            types = dict(item.types) if item.types is not None else literal_types(literal)
            params = typed_params({**literal, **item.params}, types)
            # The params as the key takes them, each beside its type, not as
            # Python compares them, where 1, 1.0 and True are one value.
            keyed_by = (item.recipe, canonical_params(params, types))
            key = self.keys.get(keyed_by)
            if key is None:
                key = self.keys[keyed_by] = self.key_of(item.recipe, params, types)[0]
        # The store's, where the worker names no toolchain to key with, or another
        # than this API's: the closure is then unavailable, which no leaf of it is
        # to blame for.
        except SolidRefused:
            raise
        # A params literal a recipe cannot hold -- a list for a name -- raises
        # outside the key's own refusals, as do params or types of no mapping.
        except (ItemKeyError, ValueError, TypeError) as refused:
            raise ClosureRefused(f"the leaf {label!r} cannot be keyed: {refused}") from None
        return ResolvedLeaf(key, label, item.recipe, params, types)


#: A key as the engine writes one: sha256, lowercase hex.
_KEY = re.compile(r"[0-9a-f]{64}")


def check_name(name: object, what: str) -> None:
    """Refuse ``name`` unless a part or group would read back under it as it is."""
    if (
        not isinstance(name, str)
        or not 0 < len(name) <= NAME_MAX
        or name != " ".join(name.split())
        or not readable(name)
    ):
        raise ClosureRefused(
            f"{what} is named {name!r}, which no part reads back under: a name is 1 to "
            f"{NAME_MAX} characters, words one space apart, of characters a name may hold"
        )


def _is_colour(colour: object) -> bool:
    return (
        isinstance(colour, (tuple, list))
        and len(colour) == 4
        and all(
            not isinstance(c, bool) and isinstance(c, (int, float)) and 0 <= c <= 1 for c in colour
        )
    )


def composed(world: _World, pose: tuple[float, ...]) -> _World:
    """``pose``, relative to ``world``, as a world placement.

    The turn composed is made unit length again: a canonical pose is rounded,
    and a turn a millionth off unit length is a scale the worker refuses to
    place a part by.
    """
    move, turn = world
    rows = turn_rows(turn)
    moved = tuple(move[i] + math.fsum(rows[i][j] * pose[j] for j in range(3)) for i in range(3))
    x1, y1, z1, w1 = turn
    x2, y2, z2, w2 = pose[3:]
    product = (
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    )
    length = math.sqrt(math.fsum(v * v for v in product))
    return moved, tuple(v / length for v in product)


def turn_rows(turn: tuple[float, float, float, float]) -> tuple[tuple[float, ...], ...]:
    """The rows of the matrix that turns as the unit quaternion ``turn`` (x, y, z, w) does."""
    x, y, z, w = turn
    return (
        (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
        (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
        (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)),
    )


def _rows(world: _World) -> list[float]:
    """A world placement as a kit's location: three rows of a turn and a move."""
    move, turn = world
    return [value for row, at in zip(turn_rows(turn), move, strict=True) for value in (*row, at)]


async def build_closure(
    items: Mapping[str, Leaf | Members | Stored],
    root: str,
    *,
    store: Store,
    solids: SolidStore,
    export_dir: str,
    kinds: list[str] | tuple[str, ...] | None = None,
    check=None,
    timeout: float | None = None,
    config: Settings | None = None,
    scale: float = 1.0,
) -> ExecResult:
    """Build the closure ``root`` heads in ``items``, reading each leaf the store holds.

    ``scale`` takes the units the leaves are built in to millimetres, and is
    applied where the parts are put together: their files are written, and the
    assembly checked, in millimetres, while what is measured of the whole reads
    in the leaves' units, as a build's does. Each leaf is built and stored at 1,
    as its key says nothing of a scale, so one stored leaf serves every scale.

    The result is the worker's for the whole, its files in ``export_dir``, with
    :attr:`~cadless.worker.ExecResult.solids` naming each distinct leaf by key
    -- whether the store held it, what the store measured of it, and why it was
    not built or not stored -- and :attr:`~cadless.worker.ExecResult.instances`
    each place one is put. Each leaf the worker built is stored with
    :func:`~cadless.solid_store.store_solid`; one that is not is named, and the
    build stands. ``timeout`` is the closure's clock: keying its leaves, reading
    the store and the build are all on it, and the build is given what is left
    of it. Past it, the closure is timed out with nothing sent. Waiting for a
    free worker is not on it: as for any build, that wait is bounded by what is
    left of the clock but not taken from it. Asking the worker the toolchain to
    key with is bounded by that question's own clock, so keying can end past the
    closure's. Storing what was built has a clock as long again; a leaf whose
    storing has not begun by then is named, and the next build of it stores it.

    An entry that cannot be read is built again. With no worker, or one that
    names no toolchain to key the leaves with, or another than this API's, the
    closure is unavailable; with more bytes of stored solids to send than a
    measurement may, or a request larger than the worker reads, it is refused;
    either before anything is sent.

    A :class:`Stored` leaf the store does not hold fails the closure with
    nothing sent: it has no recipe to be built from.

    Raises :class:`ClosureRefused` where the closure cannot be built as given,
    before anything is read or sent.
    """
    cfg = config or settings
    wall = cfg.exec_timeout_secs if timeout is None else timeout
    deadline = time.monotonic() + wall
    # A toolchain is read once for each set of helpers, and only for this
    # closure, to key its leaves and to store them: reading one asks the worker
    # and hashes the engine's files.
    toolchains: dict[frozenset[str], str] = {}
    key_of = partial(solids.key_of, toolchains=toolchains)
    try:
        resolved = await asyncio.to_thread(resolve, items, root, key_of, deadline=deadline)
    except TimeoutError as ran_out:
        return ExecResult(ok=False, timed_out=True, error=str(ran_out))
    except SolidRefused as unkeyed:
        # The worker named no toolchain to key the leaves with, or another than
        # this API's.
        return ExecResult(
            ok=False, unavailable=True, error=f"the closure cannot be keyed: {unkeyed}"
        )
    if not cfg.worker_url:
        return ExecResult(
            ok=False,
            unavailable=True,
            error="building a closure needs a worker: it never runs beside the API",
        )
    # Only the stored solids count here, as the bytes a measurement may send;
    # the request as a whole is held to what the worker reads as it is sent.
    cap = cfg.worker_measure_max_bytes
    held: dict[int, tuple[bytes, Measured]] = {}
    size = 0
    for n, leaf in enumerate(resolved.leaves):
        try:
            found = await asyncio.to_thread(solids.held, leaf.key, max(cap - size, 0))
        except SolidRefused as refused:
            return ExecResult(ok=False, error=f"the closure cannot be sent: {refused}")
        if found is not None:
            held[n] = found
            size += len(found[0])
        elif leaf.stored:
            # Nothing else could build it: its recipe, where it has one, builds a whole.
            return ExecResult(
                ok=False,
                error=f"the closure cannot be sent: the store no longer holds the leaf {leaf.key}",
            )
    # Read is used: the store collects the solids no one holds least recently
    # used first, and a closure holds none of them. Not recording it costs only
    # how long they are kept, never the closure.
    try:
        await store.touch_nodes(resolved.leaves[n].key for n in held)
    except Exception:
        logger.warning("could not record the use of a closure's stored leaves", exc_info=True)
    build = {
        "name": "",
        "solids": [
            {"key": leaf.key, "brep": base64.b64encode(held[n][0]).decode("ascii")}
            if n in held
            else {"key": leaf.key, "recipe": leaf.recipe, "params": leaf.params}
            for n, leaf in enumerate(resolved.leaves)
        ],
        "parts": list(resolved.parts),
        "export_scale": scale,
    }
    left = deadline - time.monotonic()
    if left <= 0:
        return ExecResult(
            ok=False, timed_out=True, error="the closure's clock ran out before it was sent"
        )
    result = await asyncio.to_thread(
        run_items, build, export_dir=export_dir, check=check, kinds=kinds, config=cfg, wall=left
    )
    # Storing what was built is measured on the worker, a request a leaf, so it
    # has a clock of its own, as long as the build's.
    stores_until = time.monotonic() + wall
    reported = _reported(result, resolved, held)
    out = Path(export_dir)
    entries = []
    try:
        for n, leaf in enumerate(resolved.leaves):
            if n in held:
                entries.append(_entry(leaf.key, True, held[n][1], None))
            elif reported is None:
                said = result.error if not result.ok else None
                entries.append(_entry(leaf.key, False, None, said or "the worker did not say"))
            elif reported[n]["error"] is not None:
                entries.append(_entry(leaf.key, False, None, reported[n]["error"]))
            elif time.monotonic() > stores_until:
                said = "built, but the closure's clock ran out before it was stored"
                entries.append(_entry(leaf.key, False, None, said))
            else:
                measured, error = await _stored(
                    store,
                    solids,
                    out / leaf_file(n),
                    leaf,
                    reported[n].get("toolchain"),
                    toolchains,
                )
                entries.append(_entry(leaf.key, False, measured, error))
    finally:
        await asyncio.to_thread(_remove_leaves, out)
    return replace(result, solids=entries, instances=list(resolved.instances))


def _remove_leaves(out: Path) -> None:
    """Remove every leaf file in ``out``; run off the loop, as there is one for each leaf built.

    Not the build's files: each leaf is stored, or named as not stored, and one
    numbered past the closure's leaves is none of them.
    """
    for name in os.listdir(out) if out.is_dir() else ():
        if earlier_leaf(name):
            (out / name).unlink(missing_ok=True)


def _reported(
    result: ExecResult, resolved: Resolved, held: dict[int, tuple[bytes, Measured]]
) -> list[dict] | None:
    """What the worker said of each leaf, or ``None`` where it is not a list of the leaves sent."""
    said = result.solids
    if said is None or len(said) != len(resolved.leaves):
        return None
    for n, (entry, leaf) in enumerate(zip(said, resolved.leaves, strict=True)):
        if entry["key"] != leaf.key or entry["hit"] != (n in held):
            return None
    return said


def _entry(key: str, hit: bool, measured: Measured | None, error: str | None) -> dict:
    return {
        "key": key,
        "hit": hit,
        "volume": None if measured is None else measured.volume,
        "bbox": None if measured is None else list(measured.bbox),
        "error": error,
    }


async def _stored(
    store: Store,
    solids: SolidStore,
    built: Path,
    leaf: ResolvedLeaf,
    built_on: str | None,
    toolchains: dict[frozenset[str], str],
) -> tuple[Measured | None, str | None]:
    """Store the leaf the worker built at ``built``, on the toolchain ``built_on`` its report
    names: what was measured of it, or why it was not. ``toolchains`` is the closure's, the
    one its leaves were keyed with."""
    try:
        alone = await asyncio.to_thread(_set_apart, built)
    except OSError as failed:
        logger.warning("the leaf %s could not be set apart to store: %s", leaf.key, failed)
        return None, f"built, but not stored: {failed}"
    if alone is None:
        return None, "built, but not taken out of staging"
    try:
        kept = await store_solid(
            store,
            solids,
            alone,
            recipe=leaf.recipe,
            params=leaf.params,
            types=leaf.types,
            built_on=built_on,
            toolchains=toolchains,
        )
    except (ItemKeyError, SolidRefused) as refused:
        # Quoted: a refusal can repeat what the worker said.
        logger.info("the leaf %s was built but not stored: %r", leaf.key, str(refused))
        return None, f"built, but not stored: {refused}"
    except Exception as failed:  # noqa: BLE001 - named on the leaf; the build stands
        logger.warning("the leaf %s could not be stored", leaf.key, exc_info=True)
        return None, f"built, but not stored: {failed}"
    finally:
        await asyncio.to_thread(shutil.rmtree, alone, ignore_errors=True)
    if kept.key != leaf.key:
        # Keyed again in the store, under a toolchain that changed in between.
        return None, f"built, but stored under another key: {kept.key}"
    return kept.measured, None


def _set_apart(built: Path) -> Path | None:
    """A new directory beside ``built`` holding it alone, as the store takes a solid.

    ``None``, with nothing made, where ``built`` is not a plain file: a leaf the
    worker said it built but that was not taken out of staging.
    """
    if not built.is_file() or built.is_symlink():
        return None
    alone = Path(tempfile.mkdtemp(prefix="leaf-", dir=built.parent))
    built.rename(alone / SOLID_FILE)
    return alone
