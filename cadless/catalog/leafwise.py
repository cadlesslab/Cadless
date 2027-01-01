"""A kit rebuilt leaf by leaf, so an import never builds a whole kit in one process.

A format-2 package opens as one step, the kit's flattened script
(:mod:`cadless.catalog.flatten`). Run as a script, that step builds every recipe
of the kit in one process, then meshes, writes and measures all of it there,
and keeps nothing until it ends: a kit of a few hundred recipes then needs more
time than a step's clock and more memory than a worker has, and a kill loses
all of it. So an import does not run the script. It builds what the script
would: each distinct leaf of the kit's closure, keyed as the solid store keys
it, in a process of its own on the build worker, stored under its key, so an
import cut short is taken up where it stopped by sending the package again.

Leaves go to the worker a round at a time (:data:`ROUND_MOST`), and the worker
builds a round's side by side, as many as its memory has room for. A round's
leaves are stored together once it answers, before anything it refused is
raised, so what an interruption loses is at most the round in flight. A leaf
the worker names as worth building again, because it ended at a limit it
shared with others, is sent once more alone; only what it does alone refuses
the import. Alone rather than with a smaller round: a leaf alone has exactly
what a kit built one leaf at a time gave it, so no kit that could be imported
that way is refused for being built side by side. A leaf the store already
holds is not built: the files the store keeps beside it are copied, with no
process started. A kit in other units than millimetres keeps its leaves in the
store in their own units, as every leaf is, and has its files written of them
at its scale by the worker, which no copy can stand in for.

What it leaves is laid out as a script run of the same kit leaves it: a file of
each solid kind for each distinct solid, numbered in the order the script's
parts first place them, a placement for each part, and the whole as one GLB.
Three things differ, and none changes what a reader draws or measures:

- Each solid stands in its leaf's own frame, as the solid store keeps it, where
  a script run keeps it in the frame its kernel shape was made in; each part's
  location differs by exactly that, so the part stands where it stood.
- A solid's STEP holds the solid as the one part of a product, as a stored
  solid's file is written, where a script run writes the bare solid.
- The whole GLB is put together here from the solids' own meshes
  (:func:`cadless.scene_mesh.write_instanced`), with no kernel. The motion
  measured between the parts needs every part in one process, which measures
  them and writes the whole STEP on its way: that is done only for a kit of at
  most :data:`WHOLE_MOST_PARTS` parts whose solids one measurement may carry.
  A larger kit keeps no measured motion, and its whole STEP is written from
  its stored solids by a process that measures nothing, each solid in the file
  once however many parts place it, within what the operator set for one.

Rejected: measuring the motion of a larger kit. The measurement is made by the
process a build's is made by, so that a verdict made again is made as the
build's was, and that process holds a copy of every part where it stands and
writes a file of each: its cost goes by the parts, where everything else kept
of a kit goes by its distinct solids. Past the parts the measurement's table of
pairs is held to it measures no pair and looks for no order, and the travel a
motion plays is read from no more part files than :data:`WHOLE_MOST_PARTS`.
Short of that table's bound, whether an order is found inside the
measurement's own budget is not known before the worker has been held for it,
on every import of the kit. So a kit past :data:`WHOLE_MOST_PARTS` keeps the
motion it was authored with, or none, and its import says why.

A kit that places one part is not rebuilt here: it is one leaf, which one
process builds, so its script is run and it is kept as a run keeps one part.

The script is still written, gated, keyed and stored as it always was: it is
what a version of the item runs when it is edited, and its key is the step's.
What vouches that building the leaves is building the script is the suite: for
each shape of kit, the script is run once and the leaves built, and the two are
held to the same solids, the same places and the same measurements.

Rejected: sending the whole closure in one request to the worker
(:func:`cadless.closure.build_closure`). Its leaves are stored only once the
whole request has answered, the solids it builds must fit one measurement, and
all of it is on one clock; each is what a large kit runs out of.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import logging
import math
import os
import shutil
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from cadless import scene_mesh
from cadless.artifact_kinds import ASSEMBLY_FILES, SOLID_KINDS, leaf_file, solid_file
from cadless.assembly_check import CheckRequest
from cadless.catalog.item import ItemV2, SolidBody
from cadless.catalog.rebuild import (
    MOST_KEPT_FILES,
    MOST_KIT_KEPT_BYTES,
    RebuildRefused,
    RebuildUnavailable,
    require_builder,
)
from cadless.catalog.tree import closure_of
from cadless.closure import ClosureRefused, ResolvedLeaf, _set_apart, resolve
from cadless.config import Settings
from cadless.item_key import ItemKeyError
from cadless.server_paths import told
from cadless.solid_store import (
    LEVELS,
    STEP,
    Placed,
    SolidRefused,
    SolidStore,
    Stored,
    complete_solid,
    store_solids,
    undate_step_file,
)
from cadless.store import Store
from cadless.toolchain_report import shown
from cadless.worker import (
    ExecResult,
    ToolchainUnnamed,
    measure_each,
    named_toolchain,
    of_an_earlier_release,
    run_items,
    run_leaves,
    write_whole,
)

logger = logging.getLogger(__name__)

#: How many times within the store's grace every leaf of a kit being rebuilt is
#: recorded as used. The store retires a solid no one holds once it has stood
#: unused for the grace, and a kit's leaves are held by no one until its item
#: is: used this often, none stands unused for the grace while the import runs.
#:
#: Recorded as used rather than held: a hold is a row that outlives a process
#: killed before it let go, and would keep a refused kit's leaves for good,
#: where a time recorded leaves nothing to take back.
_FRESH_PER_GRACE = 4

#: The most parts of a kit whose whole is also put together and measured in one
#: process, for the motion measured between its parts and, on its way, the
#: whole STEP. That process holds every part at once and writes a file of each
#: part, so it is bounded by the parts as a step kept in part files is
#: (:data:`cadless.catalog.rebuild.MOST_PARTS`), and by the bytes one
#: measurement may carry. A policy, held by a test: raising it has an import
#: try a process a large kit cannot finish, on every import of it. A kit past
#: it has its whole STEP written with nothing measured (:meth:`_Rebuild.whole_step`).
WHOLE_MOST_PARTS = 64

#: The most leaves one request to the worker carries. The worker builds them
#: side by side, as many as its memory holds, and hands them back together:
#: so this many, at most, are built and not yet stored when a request is cut.
ROUND_MOST = 16

#: The seconds of one request past which the worker starts no further leaf of
#: it. A build that is not the kit's waits out the request that is running
#: and goes before the next, so this, and the leaves then being built, is what
#: an import adds to its wait; and what a request cut short loses is the
#: leaves built in it. Short enough for both, long enough that the worker's
#: slots are seldom idle at a request's end.
ROUND_SECS = 30.0

#: What is said where the worker has no route for a kit's requests.
_EARLIER_WORKER = (
    "the build worker runs an earlier release than this API, one that cannot build a "
    "kit leaf by leaf: update the worker and the API together"
)

#: The same where it has every route but the whole STEP's: it built the kit's
#: leaves, and is not said to be unable to.
_NO_WHOLE_ROUTE = (
    "the build worker runs an earlier release than this API, one without the route a "
    "kit's whole STEP is written by: update the worker and the API together"
)


def _no_result(what: str, done: str, result, earlier: str = _EARLIER_WORKER) -> RebuildUnavailable:
    """Why ``what`` was not ``done`` (``built``, ``written``), of a request no worker took;
    ``earlier`` is what is said of a worker that has no route for it."""
    if of_an_earlier_release(result):
        return RebuildUnavailable(f"{what} could not be {done}: {earlier}")
    if result.busy:
        return RebuildUnavailable(
            f"{what} could not be {done} now: the build worker was busy with other builds",
            transient=True,
        )
    return RebuildUnavailable(f"{what} could not be {done}: the build worker gave no result")


#: The name the one part of a leaf's own kit goes by, in the files written of it.
PART = "solid"

#: How far from a whole number an entry of a turn may be and the turn still be
#: one that maps each axis onto an axis: then a box turned is the turned box.
_ON_AXIS = 1e-12

_UNTURNED = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)


@dataclass(frozen=True)
class KitPlan:
    """A kit's closure keyed and flattened, as its script holds it.

    ``leaves`` are distinct by key, in the order the script's parts first place
    them, which is the order a script run numbers its solids in; ``ids`` name,
    place for place, the item each is built from; ``parts`` are the script's
    parts, each saying the leaf it places by that number and where, in the
    kit's own units. ``toolchains`` are the toolchains the leaves were keyed
    with, by the helpers each calls. ``scale`` is the millimetres one of the
    kit's units is: the files kept of the kit are written at it.
    """

    leaves: tuple[ResolvedLeaf, ...]
    ids: tuple[str, ...]
    parts: tuple[dict, ...]
    toolchains: dict[frozenset[str], str]
    scale: float = 1.0


@dataclass
class Progress:
    """How far a kit's rebuild has come, for whoever reads the import's job."""

    total: int = 0
    done: int = 0
    built: int = 0
    index: int | None = None
    id: str | None = None
    #: The leaves sent to the worker in the request that is running, each by
    #: its number and its item's id.
    flight: tuple[tuple[int, str], ...] = ()
    phase: str = "reading"
    started: float = field(default_factory=time.monotonic)

    def view(self) -> dict:
        """What a reader of the job is told: the leaves of the kit's that are kept, built
        or found in the store, how many of them were built, the leaf being
        worked on by its number and its item's id, and the seconds gone."""
        said: dict = {
            "phase": self.phase,
            "leaves": self.total,
            "leaves_done": self.done,
            "leaves_built": self.built,
            "elapsed_secs": round(time.monotonic() - self.started, 1),
        }
        if self.index is not None:
            said["leaf"] = {"index": self.index, "id": self.id}
        if self.flight:
            said["leaves_in_flight"] = [{"index": at, "id": of} for at, of in self.flight]
        return said


@dataclass(frozen=True)
class KitBuilt:
    """What a kit's rebuild left in ``directory``, as a step's rebuild reports it.

    ``parts`` are the kit's parts as a build kept in solids reports them, each
    with the solid it places and where, in millimetres; ``volume`` and ``bbox``
    are in the kit's own units. ``toolchain`` is the one the worker names for
    the kit's script. ``said`` is what the import's answer says of the rebuild.
    """

    directory: Path
    parts: list[dict]
    volume: float
    bbox: tuple[float, float, float]
    toolchain: str | None
    said: dict

    def rebuild(self, code, *, export_dir, describe, config, export_scale):  # noqa: ARG002
        """The kit's files moved into ``export_dir``, answered as a rebuild of the
        kit's script is: what :func:`cadless.catalog.rebuild.rebuild_steps`
        takes in place of running ``code``."""
        from cadless.pipeline import Rebuild  # noqa: PLC0415 - the pipeline imports the catalog

        out = Path(export_dir)
        for path in sorted(self.directory.iterdir()):
            if path.is_file() and not path.is_symlink():
                path.rename(out / path.name)
        result = ExecResult(
            ok=True,
            volume=self.volume,
            bbox=self.bbox,
            parts=self.parts,
            toolchain=self.toolchain,
        )
        return Rebuild(result, True, None, None, None)


def plan_of(
    items: Mapping[str, ItemV2],
    root: str,
    solids: SolidStore,
    scale: float,
    *,
    deadline: float | None = None,
) -> KitPlan | None:
    """The kit ``root`` heads in ``items`` as its leaves and parts, each leaf keyed
    as the solid store keys it; ``None`` where the root is one solid or the kit
    places one part. ``scale`` is the millimetres one of the kit's units is.

    A root that is one solid opens as its own recipe, which one process builds
    as it always has: its script is run. So is a kit of one part: a run of
    its script keeps one part as a part's own files with no whole beside them,
    and a rebuild here would keep it as a solid, a placement and a whole, so
    its readers would find other files of it. Every other root is a kit, in
    whatever units it is authored, and its
    plan is what :func:`cadless.catalog.flatten.flatten` wrote its script from,
    read the same way, so the plan's leaves and parts are the script's.

    Raises :class:`~cadless.catalog.rebuild.RebuildUnavailable` where the worker
    names no toolchain to key the leaves with, and
    :class:`~cadless.catalog.rebuild.RebuildRefused` for a closure that cannot
    be keyed, which the package's opening would have refused first.
    """
    if isinstance(items[root].body, SolidBody):
        return None
    toolchains: dict[frozenset[str], str] = {}

    def key_of(recipe, params, types):
        return solids.key_of(recipe, params, types, toolchains=toolchains)

    try:
        resolved = resolve(closure_of(items, root), root, key_of, deadline=deadline)
    except SolidRefused as unkeyed:
        raise RebuildUnavailable(f"the kit's leaves cannot be keyed now: {unkeyed}") from None
    except (ClosureRefused, ItemKeyError, TimeoutError) as refused:
        raise RebuildRefused(f"the kit's leaves cannot be keyed: {refused}") from None
    if len(resolved.parts) == 1:
        return None
    ids = tuple(items[leaf.label.partition("+")[0]].id for leaf in resolved.leaves)
    return KitPlan(resolved.leaves, ids, resolved.parts, toolchains, scale)


async def rebuild_kit(
    plan: KitPlan,
    directory: Path,
    *,
    store: Store,
    solids: SolidStore,
    settings: Settings,
    progress: Progress | None = None,
    closing: asyncio.Event | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> KitBuilt:
    """Build each leaf of ``plan`` the store lacks, and leave the kit's files in ``directory``.

    Each in a process of its own on the build worker, up to :data:`ROUND_MOST`
    of them sent in one request, which the worker builds side by side, as many
    as its memory holds; the request on the bake clock, or what is left of the
    kit's budget (``settings.import_kit_budget_secs``) where that is less, and
    starting no further leaf past :data:`ROUND_SECS`. The leaves a request
    built are stored under their keys, measured together, before the next
    request is sent. A leaf the store holds is not built, and no process is
    started for it: its files are copied from the ones the store keeps beside
    the stored solid. Between two requests the worker is free for any other
    build, and takes the one that has waited longest.

    A leaf that did not build beside others for a reason their company could
    have caused -- its memory, where the worker gave each a share of a leaf's
    budget or ran others beside it; the clock they shared; the bytes a
    request's leaves may send together -- is built once more in a request of
    its own, with a leaf's whole budget and clock, and only what it does there
    refuses the import. So a kit that builds a leaf at a time builds.

    For as long as this runs, every leaf of the kit is recorded as used
    :data:`_FRESH_PER_GRACE` times within the store's grace, so the store's
    collection retires none of them meanwhile; a leaf found gone all the same,
    when the whole is put together, is built again.

    Raises :class:`~cadless.catalog.rebuild.RebuildRefused` naming the leaf, by
    its number among the kit's and its item's id, that did not build, did not
    build in time, or could not be stored, with what the worker said of it --
    of a leaf killed for its memory, how much it had reached and how much a
    leaf may take; and, as too large, where the budget ran out, saying how
    many leaves are kept. Raises
    :class:`~cadless.catalog.rebuild.RebuildUnavailable` where the worker gave
    nothing, as transient where it was busy or this machine is closing. Either
    way every leaf built so far is left stored, for as long as the store keeps
    a solid no one holds.
    """
    require_builder(settings)
    # Two files a solid and the whole's: a kit past the files an import keeps is
    # refused before its first leaf, not after its last.
    files = len(plan.leaves) * len(SOLID_KINDS) + len(ASSEMBLY_FILES) + 1
    if files > MOST_KEPT_FILES:
        raise RebuildRefused(
            f"this kit's {len(plan.leaves)} distinct solids would be kept in {files} files, "
            f"and an import keeps at most {MOST_KEPT_FILES}",
            too_large=True,
        )
    progress = progress or Progress()
    progress.total, progress.phase = len(plan.leaves), "building"
    deadline = clock() + settings.import_kit_budget_secs
    rebuild = _Rebuild(plan, directory, store, solids, settings, progress, closing, clock, deadline)
    fresh = asyncio.create_task(
        _kept_fresh(
            store,
            [leaf.key for leaf in plan.leaves],
            settings.solid_store_grace_secs / _FRESH_PER_GRACE,
        )
    )
    try:
        return await _rebuilt(rebuild, plan, directory, settings, progress, clock, deadline)
    finally:
        fresh.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await fresh


async def _kept_fresh(store: Store, keys: list[str], every: float) -> None:
    """Record every leaf of ``keys`` the store holds as used, now and each ``every``
    seconds, until cancelled. A time it could not record is logged: the leaf
    is then kept only as long as any solid no one holds."""
    while True:
        try:
            await store.touch_nodes(keys)
        except Exception:
            logger.warning("could not record the use of a kit's leaves", exc_info=True)
        await asyncio.sleep(every)


async def _rebuilt(
    rebuild: _Rebuild,
    plan: KitPlan,
    directory: Path,
    settings: Settings,
    progress: Progress,
    clock: Callable[[], float],
    deadline: float,
) -> KitBuilt:
    """:func:`rebuild_kit` once its leaves are being kept fresh."""
    had = await rebuild.leaves()
    volumes = [placed.volume for placed in had]
    boxes = [placed.box for placed in had]
    progress.index = progress.id = None
    progress.phase = "putting together"
    # Where each part stands in the files kept, which are in millimetres.
    placed = [_in_millimetres(part["location"], plan.scale) for part in plan.parts]
    parts = [
        {"index": at, "name": part["name"], "solid": part["solid"], "location": location}
        for at, (part, location) in enumerate(zip(plan.parts, placed, strict=True))
    ]
    whole = await rebuild.whole(parts)
    no_step = None
    if not isinstance(whole, str):
        volume, bbox = whole
    else:
        volume = math.fsum(volumes[part["solid"]] for part in plan.parts)
        bbox = tuple(side / plan.scale for side in await rebuild.box(parts, boxes))
    drawn = [
        {**part, "path": kit["path"], "group_ids": kit["group_ids"], "color": kit["color"]}
        for part, kit in zip(parts, plan.parts, strict=True)
    ]
    try:
        await asyncio.to_thread(
            scene_mesh.write_instanced,
            directory / ASSEMBLY_FILES["assembly_glb"],
            [directory / solid_file("solid_glb", n) for n in range(len(plan.leaves))],
            drawn,
            most_bytes=settings.worker_file_max_bytes,
        )
    except scene_mesh.InstancedTooLarge as past:
        raise RebuildRefused(f"the kit's whole cannot be kept: {past}", too_large=True) from None
    except (OSError, ValueError) as unwritten:
        logger.warning("a kit's whole GLB could not be written: %s", unwritten)
        raise RebuildRefused(
            "the kit's whole could not be put together from its solids' meshes"
        ) from None
    if isinstance(whole, str):
        # After the whole's mesh, which the kit cannot do without: the STEP is
        # then kept only where the kit's files have room for it.
        no_step = await rebuild.whole_step()
    return KitBuilt(
        directory=directory,
        parts=parts,
        volume=volume,
        bbox=bbox,
        toolchain=await asyncio.to_thread(_script_toolchain, plan, settings),
        said={
            "by": "leaf",
            "script_run": False,
            "leaves": len(plan.leaves),
            "leaves_built": progress.built,
            "parts": len(parts),
            "assembly_step": no_step is None,
            "seconds": round(clock() - (deadline - settings.import_kit_budget_secs), 1),
            "note": _note(whole, no_step),
        },
    )


_NOTE = (
    "This kit was rebuilt leaf by leaf: each distinct solid in a process of its own, "
    "stored under its key. Its script is kept and keyed as the item's step, and was not run."
)
_NO_MOTION = "so no measured motion is kept"
_WHOLE_WRITTEN = "its whole STEP is written from its stored solids."
_NO_WHOLE = "so no STEP of the whole is kept; each solid's STEP is."


def _note(whole: object, unwritten: str | None) -> str:
    """What the import's answer says of the rebuild: ``whole`` is, where it is text, why
    the kit's whole was not measured in one process, and ``unwritten`` why its
    STEP was then not written of its stored solids, ``None`` where it was."""
    if not isinstance(whole, str):
        return _NOTE
    if unwritten is None:
        return f"{_NOTE} {whole}, {_NO_MOTION}; {_WHOLE_WRITTEN}"
    return f"{_NOTE} {whole}, {_NO_MOTION}. {unwritten}, {_NO_WHOLE}"


def _script_toolchain(plan: KitPlan, settings: Settings) -> str | None:
    """The toolchain the worker names for the kit's script: the one for every helper
    any of its recipes calls, the script calling no other. ``None`` where the
    worker names none, which leaves the step unkeyed, saying why, as a run of
    the script on a worker that names none does."""
    helpers = frozenset().union(*plan.toolchains)
    named = plan.toolchains.get(helpers)
    if named is not None:
        return named
    try:
        return named_toolchain(helpers, settings)
    except ToolchainUnnamed:
        return None


def _in_millimetres(location, scale: float) -> list[float]:
    """``location``, a placement in a kit's units, as it stands in millimetres: turned
    as it was, and moved ``scale`` times as far."""
    moved = list(location)
    for at in (3, 7, 11):
        moved[at] = moved[at] * scale
    return moved


def _turn_of(location: list[float]) -> tuple[float, ...]:
    return tuple(location[at] for at in (0, 1, 2, 4, 5, 6, 8, 9, 10))


def _on_axes(turn: tuple[float, ...]) -> bool:
    """Whether ``turn`` maps each axis onto an axis, so that a box turned by it is the
    box of what it holds, turned."""
    return all(min(abs(value), abs(abs(value) - 1.0)) <= _ON_AXIS for value in turn)


def _matrix(location: list[float]) -> np.ndarray:
    return np.array([location[0:4], location[4:8], location[8:12], [0.0, 0.0, 0.0, 1.0]])


class _Rebuild:
    """One kit's rebuild: what its steps share."""

    def __init__(self, plan, directory, store, solids, settings, progress, closing, clock, until):
        self.plan, self.directory, self.store, self.solids = plan, directory, store, solids
        self.settings, self.progress, self.closing = settings, progress, closing
        self.clock, self.until = clock, until
        #: The bytes of the solids' files written so far.
        self.kept = 0

    def _named(self, number: int) -> str:
        return f"leaf {number + 1} of {len(self.plan.leaves)} ({self.plan.ids[number]!r})"

    def _wall(self, what: str) -> float:
        """The clock the next request runs on, or the refusals made between two."""
        if self.closing is not None and self.closing.is_set():
            raise RebuildUnavailable(
                f"this machine is closing, before {what}: every leaf built is kept, so "
                "sending the package again goes on from here",
                transient=True,
            )
        left = self.until - self.clock()
        if left <= 0:
            done = self.progress.done
            raise RebuildRefused(
                f"rebuilding this kit took longer than the "
                f"{self.settings.import_kit_budget_secs:g} s an import is "
                f"given, before {what}: {done} of its {len(self.plan.leaves)} leaves are kept, "
                "so sending the package again goes on from here",
                too_large=True,
            )
        return min(self.settings.bake_exec_timeout_secs, left)

    async def _held(self, number: int) -> bytes | None:
        leaf = self.plan.leaves[number]
        try:
            found = await asyncio.to_thread(
                self.solids.held, leaf.key, self.settings.worker_measure_max_bytes
            )
        except SolidRefused as refused:
            raise RebuildRefused(f"{self._named(number)} cannot be sent: {refused}") from None
        return None if found is None else found[0]

    async def _asked(self, build: dict, out: Path, kinds: tuple[str, ...], wall: float, what: str):
        """One request to the worker for ``build``, its unavailable answers raised."""
        result = await asyncio.to_thread(
            run_items,
            build,
            export_dir=str(out),
            kinds=kinds,
            check=CheckRequest(order=[0]) if len(build["parts"]) == 1 else None,
            config=self.settings,
            wall=wall,
            kit=True,
        )
        if result.unavailable:
            logger.warning("%s could not be sent to the worker: %s", what, result.error)
            raise _no_result(what, "built", result)
        return result

    async def leaves(self) -> list[Placed]:
        """Have every leaf: built and stored unless the store holds it, and its solid's
        files copied from the store. What places each, its volume in the kit's
        units and the box it stands in at its own origin, in millimetres.

        The files are the ones the store keeps beside the solid, made when it
        was stored and held to the digests its record states, so a leaf the
        store holds costs a copy and no process. One stored before those files
        were kept has them made once, of its stored solid, and kept from then.

        What this kit could never keep of a leaf is refused as the leaf is
        had, and not once every other is built: a solid past what the store
        takes, files past what an import keeps of a kit, and a mesh the whole
        cannot place.
        """
        had: list[Placed | None] = [None] * len(self.plan.leaves)
        if self.plan.scale != 1.0:
            return await self._leaves_at_scale(had)
        waiting: list[int] = []
        for number in range(len(had)):
            self.progress.index, self.progress.id = number + 1, self.plan.ids[number]
            self._wall(self._named(number))
            had[number] = await self._taken(number)
            if had[number] is not None:
                await self._used(number)
            elif await self._filled(number):
                had[number] = await self._surely_taken(number)
            if had[number] is None:
                waiting.append(number)
            else:
                self.progress.done += 1

        async def stored(number: int) -> None:
            had[number] = await self._surely_taken(number)
            self.progress.done += 1

        await self._rounds(waiting, stored)
        return had

    async def _leaves_at_scale(self, had: list[Placed | None]) -> list[Placed]:
        """:meth:`leaves` for a kit in other units than millimetres.

        The store keeps a solid and its files in the solid's own units, since
        no key names a scale; so a kit's files, which are in millimetres, are
        written of each stored solid at the kit's scale by the worker, several
        solids a request, side by side, each in a process of its own that runs
        no code. Every leaf the store lacks is built and stored first.
        """
        waiting: list[int] = []
        for number in range(len(had)):
            self.progress.index, self.progress.id = number + 1, self.plan.ids[number]
            self._wall(self._named(number))
            if await self._held(number) is None:
                waiting.append(number)
            else:
                await self._used(number)
                self.progress.done += 1

        async def stored(number: int) -> None:
            self.progress.done += 1

        await self._rounds(waiting, stored)
        # Every leaf is kept by now, which is what is counted; what is left is
        # each one's files, written in the kit's millimetres.
        self.progress.phase = "writing files"
        cap = self.settings.worker_measure_max_bytes
        batch: list[tuple[int, bytes]] = []
        for number in range(len(had)):
            solid = await self._kept(number)
            if batch and (
                len(batch) == ROUND_MOST or sum(len(data) for _, data in batch) + len(solid) > cap
            ):
                await self._written_at_scale(batch, had)
                batch = []
            batch.append((number, solid))
        if batch:
            await self._written_at_scale(batch, had)
        return had

    async def _written_at_scale(
        self, batch: list[tuple[int, bytes]], had: list[Placed | None]
    ) -> None:
        """Have the worker write the files of the stored solids in ``batch`` at the kit's
        scale, in one request, and keep them as the kit's; what places each goes
        into ``had``. A solid whose files were not written in company is sent
        once more alone, and refuses the import only for what is said of it
        then: the solids of a request share its clock."""
        for again in await self._written_together(batch, had):
            await self._written_together([again], had)

    async def _written_together(
        self, batch: list[tuple[int, bytes]], had: list[Placed | None]
    ) -> list[tuple[int, bytes]]:
        """:meth:`_written_at_scale` for one request: the solids of ``batch`` it sent in
        company whose files the worker did not write."""
        again: list[tuple[int, bytes]] = []
        first = self._named(batch[0][0])
        wall = self._wall(f"the files of {first} were written")
        self.progress.index, self.progress.id = batch[0][0] + 1, self.plan.ids[batch[0][0]]
        outs = [self.directory / f"leaf-{number}" for number, _ in batch]
        held: list[int] = []
        try:
            for out in outs:
                await asyncio.to_thread(out.mkdir)
                held.append(os.open(out, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW))
            results = await asyncio.to_thread(
                measure_each,
                [solid for _, solid in batch],
                _part(0, _UNTURNED),
                into=held,
                scale=self.plan.scale,
                config=self.settings,
                wall=wall,
                kit=True,
            )
            for (number, solid), out, result in zip(batch, outs, results, strict=True):
                named = self._named(number)
                if result.unavailable:
                    logger.warning("the files of %s were not written: %s", named, result.error)
                    raise _no_result(f"the files of {named}", "written", result)
                if not result.ok:
                    if len(batch) > 1:
                        again.append((number, solid))
                        continue
                    if result.timed_out:
                        raise self._late(named, wall)
                    raise RebuildRefused(
                        f"the files of {named} could not be written: {_said(result.error)}"
                    )
                box = _box_of(result)
                if result.volume is None or box is None:
                    raise RebuildRefused(f"the worker measured nothing of {named}")
                await self._keep(number, out)
                had[number] = Placed(result.volume, box)
        finally:
            for descriptor in held:
                os.close(descriptor)
            for out in outs:
                await asyncio.to_thread(shutil.rmtree, out, ignore_errors=True)
        return again

    async def _rounds(self, waiting: list[int], stored) -> None:
        """Build and store the leaves ``waiting``, a round of them a request, and await
        ``stored`` with each one's number once the store holds it."""
        alone: list[int] = []
        while waiting or alone:
            if alone:
                sent, by_itself = [alone.pop(0)], True
            else:
                sent, by_itself = waiting[:ROUND_MOST], False
                del waiting[:ROUND_MOST]
            again = await self._round(sent, by_itself)
            later = [number for number in sent if again.get(number) == "later"]
            if len(later) == len(sent):
                raise RebuildUnavailable(
                    f"the build worker started none of the {len(sent)} leaves it was sent"
                )
            for number in sent:
                if number not in again:
                    await stored(number)
                elif again[number] != "later":
                    alone.append(number)
            waiting[:0] = later

    async def _taken(self, number: int) -> Placed | None:
        """Copy the files the store keeps of leaf ``number`` into the kit's directory, as
        the files of its solid; ``None`` where the store keeps none."""
        leaf = self.plan.leaves[number]
        out = self.directory / f"leaf-{number}"
        await asyncio.to_thread(out.mkdir)
        try:
            placed = await asyncio.to_thread(self.solids.placed, leaf.key, out)
            if placed is None:
                return None
            await self._keep(number, out)
            return placed
        finally:
            await asyncio.to_thread(shutil.rmtree, out, ignore_errors=True)

    async def _keep(self, number: int, out: Path) -> None:
        """Keep the mesh and the STEP in ``out`` as the files of solid ``number`` of the
        kit, or refuse what the kit could never keep of them."""
        named = self._named(number)
        for kind, written in (("solid_glb", LEVELS[0]), ("solid_step", STEP)):
            source = out / written
            if not source.is_file() or source.is_symlink():
                raise RebuildRefused(f"the worker wrote no {written} of {named}")
            self.kept += source.stat().st_size
            source.rename(self.directory / solid_file(kind, number))
        if self.kept > MOST_KIT_KEPT_BYTES:
            raise RebuildRefused(
                f"by {named} this kit's solids came to {self.kept} bytes of files, and an "
                f"import keeps at most {MOST_KIT_KEPT_BYTES} bytes of a kit",
                too_large=True,
            )
        try:
            await asyncio.to_thread(
                scene_mesh.check_instanced, self.directory / solid_file("solid_glb", number)
            )
        except (OSError, ValueError) as undrawn:
            raise RebuildRefused(
                f"the mesh of {named} cannot be placed in the kit's whole: {undrawn}",
                too_large=isinstance(undrawn, scene_mesh.UsesPast),
            ) from None

    async def _surely_taken(self, number: int) -> Placed:
        placed = await self._taken(number)
        if placed is None:
            raise RebuildRefused(
                f"the store keeps no mesh and STEP of {self._named(number)} to place it by"
            )
        return placed

    async def _used(self, number: int) -> None:
        try:
            await self.store.touch_nodes([self.plan.leaves[number].key])
        except Exception:
            logger.warning("could not record the use of a kit's stored leaf", exc_info=True)

    async def _filled(self, number: int) -> bool:
        """Whether the store holds leaf ``number`` with the files that place it, once
        they are made of its stored solid where it holds it without them."""
        leaf, named = self.plan.leaves[number], self._named(number)
        if await self._held(number) is None:
            return False
        await self._used(number)
        try:
            return await complete_solid(
                self.store,
                self.solids,
                leaf.key,
                recipe=leaf.recipe,
                params=leaf.params,
                types=leaf.types,
            )
        except (SolidRefused, ItemKeyError) as refused:
            raise RebuildRefused(
                f"the files of {named} could not be written: {_said(str(refused))}"
            ) from None

    async def _round(self, numbers: list[int], alone: bool) -> dict[int, str]:
        """Send the leaves ``numbers`` to the worker in one request, and store each it built.

        Each leaf not built that is worth another try, by why
        (:data:`cadless.worker.AGAIN`); a leaf it names in no way is stored.
        ``alone`` sends them to be built one at a time with a leaf's whole
        budget: nothing is then tried again, and what the worker says of a
        leaf refuses the import. The leaves built are stored before anything
        is refused, so none of them is built again.
        """
        plan, first = self.plan, self._named(numbers[0])
        wall = self._wall(first)
        self.progress.index, self.progress.id = numbers[0] + 1, plan.ids[numbers[0]]
        self.progress.flight = tuple((number + 1, plan.ids[number]) for number in numbers)
        out = self.directory / f"round-{numbers[0]}"
        await asyncio.to_thread(out.mkdir)
        try:
            result = await asyncio.to_thread(
                run_leaves,
                [
                    {
                        "key": plan.leaves[number].key,
                        "recipe": plan.leaves[number].recipe,
                        "params": plan.leaves[number].params,
                    }
                    for number in numbers
                ],
                export_dir=str(out),
                config=self.settings,
                wall=wall,
                lasting=None if alone else ROUND_SECS,
                alone=alone,
            )
            if result.unavailable:
                logger.warning("%s could not be sent to the worker: %s", first, result.error)
                raise _no_result(first, "built", result)
            said = result.solids
            if (
                said is None
                or [entry["key"] for entry in said] != [plan.leaves[n].key for n in numbers]
                or any(entry["hit"] for entry in said)
            ):
                if result.timed_out:
                    raise self._late(first, wall)
                raise RebuildRefused(f"{first} was not built: {_said(result.error)}")
            again: dict[int, str] = {}
            refused: RebuildRefused | None = None
            built: list[tuple[int, Path, str | None]] = []
            most = self.settings.worker_measure_max_bytes
            for place, (number, entry) in enumerate(zip(numbers, said, strict=True)):
                named = self._named(number)
                if entry["error"] is None:
                    size = await asyncio.to_thread(_size_of, out / leaf_file(place))
                    if size is not None and size > most:
                        # Stored, it could be sent to no measurement, this import's
                        # included: said now, with the limit, and not as a solid
                        # the store lost.
                        refused = refused or RebuildRefused(
                            f"{named} is a solid of {size} bytes, and no solid past {most} "
                            "bytes is stored or measured (CADLESS_WORKER_MEASURE_MAX_BYTES, "
                            "set on the API and the worker alike)",
                            too_large=True,
                        )
                    else:
                        built.append((number, out / leaf_file(place), entry.get("toolchain")))
                elif not alone and entry.get("again") is not None:
                    again[number] = entry["again"]
                elif result.timed_out:
                    refused = refused or self._late(named, wall)
                else:
                    refused = refused or RebuildRefused(
                        f"{named} was not built: {_said(entry['error'])}"
                    )
            # Stored before anything is refused: whatever refuses the import
            # from here, no leaf built is built again.
            unstored = await _stored_all(
                self.store,
                self.solids,
                [(file, plan.leaves[number], built_on) for number, file, built_on in built],
                plan.toolchains,
            )
            for (number, _file, _built_on), why in zip(built, unstored, strict=True):
                if why is None:
                    self.progress.built += 1
                else:
                    refused = refused or RebuildRefused(f"{self._named(number)} was {_said(why)}")
            if refused is not None:
                raise refused
            return again
        finally:
            self.progress.flight = ()
            await asyncio.to_thread(shutil.rmtree, out, ignore_errors=True)

    async def _kept(self, number: int) -> bytes:
        """The stored solid of leaf ``number``, which this rebuild had: built and stored
        again where the store has let it go since, as it may a solid no one
        holds."""
        held = await self._held(number)
        if held is not None:
            return held
        named = self._named(number)
        logger.info("the store let go of %s while its kit was rebuilt: built again", named)
        await self._round([number], alone=True)
        held = await self._held(number)
        if held is None:
            raise RebuildRefused(f"the store did not keep {named}, built a second time")
        return held

    def _late(self, named: str, wall: float) -> RebuildRefused:
        # On a clock the budget cut short, running out of it is the import
        # being too large, not the leaf failing to build.
        return RebuildRefused(
            f"{named} did not build within {wall:g} s",
            too_large=wall < self.settings.bake_exec_timeout_secs,
        )

    async def whole(self, parts: list[dict]) -> tuple[float, tuple[float, float, float]] | str:
        """Put the whole kit together and measure it in one process, where it is small
        enough to: its STEP, and the motion measured between its parts, written
        beside its solids. The whole's volume and box, in the kit's units; or,
        where the kit is past what one process is asked or that process did
        not finish, a clause saying which, the kit then being kept without its
        measured motion, and with the STEP :meth:`whole_step` writes."""
        plan = self.plan
        if len(plan.parts) > WHOLE_MOST_PARTS:
            return (
                f"It places {len(plan.parts)} parts, more than the {WHOLE_MOST_PARTS} one "
                "process measures the motion between"
            )
        cap = self.settings.worker_measure_max_bytes
        sent: list[bytes] = []
        for number in range(len(plan.leaves)):
            sent.append(await self._kept(number))
            if sum(map(len, sent)) > cap:
                return f"Its solids hold more than the {cap} bytes one measurement carries"
        wall = self._wall("its whole was put together")
        out = self.directory / "whole"
        await asyncio.to_thread(out.mkdir)
        try:
            build = {
                "name": "",
                "solids": [
                    {"key": leaf.key, "brep": base64.b64encode(data).decode("ascii")}
                    for leaf, data in zip(plan.leaves, sent, strict=True)
                ],
                "parts": list(plan.parts),
                "export_scale": plan.scale,
            }
            del sent
            result = await self._asked(build, out, ("step",), wall, "the kit's whole")
            written = out / ASSEMBLY_FILES["assembly_step"]
            unfinished = "The process putting its whole together did not finish"
            if not result.ok or result.volume is None or result.bbox is None:
                logger.info("a kit's whole was not put together: %r", result.error)
                return unfinished
            if not written.is_file() or written.is_symlink():
                return unfinished
            written.rename(self.directory / written.name)
            if len(parts) > 1:
                await asyncio.to_thread(_write_motion, result, parts, self.directory)
            return result.volume, tuple(result.bbox)
        finally:
            await asyncio.to_thread(shutil.rmtree, out, ignore_errors=True)

    async def whole_step(self) -> str | None:
        """Write the whole's STEP from the kit's stored solids, with nothing measured, for
        a kit whose whole no one process measured: ``None`` once it is kept
        beside the kit's files, or a clause saying why it is not.

        One request to the worker, of each distinct solid once and every part's
        placement: the process there runs no code, holds a solid once however
        many parts place it, and is held to the memory a whole is given and to the
        cap on one file, on the clock a leaf has or what is left of the kit's
        budget. So it is asked only of a kit within the parts and the solid
        bytes the operator set for a whole, and a kit past either is not sent.
        Called once the kit's other files are written: a STEP that would take
        them past what an import keeps of a kit is dropped, and the kit kept
        without it.

        The kit is imported without the file wherever the worker took the
        request and did not write it, and where the kit's budget is spent
        before it is asked: every leaf is built and every other file written
        by then, and the kit is not refused for a file it can do without.
        Raises :class:`~cadless.catalog.rebuild.RebuildUnavailable` where no
        worker took it, as for any request of the kit's: sent again, the
        import goes on from its stored leaves. So does a worker of an earlier
        release, which has no route for it: the two are of one release or the
        import says they are not, and a kit kept without its file there would
        leave the mismatch standing with nothing said of it.

        The file's header states no time it was written at, as a stored
        solid's states none, so the same kit imported twice keeps the same
        bytes.
        """
        plan, settings = self.plan, self.settings
        spent = (
            f"The {settings.import_kit_budget_secs:g} s an import is given to rebuild a kit "
            "(CADLESS_IMPORT_KIT_BUDGET_SECS) were spent before its whole STEP was written"
        )
        if self.until - self.clock() <= 0:
            return spent
        most = settings.import_kit_whole_max_parts
        if len(plan.parts) > most:
            return (
                f"It places {len(plan.parts)} parts, more than the {most} a whole STEP is "
                "written of (CADLESS_IMPORT_KIT_WHOLE_MAX_PARTS)"
            )
        cap = settings.worker_whole_max_bytes
        sent: list[bytes] = []
        for number in range(len(plan.leaves)):
            sent.append(await self._kept(number))
            if sum(map(len, sent)) > cap:
                return (
                    f"Its solids hold more than the {cap} bytes a whole STEP is written from "
                    "(CADLESS_WORKER_WHOLE_MAX_BYTES, set on the API and the worker alike)"
                )
        what = "the kit's whole STEP"
        try:
            wall = self._wall("its whole STEP was written")
        except RebuildRefused:
            # Spent while the solids were read: the same answer as before them.
            return spent
        out = self.directory / "whole"
        await asyncio.to_thread(out.mkdir)
        try:
            kit = {"name": "", "solids": sent, "parts": list(plan.parts)}
            del sent
            result = await asyncio.to_thread(
                write_whole,
                kit,
                export_dir=str(out),
                scale=plan.scale,
                config=settings,
                wall=wall,
            )
            del kit
            if result.unavailable:
                logger.warning("%s could not be sent to the worker: %s", what, result.error)
                raise _no_result(what, "written", result, _NO_WHOLE_ROUTE)
            if result.timed_out:
                return f"Its whole STEP was not written within {wall:g} s"
            written = out / ASSEMBLY_FILES["assembly_step"]
            if not result.ok:
                logger.info("a kit's whole STEP was not written: %r", result.error)
                return f"Its whole STEP could not be written ({_said(result.error)})"
            if not written.is_file() or written.is_symlink():
                return "Its whole STEP could not be written (the worker left none)"
            size = written.stat().st_size
            kept = await asyncio.to_thread(_files_bytes, self.directory)
            if kept + size > MOST_KIT_KEPT_BYTES:
                return (
                    f"Its whole STEP of {size} bytes would take the kit's files past the "
                    f"{MOST_KIT_KEPT_BYTES} bytes an import keeps of a kit"
                )
            await asyncio.to_thread(undate_step_file, written)
            written.rename(self.directory / written.name)
            return None
        finally:
            await asyncio.to_thread(shutil.rmtree, out, ignore_errors=True)

    async def box(
        self, parts: list[dict], boxes: list[scene_mesh.Box]
    ) -> tuple[float, float, float]:
        """The sides of the box the whole kit stands in, in the kit's units, from the
        box each part stands in.

        A part turned onto the axes stands in its solid's own box, turned and
        moved, which is exact. Any other turn of a solid is measured by the
        kernel, the solid placed at that turn in a process of its own, once
        for each such turn of each solid; so every part's box is the kernel's,
        and the whole's is the box around them.
        """
        turned: dict[tuple[int, tuple[float, ...]], scene_mesh.Box] = {}
        placed: list[scene_mesh.Box] = []
        for part in parts:
            turn = _turn_of(part["location"])
            if _on_axes(turn):
                placed.append(
                    scene_mesh.placed_box(boxes[part["solid"]], _matrix(part["location"]))
                )
                continue
            known = (part["solid"], turn)
            if known not in turned:
                turned[known] = await self._turned(part["solid"], turn)
            low, high = turned[known]
            move = [part["location"][at] for at in (3, 7, 11)]
            placed.append(
                (
                    tuple(v + m for v, m in zip(low, move, strict=True)),
                    tuple(v + m for v, m in zip(high, move, strict=True)),
                )
            )
        low, high = scene_mesh.union(placed)
        return tuple(h - lo for lo, h in zip(low, high, strict=True))

    async def _turned(self, number: int, turn: tuple[float, ...]) -> scene_mesh.Box:
        """The box leaf ``number`` stands in turned by ``turn`` about its origin, in
        millimetres, as the kernel measures it."""
        named = self._named(number)
        wall = self._wall(f"{named} was measured where it is turned")
        held = await self._kept(number)
        out = self.directory / f"turned-{number}"
        await asyncio.to_thread(out.mkdir)
        try:
            build = {
                "name": "",
                "solids": [
                    {
                        "key": self.plan.leaves[number].key,
                        "brep": base64.b64encode(held).decode("ascii"),
                    }
                ],
                "parts": [_part(0, turn)],
                "export_scale": self.plan.scale,
            }
            # A request names a kind at least: the one file written is not kept.
            result = await self._asked(build, out, ("glb",), wall, named)
            box = _box_of(result) if result.ok else None
            if box is None:
                raise RebuildRefused(
                    f"{named} could not be measured where it is turned: "
                    f"{_said(result.error, 'the worker said no box')}"
                )
            return box
        finally:
            await asyncio.to_thread(shutil.rmtree, out, ignore_errors=True)


async def _stored_all(
    store: Store,
    solids: SolidStore,
    built: list[tuple[Path, ResolvedLeaf, str | None]],
    toolchains: dict[frozenset[str], str],
) -> list[str | None]:
    """Store the leaves the worker built, each ``(its file, the leaf, the toolchain its
    report names)``, measured together: for each, ``None`` once it is stored
    under its key, or why it was not."""
    answers: list[str | None] = [None] * len(built)
    apart: dict[int, Path] = {}
    try:
        for n, (file, leaf, _built_on) in enumerate(built):
            try:
                alone = await asyncio.to_thread(_set_apart, file)
            except OSError as failed:
                logger.warning("the leaf %s could not be set apart to store: %s", leaf.key, failed)
                answers[n] = f"built, but not stored: {failed}"
                continue
            if alone is None:
                answers[n] = "built, but not taken out of staging"
            else:
                apart[n] = alone
        kept = await store_solids(
            store,
            solids,
            [
                {
                    "source": apart[n],
                    "recipe": built[n][1].recipe,
                    "params": built[n][1].params,
                    "types": built[n][1].types,
                    "built_on": built[n][2],
                }
                for n in apart
            ],
            toolchains=toolchains,
        )
        for n, stored in zip(apart, kept, strict=True):
            leaf = built[n][1]
            if isinstance(stored, Stored):
                if stored.key != leaf.key:
                    # Keyed again in the store, under a toolchain that changed in between.
                    answers[n] = f"built, but stored under another key: {stored.key}"
                continue
            if isinstance(stored, ItemKeyError | SolidRefused):
                # Quoted: a refusal can repeat what the worker said.
                logger.info("the leaf %s was built but not stored: %r", leaf.key, str(stored))
            else:
                logger.warning("the leaf %s could not be stored: %r", leaf.key, stored)
            answers[n] = f"built, but not stored: {stored}"
    finally:
        for alone in apart.values():
            await asyncio.to_thread(shutil.rmtree, alone, ignore_errors=True)
    return answers


def _part(solid: int, turn: tuple[float, ...]) -> dict:
    """The one part of a kit of one solid, placing it turned by ``turn`` at the origin."""
    location = [*turn[0:3], 0.0, *turn[3:6], 0.0, *turn[6:9], 0.0]
    return {
        "name": PART,
        "path": [],
        "group_ids": [],
        "color": None,
        "solid": solid,
        "location": location,
    }


def _said(error: str | None, otherwise: str = "the worker did not say why") -> str:
    """What the worker said of a leaf, as a refusal repeats it: a recipe's own error is
    the kit's text, so it is cut to the length a refusal tells and every
    character a terminal or a log would act on is written as its escape,
    first, so the length told is the length kept."""
    return told(shown(error)) if error else otherwise


def _files_bytes(directory: Path) -> int:
    """The bytes of the files directly in ``directory``, links not followed."""
    return sum(
        entry.stat(follow_symlinks=False).st_size
        for entry in os.scandir(directory)
        if entry.is_file(follow_symlinks=False)
    )


def _size_of(path: Path) -> int | None:
    try:
        return path.stat().st_size
    except OSError:
        return None


def _box_of(result: ExecResult) -> scene_mesh.Box | None:
    """The box the one part measured stands in, in millimetres, or ``None`` where the
    worker said none that reads."""
    measured = result.assembly
    boxes = None if measured is None else measured.placed_boxes
    if not boxes or len(boxes) != 1 or len(boxes[0]) != 6:
        return None
    box = [float(value) for value in boxes[0]]
    if not all(math.isfinite(value) for value in box):
        return None
    return (box[0], box[1], box[2]), (box[3], box[4], box[5])


def _write_motion(result: ExecResult, parts: list[dict], directory: Path) -> None:
    """Write the motion the whole's measurement found beside the kit's files, as a
    run of the kit's script has it written."""
    from cadless.pipeline import write_measured_motion  # noqa: PLC0415 - imports the catalog

    write_measured_motion(result, parts, str(directory))
