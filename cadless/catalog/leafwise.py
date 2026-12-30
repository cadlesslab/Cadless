"""A kit rebuilt leaf by leaf, so an import never builds a whole kit in one process.

A format-2 package opens as one step, the kit's flattened script
(:mod:`cadless.catalog.flatten`). Run as a script, that step builds every recipe
of the kit in one process, then meshes, writes and measures all of it there,
and keeps nothing until it ends: a kit of a few hundred recipes then needs more
time than a step's clock and more memory than a worker has, and a kill loses
all of it. So an import does not run the script. It builds what the script
would: each distinct leaf of the kit's closure, keyed as the solid store keys
it, in a process of its own on the build worker, stored under its key as soon
as it is built, so an import cut short is taken up where it stopped by sending
the package again.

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
  (:func:`cadless.scene_mesh.write_instanced`), with no kernel. The whole STEP,
  and the motion measured between the parts, need every solid in one process:
  they are made only for a kit of at most :data:`WHOLE_MOST_PARTS` parts whose
  solids one measurement may carry, and a larger kit keeps neither.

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
import logging
import math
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
from cadless.closure import ClosureRefused, ResolvedLeaf, _stored, resolve
from cadless.config import Settings
from cadless.item_key import ItemKeyError
from cadless.solid_store import SolidRefused, SolidStore
from cadless.store import Store
from cadless.worker import ExecResult, ToolchainUnnamed, named_toolchain, run_items

logger = logging.getLogger(__name__)

#: Seconds one import may spend rebuilding a kit, counted from its first leaf;
#: past them it starts nothing more, and is refused as too large with every
#: leaf it built kept, so the same package sent again goes on from there.
#:
#: A policy, held by a test: it is the most of the build worker one import can
#: take, a hostile kit's included. Each leaf is one process at a time on the
#: bake clock, so this is also the most processor time an import takes, times
#: the worker's processors. Set at twice what a kit of some three hundred
#: recipes was measured to take from an empty store on a worker of two
#: processors. Lowering it refuses such a kit on its first import, though
#: sending it again goes on; raising it lets one sender hold a worker's turns
#: for longer.
KIT_BUDGET_SECS = 6 * 3600.0

#: The most parts of a kit whose whole is also put together in one process, for
#: the whole STEP and the motion measured between its parts. That process holds
#: every solid at once and writes a file of each part on its way, so it is
#: bounded by the parts as a step kept in part files is
#: (:data:`cadless.catalog.rebuild.MOST_PARTS`), and by the bytes one
#: measurement may carry. A policy, held by a test: raising it has an import
#: try a process a large kit cannot finish, on every import of it.
WHOLE_MOST_PARTS = 64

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
    with, by the helpers each calls. ``scale`` takes the kit's units to
    millimetres.
    """

    leaves: tuple[ResolvedLeaf, ...]
    ids: tuple[str, ...]
    parts: tuple[dict, ...]
    toolchains: dict[frozenset[str], str]
    scale: float


@dataclass
class Progress:
    """How far a kit's rebuild has come, for whoever reads the import's job."""

    total: int = 0
    done: int = 0
    built: int = 0
    index: int | None = None
    id: str | None = None
    phase: str = "reading"
    started: float = field(default_factory=time.monotonic)

    def view(self) -> dict:
        """What a reader of the job is told: the leaves had of the kit's, how many of
        them were built rather than read from the store, the leaf being worked
        on by its number and its item's id, and the seconds gone."""
        said: dict = {
            "phase": self.phase,
            "leaves": self.total,
            "leaves_done": self.done,
            "leaves_built": self.built,
            "elapsed_secs": round(time.monotonic() - self.started, 1),
        }
        if self.index is not None:
            said["leaf"] = {"index": self.index, "id": self.id}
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
    as the solid store keys it; ``None`` where the root is one solid.

    A root that is one solid opens as its own recipe, which one process builds
    as it always has: its script is run. Every other root is a kit, and its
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

    One leaf at a time, each in a process of its own on the build worker, on
    the bake clock or what is left of :data:`KIT_BUDGET_SECS` where that is
    less; each stored under its key as soon as it is built, before the next is
    started. A leaf the store holds is not built: its files are written from
    the stored solid. Between two leaves the worker is free for any other
    build, and takes the one that has waited longest.

    Raises :class:`~cadless.catalog.rebuild.RebuildRefused` naming the leaf, by
    its number among the kit's and its item's id, that did not build, did not
    build in time, or could not be stored, with what the worker said of it --
    of a leaf killed for its memory, how much it had reached and how much a
    leaf may take; and, as too large, where the budget ran out, saying how
    many leaves are kept. Raises
    :class:`~cadless.catalog.rebuild.RebuildUnavailable` where the worker gave
    nothing, as transient where it was busy or this machine is closing. Either
    way every leaf built so far stays stored.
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
    deadline = clock() + KIT_BUDGET_SECS
    rebuild = _Rebuild(plan, directory, store, solids, settings, progress, closing, clock, deadline)
    volumes: list[float] = []
    boxes: list[scene_mesh.Box] = []
    for number in range(len(plan.leaves)):
        volume, box = await rebuild.leaf(number)
        volumes.append(volume)
        boxes.append(box)
        progress.done = number + 1
    progress.index = progress.id = None
    progress.phase = "putting together"
    placed = [_in_millimetres(part["location"], plan.scale) for part in plan.parts]
    parts = [
        {"index": at, "name": part["name"], "solid": part["solid"], "location": location}
        for at, (part, location) in enumerate(zip(plan.parts, placed, strict=True))
    ]
    whole = await rebuild.whole(parts)
    if whole is not None:
        volume, bbox = whole
    else:
        volume = math.fsum(volumes[part["solid"]] for part in plan.parts)
        bbox = await rebuild.box(parts, boxes)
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
            "assembly_step": whole is not None,
            "seconds": round(clock() - (deadline - KIT_BUDGET_SECS), 1),
            "note": _NOTE if whole is not None else _NOTE + " " + _NO_WHOLE,
        },
    )


_NOTE = (
    "This kit was rebuilt leaf by leaf: each distinct solid in a process of its own, "
    "stored under its key. Its script is kept and keyed as the item's step, and was not run."
)
_NO_WHOLE = (
    f"It places more than {WHOLE_MOST_PARTS} parts or holds more than one measurement "
    "carries, so no STEP of the whole and no measured motion is kept; each solid's STEP is."
)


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


def _in_millimetres(location: list[float], scale: float) -> list[float]:
    """A part's location in the kit's units as one in millimetres: its move scaled."""
    return [value * scale if at % 4 == 3 else value for at, value in enumerate(location)]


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
                f"rebuilding this kit took longer than the {KIT_BUDGET_SECS:g} s an import is "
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
        )
        if result.unavailable:
            logger.warning("%s could not be sent to the worker: %s", what, result.error)
            raise RebuildUnavailable(
                f"{what} could not be built now: the build worker was busy with other builds"
                if result.busy
                else f"{what} could not be built: the build worker gave no result for it",
                transient=result.busy,
            )
        return result

    async def leaf(self, number: int) -> tuple[float, scene_mesh.Box]:
        """Have leaf ``number``: built and stored unless the store holds it, and its
        solid's files written. Its volume, in the kit's units, and the box it
        stands in at its own origin, in millimetres."""
        plan, leaf, named = self.plan, self.plan.leaves[number], self._named(number)
        self.progress.index, self.progress.id = number + 1, plan.ids[number]
        wall = self._wall(named)
        held = await self._held(number)
        if held is not None:
            try:
                await self.store.touch_nodes([leaf.key])
            except Exception:
                logger.warning("could not record the use of a kit's stored leaf", exc_info=True)
        out = self.directory / f"leaf-{number}"
        await asyncio.to_thread(out.mkdir)
        try:
            build = {
                "name": "",
                "solids": [
                    {"key": leaf.key, "brep": base64.b64encode(held).decode("ascii")}
                    if held is not None
                    else {"key": leaf.key, "recipe": leaf.recipe, "params": leaf.params}
                ],
                "parts": [_part(0, _UNTURNED)],
                "export_scale": plan.scale,
            }
            result = await self._asked(build, out, ("glb", "step"), wall, named)
            if held is None:
                said = result.solids[0] if result.solids and len(result.solids) == 1 else None
                if said is None or said["key"] != leaf.key or said["hit"]:
                    if result.timed_out:
                        raise self._late(named, wall)
                    raise RebuildRefused(
                        f"{named} was not built: {result.error or 'the worker did not say why'}"
                    )
                if said["error"] is not None:
                    if result.timed_out:
                        raise self._late(named, wall)
                    raise RebuildRefused(f"{named} was not built: {said['error']}")
                # Stored before anything else is asked of it: whatever refuses
                # the import from here, the leaf is not built again.
                _, unstored = await _stored(
                    self.store,
                    self.solids,
                    out / leaf_file(0),
                    leaf,
                    said.get("toolchain"),
                    plan.toolchains,
                )
                if unstored is not None:
                    raise RebuildRefused(f"{named} was {unstored}")
                self.progress.built += 1
            if not result.ok:
                if result.timed_out:
                    raise self._late(named, wall)
                raise RebuildRefused(
                    f"the files of {named} could not be written: "
                    f"{result.error or 'the worker did not say why'}"
                )
            box = _box_of(result)
            if result.volume is None or box is None:
                raise RebuildRefused(f"the worker measured nothing of {named}")
            for kind, written in (("solid_glb", "model.glb"), ("solid_step", "model.step")):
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
            return result.volume, box
        finally:
            await asyncio.to_thread(shutil.rmtree, out, ignore_errors=True)

    def _late(self, named: str, wall: float) -> RebuildRefused:
        # On a clock the budget cut short, running out of it is the import
        # being too large, not the leaf failing to build.
        return RebuildRefused(
            f"{named} did not build within {wall:g} s",
            too_large=wall < self.settings.bake_exec_timeout_secs,
        )

    async def whole(self, parts: list[dict]) -> tuple[float, tuple[float, float, float]] | None:
        """Put the whole kit together in one process, where it is small enough to:
        its STEP, and the motion measured between its parts, written beside its
        solids. The whole's volume and box, in the kit's units, or ``None``
        where the kit is past what one process is asked, or that process did
        not finish: the kit is then kept without either file."""
        plan = self.plan
        if len(plan.parts) > WHOLE_MOST_PARTS:
            return None
        cap = self.settings.worker_measure_max_bytes
        sent: list[bytes] = []
        for number in range(len(plan.leaves)):
            held = await self._held(number)
            if held is None:
                raise RebuildRefused(f"the store no longer holds {self._named(number)}")
            sent.append(held)
            if sum(map(len, sent)) > cap:
                return None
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
            if not result.ok or result.volume is None or result.bbox is None:
                logger.info("a kit's whole was not put together: %s", result.error)
                return None
            if not written.is_file() or written.is_symlink():
                return None
            written.rename(self.directory / written.name)
            if len(parts) > 1:
                await asyncio.to_thread(_write_motion, result, parts, self.directory, plan.scale)
            return result.volume, tuple(result.bbox)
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
        return tuple((h - lo) / self.plan.scale for lo, h in zip(low, high, strict=True))

    async def _turned(self, number: int, turn: tuple[float, ...]) -> scene_mesh.Box:
        """The box leaf ``number`` stands in turned by ``turn`` about its origin, in
        millimetres, as the kernel measures it."""
        named = self._named(number)
        wall = self._wall(f"{named} was measured where it is turned")
        held = await self._held(number)
        if held is None:
            raise RebuildRefused(f"the store no longer holds {named}")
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
                    f"{result.error or 'the worker said no box'}"
                )
            return box
        finally:
            await asyncio.to_thread(shutil.rmtree, out, ignore_errors=True)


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


def _write_motion(result: ExecResult, parts: list[dict], directory: Path, scale: float) -> None:
    """Write the motion the whole's measurement found beside the kit's files, as a
    run of the kit's script has it written."""
    from cadless.pipeline import write_measured_motion  # noqa: PLC0415 - imports the catalog

    write_measured_motion(result, parts, str(directory), scale)
