"""The solid store: each built solid kept once, under the key the engine computes for it.

A leaf's key (:mod:`cadless.item_key`) names the solid its recipe builds with
its params under one toolchain, so the same leaf on several pages, in several
versions or in several items is one entry. An entry is a directory,
``<root>/<k[:2]>/<k>/``, holding the solid as OCCT binary BREP, the files
exported from it and its record; the database's rows index it.

- **The key is computed here, never taken.** The store keys the recipe and its
  typed params with the toolchain :attr:`SolidStore.toolchain` names for its
  helpers -- the worker's, asked of it, where one builds, and only where it is
  this process's own -- so neither a caller nor a worker chooses the key a solid
  is filed under (ADR-0011 rule 2); what a build says it ran on
  is only checked against that toolchain, and the bytes filed are still the
  caller's. A recipe the key library refuses is not stored.
- **The first write wins.** An entry is written whole and flushed under
  ``.incoming/``, then renamed into place, so a reader never sees half of one and
  of two writers of one key exactly one is kept. A later write is never stored
  over it, and where its solid differs that is logged: a recall is a retirement.
  An entry is believed only once its files are found as its record states; one
  that is not is damaged, and :func:`store_solid` replaces it, unless a stored
  item is keyed by it: that solid is recalled by retiring the item first.
- **Only the API writes it** (ADR-0011 rule 1). Files are taken as a build's are
  taken out of staging: from a directory opened without following a link, each
  a plain file with one link under a fixed name and the store's caps. A source is
  refused where its way, followed link by link, passes through staging, which a
  build can still write, so only the API's own copy is taken. The store refuses
  a root that overlaps the worker's staging, asked again before every write.
- **Measured before it is kept** (ADR-0011 rule 3). The store's own copy of the
  solid, not the build's, is measured before the entry is renamed into place,
  one that replaces a damaged entry included, and what was measured is its
  record's: the volume, box and manifold reading the store holds of a solid
  were taken from the bytes it keeps. A solid that does not measure is not
  stored. Its meshes are made by the same measurement of the same copy, at
  every level from the fine one down, never taken from a build, and a coarser
  one is never larger than the one finer than it.
  :meth:`SolidStore.for_settings` measures on the worker, and only there.
- **Files and rows change together.** :func:`store_solid` and
  :func:`retire_solid` hold the key's lock across a key's files and its rows, so
  neither meets the other half done.
"""

from __future__ import annotations

import ast
import asyncio
import contextlib
import errno
import fcntl
import functools
import hashlib
import itertools
import json
import logging
import math
import os
import re
import shutil
import stat
import threading
import time
import uuid
import warnings
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, BinaryIO

from cadless import held_files, scene_mesh, staging
from cadless.artifact_kinds import LEVEL_FILES
from cadless.assembly_check import CheckRequest
from cadless.assembly_tree import MAX_PARTS
from cadless.config import Settings, settings
from cadless.item_key import (
    DEFINITIONS_VERSION,
    ItemKeyError,
    helpers_called,
    leaf_key,
    part_key,
    toolchain_identity,
)
from cadless.print_fit import _dimensions, _finite
from cadless.staging import StagingRefused
from cadless.store import MERGED_LOD, Blob, NodeInUse, Store
from cadless.worker import (
    ExecResult,
    ToolchainUnnamed,
    accepted_toolchain,
    measure_each,
    measure_solids,
    named_toolchain,
)

logger = logging.getLogger(__name__)

#: The solid itself, which every entry holds.
SOLID = "solid.brep"
#: The solid as a STEP, which an entry holds where its measurement wrote one.
STEP = "model.step"
#: The files an entry holds beside its record, each with the kind its blob row names.
_KINDS = {
    SOLID: "brep",
    STEP: "step",
    "model.glb": "glb",
    **dict.fromkeys(LEVEL_FILES, "glb"),
}
#: Where a measurement writes a solid's meshes, inside the copy it measures: a
#: directory of their own, since taking files into one clears a solid there.
_MESHES_DIR = ".meshes"
_META = "meta.json"
#: Where an entry's record keeps the box its solid stands in, as stored: its low
#: corner and its high. Beside what was measured rather than among it, so a
#: record with one reads as it always has to whatever reads only the rest.
_BOX = "box"
#: The most of an entry's record read. A record a put writes is far smaller; one
#: past this is none it wrote, and is damage rather than parsed whole.
_META_MOST_BYTES = 64 * 1024
_INCOMING = ".incoming"
_RETIRED = ".retired"
_KEY = re.compile(r"[0-9a-f]{64}")
#: The file at a solid store's root naming the database whose rows record its entries.
_RECORDED_BY = "recorded-by"
#: The most of that mark read. An id is far shorter, so a longer mark names no one.
_MARK_MOST_BYTES = 256
_PREFIX = re.compile(r"[0-9a-f]{2}")
#: What opening or reading an entry's record answers where the record itself is
#: damaged: gone, a directory, or a link. Any other error is the reading's, and
#: is passed on rather than taken for damage, which would have a sound entry
#: replaced.
_RECORD_DAMAGED = frozenset({errno.ENOENT, errno.EISDIR, errno.ELOOP})
#: The most links a source's path is followed through before it is refused, as
#: Linux follows no more in one path; past it the way is taken to loop.
_MOST_LINKS = 40
_ROOT = Path("/")
#: How long a waiter sleeps between tries at a key's lock. Polled rather than
#: blocked on in a thread, so a cancelled waiter cannot take the lock afterwards
#: and hold it with nobody left to let it go.
_LOCK_POLL_SECONDS = 0.02
#: How long a cancelled awaiter sleeps between looks at the thread it waits out.
_THREAD_POLL_SECONDS = 0.02


class SolidRefused(ValueError):
    """What the store was asked was refused, and nothing was stored or removed for it."""


class EntryDamaged(SolidRefused):
    """The entry stored under a key is not as its record states, so it is not trusted."""


@dataclass(frozen=True)
class StoredFile:
    name: str
    bytes: int
    sha256: str


@dataclass(frozen=True)
class Measured:
    """What was measured of an entry's solid, as the store keeps it.

    ``bbox`` is the size of its box along x, y and z, in the stored solid's own
    units; ``manifold`` is read as a build's is, ``None`` where it could not be.
    """

    volume: float
    bbox: tuple[float, float, float]
    manifold: bool | None

    @classmethod
    def read(cls, facts: object) -> Measured:
        """``facts`` as a record holds them, ``{"volume", "bbox", "manifold"}``.

        Raises ``ValueError`` where they are not a solid's: a volume that is not
        a finite number above nought, a box that is not three finite numbers of
        nought or more, a volume more than its box holds past what :data:`_HELD`
        allows, or a manifold that is neither true, false nor unknown. The last
        but one is no proof the facts are the solid's, only that no solid could
        have them all.
        """
        if not isinstance(facts, dict) or set(facts) != {"volume", "bbox", "manifold"}:
            raise ValueError(f"the facts measured are not volume, bbox and manifold: {facts!r}")
        volume, bbox, manifold = _finite(facts["volume"]), facts["bbox"], facts["manifold"]
        if volume is None or volume <= 0:
            raise ValueError(f"the volume measured is not above nought: {facts['volume']!r}")
        sides = _dimensions(bbox) if isinstance(bbox, list | tuple) else None
        if sides is None:
            raise ValueError(f"the box measured is not three sizes: {bbox!r}")
        if volume > math.prod(sides) * (1 + _HELD):
            raise ValueError(f"a volume of {volume!r} is more than a box of {bbox!r} holds")
        if manifold is not None and not isinstance(manifold, bool):
            raise ValueError(f"manifold is neither true, false nor unknown: {manifold!r}")
        return cls(volume, sides, manifold)

    def written(self) -> dict:
        """As a record holds it, the form :meth:`read` reads."""
        return {"volume": self.volume, "bbox": list(self.bbox), "manifold": self.manifold}


#: How far past its box's volume a solid's may be measured, as a fraction of it:
#: the two are worked out apart, each to its own precision, and a box is
#: never measured smaller than its solid.
_HELD = 1e-6


#: Each level's mesh file, finest first: what an entry holds of its solid's meshes.
LEVELS = ("model.glb", *LEVEL_FILES)
#: The longest mesher name a level is recorded with.
_MESHER_MAX = 400
#: A members node's one mesh: its leaves' coarsest meshes merged, placed as it places them.
MERGED = LEVEL_FILES[-1]
#: The row a members node whose merge was refused as too large is marked with,
#: so it is not merged again every time its tree is kept. It names no file.
MERGED_REFUSED_LOD = f"{MERGED_LOD};refused"
#: The most a merged coarse mesh may be. It stands in for a sub-assembly until
#: its members arrive, so it is worth fetching only while it is far smaller
#: than they are; past this, the members themselves are the cheaper draw. It
#: also bounds what one merge holds in memory, and each members node's file.
MERGED_MOST_BYTES = 4 * 1024 * 1024
#: The most one keeping of a tree writes of merged meshes, all its members
#: nodes together. Each node's own bound does not bound a tree's: nodes nest,
#: each one merging every leaf under it again, and these files are written by
#: the API, outside a build's own disk bound. Past this, a node is marked as
#: too large, as one past its own bound is, and is drawn by its members: a mark
#: kept with the node, so another tree placing it does not merge it either --
#: a preview given up, where unmarked every keeping would merge it again.
MERGED_BUILD_MOST_BYTES = 16 * MERGED_MOST_BYTES
#: The most a merge reads of its leaves' coarsest meshes, all together: files
#: this size hold more triangles than a merged mesh of :data:`MERGED_MOST_BYTES`
#: can carry, so leaves past it are refused as too large before any is read.
_MERGE_READ_MOST = 4 * MERGED_MOST_BYTES
_READ_CHUNK = 1024 * 1024
_MESH_FILES = frozenset(LEVELS)


@dataclass(frozen=True)
class Mesh:
    """One of an entry's meshes, as its record holds it.

    ``level`` counts from the finest, 0, and names its ``file``; ``linear`` and
    ``angular`` are the deflections it was cut at, the first relative to each
    edge's size and the second in radians, and with ``mesher`` the three are
    what names a mesh beside the leaf's key, which leaves out whatever cuts and
    writes one. ``triangles`` is how many the measurement counted in its file,
    taken at its word as the volume is: what the store records of a solid is
    what the worker measured of it.
    """

    level: int
    file: str
    linear: float
    angular: float
    triangles: int
    mesher: str

    @classmethod
    def read(cls, facts: object) -> Mesh:
        """``facts`` as a record holds them, :meth:`written`'s form.

        Raises ``ValueError`` where they are not a level's: a level that is no
        index of :data:`LEVELS`, or a file other than that level's, a deflection
        that is not a finite number above nought, a count that is not a whole
        number of nought or more, or a mesher that is not one to four hundred
        printable ASCII characters, none of them the semicolon that parts the
        fields of :meth:`named`.
        """
        fields = {"level", "file", "linear", "angular", "triangles", "mesher"}
        if not isinstance(facts, dict) or set(facts) != fields:
            raise ValueError(f"a mesh's facts are not {sorted(fields)}: {facts!r}"[:_SAID])
        level, triangles, mesher = facts["level"], facts["triangles"], facts["mesher"]
        if type(level) is not int or not 0 <= level < len(LEVELS):
            raise ValueError(f"{level!r} is no level"[:_SAID])
        if facts["file"] != LEVELS[level]:
            raise ValueError(f"level {level} is {LEVELS[level]}, not {facts['file']!r}"[:_SAID])
        linear, angular = _finite(facts["linear"]), _finite(facts["angular"])
        if linear is None or linear <= 0 or angular is None or angular <= 0:
            raise ValueError(
                f"level {level}'s deflections are not above nought: "
                f"{facts['linear']!r}, {facts['angular']!r}"[:_SAID]
            )
        if type(triangles) is not int or triangles < 0:
            raise ValueError(f"level {level}'s triangles are not a count: {triangles!r}"[:_SAID])
        if not (
            isinstance(mesher, str)
            and 0 < len(mesher) <= _MESHER_MAX
            and mesher.isascii()
            and mesher.isprintable()
            and ";" not in mesher
        ):
            raise ValueError(f"level {level}'s mesher is not a name: {mesher!r}"[:_SAID])
        return cls(level, LEVELS[level], linear, angular, triangles, mesher)

    def written(self) -> dict:
        """As a record holds it, the form :meth:`read` reads."""
        return {
            "level": self.level,
            "file": self.file,
            "linear": self.linear,
            "angular": self.angular,
            "triangles": self.triangles,
            "mesher": self.mesher,
        }

    def named(self) -> str:
        """The name its blob row files it under, beside its key and kind: all that names it."""
        return (
            f"lod={self.level};linear={self.linear!r};angular={self.angular!r};mesher={self.mesher}"
        )


@dataclass(frozen=True)
class Measurement:
    """What measuring a solid made of it: the facts of the solid, and its meshes, finest first."""

    measured: Measured
    meshes: tuple[Mesh, ...]
    #: The box the solid stands in where it is stored, its low corner and its
    #: high; ``None`` from a measurement that says none. Kept only with the
    #: solid's STEP, which the measurement then wrote beside its meshes.
    box: tuple[float, ...] | None = None


@dataclass(frozen=True)
class Placed:
    """What an entry keeps for whoever places its solid without loading it: its volume
    and the corners of the box it stands in, in the stored solid's own units."""

    volume: float
    box: tuple[tuple[float, float, float], tuple[float, float, float]]


#: Measures a solid, the bytes of the store's own copy, writes its meshes into
#: the directory the second holds open, and returns what it measured and wrote;
#: raises :class:`SolidRefused` where it will not, or cannot. Neither is a path:
#: a directory above the copy swapped for a link would have a path lead the
#: measurement to another solid, and its meshes elsewhere.
Measure = Callable[[bytes, int], Measurement]

#: Measures several solids in one go, each as :data:`Measure` measures one: the
#: bytes of the store's own copy of each and the directory, held open, its
#: files are written into. One answer a solid, in the order asked: what was
#: measured of it, or the refusal of it, which refuses that solid alone.
MeasureEach = Callable[[list[tuple[bytes, int]]], list[Measurement | SolidRefused]]


@dataclass(frozen=True)
class Stored:
    """The entry under ``key`` after a put.

    ``created`` is whether this put wrote it; ``files`` are the files of the
    entry that stands under ``key``, ``measured`` what was measured of its solid
    before it was put in place and ``meshes`` the meshes made of it then,
    whichever put returns them. An entry recorded before meshes were made with
    it has none.
    """

    key: str
    created: bool
    files: tuple[StoredFile, ...]
    measured: Measured
    meshes: tuple[Mesh, ...] = ()


@dataclass
class _Prepared:
    """A put made ready to be put in place: a measured copy, or none where a sound entry stood.

    ``digest`` is of this build's solid, copied or not. ``incoming`` and
    ``claim`` are the copy, under ``.incoming/``, and the lock that keeps a
    sweep from it, until :meth:`unclaim` or :meth:`release` lets both go;
    ``None`` where nothing was copied. Kept across a put that finds the entry
    under its key damaged and the swap that replaces it, so the copy is made and
    measured once, before the swap's transaction.
    """

    key: str
    digest: str | None
    incoming: Path | None = None
    claim: int | None = None
    files: tuple[StoredFile, ...] = ()
    measured: Measured | None = None
    meshes: tuple[Mesh, ...] = ()
    box: tuple[float, ...] | None = None
    #: The damaged entry found under the key, as it stood when found; ``None``
    #: where nothing stood there by then.
    damaged: os.stat_result | None = None
    #: Where the swap set the damaged entry aside, recorded by the thread that
    #: did it, so it is removed even where the swap's awaiter was cancelled.
    set_aside: Path | None = None

    def place(self, prefix: int) -> bool:
        """Rename the copy into ``prefix``, a descriptor of the key's prefix directory,
        unless an entry already stands under the key there."""
        if not _placed(self.incoming, self.claim, self.key, prefix):
            return False
        self.incoming = None
        return True

    def unclaim(self) -> Path | None:
        """Let the claim go, and return the copy to remove where it was not placed; once.

        Nothing here waits on the disk, so a caller on the event loop lets the
        claim go at once, where no cancellation can skip it, and removes the
        copy in a thread; where the process ends first, the sweep removes what
        no put claims any longer.
        """
        incoming, claim, self.incoming, self.claim = self.incoming, self.claim, None, None
        if claim is not None:
            os.close(claim)
        return incoming

    def release(self) -> None:
        """Let the claim go and remove the copy unless it was placed, in this thread; once."""
        incoming = self.unclaim()
        if incoming is not None:
            _discard_in_holder(incoming)


#: Where a measurement of a stored solid places it: where it stands, as stored.
_UNMOVED = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]
#: How much of the worker's own words a refusal repeats.
_SAID = 300


def kit_of(solid: bytes) -> dict:
    """The kit a stored solid is measured as: one part, placing it where it stands."""
    part = {"name": "solid", "path": [], "group_ids": [], "color": None, "solid": 0}
    return {"name": "", "solids": [solid], "parts": [part | {"location": list(_UNMOVED)}]}


def _worker_toolchain(helpers: frozenset[str], cfg: Settings) -> str:
    """The toolchain the worker names for ``helpers``, taken only where it is this
    process's own (:func:`accepted_toolchain`): a store keys with no toolchain a
    worker chooses."""
    return accepted_toolchain(named_toolchain(helpers, cfg), helpers)


def on_the_worker(config: Settings | None = None) -> Measure:
    """A :data:`Measure` that sends the stored solid to the worker alone and reads what it measured.

    The solid goes as a kit of one part placing it where it stands: a solid is
    stored unplaced, its parts place it, so one stored placed is refused there
    rather than measured somewhere else. A solid past what a measurement may
    send is refused before a kit is made of it. The kit is written here rather
    than by the kernel's encoder, so the API never loads the kernel to send it.
    The worker writes the solid's meshes at every level and its STEP in the
    same request, from the solid it measures, and says the box it stands in;
    the files are taken into the directory the store
    holds open and hands over: :func:`measure_solids` is told it as a build's
    export directory.

    Raises :class:`SolidRefused` where no worker answers -- with no worker
    address there is none, and nothing is stored -- where the worker refuses
    the solid or cannot measure it, and where it describes no levels, as a
    worker of a release that makes none does.
    """
    cfg = config or settings

    def measure(solid: bytes, into: int) -> Measurement:
        size = len(solid)
        if size > cfg.worker_measure_max_bytes:
            raise SolidRefused(
                f"the solid is {size} bytes, past the {cfg.worker_measure_max_bytes} "
                "a measurement may send"
            )
        got = measure_solids(
            kit_of(solid),
            export_dir=into,
            kinds=["glb", "step"],
            # Asked only for the box the one part stands in.
            check=CheckRequest(order=[0]),
            config=cfg,
            levels=True,
        )
        return _measurement(got)

    return measure


def _measurement(got: ExecResult) -> Measurement:
    """What the worker's answer ``got`` says it measured of one stored solid.

    Raises :class:`SolidRefused` where it measured nothing, made no meshes, or
    says what is no solid's.
    """
    if not got.ok:
        said = "no worker measured the solid" if got.unavailable else "the solid did not measure"
        # Cut short: what the worker says is the worker's, and the refusal
        # may be passed on to whoever asked for the solid to be stored.
        raise SolidRefused(f"{said}: {str(got.error)[:_SAID]}")
    if got.levels is None:
        raise SolidRefused("the worker made no meshes of the solid")
    try:
        return Measurement(
            Measured.read({"volume": got.volume, "bbox": got.bbox, "manifold": got.manifold}),
            tuple(Mesh.read(level) for level in got.levels),
            _corners(None if got.assembly is None else got.assembly.placed_boxes),
        )
    except ValueError as unread:
        raise SolidRefused(f"the worker's measurement is not a solid's: {unread}") from None


#: A STEP as the writer here opens one, up to the time its header says it was
#: written, which is the group. Anchored at the file's first byte and spelt out
#: to the time, so nothing but that one field of that one header is ever taken
#: for it. A name is a STEP string: any characters, a quote in it written twice.
_STEP_WRITTEN_AT = re.compile(
    rb"\AISO-10303-21;\s*HEADER;\s*"
    rb"FILE_DESCRIPTION\(\('Open CASCADE Model'\),'2;1'\);\s*"
    rb"FILE_NAME\('(?:[^']|'')*','(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})',"
)
#: The time a stored STEP's header states in place of the one it was written at.
_STEP_NO_TIME = b"1970-01-01T00:00:00"


def _undated(step: bytes) -> bytes:
    """``step`` with the time its header says it was written at replaced by one that says
    nothing, byte for byte the same everywhere else.

    A stored solid's STEP is copied into every kit that places the solid, for
    as long as the store keeps it: with the worker's clock in it, the same
    solid stored twice is two files, and each tells its reader when this
    store first measured it. A file that does not open as the writer's does
    is kept as it is and said in the log: its time is not found by guessing.
    """
    found = _STEP_WRITTEN_AT.match(step)
    if found is None:
        logger.warning("a stored STEP's header is not the writer's; its time is left in it")
        return step
    start, end = found.span(1)
    return step[:start] + _STEP_NO_TIME + step[end:]


#: The most of a STEP file read to find its header's time: the header's first
#: lines, with a name as long as a kit's may be.
_STEP_HEAD_BYTES = 4096


def undate_step_file(path: Path) -> bool:
    """Replace, in the STEP file at ``path``, the time its header says it was written at
    by the one a stored solid's states, as :func:`_undated` does of a file's
    bytes; whether it was found and replaced.

    In place, reading only the file's head: a kit's whole STEP is hundreds of
    megabytes, and the time is as many bytes as what replaces it. The file is
    opened without following a link. One that does not open as the writer's
    does is left as it is and said in the log, as a stored solid's is.
    """
    held = os.open(path, os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        found = _STEP_WRITTEN_AT.match(os.pread(held, _STEP_HEAD_BYTES, 0))
        if found is None:
            logger.warning("a whole STEP's header is not the writer's; its time is left in it")
            return False
        os.pwrite(held, _STEP_NO_TIME, found.start(1))
        return True
    finally:
        os.close(held)


def each_on_the_worker(config: Settings | None = None) -> MeasureEach:
    """A :data:`MeasureEach` that sends the stored solids to the worker in one request,
    which measures each apart, side by side, as :func:`on_the_worker` has one
    measured: the same kit of one part, the same files, each into its own
    directory. A solid past what a measurement may send is refused alone,
    before the rest are sent; where no worker took the request, every solid
    is refused with what it said.

    A solid the worker did not measure in company is sent once more alone,
    and what is said of it then is its answer. The solids of a request share
    its clock and the worker's processors, so one cut by the clock, or never
    started on it, says nothing of the solid; alone it has the clock one
    stored by itself has, and is refused only for what refuses it there.
    """
    cfg = config or settings

    def sent_to_the_worker(solids: list[bytes], into: list[int]) -> list[ExecResult]:
        return measure_each(
            solids, kit_of(b"")["parts"][0], into=into, levels=True, config=cfg, kit=True
        )

    def measure(asked: list[tuple[bytes, int]]) -> list[Measurement | SolidRefused]:
        answers: list[Measurement | SolidRefused | None] = [None] * len(asked)
        cap = cfg.worker_measure_max_bytes
        for n, (solid, _into) in enumerate(asked):
            if len(solid) > cap:
                answers[n] = SolidRefused(
                    f"the solid is {len(solid)} bytes, past the {cap} a measurement may send"
                )
        sent = [n for n, answer in enumerate(answers) if answer is None]
        if sent:
            got = sent_to_the_worker([asked[n][0] for n in sent], [asked[n][1] for n in sent])
            for n, one in zip(sent, got, strict=True):
                if not one.ok and not one.unavailable and len(sent) > 1:
                    [one] = sent_to_the_worker([asked[n][0]], [asked[n][1]])
                try:
                    answers[n] = _measurement(one)
                except SolidRefused as refused:
                    answers[n] = refused
        return answers

    return measure


def _corners(boxes: object) -> tuple[float, ...] | None:
    """The one box ``boxes`` holds, as six finite numbers, its low corner no higher than
    its high on any axis; ``None`` for anything else."""
    if not isinstance(boxes, list | tuple) or len(boxes) != 1:
        return None
    box = boxes[0]
    if not isinstance(box, list | tuple) or len(box) != 6:
        return None
    read = [_finite(value) for value in box]
    if any(value is None for value in read):
        return None
    if any(low > high for low, high in zip(read[:3], read[3:], strict=True)):
        return None
    return tuple(read)


class SolidStore:
    """The solid store's files, under ``root``.

    Raises :class:`SolidRefused` where ``root`` and ``staging_root`` overlap once
    their links are resolved: whatever a build runs can write staging, and a
    store inside it, or holding it, would be the build's to write.

    ``cap`` bounds every file the store takes, and ``solid_cap``, where given
    and lower, the solid alone: a store whose solids are measured again on a worker holds
    them to what a measurement may send, so it keeps none it could not measure
    again, while its meshes keep the larger bound.

    ``measure`` is handed the store's own copy of each solid before its entry is
    put in place, with a directory for its meshes; what it returns is the
    entry's record of the solid and of the meshes it wrote, and where it raises,
    nothing is stored. It runs with no key's lock held, since every key sharing
    a prefix would wait on the worker too: a writer that finds a sound entry in
    place measures nothing, and two that find none, or a damaged one, each
    measure their own copy, the one put in place first being kept.

    Only :func:`store_solid` and :func:`retire_solid` are kept apart from each
    other, by the key's lock; :meth:`put` and :meth:`retire` called directly
    take none.
    """

    def __init__(
        self,
        root: Path,
        *,
        staging_root: Path,
        cap: int,
        measure: Measure,
        solid_cap: int | None = None,
        toolchain: Callable[[frozenset[str]], str] = toolchain_identity,
        measure_each: MeasureEach | None = None,
    ):
        self._asked, self._staging = Path(root), Path(staging_root)
        self.root = self._outside_staging()
        self.cap = cap
        self.solid_cap = cap if solid_cap is None else min(cap, solid_cap)
        self.measure = measure
        #: Measures several solids stored together in one go, where there is a
        #: way to; ``None`` where each is measured apart, by :attr:`measure`.
        self.measure_each = measure_each
        #: The toolchain a recipe calling a set of helpers is built on, which it
        #: is keyed with: the worker's, asked of it, where one builds, and only
        #: where it is this process's own.
        self.toolchain = toolchain

    @classmethod
    def for_settings(cls, config: Settings | None = None) -> SolidStore:
        cfg = config or settings
        return cls(
            cfg.data_dir / "solids",
            staging_root=cfg.worker_staging_root,
            cap=cfg.worker_file_max_bytes,
            measure=on_the_worker(cfg),
            measure_each=each_on_the_worker(cfg),
            solid_cap=cfg.worker_measure_max_bytes,
            toolchain=functools.partial(_worker_toolchain, cfg=cfg)
            if cfg.worker_url
            else toolchain_identity,
        )

    def _outside_staging(self) -> Path:
        root, staged = self._asked.resolve(), self._staging.resolve()
        if root.is_relative_to(staged) or staged.is_relative_to(root):
            raise SolidRefused(
                f"the solid store at {root} overlaps the worker's staging at {staged}, "
                "which what a build runs can write"
            )
        return root

    def _writable(self) -> None:
        """Refuse unless the root still resolves where it did, outside staging.

        Asked before every write, not only once: a link put in place since would
        otherwise carry the store's writes into staging.
        """
        if self._outside_staging() != self.root:
            raise SolidRefused(f"the solid store's root no longer resolves to {self.root}")

    def _dir(self, key: str) -> Path:
        if not isinstance(key, str) or not _KEY.fullmatch(key):
            raise SolidRefused(f"{key!r} is not a key")
        return self.root / key[:2] / key

    def key_of(
        self,
        recipe: str,
        params: Mapping[str, object],
        types: Mapping[str, str],
        *,
        toolchains: dict[frozenset[str], str] | None = None,
    ) -> tuple[str, str]:
        """The key ``recipe`` built with ``params`` is stored under, and the toolchain it names.

        The toolchain is :attr:`toolchain`'s for the recipe's helpers: the one it
        is built on. ``toolchains``, where given, holds the toolchain already read
        for each set of helpers, and one read for a set it lacks is kept in it.
        Reading one hashes the engine's files, so a caller keying many leaves
        together passes one, for no longer than it may take those files to stand
        still.

        Raises ``ItemKeyError`` where the recipe cannot be keyed, and
        :class:`SolidRefused` where the worker names no toolchain to key it with,
        or another than this process's.
        """
        helpers = helpers_called(recipe)
        toolchain = None if toolchains is None else toolchains.get(helpers)
        if toolchain is None:
            try:
                toolchain = self.toolchain(helpers)
            except ToolchainUnnamed as unnamed:
                raise SolidRefused(
                    f"there is no toolchain to key the recipe with: {unnamed}"
                ) from None
            if toolchains is not None:
                toolchains[helpers] = toolchain
        return leaf_key(recipe, params, types, toolchain), toolchain

    def entry(self, key: str) -> Path | None:
        """The directory of the entry under ``key``, or ``None`` where there is none."""
        found = self._dir(key)
        return found if found.is_dir() and not found.is_symlink() else None

    def _sound(self, key: str) -> bool:
        """Whether an entry stands under ``key`` and is found as its record states.

        Raises ``OSError`` where reading it fails otherwise than its damage does.
        """
        found = self.entry(key)
        if found is None:
            return False
        try:
            _kept(found, key)
        except EntryDamaged:
            return False
        return True

    def measured(self, key: str) -> Measured | None:
        """What was measured of the solid stored under ``key``, without reading the solid.

        ``None`` where no entry stands under ``key`` or its record cannot be read,
        which is logged, as :meth:`held` logs it.
        """
        found = self.entry(key)
        if found is None:
            return None
        try:
            directory = staging.hold(found)
        except (StagingRefused, OSError) as unread:
            logger.warning("the entry stored under %s cannot be read: %s", key, unread)
            return None
        try:
            _files, measured, _meshes = _read_meta(directory, key)
        except (SolidRefused, OSError) as unread:
            logger.warning("the entry stored under %s cannot be read: %s", key, unread)
            return None
        finally:
            os.close(directory)
        return measured

    def held(self, key: str, cap: int) -> tuple[bytes, Measured] | None:
        """The solid stored under ``key`` and what was measured of it, to build with.

        ``None`` where no entry stands under ``key``, or where it cannot be read:
        its record damaged or failing to be read, or a solid that is not the one
        its record names. Either is built again rather than failing a build, so
        it is logged. Raises :class:`SolidRefused` where the solid is past
        ``cap`` bytes, before it is read.
        """
        found = self.entry(key)
        if found is None:
            return None
        try:
            directory = staging.hold(found)
        except (StagingRefused, OSError) as unread:
            logger.warning("the entry stored under %s cannot be read: %s", key, unread)
            return None
        try:
            try:
                files, measured, _meshes = _read_meta(directory, key)
            except (SolidRefused, OSError) as unread:
                logger.warning("the entry stored under %s cannot be read: %s", key, unread)
                return None
            try:
                size = staging.check_held(directory, [SOLID], self.cap)
            except StagingRefused as unread:
                logger.warning("the solid stored under %s cannot be read: %s", key, unread)
                return None
            if size > cap:
                raise SolidRefused(
                    f"the solid stored under {key} is {size} bytes, past the cap of {cap}"
                )
            try:
                data = staging.read_file(directory, SOLID, cap)
            except (StagingRefused, OSError) as unread:
                logger.warning("the solid stored under %s cannot be read: %s", key, unread)
                return None
        finally:
            os.close(directory)
        if hashlib.sha256(data).hexdigest() != _digest(files, SOLID):
            logger.warning("the solid stored under %s is not the one its record names", key)
            return None
        return data, measured

    def placed(self, key: str, into: Path) -> Placed | None:
        """Copy the fine mesh and the STEP of the solid stored under ``key`` into ``into``,
        under the names the entry keeps them by, and return what places it.

        Each copy is held to the digest the entry's record states, so what is
        left in ``into`` is what was measured of the solid when it was stored.
        ``None``, with nothing left in ``into``, where no entry stands under
        ``key``, where it keeps no STEP and box -- one stored before they were
        kept, until :func:`complete_solid` fills them in -- or where it cannot
        be read as its record states, which is logged.
        """
        found = self.entry(key)
        if found is None:
            return None
        try:
            directory = staging.hold(found)
        except (StagingRefused, OSError) as unread:
            logger.warning("the entry stored under %s cannot be read: %s", key, unread)
            return None
        try:
            try:
                files, measured, _meshes = _read_meta(directory, key)
                box = _recorded_box(directory, key)
            except (SolidRefused, OSError) as unread:
                logger.warning("the entry stored under %s cannot be read: %s", key, unread)
                return None
            wanted = (LEVELS[0], STEP)
            if box is None or any(_digest(files, name) is None for name in wanted):
                return None
            copied: list[str] = []
            try:
                for name in wanted:
                    _size, digest = staging.copy_file(directory, name, into, self.cap)
                    copied.append(name)
                    if digest != _digest(files, name):
                        raise StagingRefused(f"{name} is not the one its record names")
            except (StagingRefused, OSError) as unread:
                for name in copied:
                    with contextlib.suppress(OSError):
                        (into / name).unlink()
                logger.warning("the files stored under %s cannot be read: %s", key, unread)
                return None
        finally:
            os.close(directory)
        return Placed(measured.volume, (box[:3], box[3:]))

    def _lacking(self, key: str) -> _Prepared | bool:
        """The STEP and box the sound entry under ``key`` lacks, made of its solid under a
        claim of their own, for :meth:`_filled` to put beside it; ``True`` where
        it lacks neither, ``False`` where no entry stands there or its
        measurement made no STEP and box.

        The entry's own solid is measured, a copy of it read through the entry
        held and found as its record states, with no key's lock held. Raises
        :class:`EntryDamaged` where the entry is damaged, and
        :class:`SolidRefused` where its solid does not measure.
        """
        found = self.entry(key)
        if found is None:
            return False
        directory = staging.hold(found)
        try:
            files, _measured, _meshes = _kept_held(directory, key)
            if _digest(files, STEP) is not None and _recorded_box(directory, key) is not None:
                return True
            solid = staging.read_file(directory, SOLID, self.cap)
        finally:
            os.close(directory)
        self._writable()
        incoming, claim = self._claim_incoming()
        try:
            held_files.write_new(claim, SOLID, solid)
            digest = hashlib.sha256(solid).hexdigest()
            _measured, _meshes, taken, box = self._measured(claim, digest)
            step = tuple(f for f in taken if f.name == STEP)
        except BaseException:
            _discard_in_holder(incoming)
            os.close(claim)
            raise
        prepared = _Prepared(key, digest, incoming, claim, step, box=box)
        if not step:
            prepared.release()
            return False
        return prepared

    def _filled(self, prefix: int, lacking: _Prepared) -> tuple[_Recorded, str] | None:
        """Put the STEP and box ``lacking`` holds beside the solid they were made of, and
        return the entry as it then stands and the toolchain it records; ``None``
        where the entry is gone or holds another solid than the one measured.

        Through ``prefix``, under the key's lock. The STEP is copied in first
        and the record replaced whole after it, so a reader finds the record
        as it was or as it is, and never a file its record does not state the
        digest of. An entry another fill completed meanwhile is left as it is.
        Raises :class:`EntryDamaged` where the entry is damaged.
        """
        key = lacking.key
        try:
            entry = os.open(key, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=prefix)
        except FileNotFoundError:
            return None
        try:
            files, measured, meshes = _kept_held(entry, key)
            if _digest(files, SOLID) != lacking.digest:
                return None
            meta = json.loads(_record_bytes(entry, key).decode("utf-8"))
            if _digest(files, STEP) is None or _recorded_box(entry, key) is None:
                # A STEP no record states is one a fill cut short left.
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(STEP, dir_fd=entry)
                try:
                    size, digest = staging.copy_file(lacking.claim, STEP, entry, self.cap)
                except StagingRefused as refused:
                    raise SolidRefused(f"the STEP of {key} cannot be stored: {refused}") from None
                step = StoredFile(STEP, size, digest)
                held = os.open(STEP, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=entry)
                try:
                    os.fsync(held)
                finally:
                    os.close(held)
                meta["files"][STEP] = {"bytes": step.bytes, "sha256": step.sha256}
                meta[_BOX] = list(lacking.box)
                held_files.replace(
                    entry, _META, json.dumps(meta, sort_keys=True).encode("utf-8"), 0o644
                )
                os.fsync(entry)
                files = tuple(
                    sorted((*(f for f in files if f.name != STEP), step), key=lambda f: f.name)
                )
            return (files, measured, meshes), str(meta["toolchain"])
        finally:
            os.close(entry)

    def _standing(self, prefix: int, key: str) -> tuple[_Recorded, str] | None:
        """The entry under ``key`` as it stands, each file found as its record states, and
        the toolchain it records; ``None`` where it is gone.

        Through ``prefix``, under the key's lock. Raises :class:`EntryDamaged`
        where the entry is damaged.
        """
        try:
            entry = os.open(key, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=prefix)
        except FileNotFoundError:
            return None
        try:
            recorded = _kept_held(entry, key)
            meta = json.loads(_record_bytes(entry, key).decode("utf-8"))
            return recorded, str(meta["toolchain"])
        finally:
            os.close(entry)

    def read_mesh(self, key: str, file: str, sha256: str, cap: int | None = None) -> bytes | None:
        """The mesh ``file`` of the entry under ``key``, as its blob row names it by ``sha256``.

        ``None`` where there is none to read: no entry, no such plain file in
        it, a file past ``cap`` bytes (the store's own where none is given), or
        one whose bytes are not the ones its row names -- a reader is never
        handed a mesh other than the one recorded. Each is logged, as
        :meth:`held` logs a solid it cannot read. Read through the entry's
        directory opened without following a link. Raises :class:`SolidRefused`
        where ``key`` is no key or ``file`` none of an entry's meshes, before
        anything is opened.
        """
        reader = self.open_mesh(key, file, sha256, cap)
        if reader is None:
            return None
        with reader:
            return reader.read()

    def open_mesh(
        self, key: str, file: str, sha256: str, cap: int | None = None
    ) -> BinaryIO | None:
        """The mesh ``file`` of the entry under ``key``, open at its start once its bytes
        are found to be the ones ``sha256`` names; ``None`` as :meth:`read_mesh` answers.

        Read through once to check them, never held whole, so a large mesh is
        served a chunk at a time from the very file checked. The caller closes it.
        """
        if file not in _MESH_FILES:
            raise SolidRefused(f"{file!r} is no mesh of an entry")
        found = self.entry(key)
        if found is None:
            logger.warning("there is no entry under %s to read the mesh %s of", key, file)
            return None
        cap = self.cap if cap is None else cap
        try:
            directory = staging.hold(found)
        except (StagingRefused, OSError) as unread:
            logger.warning("the entry stored under %s cannot be read: %s", key, unread)
            return None
        try:
            reader = staging.open_file(directory, file, cap)
        except (StagingRefused, OSError) as unread:
            logger.warning("the mesh %s stored under %s cannot be read: %s", file, key, unread)
            return None
        finally:
            os.close(directory)
        try:
            digest = hashlib.sha256()
            read = 0
            while chunk := reader.read(_READ_CHUNK):
                read += len(chunk)
                if read > cap:
                    raise StagingRefused(f"{file} grew past the cap of {cap} while it was read")
                digest.update(chunk)
            if digest.hexdigest() != sha256:
                raise StagingRefused(f"{file} is not the mesh its row names")
            reader.seek(0)
        except (StagingRefused, OSError) as unread:
            reader.close()
            logger.warning("the mesh %s stored under %s cannot be read: %s", file, key, unread)
            return None
        return reader

    def mesh_head(self, key: str, file: str, most: int) -> bytes | None:
        """The start of the mesh ``file`` under ``key``: its header and JSON chunk, no more.

        Enough to read the mesh's bounds by, without reading or hashing its
        triangles. ``None``, logged, where the file cannot be read, is no binary
        glTF, or its JSON is past ``most`` bytes. Its bytes are not checked
        against a row: what is read of it is a box to draw until the mesh
        itself arrives, and the mesh is checked when it is served.
        """
        if file not in _MESH_FILES:
            raise SolidRefused(f"{file!r} is no mesh of an entry")
        found = self.entry(key)
        if found is None:
            return None
        try:
            directory = staging.hold(found)
            try:
                reader = staging.open_file(directory, file, self.cap)
            finally:
                os.close(directory)
            with reader:
                head = reader.read(scene_mesh.HEAD_BYTES)
                size = scene_mesh.json_length(head)
                if size > most:
                    raise ValueError(f"its JSON is {size} bytes, past {most}")
                return head + reader.read(size)
        except (StagingRefused, OSError, ValueError) as unread:
            logger.warning("the mesh %s stored under %s cannot be read: %s", file, key, unread)
            return None

    def put_merged(self, key: str, data: bytes) -> StoredFile:
        """Put ``data`` in place as the merged coarse mesh of the members node ``key``.

        Written whole under ``.incoming/`` and renamed into place, so a reader
        never meets half of one, and the first written is kept: where an entry
        already stands under the key, its mesh is what is returned. A members
        node's entry holds this one file and no record; its blob row is its
        record, and it is retired with its node as any entry is.

        Raises :class:`SolidRefused` where ``key`` is no key, ``data`` is past
        the store's cap, or the entry standing under the key holds no mesh that
        can be read.
        """
        self._dir(key)
        if len(data) > self.cap:
            raise SolidRefused(f"the merged mesh is {len(data)} bytes, past the cap of {self.cap}")
        self._writable()
        incoming, claim = self._claim_incoming()
        placed = False
        try:
            staging.write_file(claim, MERGED, data)
            os.fsync(claim)
            prefix = self._held_prefix(key)
            try:
                placed = _placed(incoming, claim, key, prefix)
            finally:
                os.close(prefix)
        finally:
            os.close(claim)
            if not placed:
                _discard_in_holder(incoming)
        if placed:
            return StoredFile(MERGED, len(data), hashlib.sha256(data).hexdigest())
        found = self.entry(key)
        if found is None:
            raise SolidRefused(f"the entry under {key} went while its merged mesh was put")
        try:
            directory = staging.hold(found)
            try:
                size, digest = staging.digest_file(directory, MERGED, self.cap)
            finally:
                os.close(directory)
        except (StagingRefused, OSError) as unread:
            raise SolidRefused(f"the entry under {key} holds no merged mesh: {unread}") from None
        return StoredFile(MERGED, size, digest)

    def put(
        self,
        source: Path,
        *,
        recipe: str,
        params: Mapping[str, object],
        types: Mapping[str, str],
        built_on: str | None,
    ) -> Stored:
        """Store the solid in ``source`` under the key of ``recipe`` built with ``params``.

        ``source`` holds ``solid.brep``, which is all that is taken of it: the
        meshes stored with the solid are the ones its measurement makes of the
        store's own copy, never a build's, which are at an export scale no key
        names. ``built_on`` is the toolchain the build that made the solid names,
        which must be the one its key names.

        Raises ``ItemKeyError`` where the recipe cannot be keyed;
        :class:`SolidRefused` where ``built_on`` names no toolchain or not the one
        the key names, where :attr:`toolchain` names none for the recipe, where
        ``source`` holds no solid, where its way
        passes through the worker's staging or cannot be resolved, where it or
        the solid is anything but what a build writes or past the store's cap on
        a solid, where the solid does not
        measure, where its meshes are not every level, each no larger than the
        one finer than it, where something already stands where the copy's
        record is written, where the copy is moved before it is put in place,
        where the sound entry it found under the key is retired before it is
        done, or where the store's root no longer resolves where it did;
        :class:`EntryDamaged`, one of those, where the entry
        already stored under the key is damaged -- its record gone, a directory,
        a link, too large, unparsable, naming another key, a file an entry does
        not hold or no solid, no solid's facts, or meshes that are not a level's
        or not its files, or a file it names not a plain file of the size and
        digest it records; and ``OSError`` where a file cannot be read or the
        store cannot be written. Nothing is stored then.
        """
        named = _named(built_on)
        key, toolchain = self.key_of(recipe, params, types)
        _keyed_as_built(named, toolchain)
        return self._put(source, key, toolchain)

    def _put(self, source: Path, key: str, toolchain: str) -> Stored:
        prepared = self._prepare(source, key, toolchain)
        try:
            prefix = self._held_prefix(key)
            try:
                return self._place(prefix, prepared)
            finally:
                os.close(prefix)
        finally:
            prepared.release()

    def _prepare(
        self, source: Path, key: str, toolchain: str, measure: Measure | None = None
    ) -> _Prepared:
        """``source`` made ready to be put in place under ``key``, with no key's lock held.
        Measured by ``measure`` where one is given, in place of :attr:`measure`.

        Where a sound entry already stands under the key, nothing is copied and
        nothing measured: it is kept whatever this build gave, and only the
        digest of this build's solid is taken, to say whether the two differ.
        Otherwise -- no entry, or a damaged one, which this copy may replace --
        the store's own copy is made under ``.incoming``, measured, and its
        record written, all under the copy's own claim, so the key's lock --
        which every key sharing its prefix waits on -- is never held while the
        worker measures. The caller lets the copy go: with :meth:`_Prepared.release`,
        or with :meth:`_Prepared.unclaim` and then by removing what it returns.
        """
        self._writable()
        if self._sound(key):
            return _Prepared(key, digest=self._digest_of(source))
        incoming, claim = self._claim_incoming()
        try:
            solid = self._take(source, claim)
            measured, meshes, meshed, box = self._measured(claim, _digest(solid, SOLID), measure)
            # In the order a record is read back in, so every put of a key
            # answers with the same files, whichever wrote them.
            files = tuple(sorted((*solid, *meshed), key=lambda f: f.name))
            _write_meta(claim, key, toolchain, files, measured, meshes, box)
        except BaseException:
            _discard_in_holder(incoming)
            os.close(claim)
            raise
        return _Prepared(
            key, _digest(files, SOLID), incoming, claim, files, measured, meshes, box=box
        )

    def _place(self, prefix: int, prepared: _Prepared) -> Stored:
        """Put ``prepared`` in place, or answer with the sound entry that stands in its place.

        Through ``prefix``, a descriptor of the key's prefix directory, opened
        without following a link: by path, a writer of the data directory who
        swapped the prefix for a link since it was opened would have the copy put
        where the link leads, or an entry planted there taken for this one.

        Under the key's lock where :func:`store_solid` took it. A copy renamed
        into place is the entry; one that finds another put there first, or an
        entry that stood all along, gives way to it, and its record is what is
        returned, whichever put returns it. Raises :class:`EntryDamaged` where
        the one there is damaged, recording in ``prepared`` the entry found, for
        :meth:`_swap`; and :class:`SolidRefused` where the sound entry the put
        was made ready against has been retired since, as nothing was copied to
        take its place.
        """
        key = prepared.key
        if prepared.incoming is not None and prepared.place(prefix):
            return Stored(key, True, prepared.files, prepared.measured, prepared.meshes)
        try:
            found = os.lstat(key, dir_fd=prefix)
        except FileNotFoundError:
            found = None
        if found is None and prepared.incoming is None:
            # Retired, not damaged: it stood, sound, when the put was made ready.
            raise SolidRefused(
                f"the entry stored under {key} was retired while this put was made ready"
            )
        try:
            kept, measured, meshes = _kept(key, key, dir_fd=prefix)
        except EntryDamaged:
            prepared.damaged = found
            raise
        if _digest(kept, SOLID) != prepared.digest:
            logger.warning(
                "a second build of %s gave a different solid; the one stored first is kept", key
            )
        return Stored(key, False, kept, measured, meshes)

    def _digest_of(self, source: Path) -> str:
        """The sha256 of the solid in ``source``, read as it would be taken."""
        try:
            held = self._opened(source)
            try:
                if SOLID not in os.listdir(held):
                    raise SolidRefused(f"there is no {SOLID} to store")
                return staging.digest_file(held, SOLID, self.solid_cap)[1]
            finally:
                os.close(held)
        except StagingRefused as refused:
            raise SolidRefused(str(refused)) from None

    def _claim_incoming(self) -> tuple[Path, int]:
        """A new directory under ``.incoming/`` to write an entry in, and the lock claiming it.

        Held for as long as the put that made it runs, so a sweep never takes a
        directory still being written, however long a copy is quiet; a process
        that dies lets its lock go with it. A directory a sweep took before it was
        claimed is given up for a new one.
        """
        holder = _held_directory(self.root / _INCOMING)
        try:
            while True:
                name = uuid.uuid4().hex
                os.mkdir(name, dir_fd=holder)
                try:
                    claim = os.open(
                        name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=holder
                    )
                except FileNotFoundError:
                    continue
                try:
                    fcntl.flock(claim, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    # Asked of its name, not its link count: a removed directory
                    # still open counts no links on Linux but keeps them on macOS.
                    if _still_named(claim, name, dir_fd=holder):
                        # Asked again once it is made: a link put in place since the
                        # last asking would have made it in staging, and the build's
                        # files would follow it there.
                        try:
                            self._writable()
                        except SolidRefused:
                            _remove_empty(name, dir_fd=holder)
                            raise
                        return self.root / _INCOMING / name, claim
                except BlockingIOError:
                    pass  # a sweep holds it, and is removing it
                except BaseException:
                    os.close(claim)
                    raise
                os.close(claim)
        finally:
            os.close(holder)

    def _measured(
        self, claim: int, copied: str | None, measure: Measure | None = None
    ) -> tuple[Measured, tuple[Mesh, ...], tuple[StoredFile, ...], tuple[float, ...] | None]:
        """What :attr:`measure` made of the solid in ``claim``: its facts, meshes, their files
        and, where it said the box the solid stands in and wrote its STEP, that
        box, the STEP then among the files. Both or neither: a version that
        places the solid from the store needs the two.

        Refused unless the facts read as a solid's and the meshes as every one
        of :data:`LEVELS`, finest first, each no larger than the one finer than
        it in triangles or in bytes: so an entry is never put in place with a
        record it would itself refuse to read back, or a coarse mesh larger than
        the one finer than it. The meshes are written into a directory of
        their own inside the copy and taken from it as staged files are,
        each a plain file under its own name and the size cap, then copied in
        beside the solid; the name the directory was made under is removed
        whatever comes of it, and the copy refused where that name, asked once
        the meshes are taken, no longer holds it.

        All of it through ``claim``, the descriptor of the copy under ``.incoming``
        the put holds: the solid measured is read through it, and the meshes'
        directory is handed to the measurement as made there and held open. By
        path, ``.incoming`` swapped for a link would have another solid measured
        and recorded with this one, and the files there named as an earlier
        build's removed, and the measurement's written, wherever the link
        leads. What is read is measured only where its digest is ``copied``,
        the one the copy was written with: rewritten in place since, it is
        another solid, which no link is needed to put there.
        """
        try:
            solid = staging.read_file(claim, SOLID, self.solid_cap)
        except StagingRefused as refused:
            raise SolidRefused(f"the solid cannot be measured: {refused}") from None
        if hashlib.sha256(solid).hexdigest() != copied:
            raise SolidRefused("the solid cannot be measured: it changed after it was copied")
        os.mkdir(_MESHES_DIR, dir_fd=claim)
        try:
            made = os.open(_MESHES_DIR, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=claim)
        except BaseException:
            _discard(_MESHES_DIR, dir_fd=claim)
            raise
        try:
            got = (measure or self.measure)(solid, made)
            if not isinstance(got, Measurement):
                raise SolidRefused(f"the measurement returned {type(got).__name__}, not facts")
            try:
                measured = Measured.read(got.measured.written())
                meshes = tuple(Mesh.read(mesh.written()) for mesh in got.meshes)
            except (ValueError, AttributeError, TypeError) as unread:
                raise SolidRefused(f"the solid did not measure as a solid: {unread}") from None
            if [mesh.file for mesh in meshes] != list(LEVELS):
                raise SolidRefused(
                    f"the measurement made {[mesh.file for mesh in meshes]} of the solid, "
                    f"not every level of {list(LEVELS)}"
                )
            taken = self._meshes_taken(made, claim, meshes)
            box = _corners([got.box]) if got.box is not None else None
            if box is not None and STEP in os.listdir(made):
                try:
                    staging.check_held(made, [STEP], self.cap)
                    written = _undated(staging.read_file(made, STEP, self.cap))
                    held_files.write_new(claim, STEP, written, 0o644)
                    step = StoredFile(STEP, len(written), hashlib.sha256(written).hexdigest())
                except StagingRefused as refused:
                    raise SolidRefused(f"the solid's STEP cannot be stored: {refused}") from None
                taken = (*taken, step)
            else:
                box = None
            if not _still_named(made, _MESHES_DIR, dir_fd=claim):
                # Renamed away, the directory would be put in place with the copy
                # under a name no record states, as removing its name leaves it.
                raise SolidRefused("the meshes' directory was moved while the solid was measured")
            return measured, meshes, taken, box
        finally:
            os.close(made)
            _discard(_MESHES_DIR, dir_fd=claim)

    def _meshes_taken(
        self, made: int, claim: int, meshes: tuple[Mesh, ...]
    ) -> tuple[StoredFile, ...]:
        try:
            staging.check_held(made, list(LEVELS), self.cap)
            taken = tuple(
                StoredFile(mesh.file, *staging.copy_file(made, mesh.file, claim, self.cap))
                for mesh in meshes
            )
        except StagingRefused as refused:
            raise SolidRefused(f"a mesh of the solid cannot be stored: {refused}") from None
        pairs = itertools.pairwise(zip(taken, meshes, strict=True))
        for (finer, finer_mesh), (coarser, coarser_mesh) in pairs:
            if coarser.bytes > finer.bytes or coarser_mesh.triangles > finer_mesh.triangles:
                raise SolidRefused(
                    f"{coarser.name} ({coarser.bytes} bytes, {coarser_mesh.triangles} "
                    f"triangles) is larger than {finer.name} ({finer.bytes} bytes, "
                    f"{finer_mesh.triangles} triangles)"
                )
        return taken

    def _swap(self, prefix: int, prepared: _Prepared) -> Stored:
        """Put the copy in ``prepared`` in place of the damaged entry it found.

        Returns what then stands under the key, and records in ``prepared`` where
        the damaged entry was set aside, to be removed once the swap has ended.

        Replaced rather than refused: refused, a damaged entry would keep its
        bytes under the key and fail every later store of its leaf until someone
        retired it, while a sound entry still wins over every later write. Only
        the very entry found damaged is set aside, asked of its directory just
        before: the key's lock keeps a swap apart only from other
        :func:`store_solid` and :func:`retire_solid` calls, and a direct
        :meth:`retire` and :meth:`put`, which take none, may have placed a sound
        entry since, which stands as any first write does.
        """
        key = prepared.key
        try:
            there = os.lstat(key, dir_fd=prefix)
        except FileNotFoundError:
            there = None
        damaged = prepared.damaged
        if there is not None and damaged is not None and os.path.samestat(there, damaged):
            prepared.set_aside = self._take_away(key, prefix=prefix)
        if prepared.place(prefix):
            return Stored(key, True, prepared.files, prepared.measured, prepared.meshes)
        return Stored(key, False, *_kept(key, key, dir_fd=prefix))

    def _prefix(self, key: str) -> Path:
        """The directory the entry under ``key`` sits in, made and flushed where it was not there."""
        prefix = self._dir(key).parent
        self._writable()
        self.root.mkdir(parents=True, exist_ok=True)
        try:
            prefix.mkdir()
        except FileExistsError:
            return prefix
        _sync(self.root)
        return prefix

    def _held_prefix(self, key: str) -> int:
        """The directory the entry under ``key`` sits in, made where it was not there,
        and opened without following a link: one a writer of the data directory swapped
        for a link is refused, not written through."""
        return os.open(self._prefix(key), os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)

    def _resolved_outside_staging(self, source: Path) -> Path:
        """``source`` resolved link by link, refused where its way passes through staging.

        Whatever a build runs can still write staging, and an entry is kept for
        good, so only the API's own copy of a build's files is taken. The path as
        given is walked name by name, ``..`` taken where it comes, and each link
        is read and its target walked in turn, so every directory on the way is
        asked, not only where it ends: a name a build wrote in staging can point
        anywhere, and so can a link elsewhere that points at one. Refused too is
        a path with a name that cannot be looked up, or one that follows more
        links than :data:`_MOST_LINKS`.
        """
        given = Path(source).absolute()
        try:
            staged = self._staging.resolve()
        except (OSError, RuntimeError) as unresolved:
            raise SolidRefused(
                f"the worker's staging could not be resolved: {unresolved}"
            ) from None
        # From "/", not the path's own anchor: POSIX keeps a leading "//" as an
        # anchor of its own spelling, which the kernel reads as "/", and staging
        # is compared as spelled from "/".
        here, ahead, links = _ROOT, list(reversed(given.parts[1:])), 0
        while ahead:
            name = ahead.pop()
            if name == "..":
                here = here.parent
            else:
                step = here / name
                try:
                    found = os.lstat(step)
                    target = os.readlink(step) if stat.S_ISLNK(found.st_mode) else None
                except OSError as unresolved:
                    raise SolidRefused(f"{source} could not be resolved: {unresolved}") from None
                if target is not None:
                    links += 1
                    if links > _MOST_LINKS:
                        raise SolidRefused(
                            f"{source} could not be resolved: it follows more than "
                            f"{_MOST_LINKS} links"
                        )
                    pointed = Path(target)
                    if pointed.is_absolute():
                        here, pointed = _ROOT, pointed.relative_to(pointed.anchor)
                    ahead.extend(reversed(pointed.parts))
                    continue
                here = step
            if here.is_relative_to(staged):
                raise SolidRefused(
                    f"{source} passes through the worker's staging, which what a build runs "
                    "can write; only the API's own copy of a build's files is stored"
                )
        return here

    def _opened(self, source: Path) -> int:
        """``source`` opened as staging holds a directory, unless its way passes through staging.

        Raises ``StagingRefused`` where staging would refuse to hold it.
        """
        resolved = self._resolved_outside_staging(source)
        held = staging.hold(source)
        # Asked of the directory held as well as of the path: a link on the way
        # to it could be pointed elsewhere between the resolving and the opening.
        if not _still_named(held, resolved):
            os.close(held)
            raise SolidRefused(f"{source} changed while it was opened")
        return held

    def _take(self, source: Path, claim: int) -> tuple[StoredFile, ...]:
        """The solid in ``source``, copied into the directory ``claim`` holds: the one file
        a caller's is taken."""
        try:
            held = self._opened(source)
            try:
                if SOLID not in os.listdir(held):
                    raise SolidRefused(f"there is no {SOLID} to store")
                staging.check_held(held, [SOLID], self.solid_cap)
                return (StoredFile(SOLID, *staging.copy_file(held, SOLID, claim, self.solid_cap)),)
            finally:
                os.close(held)
        except StagingRefused as refused:
            raise SolidRefused(str(refused)) from None

    def retire(self, key: str) -> bool:
        """Remove whatever stands under ``key``, and return whether anything did.

        Renamed out of place before it is removed, so it is gone at once for every
        reader even where removing it is cut short. Not only an entry: anything
        else standing at its place would keep every put of the key failing.

        Found and set aside through its prefix directory, opened without following
        a link: a prefix a writer of the data directory swapped for one is refused,
        not retired through.
        """
        entry = self._dir(key)
        self._writable()
        try:
            prefix = os.open(entry.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        except FileNotFoundError:
            return False
        try:
            gone = self._take_away(key, prefix=prefix)
        finally:
            os.close(prefix)
        if gone is not None:
            _discard_in_holder(gone)
        return gone is not None

    def _take_away(self, key: str, *, prefix: int) -> Path | None:
        """Set aside whatever stands under ``key``, and return where; ``None`` where nothing did.

        Through ``prefix``, a descriptor of the key's prefix directory, into
        ``.retired`` opened without following a link. By path, a writer of the data
        directory who swapped either for a link would have the rename set aside, and
        the caller remove, the same-named entry where the link leads, or move this
        one there.
        """
        self._dir(key)  # refuses what is not a key: it is looked up as one name inside prefix
        self._writable()
        try:
            os.lstat(key, dir_fd=prefix)
        except FileNotFoundError:
            return None
        name = uuid.uuid4().hex
        retired = _held_directory(self.root / _RETIRED)
        try:
            # Its age counts from now, set before it is set aside: renamed with
            # the entry's own, a sweep would read it as long abandoned the moment
            # it landed.
            os.utime(key, dir_fd=prefix, follow_symlinks=False)
            os.rename(key, name, src_dir_fd=prefix, dst_dir_fd=retired)
        except FileNotFoundError:
            return None  # another retirement took it first
        finally:
            os.close(retired)
        os.fsync(prefix)
        return self.root / _RETIRED / name

    def sweep(self, *, grace: float) -> list[Path]:
        """Remove what a put or a retirement cut short left behind, and return it.

        Only what no put still claims, and what was last changed ``grace`` seconds
        ago or earlier: the grace covers the moment between a put making its
        directory and claiming it.
        """
        self._writable()
        cutoff = time.time() - grace
        removed = []
        for holder in (self.root / _INCOMING, self.root / _RETIRED):
            # Walked through the directory it is, not by its path: a writer of the
            # data directory who swapped it for a link would otherwise have the
            # sweep remove whatever is old enough where the link leads.
            try:
                held = os.open(holder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            except FileNotFoundError:
                continue
            except OSError as error:
                if error.errno not in (errno.ENOTDIR, errno.ELOOP):
                    raise
                logger.warning("%s is not a directory of the store's, so it is not swept", holder)
                continue
            try:
                for name in sorted(os.listdir(held)):
                    if _swept(held, name, cutoff):
                        removed.append(holder / name)
            finally:
                os.close(held)
        return removed

    def recorded_by(self, database: str) -> bool:
        """Whether the database ``database`` names is the one whose rows record
        this store's entries.

        The first to ask is written down as that one: any other reads the
        entries it has no rows for as unrecorded, though they are another's.
        Written whole under ``.incoming``, opened without following a link, and
        linked into place, which refuses a name already taken, so two asking at
        once agree on one, a mark cut short names no one, and a crash leaves only
        what a sweep removes.
        """
        self._writable()
        mark = self.root / _RECORDED_BY
        named = _mark_read(mark)
        if named is None:
            holder = _held_directory(self.root / _INCOMING)
            written = f"{_RECORDED_BY}-{uuid.uuid4().hex}"
            try:
                fd = os.open(
                    written,
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                    0o600,
                    dir_fd=holder,
                )
                try:
                    with os.fdopen(fd, "w") as out:
                        out.write(database)
                        out.flush()
                        os.fsync(out.fileno())
                    with contextlib.suppress(FileExistsError):
                        os.link(written, mark, src_dir_fd=holder, follow_symlinks=False)
                finally:
                    os.unlink(written, dir_fd=holder)
            finally:
                os.close(holder)
            _sync(self.root)
            named = _mark_read(mark)
        return named == database

    def keys(self) -> list[tuple[str, float]]:
        """Every entry's key, with when its directory last changed, oldest first.

        What a put or a retirement has under way is in its own directory, not
        here; an entry that goes while it is listed is left out.
        """
        found = []
        if not self.root.is_dir():
            return found
        for prefix in self.root.iterdir():
            if not _PREFIX.fullmatch(prefix.name) or not prefix.is_dir() or prefix.is_symlink():
                continue
            for entry in prefix.iterdir():
                if not _KEY.fullmatch(entry.name) or entry.name[:2] != prefix.name:
                    continue
                try:
                    changed = entry.lstat()
                except FileNotFoundError:
                    continue
                if stat.S_ISDIR(changed.st_mode):
                    found.append((entry.name, changed.st_mtime))
        return sorted(found, key=lambda kept: (kept[1], kept[0]))


def _mark_read(mark: Path) -> str | None:
    """What ``mark`` says, or ``None`` where there is none.

    Anything but a regular file read whole names no one: a link, which is not
    followed; a directory; a FIFO, which is opened without waiting on a writer;
    or a mark that cannot be read.
    """
    try:
        fd = os.open(mark, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    except FileNotFoundError:
        return None
    except OSError:
        return ""
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return ""
        return os.read(fd, _MARK_MOST_BYTES).decode("utf-8", errors="replace")
    except OSError:
        return ""
    finally:
        os.close(fd)


def _swept(holder: int, name: str, cutoff: float) -> bool:
    """Remove ``name`` in the directory ``holder`` is open on where it is old enough and
    nothing claims it, and return whether it was."""
    try:
        if os.lstat(name, dir_fd=holder).st_mtime > cutoff:
            return False
        claim = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=holder)
    except FileNotFoundError:
        return False  # finished, or removed by another, since it was listed
    except OSError as error:
        if error.errno not in (errno.ENOTDIR, errno.ELOOP):
            raise
        _discard(name, dir_fd=holder)  # not a directory, so nothing claims it
        return True
    try:
        fcntl.flock(claim, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False  # a put still writing it
    else:
        _discard(name, dir_fd=holder)
        return True
    finally:
        os.close(claim)


def blobs(key: str, files: tuple[StoredFile, ...], meshes: tuple[Mesh, ...] = ()) -> list[Blob]:
    """The blob rows of the entry under ``key`` holding ``files``, of which ``meshes`` are meshes.

    A mesh's row is filed under the name :meth:`Mesh.named` gives it, its level,
    deflections and mesher, so the rows of one entry's meshes never share a
    name, and two meshes of one solid cut differently are two rows.
    """
    named = {mesh.file: mesh.named() for mesh in meshes}
    return [
        Blob(
            _KINDS[f.name],
            f"{key[:2]}/{key}/{f.name}",
            f.bytes,
            f.sha256,
            named.get(f.name, ""),
        )
        for f in files
    ]


@contextlib.asynccontextmanager
async def _locked(solids: SolidStore, key: str) -> AsyncIterator[int]:
    """Hold ``key``'s lock, which every process using the store shares.

    The lock is the entry's prefix directory, so keys that share a prefix wait
    for one another rather than leaving a lock file behind per key -- for as long
    as a put renames its copy into place and writes its rows. A holder therefore
    never takes a second key's lock: where the two keys share a prefix it would
    wait on itself.
    """
    # Made in a thread, but opened here: opened there, a waiter cancelled
    # meanwhile would leave it open, with no one to close it.
    prefix = await asyncio.to_thread(solids._prefix, key)
    held = os.open(prefix, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        while True:
            try:
                fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                await asyncio.sleep(_LOCK_POLL_SECONDS)
        yield held
    finally:
        os.close(held)


class _Hold:
    """A duplicate of a key's lock for one thread to write under, let go exactly once.

    An ``flock`` lasts while any descriptor sharing it is open, so the lock lasts
    as long as the thread, even where the task awaiting the thread is cancelled
    outright, as a loop shutting down cancels every task. Where that cancellation
    comes before the thread starts, :meth:`give_up` lets the duplicate go, and
    the thread, starting late, does nothing.
    """

    def __init__(self, lock: int):
        self._held: int | None = os.dup(lock)
        self._started = False
        self._mutex = threading.Lock()
        #: Set once a thread that started under the hold has ended.
        self.ended = threading.Event()

    def run[T](self, call: Callable[..., T], *args: object, at_lock: bool = False) -> T:
        """``call(*args)``, or ``call(lock, *args)`` with the duplicate where ``at_lock``:
        the thread's own descriptor of the lock, open for as long as the call runs,
        where the caller's may be closed beneath it once the caller is cancelled
        outright."""
        with self._mutex:
            if self._held is None:
                raise SolidRefused("given up before it began")
            self._started = True
            held = self._held
        try:
            return call(held, *args) if at_lock else call(*args)
        finally:
            self._close()
            self.ended.set()

    def give_up(self) -> bool:
        """Let the duplicate go where no thread started under it, and return whether one did."""
        # Decided and taken under one holding of the mutex: let go between the
        # two, a thread could start and be left writing with no lock.
        with self._mutex:
            if self._started:
                return True
            held, self._held = self._held, None
        if held is not None:
            os.close(held)
        return False

    def _close(self) -> None:
        with self._mutex:
            held, self._held = self._held, None
        if held is not None:
            os.close(held)


async def _in_thread[T](
    lock: int, call: Callable[..., T], *args: object, at_lock: bool = False
) -> T:
    """``call`` run in a thread under ``lock``, and awaited until that thread ends.

    A cancellation, however often it comes, is passed on only once the thread
    has ended, or at once where it never began, as it then never will. What the
    caller holds for the thread -- a connection's write lock, an entry it is
    writing -- is so let go only once nothing acts under it: a loop shutting
    down cancels every task outright, and a task awaited in the thread's place
    would end at once while the thread ran on.
    """
    hold = _Hold(lock)
    try:
        return await asyncio.to_thread(hold.run, call, *args, at_lock=at_lock)
    except asyncio.CancelledError:
        if hold.give_up():
            while not hold.ended.is_set():
                with contextlib.suppress(asyncio.CancelledError):
                    await asyncio.sleep(_THREAD_POLL_SECONDS)
        raise
    finally:
        hold.give_up()


async def _to_its_end[T](work: Coroutine[object, object, T]) -> T:
    """Await ``work`` to its end even where the caller is cancelled, then pass that on.

    A key's lock is held around work that runs in a thread, and a thread is not
    stopped by cancelling its awaiter: let go at the cancellation, the lock would
    leave the thread writing a key another holder now believes is its own.
    """
    task = asyncio.ensure_future(work)
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        while not task.done():
            # A second cancellation while waiting changes nothing: the work still
            # has to end before the lock is let go.
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.wait({task})
        if not task.cancelled() and task.exception() is not None:
            # Passed on is the cancellation, so the work's own failure is said here
            # or nowhere.
            logger.warning(
                "the solid store's work failed after its caller had gone",
                exc_info=task.exception(),
            )
        raise


async def _removed(path: Path) -> None:
    """Remove ``path`` in a thread; cancelling the awaiter ends the waiting, never the removal.

    The job is handed to the loop's executor and the future it answers with is
    shielded, so neither a cancellation of the awaiter, however often it comes,
    nor a loop shutting down, which cancels every task, reaches the job, and
    :func:`asyncio.run` shuts the executor down only once its jobs have run.
    Awaited unshielded, as :func:`asyncio.to_thread` is, a cancellation that
    lands before the executor starts the job cancels the job with it, and the
    path is left. Where the process ends before the job runs, the sweep removes
    what it left.
    """
    await asyncio.shield(asyncio.get_running_loop().run_in_executor(None, _discard_in_holder, path))


def _named(built_on: str | None) -> str:
    """``built_on``, refused, :class:`SolidRefused`, where the build named no toolchain.

    Asked before the solid is keyed: keying asks the worker, and no answer it
    gives could match.
    """
    if built_on is None:
        raise SolidRefused(
            "the build named no toolchain the solid could be keyed with; nothing was stored"
        )
    return built_on


def _keyed_as_built(built_on: str, toolchain: str) -> None:
    """Refuse, :class:`SolidRefused`, unless the solid was built on the toolchain it is keyed with.

    A solid filed under a key naming another toolchain than the one that built it
    would be found for a build it never came from: a worker whose toolchain
    changed between the build and the question, or another worker answering it. A
    build's reply is the worker's word, so this holds a worker to what it said, not
    to the truth: one that lies can name the toolchain the key names whatever it
    built on, as it already chooses the bytes that are stored.
    """
    if built_on != toolchain:
        raise SolidRefused(
            f"the build ran on {built_on}, not on {toolchain}, "
            "which the solid would be keyed with; nothing was stored"
        )


async def store_solid(
    store: Store,
    solids: SolidStore,
    source: Path,
    *,
    recipe: str,
    params: Mapping[str, object],
    types: Mapping[str, str],
    built_on: str | None,
    then: Callable[[Stored], Awaitable[object]] | None = None,
    part: int | None = None,
    patient: bool = False,
    toolchains: dict[frozenset[str], str] | None = None,
    part_at: tuple[int, Sequence[float]] | None = None,
) -> Stored:
    """Store a solid's files and record them, as :meth:`SolidStore.put` takes them.

    ``built_on`` is the toolchain the build's reply names, which must be the one
    the solid is keyed with: a solid is stored only under the key of what built
    it, so one built on another toolchain, or by a build that named none, is
    refused, :class:`SolidRefused`, with nothing stored. ``toolchains`` is
    :meth:`SolidStore.key_of`'s, for a caller storing several solids of one
    recipe, so the worker is asked its toolchain once.

    Files first: an entry whose rows a crash left unwritten is recorded by the
    next put of the same leaf, which finds its files already stored. The copy is
    made and measured before the key's lock is taken, and only the rename and
    the rows are written under it.

    An entry found damaged is replaced by this one, its copy made and measured
    as a first put's is, with no key's lock held and outside any transaction;
    only the swap and the rows then run in the one write transaction that finds
    no stored item keyed by the solid, as a retirement does, so no other writer
    waits on a copy or on the worker. Raises :class:`SolidRefused`, with the
    damaged entry left as it is, where a stored item is keyed by it: such a solid
    is recalled by retiring the item first, never changed under it.

    One put at a time in the running loop, waiting in the loop rather than in a
    thread: each holds a thread of the loop's pool for as long as its solid is
    measured, and a burst of builds let through together would hold every one.
    A put that waits past :data:`_GATE_WAIT_SECS` at the gate is refused,
    :class:`SolidRefused`, with nothing stored: the gate is every caller's, so
    one slow measurement, or a queue of ordinary ones, would otherwise hold every
    caller behind it. A ``patient`` put waits its turn however long it takes, as
    :func:`store_parts` has a build's parts wait, bounding the build's wait itself.

    The recipe is recorded without its comments (:func:`_recorded_recipe`); one
    no such text of which keys to its leaf key is refused, :class:`SolidRefused`,
    with nothing stored.

    ``then`` is awaited with what was stored once its rows are written, as part
    of the put: a caller cancelled once the put has begun waits for both, so
    whatever ``then`` records of the solid is recorded wherever the solid is.
    What it raises is raised here, the solid stored all the same.

    ``part`` stores one solid of a recipe that builds several: the ``part``-th
    of its distinct solids, under :func:`~cadless.item_key.part_key` of the
    recipe's leaf key, its node recording which it is; and, given ``part_at``,
    where the build of the whole first places it -- its place among the build's
    solids and that place's location -- so a script can take it from the whole
    (:class:`~cadless.closure.PartOf`). Recorded only as the node is first written.
    """
    named = _named(built_on)
    leaf, toolchain = await asyncio.to_thread(
        solids.key_of, recipe, params, types, toolchains=toolchains
    )
    _keyed_as_built(named, toolchain)
    key = leaf if part is None else part_key(leaf, part)
    gate = _one_at_a_time()
    if patient:
        await gate.acquire()
    else:
        try:
            await asyncio.wait_for(gate.acquire(), _GATE_WAIT_SECS)
        except TimeoutError:
            raise SolidRefused(
                f"the store was busy for {_GATE_WAIT_SECS:g} s; nothing was stored"
            ) from None
    try:
        return await _to_its_end(
            _stored_then(
                store,
                solids,
                source,
                key,
                toolchain,
                recipe,
                params,
                types,
                then,
                leaf,
                part,
                part_at,
            )
        )
    finally:
        gate.release()


async def complete_solid(
    store: Store,
    solids: SolidStore,
    key: str,
    *,
    recipe: str,
    params: Mapping[str, object],
    types: Mapping[str, str],
) -> bool:
    """Have the entry under ``key`` keep its solid's STEP and box, and return whether it does.

    An entry stored before the two were kept is measured once more, its own
    solid on the worker, and they are put beside it, its record replaced whole
    and its rows made to match, under the key's lock: the solid, its meshes and
    what was measured of it stay as they were first written. One that keeps
    them already is left alone, but for its rows, which are made to match its
    files. ``False`` where no entry stands under ``key``,
    where it is damaged -- which a put of the leaf replaces -- or was retired
    or replaced meanwhile, and where the measurement made no STEP of it.

    Waits its turn among the store's puts however long that takes, as it holds
    a thread while its solid is measured. Raises :class:`SolidRefused` where
    the solid does not measure.
    """
    gate = _one_at_a_time()
    await gate.acquire()
    try:
        return await _to_its_end(_completed(store, solids, key, recipe, params, types))
    finally:
        gate.release()


async def _completed(
    store: Store,
    solids: SolidStore,
    key: str,
    recipe: str,
    params: Mapping[str, object],
    types: Mapping[str, str],
) -> bool:
    try:
        lacking = await asyncio.to_thread(solids._lacking, key)
    except EntryDamaged:
        return False
    except (StagingRefused, OSError) as unread:
        logger.warning("the entry stored under %s cannot be read: %s", key, unread)
        return False
    if lacking is False:
        return False

    async def recorded_as(stands: tuple[_Recorded, str] | None) -> bool:
        if stands is None:
            return False
        (files, _measured, meshes), toolchain = stands
        recorded = await asyncio.to_thread(_recorded_recipe, recipe, params, types, toolchain, key)
        await store.record_solid_node(
            key,
            doc={"definitions": DEFINITIONS_VERSION, "kind": "solid", "toolchain": toolchain},
            recipe=recorded,
            params={"values": dict(params), "types": dict(types)},
            blobs=blobs(key, files, meshes),
        )
        return True

    if lacking is True:
        # The entry keeps both; its rows may not say so. A completion cut short
        # once the record was replaced and before the rows were written left
        # the STEP with no row, and every completion after it found nothing
        # lacking: so the rows are made to match here, as a put makes them.
        async with _locked(solids, key) as lock:
            try:
                return await recorded_as(
                    await _in_thread(lock, solids._standing, key, at_lock=True)
                )
            except EntryDamaged:
                return False
    try:
        async with _locked(solids, key) as lock:
            try:
                filled = await _in_thread(lock, solids._filled, lacking, at_lock=True)
            except EntryDamaged:
                return False
            return await recorded_as(filled)
    finally:
        left = lacking.unclaim()
        if left is not None:
            await _removed(left)


async def store_parts(
    store: Store,
    solids: SolidStore,
    sources: Sequence[Path],
    *,
    recipe: str,
    params: Mapping[str, object],
    types: Mapping[str, str],
    built_on: str | None,
    then: Callable[[Stored], Awaitable[object]],
    layout: Sequence[Mapping[str, Any]] | None = None,
) -> None:
    """Store each of ``sources`` as the part of ``recipe`` its place names, as :func:`store_solid` does.

    ``layout`` is the build's, as :func:`cadless.members.kit_record` reads it:
    each part's node records the first place laying it out and that place's
    location, where it gives them.

    ``built_on`` is the toolchain the build names, checked for each part as
    :func:`store_solid` checks it.

    One build at a time in the running loop, its parts in turn: so at most one
    part of any build waits at the gate beside other puts, and a put queued
    behind a build of many waits for one part's measurement, never the build's.
    A build waits for its turn however long the builds before it take, so one
    saved while another is stored is stored after it; but no more than
    :data:`_BUILDS_WAITING` wait at once, and one past them is refused before
    anything is stored, so the files that waiting builds hold stay bounded.
    Each part then waits its turn however long other puts hold the gate, rather
    than give way as a lone put does, since one part given up lets the whole
    build go.

    Once its turn comes, a build is bounded by :data:`_PARTS_SECS`, past which
    it raises :class:`SolidRefused`; a part being stored when that passes is
    stored to its end first. ``then`` is awaited with each part as it is stored,
    as :func:`store_solid` awaits it, so a caller that lets go of what it
    recorded lets go of every part stored.
    """
    turn = _one_build_at_a_time()
    if turn.waiting >= _BUILDS_WAITING:
        raise SolidRefused(
            f"{_BUILDS_WAITING} builds were already waiting to be stored; nothing was stored"
        )
    turn.waiting += 1
    try:
        await turn.gate.acquire()
    finally:
        turn.waiting -= 1
    try:
        deadline = asyncio.timeout(_PARTS_SECS)
        toolchains: dict[frozenset[str], str] = {}
        first: dict[int, tuple[int, Sequence[float]]] = {}
        for place, laid in enumerate(layout or ()):
            if "solid" in laid and "location" in laid:
                first.setdefault(laid["solid"], (place, laid["location"]))
        async with deadline:
            for number, source in enumerate(sources):
                await store_solid(
                    store,
                    solids,
                    source,
                    recipe=recipe,
                    params=params,
                    types=types,
                    built_on=built_on,
                    then=then,
                    part=number,
                    patient=True,
                    toolchains=toolchains,
                    part_at=first.get(number),
                )
    except TimeoutError:
        if not deadline.expired():
            raise
        raise SolidRefused(
            f"the build's {len(sources)} solids were not stored within {_PARTS_SECS:g} s"
        ) from None
    finally:
        turn.gate.release()


async def _stored_then(
    store: Store,
    solids: SolidStore,
    source: Path,
    key: str,
    toolchain: str,
    recipe: str,
    params: Mapping[str, object],
    types: Mapping[str, str],
    then: Callable[[Stored], Awaitable[object]] | None,
    leaf: str,
    part: int | None,
    part_at: tuple[int, Sequence[float]] | None = None,
) -> Stored:
    stored = await _files_and_rows(
        store, solids, source, key, toolchain, recipe, params, types, leaf, part, part_at
    )
    if then is not None:
        await then(stored)
    return stored


async def _files_and_rows(
    store: Store,
    solids: SolidStore,
    source: Path,
    key: str,
    toolchain: str,
    recipe: str,
    params: Mapping[str, object],
    types: Mapping[str, str],
    leaf: str,
    part: int | None,
    part_at: tuple[int, Sequence[float]] | None = None,
) -> Stored:
    rows = await _rows(recipe, params, types, toolchain, leaf, part, part_at)
    # A copy made here and then given up by a loop shutting down is left under
    # its claim until the process ends, and then for the sweep.
    prepared = await asyncio.to_thread(solids._prepare, source, key, toolchain)
    return await _put_in_place(store, solids, key, prepared, rows)


async def _rows(
    recipe: str,
    params: Mapping[str, object],
    types: Mapping[str, str],
    toolchain: str,
    leaf: str,
    part: int | None = None,
    part_at: tuple[int, Sequence[float]] | None = None,
) -> dict[str, object]:
    """What the node of a solid stored under ``leaf``'s key, or as its ``part``, records."""
    recorded = await asyncio.to_thread(_recorded_recipe, recipe, params, types, toolchain, leaf)
    doc: dict[str, object] = {
        "definitions": DEFINITIONS_VERSION,
        "kind": "solid",
        "toolchain": toolchain,
    }
    if part is not None:
        doc["part"] = part
        if part_at is not None:
            doc["place"] = part_at[0]
            doc["location"] = [float(v) for v in part_at[1]]
    return {
        "doc": doc,
        "recipe": recorded,
        "params": {"values": dict(params), "types": dict(types)},
    }


async def _put_in_place(
    store: Store, solids: SolidStore, key: str, prepared: _Prepared, rows: dict[str, object]
) -> Stored:
    """Put ``prepared`` in place under ``key`` and write its rows, under the key's lock,
    and let its copy go whatever comes of it."""
    try:
        async with _locked(solids, key) as lock:
            try:
                stored = await _in_thread(lock, solids._place, prepared, at_lock=True)
            except EntryDamaged as damaged:
                if prepared.incoming is None:
                    # Found sound when the put was made ready, so nothing was
                    # copied or measured, and damaged since: nothing measured
                    # can take its place.
                    raise
                return await _replaced(store, solids, lock, prepared, damaged, rows)
            await store.record_solid_node(
                key, **rows, blobs=blobs(key, stored.files, stored.meshes)
            )
            return stored
    finally:
        # The claim is let go here, before any await, rather than in a thread,
        # which a cancellation could keep from ever starting, leaving the copy
        # claimed for good; the copy itself is removed off the event loop. A
        # thread that began to place it has ended by now, as :func:`_in_thread`
        # waits it out, so the copy is never taken apart while it is renamed
        # into place.
        left = prepared.unclaim()
        if left is not None:
            await _removed(left)


class _Together:
    """One measurement of several solids, asked for by the threads each making one ready.

    Each thread asks for its own solid and waits; once every thread has either
    asked or said it will not, the solids asked for are measured in one go,
    and each thread is handed its own answer.
    """

    def __init__(self, each: MeasureEach, threads: int) -> None:
        self._each = each
        self._turn = threading.Condition()
        self._coming = threads
        self._asked: list[tuple[bytes, int]] = []
        self._answers: list[Measurement | SolidRefused] | None = None

    def measure(self, solid: bytes, into: int) -> Measurement:
        """What was measured of ``solid``, its files written into ``into``, once every
        other thread's solid is measured with it; raises its refusal."""
        with self._turn:
            place = len(self._asked)
            self._asked.append((solid, into))
            self._arrived()
            while self._answers is None:
                self._turn.wait()
            answer = self._answers[place]
        if isinstance(answer, SolidRefused):
            raise answer
        return answer

    def none(self) -> None:
        """This thread asks for nothing: the rest are not kept waiting for it."""
        with self._turn:
            self._arrived()

    def _arrived(self) -> None:
        self._coming -= 1
        if self._coming > 0 or not self._asked:
            return
        try:
            answers = list(self._each(list(self._asked)))
            if len(answers) != len(self._asked):
                raise SolidRefused("the solids measured are not the solids sent")
        except SolidRefused as refused:
            answers = [refused] * len(self._asked)
        except Exception as failed:  # noqa: BLE001 - each waiting put is refused with it
            answers = [SolidRefused(f"the solids could not be measured: {failed}")] * len(
                self._asked
            )
        self._answers = answers
        self._turn.notify_all()


async def store_solids(
    store: Store,
    solids: SolidStore,
    puts: Sequence[Mapping[str, Any]],
    *,
    toolchains: dict[frozenset[str], str] | None = None,
) -> list[Stored | Exception]:
    """Store several built solids as :func:`store_solid` stores each, their copies
    measured together.

    Each of ``puts`` is ``{"source", "recipe", "params", "types", "built_on"}``,
    as :func:`store_solid` takes them. Each solid is copied, keyed, measured,
    put in place and recorded exactly as one stored alone is -- the store's
    own copy of each is what is measured, before it is put in place -- but the
    copies are measured in one request to the worker, side by side
    (:attr:`SolidStore.measure_each`), where storing them one after another
    would have each wait for a measurement of its own. With no such way to
    measure, or one solid, each is stored by :func:`store_solid` in turn.

    One answer a put, in order: what was stored, or what refused it, which
    refuses that solid alone. Stored together, they take no turn among the
    store's puts: that turn is for a put that holds a thread of the loop's while
    its solid is measured, and these are measured in threads of their own, in a
    request that may first wait for the worker. Held for it, the turn would keep
    every other put at the gate past what one waits there, and a build saved
    meanwhile would have its solid refused. Each is put in place under its
    key's lock, as any put's is.
    """
    if solids.measure_each is None or len(puts) < 2:
        kept: list[Stored | Exception] = []
        for put in puts:
            try:
                kept.append(
                    await store_solid(
                        store,
                        solids,
                        put["source"],
                        **_asked(put),
                        patient=True,
                        toolchains=toolchains,
                    )
                )
            except Exception as refused:  # noqa: BLE001 - this solid's answer; the rest go on
                kept.append(refused)
        return kept
    return await _to_its_end(_stored_together(store, solids, puts, toolchains))


def _asked(put: Mapping[str, Any]) -> dict[str, Any]:
    return {name: put[name] for name in ("recipe", "params", "types", "built_on")}


async def _stored_together(
    store: Store,
    solids: SolidStore,
    puts: Sequence[Mapping[str, Any]],
    toolchains: dict[frozenset[str], str] | None,
) -> list[Stored | Exception]:
    answers: list[Stored | Exception | None] = [None] * len(puts)
    ready: dict[int, tuple[str, str, dict[str, object]]] = {}
    for n, put in enumerate(puts):
        try:
            named = _named(put["built_on"])
            key, toolchain = await asyncio.to_thread(
                solids.key_of, put["recipe"], put["params"], put["types"], toolchains=toolchains
            )
            _keyed_as_built(named, toolchain)
            rows = await _rows(put["recipe"], put["params"], put["types"], toolchain, key)
            ready[n] = (key, toolchain, rows)
        except (ItemKeyError, SolidRefused) as refused:
            answers[n] = refused
    together = _Together(solids.measure_each, len(ready))

    def prepare(n: int) -> _Prepared:
        asked = []

        def measure(solid: bytes, into: int) -> Measurement:
            asked.append(n)
            return together.measure(solid, into)

        key, toolchain, _rows_ = ready[n]
        try:
            return solids._prepare(puts[n]["source"], key, toolchain, measure)
        finally:
            if not asked:
                together.none()

    loop = asyncio.get_running_loop()
    # A thread each: every one waits for the rest before any is measured, so
    # fewer threads than solids would wait for ever.
    with ThreadPoolExecutor(max_workers=max(1, len(ready))) as pool:
        made = await asyncio.gather(
            *(loop.run_in_executor(pool, prepare, n) for n in ready), return_exceptions=True
        )
    for n, prepared in zip(ready, made, strict=True):
        if isinstance(prepared, BaseException):
            if not isinstance(prepared, Exception):
                raise prepared
            answers[n] = prepared
            continue
        key, _toolchain, rows = ready[n]
        try:
            answers[n] = await _put_in_place(store, solids, key, prepared, rows)
        except Exception as refused:  # noqa: BLE001 - this solid's answer; the rest go on
            answers[n] = refused
    return answers


#: The nodes whose body may open with a docstring.
_DOCUMENTED = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)


def _recorded_recipe(
    recipe: str,
    params: Mapping[str, object],
    types: Mapping[str, str],
    toolchain: str,
    leaf: str,
) -> str:
    """The text a node records of ``recipe``: what it builds, with no comment in it.

    A node is shared by every build of its key, which no comment or docstring is
    part of, so it records neither of any one writer's. ``recipe`` is written back
    by ``ast.unparse``, which leaves out its comments and layout, and without its
    docstrings where that text keys to ``leaf`` too: a body that opens with two
    strings keys its second as its docstring once the first is dropped, so there
    every docstring is kept. The text recorded always keys to ``leaf``, the
    recipe's leaf key, which a part's key is made from; and raises
    :class:`SolidRefused` where neither does, rather than record what the script
    says beside what it builds.
    """
    with warnings.catch_warnings():
        # As the key library parses it: a syntax warning changes nothing built.
        warnings.simplefilter("ignore")
        written = ast.unparse(ast.parse(recipe))
        undocumented = ast.unparse(_without_docstrings(ast.parse(recipe)))
    for text in (undocumented, written):
        try:
            if leaf_key(text, params, types, toolchain) == leaf:
                return text
        except ItemKeyError:
            continue
    raise SolidRefused(f"no text of the recipe without its comments keys to {leaf}")


def _without_docstrings(tree: ast.Module) -> ast.Module:
    for node in ast.walk(tree):
        if not isinstance(node, _DOCUMENTED) or not node.body:
            continue
        first = node.body[0]
        if (
            isinstance(first, ast.Expr)
            and isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, str)
        ):
            del node.body[0]
            if not node.body and not isinstance(node, ast.Module):
                node.body.append(ast.Pass())
    return tree


async def _replaced(
    store: Store,
    solids: SolidStore,
    lock: int,
    prepared: _Prepared,
    damaged: EntryDamaged,
    rows: dict,
) -> Stored:
    """The damaged entry under ``prepared.key`` swapped for its copy, and its rows with it."""
    key = prepared.key
    swapped: list[Stored] = []

    async def swap() -> list[Blob]:
        swapped.append(await _in_thread(lock, solids._swap, prepared, at_lock=True))
        return blobs(key, swapped[0].files, swapped[0].meshes)

    try:
        await store.replace_solid_node(key, **rows, then=swap)
    except NodeInUse as held:
        logger.warning(
            "the entry stored under %s is damaged (%s), and %s, which is keyed by it: "
            "retire that first",
            key,
            damaged,
            held,
        )
        raise SolidRefused(
            f"the entry stored under {key} is damaged, and {held}, which is keyed by it: "
            "retire that first"
        ) from None
    finally:
        # Removed once the swap has ended, committed, failed or cancelled: the
        # thread recorded where it set the damaged entry aside, so it is found
        # here even where the awaiter never heard the swap's answer.
        if prepared.set_aside is not None:
            await _removed(prepared.set_aside)
    stored = swapped[0]
    if stored.created:
        logger.warning(
            "the entry stored under %s is damaged (%s); this build replaced it", key, damaged
        )
    return stored


#: How long a put waits at the gate before it gives way. Every put in the loop
#: queues at the one gate, so this bounds the wait behind all of them: a put is
#: best effort, and is refused rather than hold its caller longer.
_GATE_WAIT_SECS = 10.0

#: How long storing a build's parts may take once its turn has come, but for
#: the part being stored when it passes. Each part is measured on the worker in
#: turn, so a build of many takes long; this bounds how long one holds the
#: builds' turn and the worker's measurements, and past it the build is let go
#: of whole rather than kept waiting for. Its value trades the largest build
#: that can be stored against how long one build may hold the store.
_PARTS_SECS = 3600.0

#: How many builds of several parts may wait for their turn at once. Each holds
#: the solids it set apart while it waits, so a count rather than a time bounds
#: them: a time would refuse a build saved just after a long one, which a count
#: lets wait its turn.
_BUILDS_WAITING = 4


@dataclass
class _Turn:
    """The builds' turn in one running loop: its gate, and how many wait at it."""

    gate: asyncio.Semaphore
    waiting: int = 0


#: The gate each running loop's store puts pass one at a time.
_GATES: dict[asyncio.AbstractEventLoop, asyncio.Semaphore] = {}
#: The turn each running loop's builds of several parts take one at a time.
_TURNS: dict[asyncio.AbstractEventLoop, _Turn] = {}


def _one_at_a_time() -> asyncio.Semaphore:
    """The running loop's gate for store puts, made the first time that loop asks."""
    return _for_this_loop(_GATES, lambda: asyncio.Semaphore(1))


def _one_build_at_a_time() -> _Turn:
    """The running loop's turn for builds of several parts, made as the put gate is."""
    return _for_this_loop(_TURNS, lambda: _Turn(asyncio.Semaphore(1)))


def _for_this_loop[T](held: dict[asyncio.AbstractEventLoop, T], make: Callable[[], T]) -> T:
    loop = asyncio.get_running_loop()
    # A closed loop runs no put again, so its gate goes. Held weakly instead, it
    # would stay: a gate once waited on holds its loop.
    for closed in [each for each in list(held) if each.is_closed()]:
        held.pop(closed, None)
    made = held.get(loop)
    if made is None:
        made = held[loop] = make()
    return made


async def retire_solid(
    store: Store,
    solids: SolidStore,
    key: str,
    *,
    unless_held: bool = False,
    unused_since: str | None = None,
) -> bool:
    """Recall the solid under ``key``: its files and its rows. Returns whether there was one.

    The files are taken away inside the transaction that removes the rows, before
    it commits: a retirement cut short leaves rows naming files that are gone
    rather than files a later put would record again. Raises
    :class:`SolidRefused`, with nothing removed, where the solid is a member of a
    stored item, which is keyed by it and must be retired first.

    ``unless_held`` lets go of a solid nothing needs rather than recalling one:
    a solid anyone holds, or a stored item is keyed by, is kept, nothing is
    removed, and ``False`` is returned rather than anything raised.
    ``unused_since`` keeps, in the same way, a solid used at that time or later.
    """
    taken: list[Path | None] = [None]

    def take_away(prefix: int) -> None:
        taken[0] = solids._take_away(key, prefix=prefix)

    async def rows_and_files(lock: int) -> bool:
        return await store.forget_node(
            key,
            then=functools.partial(_in_thread, lock, take_away, at_lock=True),
            unless_held=unless_held,
            unused_since=unused_since,
        )

    try:
        async with _locked(solids, key) as lock:
            try:
                forgotten = await _to_its_end(rows_and_files(lock))
            except NodeInUse as held:
                raise SolidRefused(f"{held}, which is keyed by it: retire that first") from None
    finally:
        # Removed whatever came of the rows: the thread recorded where it set the
        # files aside, and they are never put back.
        if taken[0] is not None:
            await _removed(taken[0])
    return forgotten or taken[0] is not None


async def store_merged(
    store: Store, solids: SolidStore, documents: Mapping[str, dict]
) -> list[str]:
    """Give each members node of ``documents`` its merged coarse mesh; the keys given one.

    ``documents`` are members documents by key, each placing leaves and others
    of them. A node's mesh is every leaf under it, at the poses composed down to
    it, each drawn by its own coarsest mesh as its blob row names it, merged by
    :func:`cadless.scene_mesh.merge` within :data:`MERGED_MOST_BYTES`; it is put
    in place under the node's key and its key's lock, and recorded as the node's
    blob row. A node already holding one, or marked as too large for one, is
    passed over; a node found too large is marked so, and is not merged again
    each time its tree is kept. So is a node met once this call has written
    :data:`MERGED_BUILD_MOST_BYTES`, or whose mesh would take it past them.

    Best effort, node by node: the build is kept whether or not a viewer can
    draw it coarse first, so a node whose mesh cannot be made -- a leaf with no
    mesh that reads, a merge past the bound -- is logged and passed over, and
    the others are still given theirs.
    """
    rows = {node.key: node for node in await store.nodes(list(documents))}
    leaves = {
        member["key"]
        for document in documents.values()
        for member in document["members"]
        if member["key"] not in documents
    }
    rows.update({node.key: node for node in await store.nodes(sorted(leaves))})

    def coarse_rows(keys: Sequence[str]) -> dict[str, Blob]:
        """Each leaf's coarsest mesh row, refused as too large where together they
        are past what a merge reads, before any of them is read."""
        found = {}
        for key in keys:
            node = rows.get(key)
            blob = None if node is None else coarsest_mesh(node.blobs)
            if blob is None:
                raise SolidRefused(f"the leaf {key} has no coarse mesh to merge")
            found[key] = blob
        total = sum(blob.bytes for blob in found.values())
        if total > _MERGE_READ_MOST:
            raise scene_mesh.MergeTooLarge(f"its leaves' coarse meshes are {total} bytes")
        return found

    async def read(key: str, blob: Blob) -> bytes:
        data = await asyncio.to_thread(solids.read_mesh, key, MERGED, blob.sha256, _MERGE_READ_MOST)
        if data is None:
            raise SolidRefused(f"the leaf {key}'s coarse mesh cannot be read")
        return data

    given = []
    left = MERGED_BUILD_MOST_BYTES
    for key in documents:
        node = rows.get(key)
        if node is None or any(blob.lod.startswith(MERGED_LOD) for blob in node.blobs):
            continue
        try:
            if left <= 0:
                raise scene_mesh.MergeTooLarge("its tree's merged meshes are past their bound")
            parts = _leaves_under(key, documents, scene_mesh.pose_matrix)
            # Read for this node alone and let go after it: held across nodes,
            # every leaf of the build would be in memory at once.
            wanted = coarse_rows(list(dict.fromkeys(leaf for leaf, _ in parts)))
            meshes = {leaf: await read(leaf, blob) for leaf, blob in wanted.items()}
            data = await asyncio.to_thread(
                scene_mesh.merge, parts, meshes, most_bytes=MERGED_MOST_BYTES
            )
            if len(data) > left:
                raise scene_mesh.MergeTooLarge(
                    f"it is {len(data)} bytes, past the {left} its tree has left"
                )
            async with _locked(solids, key) as lock:
                kept = await _in_thread(lock, solids.put_merged, key, data)
                path = f"{key[:2]}/{key}/{MERGED}"
                blob = Blob("glb", path, kept.bytes, kept.sha256, MERGED_LOD)
                recorded = await store.record_merged(key, blob)
            left -= kept.bytes
            if recorded:
                given.append(key)
        except scene_mesh.MergeTooLarge as large:
            logger.info("no merged coarse mesh is kept for %s: %s", key, large)
            await store.record_merged(key, Blob("glb", "", 0, "", MERGED_REFUSED_LOD))
        except (SolidRefused, ValueError, OSError) as unmade:
            logger.warning("no merged coarse mesh is kept for %s: %s", key, unmade)
    return given


def coarsest_mesh(blobs: Sequence[Blob]) -> Blob | None:
    """The blob row of a leaf's coarsest mesh among its ``blobs``, the one a merge draws it by."""
    return next((blob for blob in blobs if blob.path.endswith(f"/{MERGED}") and blob.lod), None)


#: The most leaves one merged mesh places. A build's own layout places no more
#: parts than this; the bound holds a tree written otherwise, part by part.
_MERGED_MOST = MAX_PARTS


def _leaves_under(
    key: str, documents: Mapping[str, dict], matrix_of: Callable[[Sequence[float]], Any]
) -> list[tuple[str, Any]]:
    """Every leaf under the members node ``key``, with the matrix placing it in ``key``'s frame.

    Raises :class:`~cadless.scene_mesh.MergeTooLarge` past :data:`_MERGED_MOST`
    placements, before any more are listed: nodes shared down a tree multiply
    what one places.
    """
    out: list[tuple[str, Any]] = []
    ahead = [(key, matrix_of((0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)))]
    while ahead:
        at, placed = ahead.pop()
        for member in documents[at]["members"]:
            matrix = placed @ matrix_of(member["pose"])
            if member["key"] in documents:
                ahead.append((member["key"], matrix))
                continue
            if len(out) >= _MERGED_MOST:
                raise scene_mesh.MergeTooLarge(f"{key} places more than {_MERGED_MOST} leaves")
            out.append((member["key"], matrix))
    return out


async def collect(
    store: Store,
    solids: SolidStore,
    *,
    grace: float,
    keep_bytes: int,
    now: Callable[[], float] = time.time,
    unrecorded: bool = True,
) -> list[str]:
    """Retire what no one needs, and return the keys retired.

    Only a node no one holds and no node places, and only once it has been
    unused for ``grace`` seconds. One with no files is collected then. A solid
    may be: least recently used first, for as long as the solids no one holds,
    those still within the grace period among them, take more than
    ``keep_bytes``. Those are kept for a later build or closure that would make
    the same solid again, and a held node, a user's, counts for nothing here.
    Then, where ``unrecorded``, the entries with no rows at all, whose put was
    cut short between moving them into place and recording them, once their
    directory is ``grace`` seconds old -- but only where the database is in the
    data directory that holds ``solids`` and is the one the store says records
    it (:meth:`SolidStore.recorded_by`). Any other database knows nothing of
    them, so it reads every one as unrecorded.

    The grace covers a put between recording a node and holding it. Each
    retirement asks again, under the key's lock and in the transaction that
    removes the rows, that the node is unheld, unplaced and unused since the
    cutoff, so a put that records it, or a hold taken on it, after it was
    listed keeps it. A put that found it stored before then, and had not yet
    recorded it, is refused as when any retirement crosses a put: it records
    nothing, and the next build that makes the solid stores it again. A
    retirement that fails is logged and the key left for the next collection;
    so is a failure to look through the entries with no rows, which then wait
    for the next collection that looks.
    """
    cutoff = now() - grace
    since = datetime.fromtimestamp(cutoff, UTC).isoformat()
    retired: list[str] = []
    # Passes, since a solid placed by a node collected in one pass is unplaced
    # in the next; they end with the first that collects nothing.
    while True:
        unheld = await store.unheld_nodes()
        over = sum(node.bytes for node in unheld) - keep_bytes
        collected = 0
        for node in unheld:
            if node.used_at >= since:
                break  # every node after it was used later still
            if node.bytes and over <= 0:
                continue
            if await _collected(store, solids, node.key, since):
                retired.append(node.key)
                collected += 1
                over -= node.bytes
        if not collected:
            break
    if not unrecorded:
        return retired
    try:
        retired += await _unrecorded_collected(store, solids, cutoff, since)
    except Exception:
        # Logged rather than raised, so what the passes above retired is still
        # reported.
        logger.warning("could not look for entries with no rows in %s", solids.root, exc_info=True)
    return retired


async def _unrecorded_collected(
    store: Store, solids: SolidStore, cutoff: float, since: str
) -> list[str]:
    if store.db_path.resolve().parent != solids.root.parent:
        logger.info("the database is not beside %s: its entries with no rows are left", solids.root)
        return []
    if not await asyncio.to_thread(solids.recorded_by, await store.identity()):
        logger.warning(
            "%s names another database as the one recording its solids, or its mark"
            " cannot be read, so its entries with no rows are left; where this database"
            " has replaced the one named, or the mark is not a plain file, remove %s",
            solids.root,
            solids.root / _RECORDED_BY,
        )
        return []
    retired = []
    recorded = await store.node_keys()
    for key, changed in await asyncio.to_thread(solids.keys):
        if changed > cutoff:
            break  # listed oldest first
        if key not in recorded and await _collected(store, solids, key, since):
            retired.append(key)
    return retired


async def _collected(store: Store, solids: SolidStore, key: str, since: str) -> bool:
    try:
        return await retire_solid(store, solids, key, unless_held=True, unused_since=since)
    except Exception:
        logger.warning("could not collect the node %s", key, exc_info=True)
        return False


def _digest(files: tuple[StoredFile, ...], name: str) -> str | None:
    return next((f.sha256 for f in files if f.name == name), None)


def _write_meta(
    entry: int,
    key: str,
    toolchain: str,
    files: tuple[StoredFile, ...],
    measured: Measured,
    meshes: tuple[Mesh, ...],
    box: tuple[float, ...] | None = None,
) -> None:
    """Write the record of the entry directory ``entry`` is open on, and flush it and its
    files before it is renamed into place. ``box``, given, is recorded with it.

    Flushed because the rename is what makes the entry the one kept for good: an
    entry renamed with its bytes still unwritten would be kept, short, in place
    of every later build of the same leaf. The record is made, never opened, and
    each file is opened without following a link: a link planted under the
    record's name would have the record written over what it leads to, and one
    under a file's name that file flushed in its place. Raises
    :class:`SolidRefused` where something already stands under the record's
    name, and ``OSError`` where a link stands under a file's.
    """
    meta = {
        "definitions": DEFINITIONS_VERSION,
        "key": key,
        "toolchain": toolchain,
        "files": {f.name: {"bytes": f.bytes, "sha256": f.sha256} for f in files},
        "measured": measured.written(),
        "meshes": [mesh.written() for mesh in meshes],
    }
    if box is not None:
        meta[_BOX] = list(box)
    try:
        written = os.open(
            _META, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644, dir_fd=entry
        )
    except FileExistsError:
        raise SolidRefused(f"something stands where the record of {key} is written") from None
    with open(written, "w", encoding="utf-8") as out:
        out.write(json.dumps(meta, sort_keys=True))
    for name in (*(f.name for f in files), _META):
        held = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=entry)
        try:
            os.fsync(held)
        finally:
            os.close(held)
    os.fsync(entry)


_Recorded = tuple[tuple[StoredFile, ...], Measured, tuple[Mesh, ...]]


def _kept(entry: str | Path, key: str, *, dir_fd: int | None = None) -> _Recorded:
    """The entry ``entry`` names, relative to ``dir_fd`` where it is given, as
    :func:`_kept_held` reads it, once it is opened without following a link.

    Raises :class:`EntryDamaged` too where nothing stands there, or a link or
    anything but a directory does.
    """
    try:
        held = os.open(entry, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=dir_fd)
    except OSError as error:
        if error.errno not in (errno.ENOENT, errno.ENOTDIR, errno.ELOOP):
            raise
        raise EntryDamaged(f"no entry stands under {key}: {error.strerror}") from None
    try:
        return _kept_held(held, key)
    finally:
        os.close(held)


def _kept_held(entry: int, key: str) -> _Recorded:
    """The files, facts and meshes of the entry directory ``entry`` is open on, once
    each file is found as its record states.

    Raises :class:`EntryDamaged` where its record is gone, a directory, a link,
    too large or unparsable, names another key, a file an entry does not hold or
    no solid, or records no solid's facts or meshes that are not a level's or not
    its files, or where a file it names is not a plain file of the size and
    digest it records; and ``OSError`` where reading fails otherwise, which says
    nothing of the entry.
    """
    files, measured, meshes = _read_meta(entry, key)
    for recorded in files:
        if not _as_recorded(entry, recorded):
            raise EntryDamaged(f"{recorded.name} under {key} is not what its record states")
    return files, measured, meshes


def _read_meta(entry: int, key: str) -> _Recorded:
    """The files, what was measured of the solid and the meshes of the entry directory
    ``entry`` is open on, as its record holds them.

    A record of no facts, or of facts that are not a solid's, is damage: nothing
    is put in place unmeasured, so the entry was not put there as it stands. One
    recording no meshes has none, as an entry stored before they were made with
    it does; one recording meshes that are not a level's, a mesh whose file it
    does not hold, or a coarser level's file with no mesh for it is damage, since
    no put of this store writes one.
    """
    raw = _record_bytes(entry, key)
    try:
        meta = json.loads(raw.decode("utf-8"))
        named = meta["key"]
        files = tuple(
            StoredFile(name, int(found["bytes"]), str(found["sha256"]))
            for name, found in sorted(meta["files"].items())
        )
        measured = Measured.read(meta["measured"])
        meshes = tuple(Mesh.read(mesh) for mesh in meta.get("meshes", []))
        listed, meshed = {f.name for f in files}, {mesh.file for mesh in meshes}
        if not meshed <= listed or not (listed & set(LEVEL_FILES)) <= meshed:
            raise ValueError(f"its meshes {sorted(meshed)} are not its files {sorted(listed)}")
    # RecursionError for a record nested past the parser's depth, which no
    # put writes either.
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError) as damaged:
        raise EntryDamaged(
            f"the record of the entry under {key} cannot be read: {damaged}"
        ) from None
    if named != key:
        raise EntryDamaged(f"the entry stored under {key} is recorded as {named!r}")
    names = {f.name for f in files}
    if SOLID not in names or not names <= _KINDS.keys():
        raise EntryDamaged(
            f"the entry stored under {key} records {sorted(names)}, "
            f"not {SOLID} and the files exported from it"
        )
    return files, measured, meshes


def _record_bytes(entry: int, key: str) -> bytes:
    """The record of the entry directory ``entry`` is open on, as it is written.

    Raises :class:`EntryDamaged` where it is gone, a directory, a link or past
    what a record is read to, and ``OSError`` where reading fails otherwise.
    """
    try:
        held = os.open(_META, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=entry)
        try:
            with open(held, "rb", closefd=False) as reader:
                raw = reader.read(_META_MOST_BYTES + 1)
        finally:
            os.close(held)
    except OSError as error:
        if error.errno not in _RECORD_DAMAGED:
            raise
        raise EntryDamaged(f"the record of the entry under {key} cannot be read: {error}") from None
    if len(raw) > _META_MOST_BYTES:
        raise EntryDamaged(f"the record of the entry under {key} is past {_META_MOST_BYTES} bytes")
    return raw


def _recorded_box(entry: int, key: str) -> tuple[float, ...] | None:
    """The box the record of the entry directory ``entry`` is open on keeps of its solid,
    or ``None`` where it keeps none that reads as one: an entry stored before
    one was kept has none, and is none the worse for it."""
    try:
        meta = json.loads(_record_bytes(entry, key).decode("utf-8"))
    except (ValueError, RecursionError):
        return None
    return _corners([meta.get(_BOX)]) if isinstance(meta, dict) else None


def _as_recorded(entry: int, recorded: StoredFile) -> bool:
    """Whether ``recorded`` names a plain file of the size and digest it states in the
    entry directory ``entry`` is open on."""
    try:
        held = os.open(recorded.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=entry)
    except OSError as error:
        if error.errno in (errno.ENOENT, errno.ELOOP):
            return False
        raise
    try:
        found = os.fstat(held)
        if not stat.S_ISREG(found.st_mode) or found.st_size != recorded.bytes:
            return False
        with open(held, "rb", closefd=False) as reader:
            return hashlib.file_digest(reader, "sha256").hexdigest() == recorded.sha256
    finally:
        os.close(held)


def _placed(incoming: Path, claim: int, key: str, prefix: int) -> bool:
    """Rename ``incoming``, which ``claim`` is open on, into ``prefix`` as ``key``,
    unless an entry already stands there.

    Taken from ``.incoming`` opened without following a link, and only where the
    name there, asked just before, is still the directory claimed: renamed by
    path, ``.incoming`` swapped for a link would have what stands where it leads
    put in place. Raises :class:`SolidRefused` where the name no longer holds the
    copy, and ``OSError`` where ``.incoming`` is a link.
    """
    holder = os.open(incoming.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        if not _still_named(claim, incoming.name, dir_fd=holder):
            raise SolidRefused(f"the copy made for {key} was moved before it was put in place")
        try:
            os.rename(incoming.name, key, src_dir_fd=holder, dst_dir_fd=prefix)
        except OSError as taken:
            if taken.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise
            return False
    finally:
        os.close(holder)
    os.fsync(prefix)
    return True


def _still_named(held: int, path: str | Path, *, dir_fd: int | None = None) -> bool:
    """Whether ``path``, relative to ``dir_fd`` where it is given and its last link not
    followed, still names what ``held`` is open on."""
    try:
        return os.path.samestat(os.fstat(held), os.lstat(path, dir_fd=dir_fd))
    except FileNotFoundError:
        return False


def _held_directory(path: Path) -> int:
    """``path``, one of the store's own directories, made where it was not there and
    opened without following a link: one a writer of the data directory swapped for a
    link is refused, ``OSError``, rather than written through."""
    path.mkdir(parents=True, exist_ok=True)
    return os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)


def _sync(directory: Path) -> None:
    held = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(held)
    finally:
        os.close(held)


def _remove_empty(directory: str | Path, *, dir_fd: int | None = None) -> None:
    """Remove ``directory``, relative to ``dir_fd`` where it is given, only while it is
    empty: it may stand where a build writes."""
    try:
        os.rmdir(directory, dir_fd=dir_fd)
    except OSError as error:
        logger.warning("could not remove %s from the solid store: %s", directory, error)


def _discard_in_holder(path: Path) -> None:
    """Remove ``path``, which the store set aside in one of its own directories,
    through that directory opened without following a link: by path, one a writer of
    the data directory swapped for a link would have the same-named entry where it
    leads removed. Logged, and left for no one, where that directory is refused."""
    try:
        holder = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except OSError as error:
        logger.warning("could not remove %s from the solid store: %s", path, error)
        return
    try:
        _discard(path.name, dir_fd=holder)
    finally:
        os.close(holder)


def _discard(path: Path | str, *, dir_fd: int | None = None) -> None:
    """Remove what the store set aside, relative to ``dir_fd`` where it is given, logging
    what could not be removed."""

    def left(_function, failed, error):
        # Gone already is removed: a sweep and a retirement may remove one together.
        if not isinstance(error, FileNotFoundError):
            logger.warning("could not remove %s from the solid store: %s", failed, error)

    try:
        found = os.lstat(path, dir_fd=dir_fd)
    except OSError as error:
        left(None, path, error)
        return
    if not stat.S_ISDIR(found.st_mode):
        try:
            os.unlink(path, dir_fd=dir_fd)
        except OSError as error:
            left(None, path, error)
    else:
        shutil.rmtree(path, dir_fd=dir_fd, onexc=left)
