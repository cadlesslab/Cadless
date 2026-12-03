"""The solid store: each built solid kept once, under the key the engine computes for it.

A leaf's key (:mod:`cadless.item_key`) names the solid its recipe builds with
its params under one toolchain, so the same leaf on several pages, in several
versions or in several items is one entry. An entry is a directory,
``<root>/<k[:2]>/<k>/``, holding the solid as OCCT binary BREP, the files
exported from it and its record; the database's rows index it.

- **The key is computed here, never taken.** The store keys the recipe and its
  typed params with this engine's toolchain itself, so no caller chooses the key
  a solid is filed under (ADR-0011 rule 2); the bytes filed are still the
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
  a plain file with one link under a fixed name and the size cap. A source is
  refused where its way, followed link by link, passes through staging, which a
  build can still write, so only the API's own copy is taken. The store refuses
  a root that overlaps the worker's staging, asked again before every write.
- **Measured before it is kept** (ADR-0011 rule 3). The store's own copy of the
  solid, not the build's, is measured before the entry is renamed into place,
  one that replaces a damaged entry included, and what was measured is its
  record's: the volume, box and manifold reading the store holds of a solid
  were taken from the bytes it keeps. A solid that does not measure is not
  stored. :meth:`SolidStore.for_settings` measures on the worker, and only
  there.
- **Files and rows change together.** :func:`store_solid` and
  :func:`retire_solid` hold the key's lock across a key's files and its rows, so
  neither meets the other half done.
"""

from __future__ import annotations

import asyncio
import contextlib
import errno
import fcntl
import functools
import hashlib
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
from collections.abc import AsyncIterator, Callable, Coroutine, Mapping
from dataclasses import dataclass
from pathlib import Path

from cadless import staging
from cadless.config import Settings, settings
from cadless.item_key import DEFINITIONS_VERSION, helpers_called, leaf_key, toolchain_identity
from cadless.print_fit import _dimensions, _finite
from cadless.staging import StagingRefused
from cadless.store import Blob, NodeInUse, Store
from cadless.worker import measure_solids

logger = logging.getLogger(__name__)

#: The solid itself, which every entry holds.
SOLID = "solid.brep"
#: The files an entry holds beside its record, each with the kind its blob row names.
_KINDS = {SOLID: "brep", "model.step": "step", "model.glb": "glb"}
_META = "meta.json"
_INCOMING = ".incoming"
_RETIRED = ".retired"
_KEY = re.compile(r"[0-9a-f]{64}")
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


#: Measures the solid at a path, the store's own copy, and returns what it
#: measured; raises :class:`SolidRefused` where it will not, or cannot.
Measure = Callable[[Path], Measured]


@dataclass(frozen=True)
class Stored:
    """The entry under ``key`` after a put.

    ``created`` is whether this put wrote it; ``files`` are the files of the
    entry that stands under ``key``, and ``measured`` what was measured of its
    solid before it was put in place, whichever put returns them.
    """

    key: str
    created: bool
    files: tuple[StoredFile, ...]
    measured: Measured


#: Where a measurement of a stored solid places it: where it stands, as stored.
_UNMOVED = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]
#: How much of the worker's own words a refusal repeats.
_SAID = 300


def kit_of(solid: bytes) -> dict:
    """The kit a stored solid is measured as: one part, placing it where it stands."""
    part = {"name": "solid", "path": [], "group_ids": [], "color": None, "solid": 0}
    return {"name": "", "solids": [solid], "parts": [part | {"location": list(_UNMOVED)}]}


def on_the_worker(config: Settings | None = None) -> Measure:
    """A :data:`Measure` that sends the stored solid to the worker alone and reads what it measured.

    The solid goes as a kit of one part placing it where it stands: a solid is
    stored unplaced, its parts place it, so one stored placed is refused there
    rather than measured somewhere else. Its size is asked before it is read,
    so a solid past what a measurement may send is refused unread. The kit is
    written here rather than by the kernel's encoder, so the API never loads the
    kernel to send it.

    Raises :class:`SolidRefused` where no worker answers -- with no worker
    address there is none, and nothing is stored -- and where the worker refuses
    the solid or cannot measure it.
    """
    cfg = config or settings

    def measure(solid: Path) -> Measured:
        size = solid.stat().st_size
        if size > cfg.worker_measure_max_bytes:
            raise SolidRefused(
                f"the solid is {size} bytes, past the {cfg.worker_measure_max_bytes} "
                "a measurement may send"
            )
        got = measure_solids(kit_of(solid.read_bytes()), config=cfg)
        if not got.ok:
            said = (
                "no worker measured the solid" if got.unavailable else "the solid did not measure"
            )
            # Cut short: what the worker says is the worker's, and the refusal
            # may be passed on to whoever asked for the solid to be stored.
            raise SolidRefused(f"{said}: {str(got.error)[:_SAID]}")
        try:
            return Measured.read({"volume": got.volume, "bbox": got.bbox, "manifold": got.manifold})
        except ValueError as unread:
            raise SolidRefused(f"the worker's measurement is not a solid's: {unread}") from None

    return measure


class _Incoming:
    """The entry one put writes under ``.incoming/``, claimed until it is let go.

    Kept across a put that finds the entry under its key damaged and the swap
    that replaces it, so the copy is made and measured once, before the swap's
    transaction.
    """

    def __init__(self, key: str):
        self.key = key
        self.path: Path | None = None
        self.claim: int | None = None
        self.files: tuple[StoredFile, ...] = ()
        #: What was measured of the copy; ``None`` where it was not measured, as
        #: where a sound entry stood when it was made, so it is never put in place.
        self.measured: Measured | None = None
        #: The damaged entry found under the key, as it stood when found; ``None``
        #: where nothing stood there by then.
        self.damaged: os.stat_result | None = None
        #: Where the swap set the damaged entry aside, recorded by the thread that
        #: did it, so it is removed even where the swap's awaiter was cancelled.
        self.set_aside: Path | None = None

    def place(self, final: Path) -> bool:
        """Rename the entry into place as ``final``, unless an entry already stands there."""
        if not _placed(self.path, final):
            return False
        self.path = None
        return True

    def unclaim(self) -> Path | None:
        """Let the claim go, and return the entry to remove where it was not placed; once.

        Nothing here waits on the disk, so a caller on the event loop lets the
        claim go at once, where no cancellation can skip it, and removes the
        entry in a thread; where the process ends first, the sweep removes what
        no put claims any longer.
        """
        path, claim, self.path, self.claim = self.path, self.claim, None, None
        if claim is not None:
            os.close(claim)
        return path

    def release(self) -> None:
        """Let the claim go and remove the entry unless it was placed, in this thread; once."""
        path = self.unclaim()
        if path is not None:
            _discard(path)


class SolidStore:
    """The solid store's files, under ``root``.

    Raises :class:`SolidRefused` where ``root`` and ``staging_root`` overlap once
    their links are resolved: whatever a build runs can write staging, and a
    store inside it, or holding it, would be the build's to write.

    ``measure`` is handed the store's own copy of each solid before its entry is
    put in place; what it returns is the entry's record of the solid, and where
    it raises, nothing is stored. It runs with the key's lock held where
    :func:`store_solid` took it, so a second writer of the key waits for it
    rather than measuring the same solid again -- and so does every writer of a
    key sharing its prefix, for as long as the worker takes, not briefly.

    Only :func:`store_solid` and :func:`retire_solid` are kept apart from each
    other, by the key's lock; :meth:`put` and :meth:`retire` called directly
    take none.
    """

    def __init__(self, root: Path, *, staging_root: Path, cap: int, measure: Measure):
        self._asked, self._staging = Path(root), Path(staging_root)
        self.root = self._outside_staging()
        self.cap = cap
        self.measure = measure

    @classmethod
    def for_settings(cls, config: Settings | None = None) -> SolidStore:
        cfg = config or settings
        return cls(
            cfg.data_dir / "solids",
            staging_root=cfg.worker_staging_root,
            cap=cfg.worker_file_max_bytes,
            measure=on_the_worker(cfg),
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
        self, recipe: str, params: Mapping[str, object], types: Mapping[str, str]
    ) -> tuple[str, str]:
        """The key ``recipe`` built with ``params`` is stored under, and the toolchain it names.

        Raises ``ItemKeyError`` where the recipe cannot be keyed.
        """
        # TECH-DEBT: the key names this process's toolchain, not the worker's the
        # solid was built on / key with a toolchain the worker reports and the API verifies
        toolchain = toolchain_identity(helpers_called(recipe))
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

    def put(
        self,
        source: Path,
        *,
        recipe: str,
        params: Mapping[str, object],
        types: Mapping[str, str],
    ) -> Stored:
        """Store the solid in ``source`` under the key of ``recipe`` built with ``params``.

        ``source`` holds ``solid.brep`` and may hold ``model.step`` and
        ``model.glb``; anything else in it is left.

        Raises ``ItemKeyError`` where the recipe cannot be keyed;
        :class:`SolidRefused` where ``source`` holds no solid, where its way
        passes through the worker's staging or cannot be resolved, where it or a
        file in it is anything but what a build writes, where the solid does not
        measure, or where the store's root no longer resolves where it did;
        :class:`EntryDamaged`, one of those, where the entry already stored under
        the key is damaged -- its record gone, a directory, a link, unparsable,
        naming another key, a file an entry does not hold or no solid, or no
        solid's facts, or a file it names not a plain file of the size and
        digest it records; and ``OSError`` where a file cannot be read or the
        store cannot be written. Nothing is stored then.
        """
        return self._put(source, *self.key_of(recipe, params, types))

    def _put(
        self, source: Path, key: str, toolchain: str, incoming: _Incoming | None = None
    ) -> Stored:
        """Store ``source`` under ``key``, as :meth:`put` does.

        Where ``incoming`` is given it is the caller's to let go, and where the
        entry under ``key`` is found damaged the entry written for this put is
        left in it, claimed, for :meth:`_swap`. Otherwise it is let go here.
        """
        mine = incoming is None
        incoming = _Incoming(key) if incoming is None else incoming
        handed_on = False
        try:
            self._write_incoming(incoming, source, toolchain)
            return self._settle(incoming)
        except EntryDamaged:
            handed_on = not mine
            raise
        finally:
            if not handed_on:
                incoming.release()

    def _write_incoming(self, incoming: _Incoming, source: Path, toolchain: str) -> None:
        """Write the entry for ``source`` under ``.incoming/``, claimed and flushed, into ``incoming``.

        Measured only where it may be put in place: a sound entry already under
        the key is kept whatever this copy measures, with what was measured of
        it, while a damaged one, or a directory with no record, is replaced by a
        copy measured as a first put's is.
        """
        self._writable()
        incoming.path, incoming.claim = self._claim_incoming()
        incoming.files = self._take(source, incoming.path)
        if not self._sound(incoming.key):
            incoming.measured = self._measured(incoming.path / SOLID)
            _write_meta(incoming.path, incoming.key, toolchain, incoming.files, incoming.measured)
        self._prefix(incoming.key)

    def _claim_incoming(self) -> tuple[Path, int]:
        """A new directory under ``.incoming/`` to write an entry in, and the lock claiming it.

        Held for as long as the put that made it runs, so a sweep never takes a
        directory still being written, however long a copy is quiet; a process
        that dies lets its lock go with it. A directory a sweep took before it was
        claimed is given up for a new one.
        """
        while True:
            incoming = self.root / _INCOMING / uuid.uuid4().hex
            incoming.mkdir(parents=True)
            try:
                claim = os.open(incoming, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            except FileNotFoundError:
                continue
            try:
                fcntl.flock(claim, fcntl.LOCK_EX | fcntl.LOCK_NB)
                # Asked of its name, not its link count: a removed directory
                # still open counts no links on Linux but keeps them on macOS.
                if _still_named(claim, incoming):
                    # Asked again once it is made: a link put in place since the
                    # last asking would have made it in staging, and the build's
                    # files would follow it there.
                    try:
                        self._writable()
                    except SolidRefused:
                        _remove_empty(incoming)
                        raise
                    return incoming, claim
            except BlockingIOError:
                pass  # a sweep holds it, and is removing it
            except BaseException:
                os.close(claim)
                raise
            os.close(claim)

    def _settle(self, incoming: _Incoming) -> Stored:
        """Rename the entry in ``incoming`` into place, or return the sound one already there.

        A copy that was not measured is never renamed into place. Raises
        :class:`EntryDamaged` where the one there is damaged, recording in
        ``incoming`` the entry found, for :meth:`_swap`.
        """
        key, final = incoming.key, self._dir(incoming.key)
        if incoming.measured is not None and incoming.place(final):
            return Stored(key, True, incoming.files, incoming.measured)
        try:
            found = os.lstat(final)
        except FileNotFoundError:
            found = None
        try:
            kept, measured = _kept(final, key)
        except EntryDamaged:
            incoming.damaged = found
            raise
        if _digest(kept, SOLID) != _digest(incoming.files, SOLID):
            logger.warning(
                "a second build of %s gave a different solid; the one stored first is kept", key
            )
        return Stored(key, False, kept, measured)

    def _measured(self, solid: Path) -> Measured:
        """What :attr:`measure` measured of ``solid``, refused unless it reads as a solid's facts.

        Read as a record is read, so an entry is never put in place with facts
        it would itself refuse to read back.
        """
        facts = self.measure(solid)
        if not isinstance(facts, Measured):
            raise SolidRefused(f"the measurement returned {type(facts).__name__}, not facts")
        try:
            return Measured.read(facts.written())
        except ValueError as unread:
            raise SolidRefused(f"the solid did not measure as a solid: {unread}") from None

    def _swap(self, incoming: _Incoming) -> Stored:
        """Put the entry in ``incoming`` in place of the damaged one it found.

        Returns what then stands under the key, and records in ``incoming`` where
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
        key, final = incoming.key, self._dir(incoming.key)
        try:
            there = os.lstat(final)
        except FileNotFoundError:
            there = None
        damaged = incoming.damaged
        if there is not None and damaged is not None and os.path.samestat(there, damaged):
            incoming.set_aside = self._take_away(key)
        if incoming.place(final):
            return Stored(key, True, incoming.files, incoming.measured)
        return Stored(key, False, *_kept(final, key))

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

    def _take(self, source: Path, incoming: Path) -> tuple[StoredFile, ...]:
        resolved = self._resolved_outside_staging(source)
        try:
            held = staging.hold(source)
            try:
                # Asked of the directory held as well as of the path: a link on
                # the way to it could be pointed elsewhere between the resolving
                # and the opening.
                if not _still_named(held, resolved):
                    raise SolidRefused(f"{source} changed while it was opened")
                names = sorted(set(os.listdir(held)) & _KINDS.keys())
                if SOLID not in names:
                    raise SolidRefused(f"there is no {SOLID} to store")
                staging.check_held(held, names, self.cap)
                return tuple(
                    StoredFile(name, *staging.copy_file(held, name, incoming, self.cap))
                    for name in names
                )
            finally:
                os.close(held)
        except StagingRefused as refused:
            raise SolidRefused(str(refused)) from None

    def retire(self, key: str) -> bool:
        """Remove whatever stands under ``key``, and return whether anything did.

        Renamed out of place before it is removed, so it is gone at once for every
        reader even where removing it is cut short. Not only an entry: anything
        else standing at its place would keep every put of the key failing.
        """
        gone = self._take_away(key)
        if gone is not None:
            _discard(gone)
        return gone is not None

    def _take_away(self, key: str) -> Path | None:
        found = self._dir(key)
        self._writable()
        if not os.path.lexists(found):
            return None
        gone = self.root / _RETIRED / uuid.uuid4().hex
        gone.parent.mkdir(exist_ok=True)
        try:
            # Its age counts from now, set before it is set aside: renamed with
            # the entry's own, a sweep would read it as long abandoned the moment
            # it landed.
            os.utime(found, follow_symlinks=False)
            os.rename(found, gone)
        except FileNotFoundError:
            return None  # another retirement took it first
        _sync(found.parent)
        return gone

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
            if not holder.is_dir():
                continue
            for left in sorted(holder.iterdir()):
                if _swept(left, cutoff):
                    removed.append(left)
        return removed


def _swept(left: Path, cutoff: float) -> bool:
    """Remove ``left`` where it is old enough and nothing claims it, and return whether it was."""
    try:
        if left.lstat().st_mtime > cutoff:
            return False
        claim = os.open(left, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except FileNotFoundError:
        return False  # finished, or removed by another, since it was listed
    except OSError as error:
        if error.errno not in (errno.ENOTDIR, errno.ELOOP):
            raise
        _discard(left)  # not a directory, so nothing claims it
        return True
    try:
        fcntl.flock(claim, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False  # a put still writing it
    else:
        _discard(left)
        return True
    finally:
        os.close(claim)


def blobs(key: str, files: tuple[StoredFile, ...]) -> list[Blob]:
    """The blob rows of the entry under ``key`` holding ``files``."""
    return [Blob(_KINDS[f.name], f"{key[:2]}/{key}/{f.name}", f.bytes, f.sha256) for f in files]


@contextlib.asynccontextmanager
async def _locked(solids: SolidStore, key: str) -> AsyncIterator[int]:
    """Hold ``key``'s lock, which every process using the store shares.

    The lock is the entry's prefix directory, so keys that share a prefix wait
    for one another rather than leaving a lock file behind per key -- for as long
    as a put's measurement takes on the worker. A holder therefore never takes a
    second key's lock: where the two keys share a prefix it would wait on itself.
    """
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

    def run[T](self, call: Callable[..., T], *args: object) -> T:
        with self._mutex:
            if self._held is None:
                raise SolidRefused("given up before it began")
            self._started = True
        try:
            return call(*args)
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


async def _in_thread[T](lock: int, call: Callable[..., T], *args: object) -> T:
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
        return await asyncio.to_thread(hold.run, call, *args)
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
    await asyncio.shield(asyncio.get_running_loop().run_in_executor(None, _discard, path))


async def store_solid(
    store: Store,
    solids: SolidStore,
    source: Path,
    *,
    recipe: str,
    params: Mapping[str, object],
    types: Mapping[str, str],
) -> Stored:
    """Store a solid's files and record them, as :meth:`SolidStore.put` takes them.

    Files first: an entry whose rows a crash left unwritten is recorded by the
    next put of the same leaf, which finds its files already stored.

    An entry found damaged is replaced by this one. The copy is made, measured
    and checked first, outside any transaction; only the swap and the rows then
    run in the one write transaction that finds no stored item keyed by the
    solid, as a retirement does, so no other writer waits on a copy or on the
    worker. Raises :class:`SolidRefused`, with the damaged entry left as it is,
    where a stored item is keyed by it: such a solid is recalled by retiring the
    item first, never changed under it.
    """
    key, toolchain = await asyncio.to_thread(solids.key_of, recipe, params, types)
    rows = {
        "doc": {"definitions": DEFINITIONS_VERSION, "kind": "solid", "toolchain": toolchain},
        "recipe": recipe,
        "params": {"values": dict(params), "types": dict(types)},
    }

    async def replaced(lock: int, incoming: _Incoming, damaged: EntryDamaged) -> Stored:
        swapped: list[Stored] = []

        async def swap() -> list[Blob]:
            swapped.append(await _in_thread(lock, solids._swap, incoming))
            return blobs(key, swapped[0].files)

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
            # thread recorded where it set the damaged entry aside, so it is
            # found here even where the awaiter never heard the swap's answer.
            if incoming.set_aside is not None:
                await _removed(incoming.set_aside)
        stored = swapped[0]
        if stored.created:
            logger.warning(
                "the entry stored under %s is damaged (%s); this build replaced it", key, damaged
            )
        return stored

    async def files_and_rows(lock: int) -> Stored:
        incoming = _Incoming(key)
        try:
            try:
                stored = await _in_thread(lock, solids._put, source, key, toolchain, incoming)
            except EntryDamaged as damaged:
                if incoming.measured is None:
                    # Found sound when this copy was made, so it was not
                    # measured, and damaged since: nothing measured can take its
                    # place.
                    raise
                return await replaced(lock, incoming, damaged)
            await store.record_solid_node(key, **rows, blobs=blobs(key, stored.files))
            return stored
        finally:
            # The claim is let go here, before any await, rather than in a
            # thread, which a cancellation could keep from ever starting,
            # leaving the entry claimed for good; the entry itself is removed off
            # the event loop.
            left = incoming.unclaim()
            if left is not None:
                await _removed(left)

    async with _locked(solids, key) as lock:
        return await _to_its_end(files_and_rows(lock))


async def retire_solid(store: Store, solids: SolidStore, key: str) -> bool:
    """Recall the solid under ``key``: its files and its rows. Returns whether there was one.

    The files are taken away inside the transaction that removes the rows, before
    it commits: a retirement cut short leaves rows naming files that are gone
    rather than files a later put would record again. Raises
    :class:`SolidRefused`, with nothing removed, where the solid is a member of a
    stored item, which is keyed by it and must be retired first.
    """
    taken: list[Path | None] = [None]

    def take_away() -> None:
        taken[0] = solids._take_away(key)

    async def rows_and_files(lock: int) -> bool:
        return await store.forget_node(key, then=functools.partial(_in_thread, lock, take_away))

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


def _digest(files: tuple[StoredFile, ...], name: str) -> str | None:
    return next((f.sha256 for f in files if f.name == name), None)


def _write_meta(
    entry: Path, key: str, toolchain: str, files: tuple[StoredFile, ...], measured: Measured
) -> None:
    """Write the entry's record, and flush it and its files before it is renamed into place.

    Flushed because the rename is what makes the entry the one kept for good: an
    entry renamed with its bytes still unwritten would be kept, short, in place
    of every later build of the same leaf.
    """
    meta = {
        "definitions": DEFINITIONS_VERSION,
        "key": key,
        "toolchain": toolchain,
        "files": {f.name: {"bytes": f.bytes, "sha256": f.sha256} for f in files},
        "measured": measured.written(),
    }
    (entry / _META).write_text(json.dumps(meta, sort_keys=True), encoding="utf-8")
    for name in (*(f.name for f in files), _META):
        with (entry / name).open("rb") as fh:
            os.fsync(fh.fileno())
    _sync(entry)


def _kept(entry: Path, key: str) -> tuple[tuple[StoredFile, ...], Measured]:
    """The entry's files and its solid's facts, once each file is found as its record states.

    Raises :class:`EntryDamaged` where its record is gone, a directory, a link or
    unparsable, names another key, a file an entry does not hold or no solid, or
    records no solid's facts, or where a file it names is not a plain file of the
    size and digest it records; and ``OSError`` where reading fails otherwise,
    which says nothing of the entry.
    """
    files, measured = _read_meta(entry, key)
    for recorded in files:
        if not _as_recorded(entry, recorded):
            raise EntryDamaged(f"{recorded.name} under {key} is not what its record states")
    return files, measured


def _read_meta(entry: Path, key: str) -> tuple[tuple[StoredFile, ...], Measured]:
    """The entry's files and what was measured of its solid, as its record holds them.

    A record of no facts, or of facts that are not a solid's, is damage: nothing
    is put in place unmeasured, so the entry was not put there as it stands.
    """
    try:
        held = os.open(entry / _META, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        try:
            with open(held, "rb", closefd=False) as reader:
                raw = reader.read()
        finally:
            os.close(held)
    except OSError as error:
        if error.errno not in _RECORD_DAMAGED:
            raise
        raise EntryDamaged(f"the record of the entry under {key} cannot be read: {error}") from None
    try:
        meta = json.loads(raw.decode("utf-8"))
        named = meta["key"]
        files = tuple(
            StoredFile(name, int(found["bytes"]), str(found["sha256"]))
            for name, found in sorted(meta["files"].items())
        )
        measured = Measured.read(meta["measured"])
    except (ValueError, KeyError, TypeError, AttributeError) as damaged:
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
    return files, measured


def _as_recorded(entry: Path, recorded: StoredFile) -> bool:
    """Whether ``recorded`` names a plain file in ``entry`` of the size and digest it states."""
    try:
        held = os.open(entry / recorded.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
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


def _placed(incoming: Path, final: Path) -> bool:
    """Rename ``incoming`` into place as ``final``, unless an entry already stands there."""
    try:
        os.rename(incoming, final)
    except OSError as taken:
        if taken.errno not in (errno.EEXIST, errno.ENOTEMPTY):
            raise
        return False
    _sync(final.parent)
    return True


def _still_named(held: int, path: Path) -> bool:
    """Whether ``path``, its last link not followed, still names what ``held`` is open on."""
    try:
        return os.path.samestat(os.fstat(held), os.lstat(path))
    except FileNotFoundError:
        return False


def _sync(directory: Path) -> None:
    held = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(held)
    finally:
        os.close(held)


def _remove_empty(directory: Path) -> None:
    """Remove ``directory`` only while it is empty: it may stand where a build writes."""
    try:
        os.rmdir(directory)
    except OSError as error:
        logger.warning("could not remove %s from the solid store: %s", directory, error)


def _discard(path: Path) -> None:
    """Remove what the store set aside, logging what could not be removed."""

    def left(_function, failed, error):
        # Gone already is removed: a sweep and a retirement may remove one together.
        if not isinstance(error, FileNotFoundError):
            logger.warning("could not remove %s from the solid store: %s", failed, error)

    if path.is_symlink() or not path.is_dir():
        try:
            path.unlink(missing_ok=True)
        except OSError as error:
            left(None, path, error)
    else:
        shutil.rmtree(path, onexc=left)
