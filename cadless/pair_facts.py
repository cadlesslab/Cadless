"""What two keyed items share where one meets the other, kept so the meeting is never measured twice.

A :class:`PairFact` answers one question: how much volume the item keyed ``a``
and the item keyed ``b`` share, and how far apart they stand, where ``b`` sits
at the placement ``rel`` relative to ``a``. Shared volume and distance do not
change when both move together, so the answer holds wherever the two meet that
way: in this assembly or any other, at any depth.

- **A question has one form.** The lower key comes first; for two of one key,
  the placement read from the first to the second and the one read back are
  both made canonical and the lower is taken. ``rel`` is a pose (x, y, z, qx,
  qy, qz, qw) canonical as :func:`cadless.item_key.canonical_pose` makes one,
  so a meeting is named to a millionth. A fact is measured at that rounded
  placement itself; whether it may stand for a placement that rounds to it is
  the check's question, not the store's.
- **A fact is filed under everything its answer depends on**: the two keys and
  ``rel``, the digest of each solid's bytes as measured, and the digest of the
  code and tolerances that measured it (:func:`measuring_digest`). A solid
  replaced under its key, or a check that measures differently, misses every
  fact filed before; a record read back is believed only where all of it names
  the file it was read from, so one put under another name is ignored.
- **Only the engine's own measurements are kept**, measured on solids from the
  API's own solid store. A fact supplied with an item is never kept: whoever
  supplies an item cannot write what another item's check reads. Facts are about
  solids, not owners: two owners whose items hold the same solids meeting the
  same way ask the same question, and the answer is the kernel's either way.
- **A depth proof is a hint.** ``proof`` says how a fact was found: ``"exact"``
  by the kernel, ``"box"`` by boxes that stand apart (``gap`` then a bound, never
  more than the distance), ``"depth"`` from meshes rendered along a heading. A
  mesh lies within its deflection of the surface it was made from, by samples
  rather than for certain, so a depth fact may say only that a heading is free,
  carries no shared volume or distance, and is never kept, never counted exact,
  and never says a heading is blocked.
- **The store is bounded and never fails a check.** It holds at most
  ``most_records`` records and ``most_bytes`` bytes on disk, facts no more than
  ``PAIRS_SHARE`` of those bytes so levels always have room; counted once a
  process, records of any other measuring digest removed on the way, and kept
  count of after. Past a bound it stops writing. A record that cannot be read
  is a miss, one that cannot be written is not kept, and both are logged; a
  store whose count could not be taken writes nothing more.
"""

from __future__ import annotations

import ast
import contextlib
import errno
import functools
import hashlib
import importlib.metadata
import json
import logging
import math
import os
import re
import stat
import threading
import time
import types
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from cadless import held_files
from cadless.closure import _composed, _turn_rows
from cadless.item_key import ItemKeyError, canonical_pose, jcs
from cadless.plain_file import open_plain

logger = logging.getLogger(__name__)

#: The version of the questions and of the records that answer them.
FACTS_VERSION = 1

EXACT = "exact"
BOX = "box"
DEPTH = "depth"
PROOFS = (BOX, DEPTH, EXACT)
FREE = "free"
BLOCKED = "blocked"

#: The most headings one fact's sweep may hold: the six axes, a heading towards
#: each of a few neighbours and their reverses, with room. A record is small
#: and of bounded size, so reading one back costs a bounded amount whatever
#: lies at its name.
SWEEP_MOST = 32
#: The most of a fact's record read. One the store writes is far smaller; one
#: past this is no record it wrote, and is ignored rather than parsed.
FACT_MOST_BYTES = 16 * 1024
#: The most of a level's record read or written: a level of many members writes
#: more, and a level past this is simply not kept.
LEVEL_MOST_BYTES = 1024 * 1024
#: The share of the store's bytes facts may take, so a store filled with facts
#: still keeps levels, which save the most.
PAIRS_SHARE = 0.75
#: The block a file takes on disk at the least, which a record written is
#: counted at until the store is counted again.
_BLOCK = 4096
#: How old a half-written record must be before it is taken for one a crash left.
STALE_WRITE_SECONDS = 3600.0
#: How long the records of another measuring digest are kept untouched before
#: they are taken for a build's no process runs any more. Two builds sharing a
#: data directory each mark their own as they write, at most this often, so
#: neither removes the other's while both run.
KEPT_UNTOUCHED_SECONDS = 24 * 3600.0
_MARK_EVERY_SECONDS = 3600.0

#: The modules whose code decides what a fact says, digested into its name.
MEASURING_MODULES = (
    "cadless.assembly_check",
    "cadless.assembly_measure",
    "cadless.level_check",
    "cadless.level_measure",
    "cadless.pair_facts",
)

_KEY = re.compile(r"[0-9a-f]{64}")
_DIRECTORY = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
_READ = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
_PAIRS = "pairs"
_LEVELS = "levels"
_WRITING = ".writing"
#: Where a heading counts as a unit vector: the slack a heading written to six
#: decimals leaves.
_UNIT_SLACK = 1e-5


def _shown(key: object) -> str:
    """A key as an error names it: its first digits, so a long value is never echoed whole."""
    return repr(key)[:16]


class FactRefused(ValueError):
    """A fact, or a record of one, that is not a fact as this module defines one."""


@dataclass(frozen=True)
class PairFact:
    """What ``a`` and ``b`` share, and how far apart they stand, with ``b`` at ``rel`` from ``a``.

    ``sweep`` maps a heading in ``a``'s frame, written ``"x,y,z"``, to whether
    ``b`` comes away from ``a`` along it ``"free"`` or ``"blocked"``; it is
    copied, so the fact does not change with the mapping it was made from.

    Raises :class:`FactRefused` where a field is not as the module says: a key
    that is not 64 lowercase hex digits, a ``rel`` that is not canonical, a
    shared volume or gap that is negative or not finite, an unknown proof, a
    box fact sharing volume or with no gap, an exact fact missing either, a
    depth fact carrying either or a heading not free, or a sweep past
    ``SWEEP_MOST`` headings or holding one that is not a unit vector.
    """

    a: str
    b: str
    rel: tuple[float, ...]
    shared: float | None
    gap: float | None
    proof: str
    sweep: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for key in (self.a, self.b):
            if not isinstance(key, str) or not _KEY.fullmatch(key):
                raise FactRefused(f"{_shown(key)} is not a key")
        try:
            rel = tuple(self.rel)
            canonical = canonical_pose(rel)
        except (ItemKeyError, TypeError):
            raise FactRefused("rel is not a pose") from None
        if canonical != rel:
            raise FactRefused("rel is not in its canonical form")
        object.__setattr__(self, "rel", canonical)
        for name in ("shared", "gap"):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise FactRefused(f"{name} is not a finite measure of at least zero")
        if self.proof not in PROOFS:
            raise FactRefused(f"proof {_shown(self.proof)} is none of {', '.join(PROOFS)}")
        if not isinstance(self.sweep, Mapping) or len(self.sweep) > SWEEP_MOST:
            raise FactRefused(f"a sweep is a mapping of at most {SWEEP_MOST} headings")
        sweep = dict(self.sweep)
        for heading, ruled in sweep.items():
            _check_heading(heading)
            if ruled not in (FREE, BLOCKED):
                raise FactRefused(f"heading {_shown(heading)} is ruled neither free nor blocked")
        object.__setattr__(self, "sweep", types.MappingProxyType(sweep))
        if self.proof == BOX and (self.shared != 0 or self.gap is None):
            raise FactRefused("a box fact shares no volume and bounds the gap")
        if self.proof == EXACT and (self.shared is None or self.gap is None):
            raise FactRefused("an exact fact has both a shared volume and a gap")
        if self.proof == DEPTH:
            if self.shared is not None or self.gap is not None:
                raise FactRefused("a depth fact measures no shared volume and no gap")
            if any(ruled != FREE for ruled in sweep.values()):
                raise FactRefused("a depth fact never says a heading is blocked")

    @property
    def question(self) -> tuple[str, str, tuple[float, ...]]:
        return self.a, self.b, self.rel

    def as_json(self) -> dict:
        return {
            "version": FACTS_VERSION,
            "a": self.a,
            "b": self.b,
            "rel": list(self.rel),
            "shared": self.shared,
            "gap": self.gap,
            "proof": self.proof,
            "sweep": dict(self.sweep),
        }

    @classmethod
    def from_json(cls, raw: object) -> PairFact:
        """The fact ``raw`` records. Raises :class:`FactRefused` for anything else."""
        if not isinstance(raw, dict) or raw.get("version") != FACTS_VERSION:
            raise FactRefused(f"not a version-{FACTS_VERSION} fact")
        expected = {"version", "a", "b", "rel", "shared", "gap", "proof", "sweep"}
        if set(raw) != expected:
            raise FactRefused("a fact holds exactly its own fields")
        rel = raw["rel"]
        if not isinstance(rel, list):
            raise FactRefused("rel is not a list")
        return cls(
            a=raw["a"],
            b=raw["b"],
            rel=tuple(rel),
            shared=raw["shared"],
            gap=raw["gap"],
            proof=raw["proof"],
            sweep=raw["sweep"],
        )


def _check_heading(heading: object) -> None:
    if not isinstance(heading, str) or len(heading) > 128:
        raise FactRefused("a heading is written x,y,z")
    try:
        parts = [float(part) for part in heading.split(",")]
    except ValueError:
        raise FactRefused("a heading is written x,y,z") from None
    if len(parts) != 3 or not all(math.isfinite(part) for part in parts):
        raise FactRefused("a heading is written x,y,z")
    if abs(math.sqrt(math.fsum(part * part for part in parts)) - 1.0) > _UNIT_SLACK:
        raise FactRefused(f"heading {_shown(heading)} is not a unit vector")


_PACKAGE_DIR = Path(__file__).resolve().parent

#: The distributions whose code answers what the measuring modules ask the
#: kernel, by the top-level module each provides.
KERNEL_MODULES = ("build123d", "OCP")


def measuring_modules() -> list[str]:
    """``MEASURING_MODULES`` and every ``cadless`` module they import, at any depth, sorted.

    Read from each module's source, imports inside functions included, so a
    module a measurement imports only when it runs is counted too.
    """
    found: set[str] = set()
    waiting = list(MEASURING_MODULES)
    while waiting:
        name = waiting.pop()
        if name in found:
            continue
        found.add(name)
        source = _source(name)
        if source is None:
            continue
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import):
                named = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                named = [node.module] + [f"{node.module}.{alias.name}" for alias in node.names]
            else:
                continue
            for module in named:
                if module.split(".")[0] == "cadless" and _source(module) is not None:
                    waiting.append(module)
    return sorted(found)


def _source(name: str) -> bytes | None:
    """The source of the ``cadless`` module ``name``, read by path under this package's
    directory; ``None`` for a name that is no module file there, such as a name inside one.

    Never found by the import system, which imports a dotted name's parents to
    find it and so would bring the kernel into the process that keeps the facts.
    """
    head, *rest = name.split(".")
    if head != "cadless" or not all(part.isidentifier() for part in rest):
        return None
    below = _PACKAGE_DIR.joinpath(*rest)
    for path in ((below.with_suffix(".py"),) if rest else ()) + (below / "__init__.py",):
        try:
            with open_plain(path) as reader:
                return reader.read()
        except (OSError, ValueError):
            continue
    return None


@functools.cache
def measuring_digest() -> str:
    """The sha256 of the code that decides what a fact says, taken once a process.

    Every module :func:`measuring_modules` names, each as its file holds it,
    and the installed version of each distribution in ``KERNEL_MODULES``. The
    tolerances a verdict is read at are constants of those modules, so they
    are in it too.
    """
    digest = hashlib.sha256(f"facts-v{FACTS_VERSION}".encode())
    for name in measuring_modules():
        digest.update(b"\0" + name.encode() + b"\0")
        digest.update(_source(name) or b"")
    # Read from the installed metadata, never by importing what it describes.
    provided = importlib.metadata.packages_distributions()
    for module in KERNEL_MODULES:
        for distribution in sorted(provided.get(module, [])):
            try:
                version = importlib.metadata.version(distribution)
            except importlib.metadata.PackageNotFoundError:
                version = "?"
            digest.update(f"\0{module}={distribution}=={version}".encode())
    return digest.hexdigest()


def fact_name(
    a: str, solid_a: str, b: str, solid_b: str, rel: Sequence[float], measuring: str
) -> str:
    """The sha256, as lowercase hex, of the canonical JSON of everything a fact rests on."""
    return hashlib.sha256(
        jcs([FACTS_VERSION, measuring, a, solid_a, b, solid_b, list(rel)])
    ).hexdigest()


# -- placements --------------------------------------------------------------


def compose(outer: Sequence[float], inner: Sequence[float]) -> tuple[float, ...]:
    """``inner``, a pose relative to ``outer``, as a pose relative to what ``outer`` is in.

    Not rounded: composing down a tree rounds once, at the question.
    """
    move, turn = _composed((tuple(outer[:3]), unit(outer[3:])), tuple(inner))
    return (*move, *turn)


def unit(turn: Sequence[float]) -> tuple[float, ...]:
    """``turn``, a quaternion, at unit length.

    A canonical pose keeps a quaternion on the six-decimal grid as it is, up to
    a few millionths off unit length, and a turn built from one that is not
    unit is no rotation: it scales, and carries a point millionths off where
    the kernel, which normalises, would put it.
    """
    length = math.sqrt(math.fsum(v * v for v in turn))
    return tuple(v / length for v in turn)


def invert(pose: Sequence[float]) -> tuple[float, ...]:
    """The pose that undoes ``pose``."""
    x, y, z, w = unit(pose[3:])
    back = (-x, -y, -z, w)
    rows = _turn_rows(back)
    moved = [math.fsum(row[i] * pose[i] for i in range(3)) for row in rows]
    return (-moved[0], -moved[1], -moved[2], *back)


def question(
    a: str, at_a: Sequence[float], b: str, at_b: Sequence[float]
) -> tuple[tuple[str, str, tuple[float, ...]], tuple[float, ...]]:
    """The question two items ask, ``a`` at ``at_a`` and ``b`` at ``at_b`` in one frame, and where
    the second of the question stands from the first exactly.

    The question in its one form, as the module says: the lower key first, and
    for two of one key the lower of the two canonical placements, each read
    from the placements given so neither side's rounding decides the other's.
    The exact placement is the one the question's ``rel`` rounds.
    """
    forward = compose(invert(at_a), at_b)
    if a < b:
        return (a, b, canonical_pose(forward)), forward
    backward = compose(invert(at_b), at_a)
    if a > b:
        return (b, a, canonical_pose(backward)), backward
    rounded = min((canonical_pose(forward), forward), (canonical_pose(backward), backward))
    return (a, b, rounded[0]), rounded[1]


# -- the store ----------------------------------------------------------------


class FactStore:
    """The facts the engine measured, and the levels it ruled, under ``root``.

    ``{root}/v{FACTS_VERSION}/<m[:16]>/pairs/<n[:2]>/<n>.json`` holds the fact
    named ``n`` by :func:`fact_name`, ``m`` being the measuring digest;
    ``levels/`` beside ``pairs/`` the record of a members node, named by its key,
    the digest of everything under it, and ``m``. Every directory below
    ``root``, and ``root`` itself, is opened without following a link, and every
    record is read capped, only from a plain file, and believed only where it
    answers the question its name asks. A record that is not -- a link, a pipe,
    damage, one put under another name -- is no answer: the question is asked
    again and its answer written in its place, by rename, so a link at the name
    is replaced rather than written through.
    """

    def __init__(
        self,
        root: Path,
        *,
        most_records: int | None = None,
        most_bytes: int | None = None,
        measuring: str | None = None,
    ) -> None:
        from cadless.config import settings  # noqa: PLC0415 - settings only where asked

        self.root = Path(root)
        self.most_records = settings.facts_most_records if most_records is None else most_records
        self.most_bytes = settings.facts_most_bytes if most_bytes is None else most_bytes
        self.measuring = measuring or measuring_digest()
        #: Records, bytes of facts and bytes of levels, once counted.
        self._used: dict[str, int] | None = None
        self._uncounted = False
        self._full_said = False
        self._marked = 0.0
        self._lock = threading.Lock()
        # Counted, and another digest's records cleared, here rather than at a
        # check's first write: that upkeep can take a large store a second, and
        # a check has only its own clock to spend.
        self._usage()

    @classmethod
    def for_settings(cls, config=None) -> FactStore:
        """The store under the settings' data directory: one a process for each, so its
        count is taken once."""
        from cadless.config import settings  # noqa: PLC0415 - settings only where asked

        cfg = config or settings
        held = (cfg.data_dir / "facts", cfg.facts_most_records, cfg.facts_most_bytes)
        with _STORES_LOCK:
            if held not in _STORES:
                _STORES[held] = cls(held[0], most_records=held[1], most_bytes=held[2])
            return _STORES[held]

    def name(self, fact: PairFact, solid_a: str, solid_b: str) -> str:
        return fact_name(fact.a, solid_a, fact.b, solid_b, fact.rel, self.measuring)

    def get(self, question: Sequence, solid_a: str, solid_b: str) -> PairFact | None:
        """The fact kept for ``question`` on solids of these digests, or ``None`` where none is believed."""
        a, b, rel = question
        name = fact_name(a, solid_a, b, solid_b, tuple(rel), self.measuring)
        raw = self._read(_PAIRS, name, FACT_MOST_BYTES)
        if not isinstance(raw, dict) or raw.get("solids") != [solid_a, solid_b]:
            return None
        raw = dict(raw)
        raw.pop("solids")
        if raw.pop("measuring", None) != self.measuring:
            return None
        try:
            fact = PairFact.from_json(raw)
        except (FactRefused, TypeError):
            return None
        return fact if self.name(fact, solid_a, solid_b) == name else None

    def put(self, fact: PairFact, solid_a: str, solid_b: str) -> bool:
        """Keep ``fact``, which the engine measured on solids of these digests; whether it was kept.

        Raises :class:`FactRefused` for a depth fact: it is never kept.
        """
        if fact.proof == DEPTH:
            raise FactRefused("a depth fact is a hint and is never kept")
        record = {**fact.as_json(), "solids": [solid_a, solid_b], "measuring": self.measuring}
        data = json.dumps(record, sort_keys=True).encode()
        return self._write(_PAIRS, self.name(fact, solid_a, solid_b), data)

    def level_name(self, key: str, content: str) -> str:
        return hashlib.sha256(jcs([FACTS_VERSION, self.measuring, key, content])).hexdigest()

    def level(self, key: str, content: str, members: Sequence[Sequence]) -> dict | None:
        """What was measured of the members node ``key`` over solids digesting to ``content``."""
        if not _KEY.fullmatch(key):
            return None
        raw = self._read(_LEVELS, self.level_name(key, content), LEVEL_MOST_BYTES)
        if (
            not isinstance(raw, dict)
            or raw.get("version") != FACTS_VERSION
            or raw.get("measuring") != self.measuring
            or raw.get("node") != key
            or raw.get("content") != content
            or raw.get("members") != _plain(members)
            or not isinstance(raw.get("measured"), dict)
        ):
            return None
        return raw["measured"]

    def put_level(
        self, key: str, content: str, members: Sequence[Sequence], measured: Mapping
    ) -> bool:
        """Keep what was measured of the members node ``key``; whether it was kept."""
        if not _KEY.fullmatch(key):
            raise FactRefused(f"{_shown(key)} is not a key")
        record = {
            "version": FACTS_VERSION,
            "measuring": self.measuring,
            "node": key,
            "content": content,
            "members": _plain(members),
            "measured": measured,
        }
        data = json.dumps(record, sort_keys=True).encode()
        if len(data) > LEVEL_MOST_BYTES:
            return False
        return self._write(_LEVELS, self.level_name(key, content), data)

    # -- the files -------------------------------------------------------------

    def _parts(self, kind: str, name: str) -> tuple[str, ...]:
        return (f"v{FACTS_VERSION}", self.measuring[:16], kind, name[:2])

    def _read(self, kind: str, name: str, most: int) -> object | None:
        try:
            with _HeldPrefix(self.root, self._parts(kind, name), make=False) as held:
                if held is None:
                    return None
                try:
                    opened = os.open(f"{name}.json", _READ, dir_fd=held)
                except OSError as error:
                    if error.errno in (errno.ENOENT, errno.ELOOP):
                        return None
                    raise
                with os.fdopen(opened, "rb") as reader:
                    if not stat.S_ISREG(os.fstat(reader.fileno()).st_mode):
                        return None
                    data = reader.read(most + 1)
        except (NotADirectoryError, FileNotFoundError):
            return None
        except OSError as error:
            if error.errno != errno.ELOOP:
                logger.warning("a fact store record could not be read: %s", error.strerror)
            return None
        if len(data) > most:
            return None
        try:
            return json.loads(data)
        except (ValueError, RecursionError):
            return None

    def _write(self, kind: str, name: str, data: bytes) -> bool:
        size = -(-len(data) // _BLOCK) * _BLOCK
        if self._usage() is None:
            return False
        with self._lock:
            used = self._used
            bytes_after = used[_PAIRS] + used[_LEVELS] + size
            if (
                used["records"] + 1 > self.most_records
                or bytes_after > self.most_bytes
                or (kind == _PAIRS and used[_PAIRS] + size > PAIRS_SHARE * self.most_bytes)
            ):
                if not self._full_said:
                    logger.warning("the fact store is full; nothing more is kept")
                    self._full_said = True
                return False
            used["records"] += 1
            used[kind] += size
        try:
            with _HeldPrefix(self.root, self._parts(kind, name), make=True) as held:
                held_files.replace(held, f"{name}.json", data)
        except OSError as error:
            logger.warning("a fact store record could not be written: %s", error.strerror)
            return False
        if time.time() - self._marked > _MARK_EVERY_SECONDS:
            self._mark()
        return True

    def _usage(self) -> dict[str, int] | None:
        """How many records the store holds and the bytes they take on disk, counted once.

        Counted when the store is built, with no lock held. ``None`` once a count
        has failed: the store then writes nothing more.
        """
        if self._used is None and not self._uncounted:
            try:
                counted = self._count()
            except OSError as error:
                logger.warning("the fact store could not be counted: %s", error.strerror)
                with self._lock:
                    self._uncounted = True
            else:
                with self._lock:
                    if self._used is None:
                        self._used = counted
        return self._used

    def _mark(self) -> None:
        """Mark this digest's records as in use, so another build sharing the directory keeps them."""
        self._marked = time.time()
        with contextlib.suppress(OSError):
            with _HeldPrefix(self.root, (f"v{FACTS_VERSION}",), make=False) as top:
                if top is not None:
                    os.utime(self.measuring[:16], dir_fd=top, follow_symlinks=False)

    def _count(self) -> dict[str, int]:
        """Walked by descriptor, no link followed. On the way, the records of any other measuring
        digest untouched for ``KEPT_UNTOUCHED_SECONDS`` are removed, and half-written records a
        crash left behind are swept."""
        used = {"records": 0, _PAIRS: 0, _LEVELS: 0}
        now = time.time()
        with _HeldPrefix(self.root, (f"v{FACTS_VERSION}",), make=False) as top:
            if top is None:
                return used
            for entry in os.scandir(top):
                if entry.name == self.measuring[:16]:
                    continue
                with contextlib.suppress(FileNotFoundError):
                    if entry.stat(follow_symlinks=False).st_mtime < now - KEPT_UNTOUCHED_SECONDS:
                        _remove(top, entry.name)
            ours = _opened_below(top, self.measuring[:16])
        if ours is None:
            return used
        self._mark()
        stack = [(ours, None)]
        try:
            while stack:
                held, kind = stack.pop()
                try:
                    for entry in os.scandir(held):
                        try:
                            if entry.is_dir(follow_symlinks=False):
                                below = _opened_below(held, entry.name)
                                if below is not None:
                                    stack.append((below, kind or entry.name))
                                continue
                            if not entry.is_file(follow_symlinks=False):
                                continue
                            found = entry.stat(follow_symlinks=False)
                        except FileNotFoundError:
                            continue  # gone since the directory was listed
                        if (
                            entry.name.endswith(_WRITING)
                            and found.st_mtime < now - STALE_WRITE_SECONDS
                        ):
                            with contextlib.suppress(OSError):
                                os.unlink(entry.name, dir_fd=held)
                            continue
                        used["records"] += 1
                        if kind in (_PAIRS, _LEVELS):
                            used[kind] += found.st_blocks * 512
                finally:
                    os.close(held)
        finally:
            for held, _kind in stack:
                os.close(held)
        return used


_STORES: dict[tuple, FactStore] = {}
_STORES_LOCK = threading.Lock()


def _opened_below(held: int, name: str) -> int | None:
    """The directory ``name`` in the held one, opened without following a link; ``None`` if it is
    none."""
    try:
        return os.open(name, _DIRECTORY, dir_fd=held)
    except OSError:
        return None


def _remove(held: int, name: str) -> None:
    """Remove ``name`` from the held directory, and everything under it, no link followed.

    Whatever cannot be removed is left; what is left is never read, its name
    being another digest's. A directory is told by its own entry, not by the
    error unlinking it gives, which differs between systems: ``EISDIR`` on
    Linux, ``EPERM`` on macOS.
    """
    try:
        found = os.stat(name, dir_fd=held, follow_symlinks=False)
    except OSError:
        return
    if not stat.S_ISDIR(found.st_mode):
        with contextlib.suppress(OSError):
            os.unlink(name, dir_fd=held)
        return
    below = _opened_below(held, name)
    if below is None:
        return
    try:
        for entry in os.scandir(below):
            _remove(below, entry.name)
    finally:
        os.close(below)
    with contextlib.suppress(OSError):
        os.rmdir(name, dir_fd=held)


def _plain(members: Sequence[Sequence]) -> list:
    """``members`` as JSON reads them back, so a record compares equal to what is asked."""
    return json.loads(json.dumps([list(member) for member in members]))


class _HeldPrefix:
    """The directory ``root/<parts>`` open, each step taken without following a link.

    ``None`` on entry where a step is missing and ``make`` is false. With
    ``make``, a missing step is made, ``root`` and the directories above it too.
    """

    def __init__(self, root: Path, parts: tuple[str, ...], make: bool) -> None:
        self.root, self.parts, self.make = root, parts, make
        self.held: int | None = None

    def __enter__(self) -> int | None:
        if self.make:
            self.root.mkdir(parents=True, exist_ok=True)
        try:
            held = held_files.hold_dir(self.root)
        except FileNotFoundError:
            if self.make:
                raise
            return None
        try:
            for part in self.parts:
                try:
                    below = os.open(part, _DIRECTORY, dir_fd=held)
                except FileNotFoundError:
                    if not self.make:
                        os.close(held)
                        return None
                    try:
                        os.mkdir(part, dir_fd=held)
                    except FileExistsError:
                        pass
                    below = os.open(part, _DIRECTORY, dir_fd=held)
                os.close(held)
                held = below
        except BaseException:
            os.close(held)
            raise
        self.held = held
        return held

    def __exit__(self, *exc) -> None:
        if self.held is not None:
            os.close(self.held)
            self.held = None
