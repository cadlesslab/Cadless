"""Reading a package's code in a process of its own, held in memory and in time.

Gating a recipe and flattening a kit parse code somebody else wrote. A parse
holds far more than the code weighs, for as long as it takes, in one stretch
nothing in the same process can interrupt: code made for it can ask for
gigabytes, or minutes. So an import has that reading done by a child process
(:mod:`cadless.catalog._confined_child`) that is limited in the memory it may
map and the processor time it may use, and is killed where it is not done by a
deadline. What comes back is the opening of a closure or the gate's verdict, or
a refusal saying the package needs more memory or time than an import is given.

It is also what bounds what this process does with the same code afterwards:
keying a step, storing an item and loading it parse code the child has already
parsed within its limits, so none of them holds more than the child could.

Rejected: a thread with a clock. A clock is read between pieces of work and
stops none, and nothing takes memory back from a parse that is running.

Rejected: the build worker's child (:mod:`cadless.child_launch`). That one runs
a sender's code, and is confined for it; this one only reads code, runs none of
it, and needs none of what a build is handed.
"""

from __future__ import annotations

import atexit
import base64
import binascii
import contextlib
import importlib.util
import json
import logging
import math
import os
import pickle
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from cadless.api_subset import ALLOWED_IMPORT_MODULES
from cadless.catalog.domains import all_domains
from cadless.catalog.flatten import MOST_FLATTEN_SECONDS, MOST_OPENING_SECONDS, FlattenRefused
from cadless.catalog.importer import (
    CatalogImportError,
    CatalogImportTooLarge,
    CatalogImportUnavailable,
    ClosureOpening,
    Verifier,
    opening_of,
)
from cadless.catalog.pack import (
    CLOSURE_FORMAT,
    ITEM_DOCUMENT,
    ITEM_RECIPE,
    META_NAME,
    ClsPackage,
    StepRefusal,
)
from cadless.catalog.rebuild import MOST_CODE_BYTES, MOST_SCRIPT_BYTES
from cadless.validation import ValidationResult

logger = logging.getLogger(__name__)

#: The most memory reading one package's code may map, over what the child
#: holds once it has started. Code past it is refused, so this is also the most
#: any later parse of code an import took can hold.
MOST_READ_MEMORY_BYTES = 384 * 1024 * 1024

#: The most seconds of processor time reading one package's code may use. Past
#: an opening's own clock, which is read between pieces of work: this is what
#: stops the piece that clock cannot, a gate over code made to be slow to read.
MOST_READ_CPU_SECONDS = 240

#: How many times its seconds of processor time a script is given by the wall
#: before the process writing it is killed, and a reading asked for inside a
#: request: a busy machine gives one process a fraction of a processor.
WALL_TO_CPU = 3.0

#: The seconds by the wall after which a child reading for a job is killed,
#: whatever it has used: a child that is waiting rather than working is not
#: held by the limit above. Seven and a half times that limit, since a small
#: host gives one process a fraction of a processor: on one processor beside a
#: process that never rests, one reading of a kit of 291 recipes took 785 s,
#: which three times the limit killed. No job's reading is given longer.
MOST_READ_WALL_SECONDS = 1800.0

#: The most seconds of processor time one parse of one recipe, one step or one
#: script may take in the child. Everything that later keys, stores, loads or
#: builds that code parses it again, in one stretch that holds the process it
#: runs in, so this is the longest such stretch code an import took can cost
#: this process: several times what a script of ordinary code at its ceiling
#: takes, and a fraction of what one dense in formatted strings does, which
#: the parser reads in time that grows with the square of its length.
MOST_PARSE_SECONDS = 2.0

#: The same for the one script a kit is written as, which may be two and a half
#: times a recipe's size and is given two and a half times its bound: this
#: process parses that script whole as well, to key its rebuild and to read
#: its params, so this is the longest stretch one import can hold it for. A
#: script of ordinary code with a formatted string every five lines takes
#: 2.7 s at the script's ceiling, which a bound of a recipe's 2 s refused.
MOST_SCRIPT_PARSE_SECONDS = MOST_PARSE_SECONDS * MOST_SCRIPT_BYTES / MOST_CODE_BYTES

#: How many times that bound the script may take where a load writes it again
#: to find the item's tree: the load must not refuse, on a busier machine,
#: the script the import just took, since what it loses is the tree for good.
LOAD_PARSE_MARGIN = 1.5

#: The environment variable an operator sets to ``1`` to have code read where
#: the process reading it cannot limit its own memory (a system with no
#: ``/proc``). Unset, such a machine reads none and says so; set, a package's
#: code can take whatever memory it asks for. Read from the environment alone,
#: never from a request or a stored setting.
UNLIMITED_VARIABLE = "CADLESS_READ_CODE_UNLIMITED"

#: How many times its clock a script may use of processor time: the clock is
#: read before the script's last gate, which then runs to its end or to this.
FLATTEN_CPU_TO_CLOCK = 2

#: The seconds by the wall a child is given over its task's own, for starting:
#: it loads this package's readers before it reads a line. Its limits are set
#: once it has, so they count none of this.
_STARTING_SECONDS = 30

#: The processor time the child may use to gate one recipe inside a request,
#: and the seconds after which it is killed whatever it has used. A request
#: sends one recipe of a step's size at most, gated in a few seconds at its
#: slowest shape; its caller holds a connection open and every other request's
#: reading waits in its lane, so it is given neither a package's four minutes
#: nor a slow host's half hour. A node edit's script has its own, from the
#: clock a script is written on.
MOST_REQUEST_READ_CPU_SECONDS = 30
MOST_REQUEST_READ_WALL_SECONDS = WALL_TO_CPU * MOST_REQUEST_READ_CPU_SECONDS + _STARTING_SECONDS

#: The two kinds of turn a reading takes, each a lane of its own: one asked for
#: inside a request, whose caller holds a connection open, and one a job asks
#: for. A request's reading runs beside a job's, never behind it: an import
#: reads for minutes, and a node edit asked meanwhile has ten seconds.
REQUEST, JOB = "request", "job"

#: What a reading is told where this process is closing.
_TOO_BUSY = (
    "this machine was too busy to finish reading this code in the time a reading is given, "
    "so it was not read: ask again"
)
_CLOSING = "this machine is shutting down, so the code was not read: ask again once it is back"

#: The seconds :class:`_Turns` waits for each lane where it is entered whole.
_WHOLE_WAIT_SECONDS = 60.0


class _Turns:
    """One reading of each kind at a time, in this process, whoever asks: what a
    machine holds for code it is reading is then two children's at most, a
    request's and a job's, not one for each caller. A caller waits its turn in
    the thread it called from, for no longer than the wait it names; within a
    kind, first come first served, and neither kind waits for the other.

    Rejected: one lane with requests let ahead of waiting jobs. A request then
    still waited for the job that was reading, which is minutes: with two
    imports reading one after the other, a gate asked for every second was
    answered twice in fifteen.
    """

    def __init__(self) -> None:
        self._changed = threading.Condition()
        self._held = {REQUEST: False, JOB: False}
        self._waiting: dict[str, deque[tuple[object, object]]] = {REQUEST: deque(), JOB: deque()}
        # The owner each lane's turn is held for, and when each owner that
        # still matters was last given one: see `_next`.
        self._holder: dict[str, object] = {REQUEST: None, JOB: None}
        self._served: dict[str, dict[object, int]] = {REQUEST: {}, JOB: {}}
        self._turn = 0
        self.closing = False

    def take(self, kind: str, wait: float, owner: object = None) -> None:
        """Take the turn of ``kind``, waiting ``wait`` seconds for it at most.

        ``owner`` is whose reading it is, where the caller says: the owners
        waiting are served in turn, the one served longest ago first, so that
        one owner's readings are one place in the lane to another's however
        many it asks for; and an owner with a reading running or waiting is
        refused another while a different owner waits. Readings of no owner
        are one owner's in that order, served among themselves as they came,
        and none of them is refused for another's being there.

        Raises :class:`ReadingBusy` where the turn did not come, the owner has
        a reading in the lane that another waits behind, or this process began
        closing first.
        """
        mine = (object(), owner)
        deadline = time.monotonic() + max(0.0, wait)
        with self._changed:
            waiting = self._waiting[kind]
            if owner is not None and self._in_the_lane(kind, owner):
                if any(other != owner for _, other in waiting):
                    raise ReadingBusy(
                        "this machine is busy reading other code, and this account has a "
                        "reading of its own that others wait behind: nothing was read, so ask "
                        "again shortly"
                    )
            waiting.append(mine)
            try:
                while True:
                    if self.closing:
                        raise ReadingBusy(_CLOSING)
                    if not self._held[kind] and self._next(kind) is mine:
                        break
                    left = deadline - time.monotonic()
                    if left <= 0:
                        raise ReadingBusy(
                            "this machine is busy reading other code: nothing was read, so "
                            "ask again shortly"
                        )
                    self._changed.wait(left)
                self._held[kind] = True
                self._holder[kind] = owner
                self._turn += 1
                self._served[kind][owner] = self._turn
            finally:
                waiting.remove(mine)
                # Kept only for owners it still orders: whoever waits, and
                # whoever holds the turn they wait for.
                kept = {other for _, other in waiting}
                if self._held[kind]:
                    kept.add(self._holder[kind])
                served = self._served[kind]
                for gone in [other for other in served if other not in kept]:
                    del served[gone]
                self._changed.notify_all()

    def _in_the_lane(self, kind: str, owner: object) -> bool:
        running = self._held[kind] and self._holder[kind] == owner
        return running or any(other == owner for _, other in self._waiting[kind])

    def _next(self, kind: str) -> tuple[object, object]:
        # Whose turn is next: of the owners waiting, the one served longest
        # ago, by its first reading waiting. The readings of no owner are one
        # owner's among them, served as they came: counted as never served
        # each, they went ahead of every owner that had been.
        served = self._served[kind]
        return min(
            enumerate(self._waiting[kind]),
            key=lambda at: (served.get(at[1][1], -1), at[0]),
        )[1]

    def give(self, kind: str) -> None:
        with self._changed:
            self._held[kind] = False
            self._holder[kind] = None
            self._changed.notify_all()

    def held(self, kind: str) -> bool:
        return self._held[kind]

    def close(self, closing: bool) -> None:
        with self._changed:
            self.closing = closing
            self._changed.notify_all()

    def __enter__(self) -> None:
        """Hold both lanes, so no reading runs: for whatever must have none beside
        it, a test above all. Raises :class:`ReadingBusy` where either is not
        free within :data:`_WHOLE_WAIT_SECONDS`, holding neither."""
        self.take(JOB, _WHOLE_WAIT_SECONDS)
        try:
            self.take(REQUEST, _WHOLE_WAIT_SECONDS)
        except BaseException:
            self.give(JOB)
            raise

    def __exit__(self, *exc: object) -> None:
        self.give(REQUEST)
        self.give(JOB)


_ONE_AT_A_TIME = _Turns()

#: How long, in seconds, a reading asked for inside a request waits for its turn
#: before the request is told the machine is busy: the caller is holding a
#: connection open, and asks again.
MOST_WAIT_IN_A_REQUEST = 10.0

#: The same for a reading asked for by a job, which nobody is held open for:
#: as long as the one reading ahead of it can take, which is a job's too.
MOST_WAIT_IN_A_JOB = MOST_READ_WALL_SECONDS

#: How far the child lowers its own scheduling priority: a reading is minutes
#: of one processor, and the process that answers requests shares it. Not
#: further: on one processor beside a process that never rests, a child at 10
#: had a twelfth of it, and the reading of a kit of 291 recipes was killed at
#: :data:`MOST_READ_WALL_SECONDS`; at 5 it has a quarter, and that kit imports.
NICENESS = 5

#: What the child is started with in its environment, besides where to import
#: from: it parses a sender's text, and is handed nothing of this process's
#: own, a credential least of all.
_ENVIRONMENT = {"PATH": os.defpath, "LANG": "C.UTF-8", "PYTHONDONTWRITEBYTECODE": "1"}

#: The signals a child held to its memory ends on where the limit is met inside
#: a library that does not expect to be refused memory.
_OUT_OF_MEMORY = (signal.SIGSEGV, signal.SIGABRT, signal.SIGBUS, signal.SIGKILL)

_NEEDS_MEMORY = (
    "this package was not imported: its code could not be read within the memory an import allows"
)
_NEEDS_TIME = "this package was not imported: its code takes longer to read than an import is given"


class ReadingBusy(CatalogImportUnavailable):
    """Another reading was still running when the wait for a turn ran out. Says
    nothing of the code: asking again later can work."""


class ReadingUnsupported(CatalogImportUnavailable):
    """This machine cannot hold a reading to its limits, so reads no sender's code."""


def opened(package: ClsPackage) -> ClosureOpening:
    """:func:`~cadless.catalog.importer.closure_as_item` of ``package``, its
    reading done in a confined process.

    Raises what that raises, and :class:`CatalogImportTooLarge` where the
    reading needed more memory or processor time than
    :data:`MOST_READ_MEMORY_BYTES` or :data:`MOST_READ_CPU_SECONDS` give it,
    where it was still running :data:`MOST_READ_WALL_SECONDS` on having used
    its clock's worth of a processor, or where one recipe or the script
    written takes longer than :data:`MOST_PARSE_SECONDS` to parse once;
    :class:`ReadingBusy` where its turn did not come within
    :data:`MOST_WAIT_IN_A_JOB`, or it was killed at that wall having been
    given less of a processor than its clock; and :class:`ReadingUnsupported`
    where this machine cannot limit a reading.
    """
    found = _answered("open", package)
    try:
        entries = {name: _blob(text) for name, text in found["entries"].items()}
        motion = None if found["motion"] is None else _blob(found["motion"])
        sizes = {str(key): int(size) for key, size in found["sizes"].items()}
        return opening_of(entries, sizes, str(found["root"]), motion)
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise _unreadable(f"an opening that could not be read back: {exc!r}") from exc


def verified(package: ClsPackage) -> list[StepRefusal]:
    """:func:`~cadless.catalog.pack.verify_steps` of ``package``, run in a
    confined process. Raises :class:`CatalogImportTooLarge` as :func:`opened` does."""
    found = _answered("gate", package)
    try:
        return [
            StepRefusal(path=str(path), reasons=tuple(str(reason) for reason in reasons))
            for path, reasons in found["refused"]
        ]
    except (KeyError, TypeError, ValueError) as exc:
        raise _unreadable(f"a verdict that could not be read back: {exc!r}") from exc


def gated_once() -> Verifier:
    """A verifier that has each package it is asked about gated once, in a confined
    process, and answers with that verdict however often it is asked again.

    An import checks a package before it stages it and again as it does, since
    what is loaded can change between the two; the code does not, and gating it
    is the costly part. Keyed by the package itself, which is held here for as
    long as the verifier is: one verifier for one import.
    """
    verdicts: dict[int, tuple[ClsPackage, list[StepRefusal]]] = {}

    def verify(package: ClsPackage) -> list[StepRefusal]:
        if id(package) not in verdicts:
            verdicts[id(package)] = (package, verified(package))
        return verdicts[id(package)][1]

    def gated(package: ClsPackage) -> None:
        verdicts[id(package)] = (package, [])

    verify.gated = gated  # type: ignore[attr-defined]
    return verify


def gated(code: str, *, owner: object = None) -> ValidationResult:
    """:func:`~cadless.validation.validate_code` of ``code``, run in a confined
    process, for a request. Code that needs more memory or time to read than a
    request's recipe is given is refused as the gate refuses, saying so.

    ``owner`` is whose request it is, where the caller says: an owner's
    readings are one place in the lane to another owner's, however many it
    asks for."""
    found = _run(
        {
            "task": "script",
            "code": code,
            "turn": REQUEST,
            **_owned(owner),
            **_limits(MOST_REQUEST_READ_CPU_SECONDS),
        },
        MOST_REQUEST_READ_WALL_SECONDS,
        MOST_WAIT_IN_A_REQUEST,
    )
    if found.get("ok") is True:
        try:
            return ValidationResult(
                ok=found["passed"] is True, reasons=[str(reason) for reason in found["reasons"]]
            )
        except (KeyError, TypeError) as exc:
            raise _unreadable(f"a verdict that could not be read back: {exc!r}") from exc
    if found.get("kind") == "memory":
        return ValidationResult(
            ok=False, reasons=["it could not be read within the memory a script is given"]
        )
    if found.get("kind") == "time":
        return ValidationResult(
            ok=False, reasons=["it takes longer to read than a script is given"]
        )
    if found.get("kind") == "unlimited":
        raise _unlimited()
    if found.get("kind") == "slow":
        return ValidationResult(ok=False, reasons=[f"it {_slow(found)}"])
    raise _unreadable(f"an answer of no kind: {sorted(found)}")


def _owned(owner: object) -> dict[str, object]:
    # Named in the request only where there is one: a reading of no owner is
    # asked for as it always was.
    return {} if owner is None else {"owner": owner}


@dataclass(frozen=True)
class Written:
    """A closure as one script: its code, and the script's params literal."""

    code: str
    params: dict[str, object]


def flatten(
    items: Mapping[str, Any],
    root: str,
    *,
    seconds: float | None = None,
    wait: float | None = None,
) -> Written:
    """:func:`cadless.catalog.flatten.flatten` of ``items``, written in a confined
    process: a load's writing of a stored closure again, a job's, with
    :data:`LOAD_PARSE_MARGIN` over the bound on one parse of the script.

    Raises :class:`~cadless.catalog.flatten.FlattenRefused` as that does, and
    where writing it needed more memory than :data:`MOST_READ_MEMORY_BYTES`, or
    had used ``seconds`` of a processor and was not done by the wall when the
    process is killed: the items cannot be written as one script here. The
    wall is :data:`WALL_TO_CPU` times ``seconds`` later, and for a caller that
    gives no ``wait`` never sooner than :data:`MOST_READ_WALL_SECONDS`, the
    wall the import that wrote the script was read under. A caller that gives
    one holds something others wait behind, and is not given a slow host's
    half hour to hold it for.
    Raises :class:`ReadingBusy` where its turn did not come within ``wait``
    seconds, :data:`MOST_WAIT_IN_A_JOB` unless given, or it was killed at the
    wall having had less of a processor than ``seconds``, and
    :class:`CatalogImportUnavailable` where the reading itself failed: none
    says anything of the items."""
    seconds = MOST_FLATTEN_SECONDS if seconds is None else seconds
    wall = WALL_TO_CPU * seconds + _STARTING_SECONDS
    return _written(
        {"kind": "items", "items": dict(items), "root": root},
        seconds,
        max(wall, MOST_READ_WALL_SECONDS) if wait is None else wall,
        MOST_WAIT_IN_A_JOB if wait is None else wait,
        JOB,
        LOAD_PARSE_MARGIN * MOST_SCRIPT_PARSE_SECONDS,
    )


def flatten_closure(
    items: Mapping[str, Any],
    root: str,
    parts: Mapping[str, Any] | None = None,
    *,
    seconds: float | None = None,
    wait: float | None = None,
    owner: object = None,
) -> Written:
    """:func:`cadless.catalog.flatten.flatten_closure`, as :func:`flatten` is that
    module's: asked for inside a request, so its wait is
    :data:`MOST_WAIT_IN_A_REQUEST` unless given, its turn is a request's, which
    waits for no job's reading, and it is killed :data:`WALL_TO_CPU` times
    ``seconds`` later by the wall. ``owner`` is whose request it is, as
    :func:`gated` takes it."""
    seconds = MOST_FLATTEN_SECONDS if seconds is None else seconds
    return _written(
        {"kind": "closure", "items": dict(items), "root": root, "parts": dict(parts or {})},
        seconds,
        WALL_TO_CPU * seconds + _STARTING_SECONDS,
        MOST_WAIT_IN_A_REQUEST if wait is None else wait,
        REQUEST,
        MOST_SCRIPT_PARSE_SECONDS,
        owner,
    )


def _written(
    asked: Mapping[str, Any],
    seconds: float,
    wall: float,
    wait: float,
    turn: str,
    parse: float,
    owner: object = None,
) -> Written:
    """The script the child wrote for ``asked``. A refusal is raised as
    :class:`FlattenRefused` only where it is one of what was asked: that the
    reading had no turn, or failed, is raised as what it is, so no caller takes
    a busy machine for a tree no script can hold."""
    found = _run(
        {
            "task": "flatten",
            **asked,
            "seconds": seconds,
            "runtime": runtime_names(wait, turn, owner),
            "turn": turn,
            **_owned(owner),
            **_limits(FLATTEN_CPU_TO_CLOCK * seconds),
            "parse_script": parse,
        },
        wall,
        wait,
    )
    if found.get("ok") is True:
        code, params = found.get("code"), found.get("params")
        if isinstance(code, str) and isinstance(params, dict):
            return Written(code=code, params=params)
        raise _unreadable("a script that could not be read back")
    kind = found.get("kind")
    if kind == "memory":
        raise FlattenRefused(
            "its recipes could not be read within the memory a script is written in: it needs "
            "fewer or smaller recipes"
        )
    if kind == "unlimited":
        raise _unlimited()
    if kind == "time":
        raise FlattenRefused(
            f"it took more than {seconds:g} seconds to read its recipes, the most this script "
            "is written in: it needs fewer or smaller recipes"
        )
    if kind == "slow":
        raise FlattenRefused(f"{found.get('detail')} {_slow(found)}")
    if kind == "refused" and isinstance(found.get("detail"), str):
        raise FlattenRefused(found["detail"])
    raise _unreadable(f"an answer of no kind: {sorted(found)}")


def _code_of(package: ClsPackage) -> dict[str, bytes]:
    """The entries of ``package`` a reading reads: its record, and its steps' code
    or its items' documents and recipes. Not the files it carries beside them,
    which can be a hundred megabytes: they would be copied to the child, and
    held there and in the copy for as long as the reading takes."""
    if package.format_version == CLOSURE_FORMAT:
        wanted = {
            listed.entry(name)
            for listed in package.closure()
            for name in (ITEM_DOCUMENT, ITEM_RECIPE)
        }
    else:
        wanted = set(package.step_names())
    wanted.add(META_NAME)
    return {name: blob for name, blob in package.entries.items() if name in wanted}


_names: dict[str, Any] | None = None

#: When the reading of the runtime's names last failed, on the monotonic clock.
_names_failed: float | None = None

#: How long, in seconds, after a failed reading of the runtime's names the next
#: is tried: a machine that cannot make one is not asked to load the modelling
#: library again by every caller that comes.
NAMES_RETRY_SECONDS = 60.0

#: What the child that reads the runtime's names is held to. It reads nothing
#: of a sender's, and it is held all the same: the address space is three
#: times the 1.3 GiB the modelling library was measured to map, the processor
#: time twelve times the 5 s loading it took.
MOST_NAMES_MEMORY_BYTES = 4 * 1024 * 1024 * 1024
MOST_NAMES_CPU_SECONDS = 60
MOST_NAMES_WALL_SECONDS = 180.0

#: Names every script is handed, whatever the runtime's version: an answer
#: without them is not the runtime's names.
_ALWAYS_NAMED = frozenset({"__builtins__", "__import__", "print"})


def runtime_names(
    wait: float | None = None, turn: str = JOB, owner: object = None
) -> dict[str, Any]:
    """The script runtime's names (:func:`cadless.catalog.flatten.runtime_names`),
    read once for this process by a child that is handed nothing of a sender's,
    and kept: each reading that writes a script is handed them, and so does
    not load the modelling library to learn them. Two that ask at once before
    any has answered each read them: one after the other where they are of
    one kind, and beside each other where one is a request's.

    Waits ``wait`` seconds for its turn, :data:`MOST_WAIT_IN_A_JOB` unless given,
    as ``owner``'s reading where one is named: it is read for whoever first
    asks for a script, and stands in the lane as theirs.
    Raises :class:`ReadingBusy` or :class:`CatalogImportUnavailable` as a
    reading does, where the first one could not be made; a reading that failed
    is not tried again for :data:`NAMES_RETRY_SECONDS`.
    """
    global _names, _names_failed  # noqa: PLW0603 - read once, kept for the process
    if _names is not None:
        return _names
    if _names_failed is not None and time.monotonic() - _names_failed < NAMES_RETRY_SECONDS:
        raise CatalogImportUnavailable("this package's code could not be read on this machine")
    try:
        found = _run(
            {
                "task": "names",
                "turn": turn,
                **_owned(owner),
                "memory": MOST_NAMES_MEMORY_BYTES,
                "cpu": MOST_NAMES_CPU_SECONDS,
                "nice": NICENESS,
            },
            MOST_NAMES_WALL_SECONDS,
            MOST_WAIT_IN_A_JOB if wait is None else wait,
        )
        names = found.get("names")
        if not _are_names(names):
            raise _unreadable(f"the runtime's names could not be read back: {sorted(found)}")
    except (ReadingBusy, ReadingUnsupported):
        raise
    except CatalogImportUnavailable:
        _names_failed = time.monotonic()
        raise
    _names, _names_failed = names, None
    return names


def _are_names(names: object) -> bool:
    """Whether ``names`` is the runtime's names as they are handed over: in that
    shape, naming what every script is handed, and exporting something from
    each module a script may import and from no other. An empty answer is in
    the shape too, and would let a recipe bind what the runtime provides."""
    if not isinstance(names, dict):
        return False
    listed, exports = names.get("names"), names.get("exports")
    return (
        isinstance(listed, list)
        and all(isinstance(name, str) for name in listed)
        and _ALWAYS_NAMED <= set(listed)
        and isinstance(exports, dict)
        and set(exports) == set(ALLOWED_IMPORT_MODULES)
        and all(
            isinstance(shared, dict)
            and bool(shared)
            and all(isinstance(k, str) and isinstance(v, bool) for k, v in shared.items())
            for shared in exports.values()
        )
    )


def _slow(found: Mapping[str, Any]) -> str:
    """What is said of code that took too long to parse once: past the bound the
    child says it held it to, which is a recipe's or a script's."""
    most = found.get("most")
    if isinstance(most, bool) or not isinstance(most, (int, float)):
        most = MOST_PARSE_SECONDS
    return (
        f"takes more than {most:g} seconds to parse once, the most code read here "
        "may: it needs fewer formatted strings, or less in one piece"
    )


def _limits(seconds: float) -> dict[str, float]:
    """The limits a child is asked to set on itself for a task given ``seconds`` of
    processor time."""
    return {
        "memory": MOST_READ_MEMORY_BYTES,
        "cpu": max(1, int(seconds)),
        "parse": MOST_PARSE_SECONDS,
        "parse_script": MOST_SCRIPT_PARSE_SECONDS,
        "nice": NICENESS,
        "unlimited": os.environ.get(UNLIMITED_VARIABLE) == "1",
    }


def _answered(task: str, package: ClsPackage) -> Mapping[str, Any]:
    """The child's answer to ``task`` on ``package`` where it is one to go on with;
    its refusal raised."""
    found = _run(
        {
            "task": task,
            "entries": _code_of(package),
            "runtime": runtime_names() if task == "open" else None,
            # This process's own, an extension's among them: the child starts
            # with the built-in ones alone, and would refuse an item filed
            # under any other as one of no domain it knows.
            "domains": all_domains(),
            "turn": JOB,
            "meta": dict(package.meta),
            "digest": package.canonical_digest,
            "opening": package.opening,
            **_limits(MOST_READ_CPU_SECONDS),
        },
        MOST_READ_WALL_SECONDS,
        MOST_WAIT_IN_A_JOB,
    )
    if found.get("ok") is True:
        return found
    kind = found.get("kind")
    if kind == "memory":
        raise CatalogImportTooLarge(_NEEDS_MEMORY)
    if kind == "time":
        raise CatalogImportTooLarge(_NEEDS_TIME)
    if kind == "too_large":
        raise CatalogImportTooLarge(str(found.get("detail")))
    if kind == "slow":
        raise CatalogImportTooLarge(
            f"this package was not imported: {found.get('detail')} {_slow(found)}"
        )
    if kind == "error":
        raise CatalogImportError(str(found.get("detail")))
    if kind == "unlimited":
        raise _unlimited()
    raise _unreadable(f"an answer of no kind: {sorted(found)}")


def unsupported() -> str | None:
    """Why this machine reads no sender's code, or ``None`` where it can: the child
    limits itself through :mod:`resource`, which some systems do not have."""
    if importlib.util.find_spec("resource") is None:
        return (
            "packages cannot be imported on this system: reading a package's code needs "
            "limits on a process's memory and time that it does not offer"
        )
    return None


def _unlimited() -> ReadingUnsupported:
    """The refusal where the child could not limit its own memory."""
    return ReadingUnsupported(
        "this machine cannot limit the memory a reading of code uses, so the code was not "
        f"read: set {UNLIMITED_VARIABLE}=1 to read code with no limit on its memory, "
        "on a machine where only code you trust arrives"
    )


def _environment() -> dict[str, str]:
    """What the child is started with: :data:`_ENVIRONMENT`, and this process's own
    import path, so it imports what this process runs."""
    return {**_ENVIRONMENT, "PYTHONPATH": os.pathsep.join(path for path in sys.path if path)}


def _started() -> subprocess.Popen[bytes]:
    """A child, started: it loads its readers and waits to be asked."""
    return subprocess.Popen(  # noqa: S603 - this interpreter, this package
        [sys.executable, "-m", "cadless.catalog._confined_child"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=_environment(),
        # Nowhere in particular: it reads nothing from where it runs,
        # and settings are read from a file there if one is found.
        cwd=os.path.abspath(os.sep),
    )


#: Whether a child is started as each reading ends, for the next one to ask.
#: Starting one is half a second of loading this package's readers, which a
#: change to one node of an assembly would otherwise wait for every time. It
#: has read nothing: each child still answers one request and ends.
KEEP_ONE_READY = True

#: The child started for the next request's reading, if one is. A request's
#: alone: it is the caller holding a connection open that the half second is
#: saved for, and a job's reading, of seconds to minutes, starts its own. Taken
#: as a request's reading starts and set as a reading ends with no request's
#: running, so beside a request's child that is reading there is none.
_spare: subprocess.Popen[bytes] | None = None


def _ready(kind: str) -> subprocess.Popen[bytes]:
    """The child to ask for a reading of ``kind``: for a request's, the one kept
    started where it still runs; otherwise a new one."""
    global _spare  # noqa: PLW0603 - one for the process
    if kind != REQUEST:
        return _started()
    with _children:
        spare, _spare = _spare, None
    if spare is not None:
        if spare.poll() is None:
            return spare
        _ended(spare)
    return _started()


def _make_ready(ended: str) -> None:
    """Start the child the next request's reading asks, where one is kept, as a
    reading of the kind ``ended`` ends. Not as a job's ends beside a request's
    that is still reading: that one starts the next as it ends. A machine that
    cannot start it now starts one when the reading comes."""
    global _spare  # noqa: PLW0603 - one for the process
    if not KEEP_ONE_READY or unsupported() is not None:
        return
    with _children:
        # Under the lock a closing ends the child kept ready under: one that
        # comes after this look ends what is started here, and one that came
        # before is seen.
        if _ONE_AT_A_TIME.closing:
            return
        # Asked under the lock a request's reading takes the spare under, and
        # after its turn is held: one starting now either finds this child or
        # is seen here.
        if ended != REQUEST and _ONE_AT_A_TIME.held(REQUEST):
            return
        if _spare is None:
            with contextlib.suppress(OSError):
                _spare = _started()


def _ended(child: subprocess.Popen[bytes]) -> None:
    """Stop ``child`` and take what it left, so nothing of it stays behind."""
    with contextlib.suppress(OSError):
        child.kill()
    with contextlib.suppress(OSError, ValueError):
        child.communicate()


#: Held while the child kept ready, or one that is reading, is taken, set or
#: ended: for no longer than that takes, so ending them never waits for a reading.
_children = threading.Lock()

#: The child that is reading now for each kind of turn, if one is.
_reading: dict[str, subprocess.Popen[bytes] | None] = {REQUEST: None, JOB: None}


def end_spare() -> None:
    """End the child kept for the next reading, if there is one, wherever one must
    not outlive what started it. Does not wait for a reading that is running."""
    global _spare  # noqa: PLW0603 - one for the process
    with _children:
        spare, _spare = _spare, None
    if spare is not None:
        _ended(spare)


@atexit.register
def close() -> None:
    """Stop reading, as this process closes: every reading waiting for its turn, of
    either kind, is told so at once, each one that is running is killed and
    told so, and the child kept ready is ended. Nothing a reading does is written anywhere but
    its answer, so a reading stopped partway leaves nothing behind; whoever
    asked for it answers that the machine is shutting down, to be asked again.
    Returns without waiting for any of it. :func:`reopen` undoes it.
    """
    _ONE_AT_A_TIME.close(True)
    with _children:
        reading = [child for child in _reading.values() if child is not None]
    for child in reading:
        with contextlib.suppress(OSError):
            child.kill()
    end_spare()


def reopen() -> None:
    """Read again after :func:`close`: for a process that starts serving again."""
    _ONE_AT_A_TIME.close(False)


def _run(request: Mapping[str, Any], wall: float, wait: float) -> Mapping[str, Any]:
    """Start the child on ``request`` and wait for its answer, killing it ``wall``
    seconds on. An answer of kind ``memory`` or ``time`` where it ended on a
    limit of its own; killed at ``wall`` it is :class:`ReadingBusy`.

    Takes the turn ``request`` names as its ``turn``, a job's unless it says a
    request's, for the owner it names as its ``owner`` where it names one.
    Raises :class:`ReadingUnsupported` where this system cannot
    limit a child, :class:`ReadingBusy` where another reading of its kind was
    still running ``wait`` seconds on or this process is closing, and
    :class:`CatalogImportUnavailable` where the child could not be started or
    ended some other way without an answer.
    """
    why = unsupported()
    if why is not None:
        raise ReadingUnsupported(why)
    kind = REQUEST if request.get("turn") == REQUEST else JOB
    # Whose reading it is orders the wait and goes no further: the child is
    # handed the code and its limits.
    asked = {name: value for name, value in request.items() if name != "owner"}
    _ONE_AT_A_TIME.take(kind, wait, request.get("owner"))
    try:
        try:
            child = _ready(kind)
        except OSError as exc:
            raise _unreadable(f"the reading could not be started: {exc!r}") from exc
        with _children:
            _reading[kind] = child
        try:
            if _ONE_AT_A_TIME.closing:
                # The closing came between the turn and the line above, and
                # found no child to kill: this one is not left to run on.
                raise ReadingBusy(_CLOSING)
            out, err = child.communicate(pickle.dumps(asked), timeout=wall)
        except subprocess.TimeoutExpired as late:
            used = _processor_seconds(child)
            child.kill()
            child.communicate()
            # Told apart by what the child was given. One that had its clock's
            # worth of a processor and is still running is refused as code that
            # takes too long, as its own clock would have refused it at its
            # next look: answered as busy, it would be sent again and read as
            # long again, for ever. One that had less was given too little of
            # a processor, which is this machine's load and says nothing of
            # the code; so is one whose share cannot be read.
            if used is not None and used >= _clock_of(request):
                return {"ok": False, "kind": "time"}
            raise ReadingBusy(_TOO_BUSY) from late
        except BaseException:
            # Whatever stops the wait stops the reading: nobody is left to
            # take its answer.
            child.kill()
            child.communicate()
            raise
        finally:
            with _children:
                _reading[kind] = None
    finally:
        try:
            _make_ready(kind)
        finally:
            _ONE_AT_A_TIME.give(kind)
    if _ONE_AT_A_TIME.closing:
        # Killed by the closing, or ended as it began: either way its answer
        # is not gone on with.
        raise ReadingBusy(_CLOSING)
    if child.returncode == -signal.SIGXCPU:
        return {"ok": False, "kind": "time"}
    if child.returncode in {-int(sign) for sign in _OUT_OF_MEMORY}:
        return {"ok": False, "kind": "memory"}
    if child.returncode != 0:
        raise _unreadable(
            f"the reading ended with {child.returncode}: {err.decode('utf-8', 'replace')[-2000:]}"
        )
    try:
        found = json.loads(out)
    except ValueError as exc:
        raise _unreadable(f"an answer that is not JSON: {exc!r}") from exc
    if not isinstance(found, dict):
        raise _unreadable("an answer that is not an object")
    return found


def _clock_of(request: Mapping[str, Any]) -> float:
    """The seconds of processor time the reading ``request`` asks for is refused
    past by its own clock: a script's writing clock, an opening's, or the most
    the child may use at all."""
    if "seconds" in request:
        return float(request["seconds"])
    if request.get("task") == "open":
        return float(MOST_OPENING_SECONDS)
    return float(request.get("cpu", math.inf))


def _processor_seconds(child: subprocess.Popen[bytes]) -> float | None:
    """The processor time ``child`` has used, read while it still runs, or
    ``None`` where this system does not say."""
    try:
        with open(f"/proc/{child.pid}/stat", "rb") as stat:
            # Past the name, which may hold spaces: the fields after the last ")".
            fields = stat.read().rsplit(b")", 1)[1].split()
        return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, IndexError, AttributeError):
        return None


def _blob(text: object) -> bytes:
    if not isinstance(text, str):
        raise TypeError("not text")
    try:
        return base64.b64decode(text, validate=True)
    except binascii.Error as exc:
        raise ValueError(str(exc)) from exc


def _unreadable(why: str) -> CatalogImportUnavailable:
    """The refusal where the reading itself failed, which is this machine's
    doing and not the package's: why is logged, not told."""
    logger.error("a package's code could not be read in a confined process: %s", why)
    return CatalogImportUnavailable("this package's code could not be read on this machine")
