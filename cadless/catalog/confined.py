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

import base64
import binascii
import json
import logging
import pickle
import signal
import subprocess
import sys
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cadless
from cadless.catalog.flatten import MOST_FLATTEN_SECONDS, FlattenRefused
from cadless.catalog.importer import (
    CatalogImportError,
    CatalogImportTooLarge,
    CatalogImportUnavailable,
    ClosureOpening,
    Verifier,
    opening_of,
)
from cadless.catalog.pack import ClsPackage, StepRefusal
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

#: The seconds by the wall after which the child is killed, whatever it has
#: used: a child that is waiting rather than working is not held by the limit
#: above. Three times that limit, since a busy machine gives one process a
#: fraction of a processor.
MOST_READ_WALL_SECONDS = 720.0

#: The most seconds of processor time one parse of one recipe, one step or one
#: script may take in the child. Everything that later keys, stores, loads or
#: builds that code parses it again, in one stretch that holds the process it
#: runs in, so this is the longest such stretch code an import took can cost
#: this process: several times what a script of ordinary code at its ceiling
#: takes, and a fraction of what one dense in formatted strings does, which
#: the parser reads in time that grows with the square of its length.
MOST_PARSE_SECONDS = 5.0

#: How many times its seconds of processor time a script is given by the wall
#: before the process writing it is killed.
WALL_TO_CPU = 3.0

#: The seconds by the wall a child is given over its task's own, for starting:
#: it loads the modelling library before it reads a line. Its limits are set
#: once it has, so they count none of this.
_STARTING_SECONDS = 30

#: One reading at a time, in this process, whoever asks: what a machine holds
#: for code it is reading is then one child's, not one for each caller. A
#: caller waits its turn in the thread it called from; each wait ends by the
#: deadline of the reading ahead of it.
_ONE_AT_A_TIME = threading.Lock()

#: The signals a child held to its memory ends on where the limit is met inside
#: a library that does not expect to be refused memory.
_OUT_OF_MEMORY = (signal.SIGSEGV, signal.SIGABRT, signal.SIGBUS, signal.SIGKILL)

_NEEDS_MEMORY = (
    "this package was not imported: its code needs more memory to read than an import is given"
)
_NEEDS_TIME = "this package was not imported: its code takes longer to read than an import is given"


def opened(package: ClsPackage) -> ClosureOpening:
    """:func:`~cadless.catalog.importer.closure_as_item` of ``package``, its
    reading done in a confined process.

    Raises what that raises, and :class:`CatalogImportTooLarge` where the
    reading needed more memory or time than :data:`MOST_READ_MEMORY_BYTES`,
    :data:`MOST_READ_CPU_SECONDS` or :data:`MOST_READ_WALL_SECONDS` give it, or
    one recipe or the script written takes longer than
    :data:`MOST_PARSE_SECONDS` to parse once.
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


def gated(code: str) -> ValidationResult:
    """:func:`~cadless.validation.validate_code` of ``code``, run in a confined
    process. Code that needs more memory or time to read than an import's is
    given is refused as the gate refuses, saying so."""
    found = _run(
        {"task": "script", "code": code, **_limits(MOST_READ_CPU_SECONDS)},
        MOST_READ_WALL_SECONDS,
    )
    if found.get("ok") is True:
        try:
            return ValidationResult(
                ok=found["passed"] is True, reasons=[str(reason) for reason in found["reasons"]]
            )
        except (KeyError, TypeError) as exc:
            raise _unreadable(f"a verdict that could not be read back: {exc!r}") from exc
    if found.get("kind") in ("memory", "time"):
        return ValidationResult(
            ok=False,
            reasons=[f"it needs more {found['kind']} to read than a script is given"],
        )
    if found.get("kind") == "slow":
        return ValidationResult(ok=False, reasons=[f"it {_slow()}"])
    raise _unreadable(f"an answer of no kind: {sorted(found)}")


@dataclass(frozen=True)
class Written:
    """A closure as one script: its code, and the script's params literal."""

    code: str
    params: dict[str, object]


def flatten(items: Mapping[str, Any], root: str, *, seconds: float | None = None) -> Written:
    """:func:`cadless.catalog.flatten.flatten` of ``items``, written in a confined
    process. Raises :class:`~cadless.catalog.flatten.FlattenRefused` as that
    does, and where writing it needed more memory than
    :data:`MOST_READ_MEMORY_BYTES`, or was not done :data:`WALL_TO_CPU` times
    ``seconds`` later by the wall, when the process is killed."""
    return _written({"kind": "items", "items": dict(items), "root": root}, seconds)


def flatten_closure(
    items: Mapping[str, Any],
    root: str,
    parts: Mapping[str, Any] | None = None,
    *,
    seconds: float | None = None,
) -> Written:
    """:func:`cadless.catalog.flatten.flatten_closure`, as :func:`flatten` is that
    module's."""
    return _written(
        {"kind": "closure", "items": dict(items), "root": root, "parts": dict(parts or {})},
        seconds,
    )


def _written(asked: Mapping[str, Any], seconds: float | None) -> Written:
    seconds = MOST_FLATTEN_SECONDS if seconds is None else seconds
    try:
        found = _run(
            # Twice its clock: the clock is read before the script's last gate,
            # which then runs to its end or to this.
            {"task": "flatten", **asked, "seconds": seconds, **_limits(2 * seconds)},
            WALL_TO_CPU * seconds + _STARTING_SECONDS,
        )
    except CatalogImportUnavailable as exc:
        raise FlattenRefused(str(exc)) from exc
    if found.get("ok") is True:
        code, params = found.get("code"), found.get("params")
        if isinstance(code, str) and isinstance(params, dict):
            return Written(code=code, params=params)
        raise FlattenRefused("the script written could not be read back")
    kind = found.get("kind")
    if kind == "memory":
        raise FlattenRefused(
            "it needs more memory to read its recipes than a script is written in: it needs "
            "fewer or smaller recipes"
        )
    if kind == "time":
        raise FlattenRefused(
            f"it took more than {seconds:g} seconds to read its recipes, the most this script "
            "is written in: it needs fewer or smaller recipes"
        )
    if kind == "slow":
        raise FlattenRefused(f"{found.get('detail')} {_slow()}")
    raise FlattenRefused(str(found.get("detail")))


def _slow() -> str:
    """What is said of code that took too long to parse once."""
    return (
        f"takes more than {MOST_PARSE_SECONDS:g} seconds to parse once, the most code read here "
        "may: it needs fewer formatted strings, or less in one piece"
    )


def _limits(seconds: float) -> dict[str, float]:
    """The limits a child is asked to set on itself for a task given ``seconds`` of
    processor time."""
    return {
        "memory": MOST_READ_MEMORY_BYTES,
        "cpu": max(1, int(seconds)),
        "parse": MOST_PARSE_SECONDS,
    }


def _answered(task: str, package: ClsPackage) -> Mapping[str, Any]:
    """The child's answer to ``task`` on ``package`` where it is one to go on with;
    its refusal raised."""
    found = _run(
        {
            "task": task,
            "entries": dict(package.entries),
            "meta": dict(package.meta),
            "digest": package.canonical_digest,
            "opening": package.opening,
            **_limits(MOST_READ_CPU_SECONDS),
        },
        MOST_READ_WALL_SECONDS,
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
            f"this package was not imported: {found.get('detail')} {_slow()}"
        )
    if kind == "error":
        raise CatalogImportError(str(found.get("detail")))
    raise _unreadable(f"an answer of no kind: {sorted(found)}")


def _run(request: Mapping[str, Any], wall: float) -> Mapping[str, Any]:
    """Start the child on ``request`` and wait for its answer, killing it ``wall``
    seconds on. An answer of kind ``memory`` or ``time`` where it ended on a limit.

    Raises :class:`CatalogImportUnavailable` where the child could not be
    started or ended some other way without an answer.
    """
    with _ONE_AT_A_TIME:
        try:
            child = subprocess.Popen(  # noqa: S603 - this interpreter, this package
                [sys.executable, "-m", "cadless.catalog._confined_child"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                # So the child imports the package this process runs, wherever
                # it was started from.
                cwd=Path(cadless.__file__).resolve().parent.parent,
            )
        except OSError as exc:
            raise _unreadable(f"the reading could not be started: {exc!r}") from exc
        try:
            out, err = child.communicate(pickle.dumps(dict(request)), timeout=wall)
        except subprocess.TimeoutExpired:
            child.kill()
            child.communicate()
            return {"ok": False, "kind": "time"}
        except BaseException:
            # Whatever stops the wait stops the reading: nobody is left to
            # take its answer.
            child.kill()
            child.communicate()
            raise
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
