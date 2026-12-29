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
import os
import pickle
import signal
import subprocess
import sys
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from cadless.catalog.flatten import MOST_FLATTEN_SECONDS, FlattenRefused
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
MOST_PARSE_SECONDS = 2.0

#: How many times its seconds of processor time a script is given by the wall
#: before the process writing it is killed.
WALL_TO_CPU = 3.0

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

#: One reading at a time, in this process, whoever asks: what a machine holds
#: for code it is reading is then one child's, not one for each caller. A
#: caller waits its turn in the thread it called from, for no longer than the
#: wait it names.
_ONE_AT_A_TIME = threading.Lock()

#: How long, in seconds, a reading asked for inside a request waits for its turn
#: before the request is told the machine is busy: the caller is holding a
#: connection open, and asks again.
MOST_WAIT_IN_A_REQUEST = 10.0

#: The same for a reading asked for by a job, which nobody is held open for:
#: as long as the one reading ahead of it can take.
MOST_WAIT_IN_A_JOB = MOST_READ_WALL_SECONDS

#: How far the child lowers its own scheduling priority: a reading is minutes
#: of one processor, and the process that answers requests shares it.
NICENESS = 10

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
    reading needed more memory or time than :data:`MOST_READ_MEMORY_BYTES`,
    :data:`MOST_READ_CPU_SECONDS` or :data:`MOST_READ_WALL_SECONDS` give it, or
    one recipe or the script written takes longer than
    :data:`MOST_PARSE_SECONDS` to parse once; :class:`ReadingBusy` where its
    turn did not come within :data:`MOST_WAIT_IN_A_JOB`; and
    :class:`ReadingUnsupported` where this machine cannot limit a reading.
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
        return ValidationResult(ok=False, reasons=[f"it {_slow()}"])
    raise _unreadable(f"an answer of no kind: {sorted(found)}")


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
    wait: float = MOST_WAIT_IN_A_JOB,
) -> Written:
    """:func:`cadless.catalog.flatten.flatten` of ``items``, written in a confined
    process. Raises :class:`~cadless.catalog.flatten.FlattenRefused` as that
    does, and where writing it needed more memory than
    :data:`MOST_READ_MEMORY_BYTES`, or was not done :data:`WALL_TO_CPU` times
    ``seconds`` later by the wall, when the process is killed, or its turn did
    not come within ``wait`` seconds."""
    return _written({"kind": "items", "items": dict(items), "root": root}, seconds, wait)


def flatten_closure(
    items: Mapping[str, Any],
    root: str,
    parts: Mapping[str, Any] | None = None,
    *,
    seconds: float | None = None,
    wait: float = MOST_WAIT_IN_A_REQUEST,
) -> Written:
    """:func:`cadless.catalog.flatten.flatten_closure`, as :func:`flatten` is that
    module's: asked for inside a request, so its wait is a request's unless given."""
    return _written(
        {"kind": "closure", "items": dict(items), "root": root, "parts": dict(parts or {})},
        seconds,
        wait,
    )


def _written(asked: Mapping[str, Any], seconds: float | None, wait: float) -> Written:
    seconds = MOST_FLATTEN_SECONDS if seconds is None else seconds
    try:
        found = _run(
            {
                "task": "flatten",
                **asked,
                "seconds": seconds,
                "runtime": runtime_names(wait),
                **_limits(FLATTEN_CPU_TO_CLOCK * seconds),
            },
            WALL_TO_CPU * seconds + _STARTING_SECONDS,
            wait,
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
            "its recipes could not be read within the memory a script is written in: it needs "
            "fewer or smaller recipes"
        )
    if kind == "unlimited":
        raise FlattenRefused(str(_unlimited()))
    if kind == "time":
        raise FlattenRefused(
            f"it took more than {seconds:g} seconds to read its recipes, the most this script "
            "is written in: it needs fewer or smaller recipes"
        )
    if kind == "slow":
        raise FlattenRefused(f"{found.get('detail')} {_slow()}")
    raise FlattenRefused(str(found.get("detail")))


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


def runtime_names(wait: float = MOST_WAIT_IN_A_JOB) -> dict[str, Any]:
    """The script runtime's names (:func:`cadless.catalog.flatten.runtime_names`),
    read once for this process by a child that is handed nothing of a sender's,
    and kept: each reading that writes a script is handed them, and so does
    not load the modelling library to learn them. Two that ask at once before
    any has answered each read them, one after the other.

    Raises :class:`ReadingBusy` or :class:`CatalogImportUnavailable` as a
    reading does, where the first one could not be made.
    """
    global _names  # noqa: PLW0603 - read once, kept for the process
    if _names is None:
        names = _run({"task": "names"}, MOST_READ_WALL_SECONDS, wait).get("names")
        if not _are_names(names):
            raise _unreadable("the runtime's names could not be read back")
        _names = names
    return _names


def _are_names(names: object) -> bool:
    """Whether ``names`` has the shape the runtime's names are handed over in."""
    if not isinstance(names, dict):
        return False
    listed, exports = names.get("names"), names.get("exports")
    return (
        isinstance(listed, list)
        and all(isinstance(name, str) for name in listed)
        and isinstance(exports, dict)
        and all(
            isinstance(module, str)
            and isinstance(shared, dict)
            and all(isinstance(k, str) and isinstance(v, bool) for k, v in shared.items())
            for module, shared in exports.items()
        )
    )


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
            "runtime": runtime_names(MOST_WAIT_IN_A_JOB) if task == "open" else None,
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
            f"this package was not imported: {found.get('detail')} {_slow()}"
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

#: The child started for the next reading, if one is. Taken and set under
#: :data:`_ONE_AT_A_TIME`, so beside a child that is reading there is none.
_spare: subprocess.Popen[bytes] | None = None


def _ready() -> subprocess.Popen[bytes]:
    """The child to ask: the one started when the last reading ended, where it
    still runs, and otherwise a new one."""
    global _spare  # noqa: PLW0603 - one for the process
    spare, _spare = _spare, None
    if spare is not None:
        if spare.poll() is None:
            return spare
        _ended(spare)
    return _started()


def _make_ready() -> None:
    """Start the child the next reading asks, where one is kept. A machine that
    cannot start it now starts one when the reading comes."""
    global _spare  # noqa: PLW0603 - one for the process
    if KEEP_ONE_READY and _spare is None and unsupported() is None:
        with contextlib.suppress(OSError):
            _spare = _started()


def _ended(child: subprocess.Popen[bytes]) -> None:
    """Stop ``child`` and take what it left, so nothing of it stays behind."""
    with contextlib.suppress(OSError):
        child.kill()
    with contextlib.suppress(OSError, ValueError):
        child.communicate()


@atexit.register
def end_spare() -> None:
    """End the child kept for the next reading, if there is one: as this process
    ends, and wherever one must not outlive what started it."""
    global _spare  # noqa: PLW0603 - one for the process
    with _ONE_AT_A_TIME:
        spare, _spare = _spare, None
    if spare is not None:
        _ended(spare)


def _run(request: Mapping[str, Any], wall: float, wait: float) -> Mapping[str, Any]:
    """Start the child on ``request`` and wait for its answer, killing it ``wall``
    seconds on. An answer of kind ``memory`` or ``time`` where it ended on a limit.

    Raises :class:`ReadingUnsupported` where this system cannot limit a child,
    :class:`ReadingBusy` where another reading was still running ``wait``
    seconds on, and :class:`CatalogImportUnavailable` where the child could not
    be started or ended some other way without an answer.
    """
    why = unsupported()
    if why is not None:
        raise ReadingUnsupported(why)
    if not _ONE_AT_A_TIME.acquire(timeout=max(0.0, wait)):
        raise ReadingBusy(
            "this machine is busy reading other code: nothing was read, so ask again shortly"
        )
    try:
        try:
            child = _ready()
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
    finally:
        try:
            _make_ready()
        finally:
            _ONE_AT_A_TIME.release()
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
