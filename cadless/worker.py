"""Resource/time-limited execution worker.

Runs generated build123d code in a **fresh subprocess** with CPU, memory, and
wall-clock limits, capturing exceptions and timeouts. This is the PoC isolation
boundary at the process level; the container adds network/FS isolation.
"""

from __future__ import annotations

import array
import base64
import hashlib
import http.client
import json
import logging
import math
import os
import re
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

import cadless
from cadless import _held, _whole_child, reaper
from cadless._worker_child import LEAF_SOLID, MEASURE, SEALED, SENTINEL, _processors
from cadless.artifact_kinds import ASSEMBLY_FILES, PART_KINDS, SOLID_FILE, SOLID_KINDS, leaf_file
from cadless.assembly_check import (
    _ORDER_UNCHECKED_PREFIX,
    AssemblyMeasurements,
    CheckRequest,
    read_check_request,
)
from cadless.assembly_tree import MAX_PARTS, parts_record
from cadless.child_launch import (
    LEAF_KINDS,
    LeafRefused,
    child_command,
    child_environment,
    leaf_arguments,
    leaf_script,
    sealed_script,
    with_transport,
    write_script,
)
from cadless.config import Settings, file_size_limit, settings
from cadless.exporters import read_kinds
from cadless.held_files import hold_dir, is_named, write_new
from cadless.item_key import helpers_called, is_toolchain, toolchain_identity
from cadless.print_fit import _dimensions, _finite
from cadless.server_paths import TOLD_MOST, told, told_logged
from cadless.staging import (
    StagingRefused,
    build_files_in,
    check_run,
    hold,
    open_run,
    read_file,
    remove_run,
    remove_written_since,
    take_run,
)

logger = logging.getLogger(__name__)


@dataclass
class RepairContext:
    """Structured, line-anchored failure context for the repair loop.

    Richer than the flat ``error`` string: it carries the exception type, its
    message, the generated-script source line the failure maps back to, and the
    full formatted traceback so the repair prompt can point the model at the
    exact offending line of deep OCCT failures.
    """

    error_type: str
    message: str
    offending_line: str | None = None
    last_traceback: str | None = None


@dataclass
class ExecResult:
    ok: bool
    error: str | None = None
    timed_out: bool = False
    # No result came back, for a reason that is not the script's: no worker slot
    # came free in time, the worker could not be reached, a gateway answered in
    # its place, what came back was not a result, or, run locally, its holder
    # could hold or start nothing. Changing the code cannot help, so it is
    # never repaired.
    unavailable: bool = False
    # Set with ``unavailable`` where the build waited all it may for a worker
    # busy with other builds: no slot came free, or the worker kept answering
    # that it was running another. Asking again later can work, where every other
    # unavailable answer -- a stopped worker's, a gateway's, no answer at all --
    # is final.
    busy: bool = False
    volume: float | None = None
    bbox: tuple[float, float, float] | None = None
    # Cheap geometry metrics for deterministic post-condition assertions.
    # ``part_count`` is the number of disjoint solids; ``manifold`` is whether the
    # result is a single closed (watertight) shell; both default conservatively.
    # ``min_wall_thickness`` is None at PoC scale (not cheaply computable via OCCT)
    # so thickness assertions are skipped rather than spuriously failed.
    part_count: int | None = None
    manifold: bool | None = None
    min_wall_thickness: float | None = None
    # A build's only: whether every solid of the result would be read back to be
    # measured again; ``None`` where none was read, as from a worker that does
    # not say.
    valid: bool | None = None
    step_path: str | None = None
    glb_path: str | None = None
    stl_path: str | None = None
    obj_path: str | None = None
    # How the parts of a multi-part result relate to each other, measured only
    # when the caller asked for it. ``None`` means nothing was measured, which is
    # not the same as "measured and found nothing wrong".
    assembly: AssemblyMeasurements | None = None
    # One entry per part, in part order: ``{"index", "name", "path", "color"}``,
    # as the build's tree names them. ``None`` where the build could not be read
    # as a tree, the worker that ran it does not report parts, or the list it
    # reported is not one the store would keep -- which is not the same as one
    # part.
    parts: list[dict] | None = None
    # The whole build as one file of each; ``None`` where the child wrote none.
    assembly_glb_path: str | None = None
    assembly_step_path: str | None = None
    repair_context: RepairContext | None = None
    # A closure's build only, ``None`` for any other: one entry per distinct
    # leaf, in the order the closure's kit holds them, ``{"key", "hit",
    # "volume", "bbox", "error"}`` -- ``hit`` where the store already held
    # it, so nothing ran for it, the volume and box as the store measured it,
    # and why it was not built or not stored. From the worker, only the key,
    # the hit, the error and the toolchain a leaf was built on are read.
    solids: list[dict] | None = None
    # A closure's build only: per placed part, in part order, ``{"index",
    # "name", "path", "solid", "pose"}``, its leaf by key and where it is
    # placed as seven numbers. The api's own reading of the closure, never
    # read from a worker.
    instances: list[dict] | None = None
    # A measurement asked for a stored solid's meshes only, ``None`` for any
    # other: per level, finest first, ``{"level", "file", "linear", "angular",
    # "triangles", "mesher"}``, each file by its name in the export directory
    # rather than by a path, so nothing here moves it. Read as the worker sent
    # it; the store holds each level to what it stores.
    levels: list[dict] | None = None
    # A build on the worker only: the toolchain the worker built it on, as
    # ``cadless.item_key.toolchain_identity`` names it there, for a caller that
    # keys what was built. ``None`` from a worker that does not say, or says it
    # in another form than the key library writes, and from a build run here.
    # ``None`` too where the reply does not name this API's engine release
    # beside it (:func:`engine_release`): no key holds how a worker carries
    # what it built, so only a worker of this release is believed to carry it
    # as this API does.
    toolchain: str | None = None
    # A request measuring several solids apart only, ``None`` for any other:
    # what the worker said of each, in the order they were sent, as it sent it.
    # Each is read as a measurement's result is before anything is believed.
    measured: list[dict] | None = None

    def __post_init__(self) -> None:
        # What a failed build says reaches the person who asked for it, by every
        # route that reports one, and where the server keeps a file it names is
        # the server's own. Cut here, where every failure is made a result --
        # the child's, this process's, a worker's, a leaf's -- so one added later
        # is cut too, and shortened first, since what a build raises is as long
        # as it chose. The paths cut go to the server's log, where they are the
        # operator's to read: a disk that is full is found by its directory.
        if self.error is not None:
            self.error = _told(self.error)
        if self.solids:
            # Read as text whatever it holds, so a leaf that says something
            # other than text is cut too, rather than passed on as it came.
            self.solids = [
                {**entry, "error": _told(str(entry["error"]))}
                if isinstance(entry, dict) and entry.get("error") is not None
                else entry
                for entry in self.solids
            ]


def _told(error: str) -> str:
    """``error`` as the person who asked may read it; the paths cut from it are logged."""
    return told_logged(error, logger, "a build failed")


#: How much of what a child wrote before it ended the person is told: its last
#: words are what say why.
_LAST_WORDS_TOLD = 500


def _last_words(stderr: str) -> str:
    """The end of what a child wrote, with where the server keeps a file cut out.

    Cut before it is shortened to what is told, and read from the start of a
    line: shortened first, it can open part-way through a path, which nothing
    then knows for one.
    """
    return told(stderr, end=True)[-_LAST_WORDS_TOLD:]


def _repair_context_from_payload(
    payload: dict, traceback_key: str = "traceback"
) -> RepairContext | None:
    """Build a RepairContext from a child/worker failure payload, if structured.

    Key by key, as the rest of a result is read: unpacked, a key this build does
    not know raised out of the call, and a field of the wrong type was handed
    on to a repair prompt that reads every one as text.
    """
    error_type = payload.get("error_type")
    if not isinstance(error_type, str):
        return None
    return RepairContext(
        error_type=error_type,
        message=_text(payload.get("message")) or "",
        offending_line=_text(payload.get("offending_line")),
        last_traceback=_text(payload.get(traceback_key)),
    )


def _read_result(
    payload: dict,
    repair_context: RepairContext | None,
    *,
    leaves: bool = False,
    levels: bool = True,
    toolchain: bool = False,
) -> ExecResult:
    """The result a child printed or the worker service sent, every field checked.

    A worker on another engine build sends shapes this one never wrote, and a
    child is only as sound as the engine build it runs. Handed on as it came, a
    field of the wrong shape raised here, or passed downstream as a reading -- a
    box read a letter to a side, a count or a flag in text -- so a value that is
    not what its field holds is read as ``None``, not measured, instead.

    Except the volume and the box, which every success the child reports
    carries: one without them is no success. Read as not measured, a lone part
    on a turn held to the bed was handed over without being held to it.

    ``leaves`` reads what a closure's build says of its leaves, for the reply
    to a closure alone: a ``solids`` list any other build sends is not read.
    ``levels`` reads the coarser meshes a measurement says it wrote; a reply to
    any other route is not read for them. ``toolchain`` reads the toolchain a
    build's worker says it ran on, for the reply to a build alone, and only in
    the form the key library writes: text in any other is read as ``None``.
    """
    if payload.get("ok") is not True:
        return ExecResult(
            ok=False,
            error=_text(payload.get("error")) or "unknown error",
            timed_out=payload.get("timed_out") is True,
            repair_context=repair_context,
            solids=_leaves_reported(payload.get("solids"), payload.get("release"))
            if leaves
            else None,
        )
    volume, bbox = _amount(payload.get("volume")), _dimensions(payload.get("bbox"))
    if volume is None or bbox is None:
        return ExecResult(
            ok=False, error="the build reported no volume and bounding box that can be read"
        )
    return ExecResult(
        ok=True,
        volume=volume,
        bbox=bbox,
        part_count=_count(payload.get("part_count")),
        manifold=_flag(payload.get("manifold")),
        min_wall_thickness=_amount(payload.get("min_wall_thickness")),
        valid=_flag(payload.get("valid")),
        step_path=_text(payload.get("step_path")),
        glb_path=_text(payload.get("glb_path")),
        stl_path=_text(payload.get("stl_path")),
        obj_path=_text(payload.get("obj_path")),
        assembly=AssemblyMeasurements.from_payload(payload.get("assembly")),
        parts=parts_record(payload.get("parts")),
        assembly_glb_path=_text(payload.get("assembly_glb_path")),
        assembly_step_path=_text(payload.get("assembly_step_path")),
        solids=_leaves_reported(payload.get("solids"), payload.get("release")) if leaves else None,
        levels=_records(payload.get("levels")) if levels else None,
        toolchain=named
        if toolchain
        and is_toolchain(named := payload.get("toolchain"))
        and release_refused(payload.get("release")) is None
        else None,
    )


def _records(value: object) -> list[dict] | None:
    """``value`` where it is a list of records, ``None`` where it is anything else."""
    if isinstance(value, list) and all(isinstance(entry, dict) for entry in value):
        return value
    return None


#: A leaf key as the engine writes one: sha256, in lowercase hex.
_KEY = re.compile(r"[0-9a-f]{64}")


def _leaves_reported(
    value: object, release: object = None, *, again: bool = False
) -> list[dict] | None:
    """The leaves a closure's build reports, each ``{"key", "hit", "error", "toolchain"}``,
    or ``None``. ``release`` is the engine release the reply names; where it is
    not this API's, no leaf's toolchain is read, so none is stored. ``again``
    reads, for the reply to leaves built side by side, why a leaf not built is
    worth sending once more (one of :data:`AGAIN`, else ``None``) and the most
    memory it held, in bytes.

    ``None`` for the whole list where any entry is not one: an entry read as
    something else would put a leaf's outcome under another's key. What it
    says of a leaf is cut short. A toolchain not in the form the key library
    writes is read as none named, as a worker of an earlier release names none:
    that leaf is then not stored, rather than the whole report lost.
    """
    if not isinstance(value, list) or not 0 < len(value) <= MAX_PARTS:
        return None
    believed = release_refused(release) is None
    read = []
    for entry in value:
        if not isinstance(entry, dict):
            return None
        key, hit, error = entry.get("key"), entry.get("hit"), entry.get("error")
        if not (isinstance(key, str) and _KEY.fullmatch(key)) or not isinstance(hit, bool):
            return None
        if error is not None and _text(error) is None:
            return None
        named = entry.get("toolchain")
        read.append(
            {
                "key": key,
                "hit": hit,
                "error": None if error is None else error[:_SAID_OF_A_LEAF],
                "toolchain": named if believed and is_toolchain(named) else None,
            }
        )
        if again:
            why = entry.get("again")
            read[-1]["again"] = why if isinstance(why, str) and why in AGAIN else None
            read[-1]["peak"] = _count(entry.get("peak"))
    return read


#: Why a leaf not built in a request of several is worth sending once more: it
#: ended at a limit on its memory while others were built beside it, or under
#: the smaller budget leaves share; it was cut by the one clock they share; its
#: solid did not fit what the request's leaves may send together; or the
#: request ended before it was started. All but the last are sent alone, where
#: a leaf has the whole budget, clock and room: so no kit that builds a leaf at
#: a time fails for being built several at a time.
AGAIN = ("memory", "clock", "room", "later")


#: How many characters of what is said of one leaf the worker sends and the API
#: keeps: enough to name the fault. Cut before the reply, so one leaf's fault
#: cannot take the reply past what the API reads, and every other leaf with it.
_SAID_OF_A_LEAF = 1000


def _amount(value: object) -> float | None:
    """``value`` where it is a finite number no smaller than zero, else ``None``."""
    number = _finite(value)
    return number if number is not None and number >= 0.0 else None


def _count(value: object) -> int | None:
    """``value`` where it is a whole number no smaller than zero, else ``None``."""
    return value if type(value) is int and value >= 0 else None


def _flag(value: object) -> bool | None:
    return value if isinstance(value, bool) else None


def _text(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _cpu_secs(wall: float) -> int:
    """The CPU limit for a child on the clock ``wall``: the clock and a second, on each processor.

    The clock is what a child is held to, and the CPU limit only the backstop
    behind it, so the clock has to be reached first. A child's CPU time counts
    every thread it runs, and one running on each processor it is given spends
    it that many times faster than the clock runs: held to the clock and a
    second, as if it ran one thread, such a child ended on the CPU limit first.
    """
    return max(1, math.ceil((wall + 1) * _processors()))


def _limit_resources(cpu_secs: int, file_bytes: int | None = None):
    """preexec_fn: :func:`cadless._held.apply_limits` in the child, for a child run
    with no holder to set them (off Linux, and by the tests of the limits).

    Note: we deliberately do NOT set RLIMIT_AS. OCCT reserves a very large
    virtual address space, so an AS cap makes it thrash rather than fail cleanly.
    Real *memory* limiting is enforced at the container level (cgroup mem_limit);
    at the process level we rely on the CPU rlimit plus the caller's wall-clock
    timeout.
    """

    def _apply():
        _held.apply_limits(cpu_secs, file_bytes)

    return _apply


#: The signals a child is ended with from outside it, what each is reported as,
#: and whether it ran out of time. The CPU limit sends SIGXCPU. SIGKILL is how a
#: container's memory limit ends a process, or anything else that kills it, and
#: the CPU limit only past a soft limit the child ignored: all are read as a
#: kill, not as running out of time. Off POSIX there are neither, nor the limits
#: that send them.
_ENDED_FROM_OUTSIDE = {
    getattr(signal, name): read
    for name, read in (
        ("SIGXCPU", ("ran out of CPU time", True)),
        ("SIGKILL", ("killed, past its memory limit or from outside", False)),
    )
    if hasattr(signal, name)
}


#: How the report of a child that held itself to a memory limit, and ended on a
#: signal, closes: which of the two it was cannot be told.
_OR_ITS_MEMORY = "a crash, or past its memory limit"


def ended_on_signal(returncode: int, *, memory_limited: bool = False) -> tuple[str, bool]:
    """What a child a signal ended, ``-returncode``, is reported as, and whether it ran out of time.

    Only the CPU limit's signal is running out of time: read as that, a crash
    or a kill is repaired as a script that took too long and refused as an
    import too large to rebuild.
    A memory limit a process holds itself to is not among them. Past it an
    allocation fails, and the kernel does not always survive that: it ends on
    the signal of a crash, as it does on bytes it cannot read. Where
    ``memory_limited``, which of the two it was cannot be told, and the report
    says so.
    """
    number = -returncode
    read = _ENDED_FROM_OUTSIDE.get(number)
    if read is not None:
        return read
    try:
        name = signal.Signals(number).name
    except ValueError:
        name = f"signal {number}"
    if memory_limited:
        return f"ended on {name}: {_OR_ITS_MEMORY}", False
    return f"crashed ({name})", False


def run_code(
    code: str,
    *,
    export_dir: str | None = None,
    export_scale: float = 1.0,
    check_assembly: bool = False,
    assembly_turn: bool = False,
    config: Settings | None = None,
    check: CheckRequest | dict | None = None,
    kinds: list[str] | tuple[str, ...] | None = None,
) -> ExecResult:
    """Execute `code` in an isolated subprocess and return an ExecResult.

    ``export_scale`` scales the shape at export time only (authoring units ->
    millimetres, from the catalog domain registry); the returned geometry
    summary (volume/bbox) always stays in authoring units.

    ``check_assembly`` asks the child to measure how the parts of a multi-part
    result relate to each other. Off by default, so a caller that only wants the
    files does not spend the build's wall clock on a measurement nobody reads.

    ``assembly_turn`` runs the build on the assembly clock rather than the plain
    one. It is the turn's ask, not the measurement, that earns it: the pipeline
    measures every build, so keying the clock on ``check_assembly`` would hand
    the longer clock to every build there is.

    ``check`` is what the caller asks of that measurement beyond taking it -- an
    order to confirm in place of the search, a heading per part, budgets of its
    own -- as a :class:`~cadless.assembly_check.CheckRequest` or the object one
    is sent as. Giving one asks for the measurement. It is read here whichever
    it is, so that a request no worker could use fails the run before anything
    is started, the same way on both paths.

    ``kinds`` names the export kinds the run is to write, by the names the
    exporter registry gives them; ``None`` writes every kind. It is read here
    as ``check`` is, and for the same reason. What is sent on is what was read
    rather than what was handed over, which may hold one name any number of
    times. Nothing here removes a kind that was written without being asked
    for: a worker on an older build takes no kinds and writes them all, and
    the paths in the result are then the record of it.
    """
    cfg = config or settings
    wall = cfg.assembly_exec_timeout_secs if assembly_turn else cfg.exec_timeout_secs
    asked = _read_asked(check, kinds)
    if isinstance(asked, ExecResult):
        return asked
    check, kinds = asked
    if check is not None:
        check_assembly = True
    if cfg.worker_url:
        body = {"code": code, "export_scale": export_scale, "check_assembly": check_assembly}
        return _held_to_its_order(
            _delegate("/run", _asked_of(body, check, kinds), export_dir, cfg, wall), check
        )
    try:
        code.encode("utf-8")
    except UnicodeEncodeError as error:
        # A lone surrogate has no UTF-8 form, so the script could not be written out.
        return ExecResult(ok=False, error=f"the script is not UTF-8 text: {error}")
    with tempfile.TemporaryDirectory() as tmp:
        code_file = write_script(tmp, code)

        try:
            before = build_files_in(export_dir)
        except OSError as unread:
            # What the child wrote there could not be told from what it did
            # not, so none of it could be removed were the build to fail.
            return ExecResult(ok=False, error=f"the export directory cannot be listed: {unread}")
        # Resolved before the child runs, as a caller may name the directory
        # through a link: a link put in its place while the build runs is then
        # met, and refused, rather than followed.
        real = Path(os.path.realpath(export_dir)) if export_dir else None
        # A held directory's name is this process's own, so the child is handed
        # where it resolves to: the child is the build, writing as this process
        # does, so nothing it could reach is kept from it by a name.
        into = str(real) if is_named(export_dir) else export_dir or ""
        ran = _run_child(
            [code_file, into, str(export_scale), "1" if check_assembly else ""],
            wall=wall,
            check=check,
            kinds=kinds,
            tmp=tmp,
            config=cfg,
        )
        if ran.ok:
            ran = _held_as_taken(ran, export_dir, real, cfg)
        if not ran.ok:
            remove_written_since(export_dir, before)
        return _held_to_its_order(ran, check)


def _held_as_taken(
    result: ExecResult, export_dir: str | None, real: Path | None, cfg: Settings
) -> ExecResult:
    """``result`` as :func:`_taken` would hand on a delegated build's, of a build that
    ran in this process into ``export_dir``, which resolves to ``real``.

    Run in this process -- the API's with no worker, or a worker's own -- the build
    writes straight into the directory its files are filed from, with no staging
    between to refuse what it left: held to the checks staging makes of a
    delegated build's files, it fails here, in the same words, and its files are
    removed. A reported path is kept only where it names one of the files those
    checks passed, directly in the export directory as the caller named it or as
    it resolves; every other path is dropped, a run with no directory keeping
    none, since whatever it names is not the build's to hand on.
    """
    if real is None:
        return replace(result, **dict.fromkeys(_FILE_FIELDS))
    try:
        # Checked through the directory held where the caller holds one: the
        # path it resolved to may lead elsewhere by now.
        checked = Path(export_dir) if is_named(export_dir) else real
        names = set(check_run(checked, **_run_caps(cfg)))
    except StagingRefused as refused:
        return ExecResult(ok=False, error=f"the build's files were refused: {refused}")
    named = {Path(export_dir), real}

    def kept(reported: str | None) -> str | None:
        if reported is None:
            return None
        path = Path(reported)
        if path.parent not in named or path.name not in names:
            return None
        # Under the name as given, as the caller reads what it gave against it.
        return str(Path(export_dir) / path.name)

    return replace(result, **{field: kept(getattr(result, field)) for field in _FILE_FIELDS})


def measure_solids(
    kit: dict,
    *,
    export_dir: str | int | None = None,
    scale: float = 1.0,
    check: CheckRequest | dict | None = None,
    kinds: list[str] | tuple[str, ...] | None = None,
    config: Settings | None = None,
    levels: bool = False,
) -> ExecResult:
    """Measure a build's parts again on the worker, where no item script runs (ADR-0011 rule 3).

    ``kit`` as :func:`cadless.solid_bytes.encode_kit` writes it, in millimetres:
    each solid once, and per part its name, groups, colour and where it places
    its solid. The worker puts the parts together again as the build had them,
    measures them as a build's are measured and writes their files from the same
    solids; the files are taken into ``export_dir`` as a build's are: a
    directory, or a descriptor of one held open, which the files reported are
    then named in by their names alone.

    ``scale`` is the factor the engine built those solids at, from its own
    record of the build -- never from what a package says of itself. What the
    measurement reports is divided by it to read in the build's units, so a
    scale from anywhere else reports a solid of another size. ``check`` and
    ``kinds`` are read as :func:`run_code` reads them, and a check request is
    held to its order the same way.

    ``levels`` asks for a stored solid's coarser meshes beside its ``model.glb``,
    described in :attr:`ExecResult.levels`: only of a kit of one part, written
    as a glb into ``export_dir``. Sent only where asked, so a request that asks
    for none reads as one always has.

    Only ever on a worker: with no worker address it answers unavailable rather
    than measure beside the API, which the rule forbids.
    """
    cfg = config or settings
    if not cfg.worker_url:
        return ExecResult(
            ok=False,
            unavailable=True,
            error="measuring a stored solid needs a worker: it never runs beside the API",
        )
    asked = _read_asked(check, kinds)
    if isinstance(asked, ExecResult):
        return asked
    check, kinds = asked
    size = sum(len(data) for data in kit["solids"])
    if size > cfg.worker_measure_max_bytes:
        return ExecResult(
            ok=False,
            error=f"the solids are {size} bytes, past the cap of {cfg.worker_measure_max_bytes}",
        )
    body = {
        "name": kit["name"],
        "solids": [base64.b64encode(data).decode("ascii") for data in kit["solids"]],
        "parts": kit["parts"],
        "scale": scale,
    }
    if levels:
        body["levels"] = True
    wall = cfg.assembly_exec_timeout_secs
    result = _held_to_its_order(
        _delegate("/measure", _asked_of(body, check, kinds), export_dir, cfg, wall), check
    )
    # A measurement not asked for its levels has none, whatever its reply says.
    return result if levels else replace(result, levels=None)


def built_on(code: str, named: dict[frozenset[str], str] | None = None) -> str | None:
    """The toolchain this process builds ``code`` on, as a leaf key names it, for a
    build reply to name.

    Named where the build ran, rather than by whoever keys it: the two agree only
    where both are built from one tree. ``None``, said on stderr, where it cannot
    be named: the build stands. ``named``, where given, holds the toolchain already
    named for each set of helpers, and one named for a set it lacks is kept in it:
    naming one hashes the engine's files, and a closure names each leaf it built.
    """
    try:
        helpers = helpers_called(code)
        toolchain = named.get(helpers) if named is not None else None
        if toolchain is None:
            toolchain = toolchain_identity(helpers)
    # Any failure, not only the key library's refusal of its own install:
    # reading that install's metadata can fail in ways the library does not
    # name, and a build that finished is not lost to its name.
    except Exception as exc:  # noqa: BLE001 - the build stands, unkeyed
        print(
            f"cadless worker: cannot name the toolchain a build ran on: {exc!r}",
            file=sys.stderr,
            flush=True,
        )
        return None
    if named is not None:
        named[helpers] = toolchain
    return toolchain


def _read_release() -> str | None:
    """The package's version and the sha256 over every module of the package, each
    by its path; ``None`` where a module cannot be read, which names no release."""
    package = Path(cadless.__file__).parent
    digest = hashlib.sha256()
    try:
        for path in sorted(package.rglob("*.py"), key=lambda found: found.relative_to(package)):
            digest.update(path.relative_to(package).as_posix().encode() + b"\0")
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    except OSError as unread:
        logger.warning("this engine's release cannot be named: %s", unread)
        return None
    return f"{cadless.__version__}+{digest.hexdigest()}"


#: This engine's release, read as this module is imported: it names the code
#: this process loaded, not files replaced on the disk since. ``None`` where the
#: package could not be read then, which stays so for the process.
_RELEASE = _read_release()


def engine_release() -> str | None:
    """This engine's release as a worker and its API compare it (:func:`_read_release`).

    No key holds it. A leaf key holds only the files that decide a solid, so a
    worker whose other code differs from the API's -- how it starts, holds and
    carries a build and the solid a build leaves -- names the same toolchain.
    The API keys nothing a worker builds unless the two are one release, so a
    solid is stored only from a worker whose carrying code is its own. Where the
    package could not be read (an editor's lock file left beside a module, say),
    builds stand and nothing is stored, rather than a build failing for it.
    """
    return _RELEASE


def release_refused(release: object) -> str | None:
    """Why a worker naming ``release`` is not this API's engine release, or ``None`` where it is.

    What the worker named is not repeated: it is the worker's to write.
    """
    own = engine_release()
    if own is None:
        return "this API cannot name its own engine release"
    if release == own:
        return None
    return "the worker runs another engine release than this API's"


class ToolchainUnnamed(RuntimeError):
    """The worker named no toolchain to key with: none, or another than this process's own."""


#: How long the worker is given to name its toolchain: it hashes the engine's
#: files, and builds nothing.
_TOOLCHAIN_SECS = 30.0

#: The most of the worker's answer read for its toolchain: an answer past it
#: names none.
_TOOLCHAIN_REPLY_MAX = 4 * 1024

#: The most of why the worker could not be asked that is told: it can carry
#: what the worker said, which is as long as the worker chose.
_UNNAMED_SAID = 200


def named_toolchain(helpers: frozenset[str], cfg: Settings | None = None) -> str:
    """The toolchain the worker builds a recipe calling ``helpers`` on, as a leaf key
    names it.

    The worker's word as it is, which a caller keying with it holds to its own
    (:func:`accepted_toolchain`): asking still catches a worker of another tree, or
    one that cannot build the helpers, before anything is built. Raises
    :class:`ToolchainUnnamed` where the worker cannot be reached, is of a release
    with no such question, refuses the helpers, answers with no toolchain, or
    names another engine release than this process's (:func:`engine_release`).

    Sent outside the slot a build holds (:func:`_delegate`), so a store does not
    wait behind a build. Over a socket, something a build left at its path can
    answer then; whatever it names, a solid is stored only where the reply of the
    build that made it names the same toolchain.
    """
    cfg = cfg or settings
    deadline = time.monotonic() + _TOOLCHAIN_SECS
    cutoffs: list[threading.Timer] = []
    try:
        # Over a socket the host is a placeholder the request needs, never looked up.
        base = "http://worker" if cfg.worker_url.startswith(_SOCKET) else cfg.worker_url.rstrip("/")
        req = urllib.request.Request(
            base + "/toolchain",
            data=json.dumps({"helpers": sorted(helpers)}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with _send(req, cfg, _TOOLCHAIN_SECS, deadline, cutoffs) as resp:
            reply = json.loads(_read_bounded(resp, deadline, _TOOLCHAIN_REPLY_MAX).decode())
    # Only the status: the reason that comes with it is the worker's to write.
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            raise ToolchainUnnamed(
                "the worker is of a release that cannot do this: HTTP 404"
            ) from None
        raise ToolchainUnnamed(f"the worker did not name its toolchain: HTTP {exc.code}") from None
    except Exception as exc:  # noqa: BLE001 - any failure to ask is the worker naming none
        said = repr(exc)[:_UNNAMED_SAID]
        raise ToolchainUnnamed(f"the worker did not name its toolchain: {said}") from None
    finally:
        for cutoff in cutoffs:
            cutoff.cancel()
    named = reply.get("toolchain") if isinstance(reply, dict) else None
    if not is_toolchain(named):
        raise ToolchainUnnamed("the worker's answer names no toolchain")
    refused = release_refused(reply.get("release"))
    if refused is not None:
        raise ToolchainUnnamed(refused)
    return named


def accepted_toolchain(named: str, helpers: frozenset[str]) -> str:
    """``named``, a toolchain a worker names for a recipe calling ``helpers``, where it
    is the one this process builds that recipe on.

    The worker's word alone would let a worker of another tree, or one that lies,
    choose the key a solid or a step is filed under: the form the key library
    checks bounds only how a toolchain is written. This process's own toolchain is
    the one thing here a worker cannot choose. Raises :class:`ToolchainUnnamed`,
    naming the parts that differ, where ``named`` is any other, and ``ItemKeyError``
    where this process cannot name its own.
    """
    own = toolchain_identity(helpers)
    if named == own:
        return named
    # Only this process's own part names are told, so nothing the worker chose
    # is repeated; one written with other parts than these differs in its form.
    theirs = dict(part.partition("=")[::2] for part in named.split(";"))
    differ = [
        name
        for name, value in (part.partition("=")[::2] for part in own.split(";"))
        if theirs.get(name) != value
    ] or ["its form"]
    raise ToolchainUnnamed(
        "the worker builds on another toolchain than this API's: "
        f"{', '.join(differ)} {'differs' if len(differ) == 1 else 'differ'}"
    )


def run_items(
    build: dict,
    *,
    export_dir: str,
    check: CheckRequest | dict | None = None,
    kinds: list[str] | tuple[str, ...] | None = None,
    config: Settings | None = None,
    wall: float | None = None,
    kit: bool = False,
) -> ExecResult:
    """Send a closure's kit to the worker to build, and take back its files and new leaves.

    ``build`` as :func:`build_items_locally` reads it. What the worker wrote is
    taken into ``export_dir`` as a build's files are, each leaf it built among
    them under :func:`~cadless.artifact_kinds.leaf_file`. ``wall`` is the clock
    for the whole closure, the plain build clock where it is not given.
    ``check`` and ``kinds`` are read as :func:`run_code` reads them. ``kit``
    says the request is one of many an import sends to rebuild a kit, each of
    which may hold the worker for the bake clock: a build that finds one ahead
    of it waits it out (:func:`_delegate`).

    Only ever on a worker: with no worker address it answers unavailable, as it
    does where the worker is of a release that builds no closure.
    """
    cfg = config or settings
    if not cfg.worker_url:
        return ExecResult(
            ok=False,
            unavailable=True,
            error="building a closure needs a worker: it never runs beside the API",
        )
    asked = _read_asked(check, kinds)
    if isinstance(asked, ExecResult):
        return asked
    check, kinds = asked
    wall = cfg.exec_timeout_secs if wall is None else wall
    return _held_to_its_order(
        _delegate("/items", _asked_of(build, check, kinds), export_dir, cfg, wall, kit=kit),
        check,
    )


def run_leaves(
    leaves: list[dict],
    *,
    export_dir: str,
    config: Settings | None = None,
    wall: float | None = None,
    lasting: float | None = None,
    alone: bool = False,
) -> ExecResult:
    """Send ``leaves`` to the worker to build side by side, and take back each it built.

    ``leaves``, ``lasting`` and ``alone`` as :func:`build_leaves_locally` reads
    them; each leaf built is taken into ``export_dir`` under
    :func:`~cadless.artifact_kinds.leaf_file`, and the result's ``solids`` say
    what became of each. ``wall`` is the one clock for the request. One of a
    kit's requests, as :func:`run_items` sends with ``kit``: a build that finds
    it ahead waits it out and goes before the kit's next.

    Only ever on a worker: with no worker address it answers unavailable, as it
    does where the worker is of a release that builds no leaves so.
    """
    cfg = config or settings
    if not cfg.worker_url:
        return ExecResult(
            ok=False,
            unavailable=True,
            error="building a kit's leaves needs a worker: it never runs beside the API",
        )
    body: dict = {"leaves": leaves, "alone": alone}
    if lasting is not None:
        body["lasting"] = lasting
    wall = cfg.exec_timeout_secs if wall is None else wall
    return _delegate("/leaves", body, export_dir, cfg, wall, kit=True)


def measure_each(
    solids: list[bytes],
    part: dict,
    *,
    into: list[int],
    scale: float = 1.0,
    levels: bool = False,
    config: Settings | None = None,
    wall: float | None = None,
    kit: bool = False,
) -> list[ExecResult]:
    """Measure each of ``solids`` on the worker in one request, side by side, where no
    code runs, and take each one's files into its own directory of ``into``.

    Each solid is measured as a kit of the one part ``part`` put together at
    ``scale``, as :func:`measure_each_locally` says, and its files are taken
    into the directory the descriptor at its place in ``into`` holds open, as
    a measurement's are, each named there by its name alone. One result a
    solid, in the order sent: a solid that did not measure fails alone, and
    where the request itself brought nothing back every result says so.
    ``kit`` marks the request as one of a kit's, as :func:`run_items` reads it.
    """
    cfg = config or settings
    if not cfg.worker_url:
        nowhere = ExecResult(
            ok=False,
            unavailable=True,
            error="measuring a stored solid needs a worker: it never runs beside the API",
        )
        return [nowhere] * len(solids)
    size = sum(len(data) for data in solids)
    if size > cfg.worker_measure_max_bytes:
        past = ExecResult(
            ok=False,
            error=f"the solids are {size} bytes, past the cap of {cfg.worker_measure_max_bytes}",
        )
        return [past] * len(solids)
    body = {
        "solids": [base64.b64encode(data).decode("ascii") for data in solids],
        "part": part,
        "scale": scale,
        "levels": levels,
    }
    asked = CheckRequest(order=[0])
    read: list[ExecResult] = []

    def taken(result: ExecResult, run_dir: Path) -> ExecResult:
        said = result.measured
        if said is None or len(said) != len(solids):
            return result
        for n, record in enumerate(said):
            one = _read_result(record, None, levels=levels)
            if one.ok:
                one = _taken(one, run_dir / str(n), into[n], cfg)
            read.append(_held_to_its_order(one, asked))
        return result

    wall = cfg.assembly_exec_timeout_secs if wall is None else wall
    whole = _delegate("/measures", body, into[0], cfg, wall, kit=kit, taken=taken)
    if len(read) == len(solids):
        return read
    nothing = ExecResult(
        ok=False,
        unavailable=whole.unavailable,
        busy=whole.busy,
        timed_out=whole.timed_out,
        error=whole.error or "the worker did not say what it measured of each solid",
    )
    return [nothing] * len(solids)


def write_whole(
    kit: dict,
    *,
    export_dir: str,
    scale: float = 1.0,
    config: Settings | None = None,
    wall: float | None = None,
) -> ExecResult:
    """Have the worker write a kit's whole STEP from its solids, where no code runs, and
    take the one file into ``export_dir``.

    ``kit`` is ``{"name", "solids", "parts"}``: each distinct solid's bytes
    once, in the kit's own units as the solid store keeps them, and the parts
    that place them, in those units; ``scale`` is the millimetres one of them
    is, which the file is written in. Nothing is measured and no file of a part
    is written (:func:`write_whole_locally`), so the result names the file and
    nothing else: ``assembly_step_path``.

    ``wall`` is the clock the request runs on there, the bake clock where none
    is given. One of a kit's requests, as :func:`run_items` sends with ``kit``:
    a build that finds it ahead waits it out and goes before the kit's next.
    Solids past ``worker_whole_max_bytes`` are refused with nothing sent.

    Only ever on a worker: with no worker address it answers unavailable, as it
    does where the worker is of a release without the route.
    """
    cfg = config or settings
    if not cfg.worker_url:
        return ExecResult(
            ok=False,
            unavailable=True,
            error="writing a kit's whole needs a worker: it never runs beside the API",
        )
    size = sum(len(data) for data in kit["solids"])
    if size > cfg.worker_whole_max_bytes:
        return ExecResult(
            ok=False,
            error=f"the solids are {size} bytes, past the cap of {cfg.worker_whole_max_bytes}",
        )
    body = {
        "name": kit["name"],
        "solids": [base64.b64encode(data).decode("ascii") for data in kit["solids"]],
        "parts": kit["parts"],
        "scale": scale,
    }
    wall = cfg.bake_exec_timeout_secs if wall is None else wall
    return _delegate(WHOLE_ROUTE, body, export_dir, cfg, wall, kit=True)


def _whole_room(
    config: Settings, sent: int, root: str, own: str, meminfo: str
) -> tuple[int, int] | None:
    """The memory this worker has room for and what a whole's process may take of
    it, where the first is less; ``None`` where there is room, or none can be
    told.

    A worker runs one job at a time, so the process that writes a whole has no
    leaf or measurement beside it: nothing is shared out, and what is asked is
    only whether the worker's own cap holds one such process. That is the
    kernel it loads, ``worker_whole_memory_bytes`` past it, the ``sent`` bytes
    of solids in its temporary files and the largest file a build may write,
    a worker's files being as a rule held in memory, and its holder. The room
    is read as a leaf's is (:func:`_memory_room`), with what this worker's
    own cgroup holds as files it has read counted as room: an import has just
    read and written hundreds of them, and that memory is given up when asked
    for. Where no cgroup has a cap the host's available memory is the room;
    where neither reads, nothing is refused, as nothing is for a measurement.
    """
    where = _own_cgroup(root, own)
    room = _memory_room(where, root)
    if room == "max":
        room = _available(meminfo)
    elif isinstance(room, int):
        room += _file_cache(where)
    if not isinstance(room, int):
        return None
    processors = _processors(os.path.join(where, "cpu.max"))
    needed = (
        _KERNEL_BYTES
        + _KERNEL_BYTES_PER_PROCESSOR * processors
        + config.worker_whole_memory_bytes
        + config.worker_file_max_bytes
        + _HOLDER_BYTES
        + sent
    )
    return None if room >= needed else (room, needed)


def _file_cache(where: str) -> int:
    """The bytes the cgroup ``where`` holds as files read or written, which it gives up
    under pressure; none where its statistics do not read."""
    try:
        with open(os.path.join(where, "memory.stat"), encoding="ascii") as fh:
            return sum(
                int(line.split()[1])
                for line in fh
                if line.startswith(("inactive_file ", "active_file "))
            )
    except (OSError, ValueError, IndexError, UnicodeDecodeError):
        return 0


def write_whole_locally(
    kit: dict,
    *,
    export_dir: str | None,
    config: Settings,
    root: str = "/sys/fs/cgroup",
    own: str = "/proc/self/cgroup",
    meminfo: str = "/proc/meminfo",
) -> ExecResult:
    """Write the whole STEP of the kit a request sent, in a child of this process that
    runs no code (:mod:`cadless._whole_child`).

    ``kit`` as :func:`write_whole` sends it, ``{"name", "solids", "parts",
    "scale"}`` with each solid's bytes in base64. Each solid is written to a
    file of its own in a directory only this job has, so the child reads one at
    a time and never holds the request. The child is held as a measurement's
    is, to a memory of its own: to ``worker_whole_memory_bytes`` past its
    loaded kernel, to the clock ``config`` gives the job, and to the caps on
    one file and on a run's files while it writes. It is started only where
    this worker's memory has room for it (:func:`_whole_room`), read from the
    cgroup under ``root`` that ``own`` names; refused there, nothing is
    started. What it wrote is removed where it did not finish.

    Raises ``RuntimeError`` where ``config`` names a worker: like a
    measurement, a whole is only ever written on one.
    """
    if config.worker_url:
        raise RuntimeError("a kit's whole is written on the worker, never in the API's process")
    if not export_dir:
        return ExecResult(ok=False, error="a whole is written into a directory, and none was named")
    with tempfile.TemporaryDirectory() as tmp:
        sent = 0
        for place, data in enumerate(kit["solids"]):
            try:
                solid = base64.b64decode(data, validate=True)
            except (ValueError, TypeError):
                return ExecResult(ok=False, error=f"solid {place} is not a solid's bytes in base64")
            with open(os.path.join(tmp, _whole_child.solid_name(place)), "wb") as fh:
                fh.write(solid)
            sent += len(solid)
            del solid
        short = _whole_room(config, sent, root, own, meminfo) if _HOLDS else None
        if short is not None:
            # How much room this worker has is its operator's to read, here.
            logger.warning(
                "a kit's whole was not started: this worker has room for %d bytes and the "
                "whole's process may take %d (CADLESS_WORKER_WHOLE_MEMORY_BYTES)",
                *short,
            )
            return ExecResult(
                ok=False,
                error=(
                    "the worker has no room for the memory a whole's process is given "
                    "(CADLESS_WORKER_WHOLE_MEMORY_BYTES)"
                ),
            )
        kit_file = os.path.join(tmp, _whole_child.KIT)
        with open(kit_file, "w", encoding="utf-8") as fh:
            json.dump({**kit, "solids": len(kit["solids"])}, fh)
        try:
            before = build_files_in(export_dir)
        except OSError as unread:
            return ExecResult(ok=False, error=f"the export directory cannot be listed: {unread}")
        ran = _run_child(
            [kit_file, export_dir, str(config.worker_whole_memory_bytes)],
            wall=config.exec_timeout_secs,
            check=None,
            kinds=None,
            tmp=tmp,
            config=config,
            memory_limited=True,
            module=_whole_child.MODULE,
        )
        if not ran.ok:
            remove_written_since(export_dir, before)
            if (ran.error or "").endswith(_OR_ITS_MEMORY):
                # Ended on a signal, as the kernel often does at its limit:
                # the limit is named, as the child names it where it can.
                named = f"{ran.error} (CADLESS_WORKER_WHOLE_MEMORY_BYTES)"
                ran = replace(ran, error=named)
        return ran


def _whole_read(payload: dict) -> ExecResult:
    """What the child that writes a whole printed, or the worker sent of it: whether the
    file was written and under what name, and nothing a build's result holds."""
    if payload.get("ok") is not True:
        return ExecResult(
            ok=False,
            error=_text(payload.get("error")) or "unknown error",
            timed_out=payload.get("timed_out") is True,
        )
    return ExecResult(ok=True, assembly_step_path=_text(payload.get("assembly_step_path")))


def measure_locally(
    kit: dict,
    *,
    export_dir: str | None,
    scale: float,
    check,
    kinds,
    config: Settings,
    levels: bool = False,
    export_scale: float = 1.0,
) -> ExecResult:
    """Measure the kit a measurement request sent, in a child of this process.

    ``export_scale`` scales the parts as they are put together, for a kit whose
    solids are in a build's own units rather than millimetres: a closure's
    leaves. Sent inside the kit, so the child's arguments read as they did.

    ``kit`` as :func:`measure_solids` sends it, ``{"name", "solids", "parts"}``
    with each solid's bytes in base64, handed to the child unopened. The child
    runs no code; it decodes, puts the parts together, measures and exports,
    and writes the coarser meshes too where ``levels`` asks for them.

    Raises ``RuntimeError`` where ``config`` names a worker, as the API's
    settings do: the API never measures (ADR-0011 rule 3), it asks
    :func:`measure_solids`. A worker runs every job under settings that name
    none, whatever its own environment names.
    """
    if config.worker_url:
        raise RuntimeError("the API measures through measure_solids, never in its own process")
    asked = _read_asked(check, kinds)
    if isinstance(asked, ExecResult):
        return asked
    check, kinds = asked
    wall = config.exec_timeout_secs
    with tempfile.TemporaryDirectory() as tmp:
        parts_file = os.path.join(tmp, "kit.json")
        with open(parts_file, "w", encoding="utf-8") as fh:
            json.dump({**kit, "export_scale": export_scale} if export_scale != 1.0 else kit, fh)
        try:
            before = build_files_in(export_dir)
        except OSError as unread:
            # What the child wrote there could not be told from what it did
            # not, so none of it could be removed were the build to fail.
            return ExecResult(ok=False, error=f"the export directory cannot be listed: {unread}")
        ran = _run_child(
            [
                MEASURE,
                parts_file,
                export_dir or "",
                str(scale),
                str(config.worker_measure_memory_bytes),
                "levels" if levels else "",
            ],
            wall=wall,
            check=check,
            kinds=kinds,
            tmp=tmp,
            config=config,
            memory_limited=True,
        )
        if not ran.ok:
            remove_written_since(export_dir, before)
        return _held_to_its_order(ran, check)


def build_items_locally(
    build: dict,
    *,
    export_dir: str | None,
    check,
    kinds,
    config: Settings,
    settle: Callable[[], None] | None = None,
) -> ExecResult:
    """Build the kit an items request sent: each leaf to build in a child of its own, then the whole.

    ``build`` is ``{"name", "solids", "parts"}``. Its parts are a kit's, as
    :func:`measure_solids` sends them; each of its solids is either ``{"key",
    "brep"}``, a leaf the api's store holds, its bytes in base64, or ``{"key",
    "recipe", "params"}``, one it does not, its params typed as its key holds
    them. The keys are the api's; here they only name a leaf in what is said of
    it.

    Each recipe is gated by the closed-recipe rules here, whoever sent it, then
    built as a script is, in a child of its own, as many side by side as the
    worker has slots for (:func:`_leaf_plan`), each handed over as a slot comes
    free; each child is on what is left, as its turn comes, of the one clock
    ``config`` gives the whole build, holds itself to
    ``worker_leaf_memory_bytes`` past its loaded kernel whether it is built
    alone or beside others, and is held apart from the others (:func:`_build_leaf`).
    ``settle`` stops everything the build started, so it is called only once no
    leaf's child is running: after each where one runs at a time, before its
    solid is read or the next starts. A leaf has to
    leave exactly one solid, and the leaves built no
    more bytes than a measurement may send beside the stored solids sent with
    them. When every leaf is had, the parts are put
    together in a child that runs no code, as a measurement's are, at scale 1:
    leaves are in millimetres. Each leaf built is then written into
    ``export_dir`` under :func:`~cadless.artifact_kinds.leaf_file`, for the api
    to store.

    A leaf that is not built -- refused, failed, killed, past its clock or its
    memory -- fails only itself: the others are still built and written,
    nothing is put together, and the result names each leaf with what became
    of it in ``solids``. Leaves the clock ran out before are named as not
    reached.

    Raises ``RuntimeError`` where ``config`` names a worker: like a measurement,
    a closure is only ever built on one.
    """
    if config.worker_url:
        raise RuntimeError("a closure is built on the worker, never in the API's process")
    asked = _read_asked(check, kinds)
    if isinstance(asked, ExecResult):
        return asked
    check, kinds = asked
    deadline = time.monotonic() + config.exec_timeout_secs
    # What the leaves built may add to the kit: what a measurement may send,
    # less the stored solids sent with them, base64 being a third larger.
    room = _Room(
        config.worker_measure_max_bytes
        - sum(
            len(solid["brep"]) * 3 // 4 for solid in build["solids"] if solid.get("recipe") is None
        )
    )
    children = _Children(settle)
    to_build = [n for n, solid in enumerate(build["solids"]) if solid.get("recipe") is not None]
    slots = _leaf_plan(config, len(to_build))

    def leaf(solid: dict) -> tuple[bytes | str, bool]:
        return _build_leaf(
            solid["recipe"],
            solid["params"],
            deadline=deadline,
            room=room,
            children=children,
            config=config,
            budget=config.worker_leaf_memory_bytes,
        )

    made: dict[int, tuple[bytes | str, bool]] = {}
    if to_build:
        # Each leaf handed over only as a slot comes free: one that raises then
        # stops the closure with only the leaves already running left to end.
        waiting = iter(to_build)
        with ThreadPoolExecutor(max_workers=min(slots, len(to_build))) as pool:
            running: dict[Future, int] = {}

            def hand_over() -> None:
                n = next(waiting, None)
                if n is not None:
                    running[pool.submit(leaf, build["solids"][n])] = n

            for _ in range(min(slots, len(to_build))):
                hand_over()
            while running:
                done, _ = wait(running, return_when=FIRST_COMPLETED)
                for future in done:
                    made[running.pop(future)] = future.result()
                    hand_over()
    sent, reported, built, ran_out = [], [], {}, False
    named: dict[frozenset[str], str] = {}
    for n, solid in enumerate(build["solids"]):
        if n not in made:
            sent.append(solid["brep"])
            reported.append({"key": solid["key"], "hit": True, "error": None, "toolchain": None})
            continue
        made_of, timed_out = made[n]
        ran_out = ran_out or timed_out
        if isinstance(made_of, bytes):
            built[n] = made_of
            sent.append(base64.b64encode(made_of).decode("ascii"))
        reported.append(
            {
                "key": solid["key"],
                "hit": False,
                "error": None if isinstance(made_of, bytes) else made_of[:_SAID_OF_A_LEAF],
                "toolchain": built_on(solid["recipe"], named)
                if isinstance(made_of, bytes)
                else None,
            }
        )
    failed = [entry for entry in reported if entry["error"] is not None]
    left = deadline - time.monotonic()
    if failed:
        said = "; ".join(f"{entry['key'][:12]}: {entry['error']}" for entry in failed[:3])
        more = f" and {len(failed) - 3} more" if len(failed) > 3 else ""
        result = ExecResult(
            ok=False,
            error=f"{len(failed)} of the closure's leaves were not built: {said}{more}",
            timed_out=ran_out,
        )
    elif left <= 0:
        result = ExecResult(
            ok=False,
            error="the build's clock ran out before its parts were put together",
            timed_out=True,
        )
    else:
        export_scale = build.get("export_scale", 1.0)
        result = measure_locally(
            {"name": build["name"], "solids": sent, "parts": build["parts"]},
            export_dir=export_dir,
            scale=export_scale,
            export_scale=export_scale,
            check=check,
            kinds=kinds,
            config=config.model_copy(update={"exec_timeout_secs": left}),
        )
    if export_dir:
        _write_leaves(export_dir, built, reported)
    return replace(result, solids=reported)


def build_leaves_locally(
    leaves: list[dict],
    *,
    export_dir: str | None,
    config: Settings,
    settle: Callable[[], None] | None = None,
    alone: bool = False,
    lasting: float | None = None,
) -> ExecResult:
    """Build each of ``leaves`` in a child of its own, side by side, and put nothing together.

    Each of ``leaves`` is ``{"key", "recipe", "params"}``, gated and built as
    :func:`build_items_locally` builds a leaf, as many side by side as
    :func:`_leaf_shares` plans, each holding itself to the budget it gives:
    a leaf's whole budget where that many fit the worker's memory at it, a
    smaller share where only that fits. On the one clock ``config`` gives the
    request. Past ``lasting`` seconds no further leaf is started, though as
    many as are built side by side are started whatever it is, so every
    request builds something. Each leaf built is written into ``export_dir``
    under :func:`~cadless.artifact_kinds.leaf_file` once no leaf's child is
    running, for the api to store.

    ``solids`` in the result names each leaf with what became of it, and, for
    one not built that another try could build, why in ``again``
    (:data:`AGAIN`): ended at a limit on its memory while others ran beside it
    or under a share of the budget; cut by the clock it shared; its solid past
    what was left of the bytes the request's leaves may send together; or not
    started. A leaf built under a share of the budget is kept only where it
    stayed well inside it (:data:`_SHARED_KEPT_PER_MILLE`), and is otherwise
    named to be built again. ``alone`` builds one at a time at the whole
    budget, and a request of one leaf is always so: there nothing is worth
    another try, and what is said of the leaf is final.

    Raises ``RuntimeError`` where ``config`` names a worker.
    """
    if config.worker_url:
        raise RuntimeError("leaves are built on the worker, never in the API's process")
    started = time.monotonic()
    deadline = started + config.exec_timeout_secs
    start_by = deadline if lasting is None else min(deadline, started + lasting)
    full = config.worker_leaf_memory_bytes
    several = len(leaves) > 1
    slots, budget = _leaf_shares(config, len(leaves)) if several and not alone else (1, full)
    room = _Room(config.worker_measure_max_bytes)
    children = _Children(settle)

    def leaf(n: int) -> tuple[bytes | str, bool, dict]:
        seen: dict = {}
        made_of, timed_out = _build_leaf(
            leaves[n]["recipe"],
            leaves[n]["params"],
            deadline=deadline,
            room=room,
            children=children,
            config=config,
            budget=budget,
            seen=seen,
        )
        return made_of, timed_out, seen

    made: dict[int, tuple[bytes | str, bool, dict]] = {}
    waiting = iter(range(len(leaves)))
    with ThreadPoolExecutor(max_workers=slots) as pool:
        running: dict[Future, int] = {}

        def hand_over(whatever_the_time: bool = False) -> None:
            if not whatever_the_time and time.monotonic() >= start_by:
                return
            n = next(waiting, None)
            if n is not None:
                running[pool.submit(leaf, n)] = n

        for _ in range(slots):
            hand_over(whatever_the_time=True)
        while running:
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in done:
                made[running.pop(future)] = future.result()
                hand_over()
    reported, built, ran_out = [], {}, False
    named: dict[frozenset[str], str] = {}
    for n, sent in enumerate(leaves):
        entry = {"key": sent["key"], "hit": False, "error": None, "toolchain": None}
        entry |= {"again": None, "peak": None}
        reported.append(entry)
        if n not in made:
            entry["error"], entry["again"] = (
                "this request ended before the leaf was started",
                "later",
            )
            continue
        made_of, timed_out, seen = made[n]
        entry["peak"] = seen.get("peak")
        if isinstance(made_of, bytes):
            if budget < full and _close_to(seen.get("peak"), budget):
                entry["error"] = (
                    "built beside other leaves, on a share of a leaf's memory it came close to"
                )
                entry["again"] = "memory"
                continue
            built[n] = made_of
            entry["toolchain"] = built_on(sent["recipe"], named)
            continue
        entry["error"] = made_of[:_SAID_OF_A_LEAF]
        if seen.get("memory") and slots > 1:
            entry["again"] = "memory"
        elif seen.get("room") and several:
            entry["again"] = "room"
        elif timed_out and several:
            entry["again"] = "clock"
        else:
            ran_out = ran_out or timed_out
    if export_dir:
        _write_leaves(export_dir, built, reported)
    failed = [entry for entry in reported if entry["error"] is not None]
    if not failed:
        return ExecResult(ok=True, solids=reported)
    return ExecResult(
        ok=False,
        error=f"{len(failed)} of the request's {len(leaves)} leaves were not built",
        timed_out=ran_out,
        solids=reported,
    )


def _close_to(peak: int | None, share: int) -> bool:
    """Whether a leaf built under ``share`` bytes of a leaf's budget held, at its most,
    close enough to it that its solid is not kept. One whose holder said no
    peak is taken to have."""
    return peak is None or (peak - _KERNEL_BYTES) * 1000 >= share * _SHARED_KEPT_PER_MILLE


def measure_each_locally(
    solids: list[str],
    part: dict,
    *,
    export_dir: str,
    scale: float,
    levels: bool,
    config: Settings,
) -> ExecResult:
    """Measure each of ``solids`` as a kit of the one part ``part``, side by side, each in a
    child of its own that runs no code, into a directory of its own.

    ``solids`` are each a solid's bytes in base64; ``part`` places the one
    solid of each kit. Each is measured as :func:`measure_locally` measures a
    kit of one, put together at ``scale``, its STEP and its mesh written, its
    coarser meshes too where ``levels`` asks, into the directory named by its
    place among them inside ``export_dir``, made here. As many side by side as
    the worker's memory holds of a measurement's, each holding itself to
    ``worker_measure_memory_bytes`` as one alone does, all on the one clock
    ``config`` gives the request. ``measured`` in the result is each one's
    own result, in the order sent: one that failed fails only itself.

    Raises ``RuntimeError`` where ``config`` names a worker.
    """
    if config.worker_url:
        raise RuntimeError("solids are measured on the worker, never in the API's process")
    deadline = time.monotonic() + config.exec_timeout_secs
    try:
        held = hold_dir(export_dir)
        try:
            for n in range(len(solids)):
                os.mkdir(str(n), dir_fd=held)
        finally:
            os.close(held)
    except OSError as refused:
        return ExecResult(ok=False, error=f"no directory could be made for each solid: {refused}")
    slots = _leaf_plan(
        config.model_copy(update={"worker_leaf_memory_bytes": config.worker_measure_memory_bytes}),
        len(solids),
    )

    def one(n: int) -> ExecResult:
        left = deadline - time.monotonic()
        if left <= 0:
            return ExecResult(
                ok=False, timed_out=True, error="the clock ran out before this solid was measured"
            )
        return measure_locally(
            {"name": "", "solids": [solids[n]], "parts": [part]},
            export_dir=os.path.join(export_dir, str(n)),
            scale=scale,
            export_scale=scale,
            check=CheckRequest(order=[0]),
            kinds=("glb", "step"),
            config=config.model_copy(update={"exec_timeout_secs": left}),
            levels=levels,
        )

    with ThreadPoolExecutor(max_workers=slots) as pool:
        results = list(pool.map(one, range(len(solids))))
    failed = sum(1 for result in results if not result.ok)
    return ExecResult(
        ok=not failed,
        error=f"{failed} of the {len(solids)} solids were not measured" if failed else None,
        measured=[asdict(result) for result in results],
    )


def _write_leaves(export_dir: str, built: dict[int, bytes], reported: list[dict]) -> None:
    """Write each built leaf's solid into ``export_dir`` for the api, or say why not.

    Into ``export_dir`` held, not wherever a link in its place points; and each
    file made new, since one already there was not written by this build.
    """
    try:
        held = hold_dir(export_dir)
    except OSError as refused:
        for n in built:
            reported[n]["error"] = f"built, but not written for the api: {refused}"
        return
    try:
        for n, data in built.items():
            try:
                write_new(held, leaf_file(n), data)
            except OSError as failed_write:
                reported[n]["error"] = f"built, but not written for the api: {failed_write}"
    finally:
        os.close(held)


#: The memory a leaf's slot keeps beside the leaf's own budget: its holder's process.
_HOLDER_BYTES = 64 * 1024 * 1024
#: The data a leaf's kernel holds once loaded, before its budget: a part of its
#: own, and a part for each thread of its pool, one a processor. Set above what
#: the kernel was seen to hold, so a slot is never counted short of it.
_KERNEL_BYTES = 352 * 1024 * 1024
_KERNEL_BYTES_PER_PROCESSOR = 12 * 1024 * 1024
#: The files a leaf holds at once outside its data limit, each up to the largest
#: a build may write: the file its build exports, and the solid it sends.
_LEAF_FILES = 2

#: Where the kernel says whether a process may trace another of its user that is
#: not its descendant: 0, or no such file, where it may.
_PTRACE_SCOPE = "/proc/sys/kernel/yama/ptrace_scope"


def _leaf_plan(
    config: Settings,
    wanted: int,
    root: str = "/sys/fs/cgroup",
    own: str = "/proc/self/cgroup",
    ptrace_scope: str = _PTRACE_SCOPE,
    meminfo: str = "/proc/meminfo",
) -> int:
    """How many of the ``wanted`` leaves of a closure the worker builds side by side.

    Read from this process's own cgroup, version 2's files; a cgroup of
    version 1 names none of them, and is read as one whose memory cannot be.
    As many as the processors it is given, as many as its cap on processes
    holds of a leaf's (a thread on each processor and a few more), and as many
    as its memory has room for past what it holds already: each slot a leaf's
    kernel, its ``worker_leaf_memory_bytes`` past it, the files it holds at
    once (:data:`_LEAF_FILES`), each up to the largest a build may write -- a
    worker's temporary files are as a rule held in memory -- and its holder.
    The room is the least any cgroup it is in has left under its memory cap,
    its own or one above it, or where none has a cap, the memory the host has
    available. Where neither can be read, one at a time. At least one.

    How many share the worker never changes what one is built with: each
    holds itself to the same budget past the same kernel, alone or not, so a
    recipe that asks for more memory than it has builds the same solid under
    its key either way. Its kernel's pool is a thread a processor, as alone,
    and its slot is counted so.

    One at a time where :mod:`cadless._held` does not hold each child, since
    only the settle after each then stops what a leaf left running; and where
    the kernel lets a process trace another of its user that is not its
    descendant, since a leaf is reachable so between its start and its making
    itself undumpable, and one leaf could then take another over.
    """
    return _leaf_shares(config, wanted, root, own, ptrace_scope, meminfo, whole=True)[0]


#: The least a leaf's budget may be cut to for leaves to be built side by side
#: where they cannot be at a leaf's whole budget. Below it most leaves that
#: build alone would not build beside another, and each would be built twice.
_SHARED_LEAST_BYTES = 512 * 1024 * 1024

#: How much of a cut budget a leaf may have held, past its loaded kernel, and
#: its solid still be kept; closer to it, the leaf is built again alone. A
#: recipe can meet its limit and go on, to another solid than it builds with
#: the memory a leaf alone has, and its key names one solid.
_SHARED_KEPT_PER_MILLE = 750


def _leaf_shares(
    config: Settings,
    wanted: int,
    root: str = "/sys/fs/cgroup",
    own: str = "/proc/self/cgroup",
    ptrace_scope: str = _PTRACE_SCOPE,
    meminfo: str = "/proc/meminfo",
    *,
    whole: bool = False,
) -> tuple[int, int]:
    """How many of ``wanted`` leaves are built side by side, and the budget each holds
    itself to past its kernel.

    As :func:`_leaf_plan` counts them at a leaf's whole budget, where that is
    two or more or ``whole`` asks for no other. Where the worker's memory has
    room for one such slot only, as many as its processors and processes allow
    at the largest budget its room gives each of them, where that is at least
    :data:`_SHARED_LEAST_BYTES`: never more together than fits, each child
    holding itself to that share. A leaf that needs more is one the caller
    builds again alone, at the whole budget.
    """
    full = config.worker_leaf_memory_bytes
    if not _HOLDS:
        return 1, full
    where = _own_cgroup(root, own)
    processors = _processors(os.path.join(where, "cpu.max"))
    slots = min(processors, wanted)
    pids = _cgroup_value(os.path.join(where, "pids.max"))
    if isinstance(pids, int):
        held = _cgroup_value(os.path.join(where, "pids.current"))
        free = pids - (held if isinstance(held, int) else 0)
        slots = min(slots, free // (processors + 3))
    if _traceable(ptrace_scope):
        return 1, full
    room = _memory_room(where, root)
    if room == "max":
        room = _available(meminfo)
    if not isinstance(room, int):
        return 1, full  # memory that cannot be told is not taken to be there
    fixed = (
        _KERNEL_BYTES
        + _KERNEL_BYTES_PER_PROCESSOR * processors
        + _LEAF_FILES * config.worker_file_max_bytes
        + _HOLDER_BYTES
    )
    at_full = max(1, min(slots, room // (fixed + full)))
    if whole or at_full > 1:
        return at_full, full
    for beside in range(slots, 1, -1):
        share = room // beside - fixed
        if share >= _SHARED_LEAST_BYTES:
            return beside, min(share, full)
    return 1, full


def _memory_room(where: str, root: str) -> int | str | None:
    """The least room left under a memory cap of the cgroup ``where`` and each above
    it up to ``root``: a pod's cap holds a container's too. ``"max"`` where none
    of them has a cap; ``None`` where its own names none that reads, as a cgroup
    of version 1 does."""
    room: int | str | None = "max"
    at = where
    while True:
        cap = _cgroup_value(os.path.join(at, "memory.max"))
        if at == where and cap is None:
            return None
        if isinstance(cap, int):
            used = _cgroup_value(os.path.join(at, "memory.current"))
            left = cap - (used if isinstance(used, int) else 0)
            room = left if not isinstance(room, int) else min(room, left)
        above = os.path.dirname(at)
        if os.path.normpath(at) == os.path.normpath(root) or above == at:
            return room
        at = above


def _available(meminfo: str) -> int | None:
    """The memory the host has available for new work, or ``None`` where it does not say."""
    try:
        with open(meminfo, encoding="ascii") as fh:
            return next(
                int(line.split()[1]) * 1024 for line in fh if line.startswith("MemAvailable:")
            )
    except (OSError, StopIteration, ValueError, IndexError, UnicodeDecodeError):
        return None


def _own_cgroup(root: str, own: str) -> str:
    """The directory of this process's own cgroup under ``root``, or ``root`` where
    ``own`` names none, as inside a container that sees only its own."""
    try:
        with open(own, encoding="ascii") as fh:
            path = next(line[3:].strip() for line in fh if line.startswith("0::"))
    except (OSError, StopIteration, UnicodeDecodeError):
        return root
    where = os.path.join(root, path.lstrip("/"))
    return where if os.path.isdir(where) else root


def _cgroup_value(path: str) -> int | str | None:
    """What a cgroup file names: a number, ``"max"`` for none, or ``None`` where it
    cannot be read or names neither."""
    try:
        with open(path, encoding="ascii") as fh:
            text = fh.read().strip()
    except (OSError, UnicodeDecodeError):
        return None
    if text == "max":
        return text
    try:
        return int(text)
    except ValueError:
        return None


def _traceable(ptrace_scope: str) -> bool:
    """Whether a process may trace another of its user that is not its descendant."""
    try:
        with open(ptrace_scope, encoding="ascii") as fh:
            return int(fh.read().strip()) < 1
    except (OSError, ValueError, UnicodeDecodeError):
        return True


class _Room:
    """The bytes the leaves built may still add to a closure, taken by one leaf at a time."""

    def __init__(self, left: int) -> None:
        self.left = left
        self.lock = threading.Lock()


class _Children:
    """The leaves' children running at once, and the build's settle once none is.

    The settle stops everything the build started, so run while a leaf's child
    is, it would end that child too. It is made with the count held, so no
    child starts while it runs.
    """

    def __init__(self, settle: Callable[[], None] | None) -> None:
        self._settle = settle
        self._lock = threading.Lock()
        self._running = 0

    @contextmanager
    def running(self) -> Iterator[None]:
        with self._lock:
            self._running += 1
        try:
            yield
        finally:
            with self._lock:
                self._running -= 1
                if self._running == 0 and self._settle is not None:
                    self._settle()


#: How many descriptors one message on a leaf's socket is read with at most.
_MOST_PASSED = 4

#: The most of one message on a leaf's socket read: more than a socket's send
#: buffer lets one message hold, so a result is read whole or not sent at all.
_SAID_MOST = 512 * 1024


class _LeafChannel:
    """A leaf's recipe and its solid, carried by nothing another process can name.

    The recipe is a memory file, sealed before the child starts, so no process
    can change it; the child reads it through its own descriptor. The solid
    comes back on a socket, in a memory file the child sealed once undumpable.
    Every message there carries the credentials of the process that sent it,
    which no process can forge: the holder, the one process this one started,
    says which process the child is and when it ended, and only a solid the
    child sent between the two is taken. Another process can still send on
    the socket, having opened it through the child or its holder before either
    was undumpable, but nothing it sends is taken.
    """

    def __init__(self, code: str) -> None:
        self.code = sealed_script(code)
        try:
            self.ours, self._theirs = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        except BaseException:
            os.close(self.code)
            raise
        try:
            self.ours.setsockopt(socket.SOL_SOCKET, socket.SO_PASSCRED, 1)
        except BaseException:
            os.close(self.code)
            self.ours.close()
            self._theirs.close()
            raise
        self.holder: int | None = None
        self._read, self._solid, self._result = False, None, None
        #: The most memory the child held at once, in bytes, as its holder said
        #: it once the child had ended; ``None`` where it said none.
        self.peak: int | None = None
        #: Whether a signal ended the child, set by whoever ran it.
        self.signalled = False

    @property
    def recipe(self) -> str:
        """Where the child reads its recipe: its own descriptor of the sealed file."""
        return f"/dev/fd/{self.code}"

    def passed(self) -> tuple[int, int]:
        return self.code, self._theirs.fileno()

    def environment(self) -> dict[str, str]:
        theirs = str(self._theirs.fileno())
        return {
            _held.PASSED: ",".join(map(str, self.passed())),
            _held.REPORT: theirs,
            LEAF_SOLID: theirs,
        }

    def started(self, holder: int) -> None:
        """The holder is ``holder``; the child's end of the socket is now the child's alone."""
        self.holder = holder
        self._theirs.close()

    def read(self) -> None:
        """Take what the child sent: its result and its solid, each the first it sent
        between the holder naming it and the holder saying it ended. Read once,
        after the child's run; everything else sent is dropped."""
        if self._read:
            return
        self._read = True
        child, ended = None, False
        # Room for a message's descriptors and the credentials of its sender.
        ancillary_room = socket.CMSG_SPACE(4 * _MOST_PASSED) + socket.CMSG_SPACE(12)
        while True:
            try:
                said, ancillary, flags, _ = self.ours.recvmsg(
                    _SAID_MOST, ancillary_room, socket.MSG_DONTWAIT
                )
            except (BlockingIOError, InterruptedError):
                break
            if not said and not ancillary:
                break  # every end but this one closed
            sender, passed = None, []
            for level, kind, data in ancillary:
                if level == socket.SOL_SOCKET and kind == socket.SCM_RIGHTS:
                    passed.extend(array.array("i", data[: len(data) - len(data) % 4]))
                elif level == socket.SOL_SOCKET and kind == socket.SCM_CREDENTIALS:
                    sender = struct.unpack("3i", data[:12])[0]
            if sender is not None and sender == self.holder:
                if said.startswith(b"child ") and child is None:
                    child = int(said[6:]) if said[6:].isdigit() else None
                elif said == b"ended":
                    ended = True
                elif said.startswith(b"peak ") and said[5:].isdigit() and len(said) < 32:
                    # In kilobytes, as the system counts a process's memory.
                    self.peak = int(said[5:]) * 1024
            keep = None
            from_the_child = sender is not None and sender == child and not ended
            if from_the_child and not flags & socket.MSG_TRUNC:
                if said == b"solid" and len(passed) == 1 and self._solid is None:
                    keep = self._solid = passed[0]
                elif said.startswith(b"result ") and self._result is None:
                    self._result = said[len(b"result ") :].decode("utf-8", "replace")
            for fd in passed:
                if fd != keep:
                    os.close(fd)

    def solid(self) -> int | None:
        """The memory file holding the solid the child sent, or ``None`` where it sent
        none; the caller closes it."""
        self.read()
        held, self._solid = self._solid, None
        return held

    def result(self) -> dict | None:
        """The result the child sent, or ``None`` where it sent none that reads."""
        self.read()
        return None if self._result is None else _parse_payload(f"{SENTINEL} {self._result}")

    def close(self) -> None:
        os.close(self.code)
        if self._solid is not None:
            os.close(self._solid)
        self.ours.close()
        self._theirs.close()


def _read_sealed(held: int, most: int) -> bytes:
    """The bytes of the sealed memory file ``held``, at most ``most`` of them.

    Raises ``OSError`` where it is not sealed against every change, or holds more.
    """
    import fcntl  # noqa: PLC0415 - POSIX, and only where a holder runs the child

    if fcntl.fcntl(held, fcntl.F_GET_SEALS) & SEALED != SEALED:
        raise OSError("the solid sent was not sealed")
    size = os.fstat(held).st_size
    if size > most:
        raise OSError(
            f"the solid is {size} bytes, past the {max(most, 0)} the closure has room for"
        )
    data = os.pread(held, size, 0)
    if len(data) != size:
        raise OSError("the solid sent could not be read whole")
    return data


def _build_leaf(
    recipe: str,
    params: dict,
    *,
    deadline: float,
    room: _Room,
    children: _Children,
    config: Settings | None = None,
    budget: int | None = None,
    seen: dict | None = None,
) -> tuple[bytes | str, bool]:
    """Build one leaf, as ``(its solid's bytes, False)`` or ``(why it was not built, timed out)``.

    ``seen``, given, is told what the caller cannot read from either: the most
    memory the child held (``peak``, where its holder said it), and whether it
    ended at a limit on its memory (``memory``) or left a solid that could not
    be read within ``room`` (``room``).

    Its params written into its literal, then gated by the closed-recipe rules
    as the child will run it -- a param is text the recipe writes too -- run as
    a script is in a child of its own on what is left of the clock ending at
    ``deadline`` once its turn among the leaves' children comes, held to
    ``budget`` bytes of data past its loaded kernel, into a directory of its own that goes with it. The solid
    is the one the child leaves for the store: the part as the recipe placed
    it, unscaled, and only where the recipe left exactly one and it fit the
    caps on a build's files, within the bytes left in ``room``, which it then
    takes.

    Where :mod:`cadless._held` holds the child, the recipe and the solid travel
    by :class:`_LeafChannel`, by nothing another leaf's child could name, so
    leaves built side by side cannot change what each other is built from or
    leaves. Elsewhere, where leaves are built one at a time, the recipe is a
    file and the solid one the child leaves, read as a build's files are taken
    -- without following a link, a plain file -- and only once the settle
    ``children`` makes has stopped whatever the child left running, which could
    otherwise change it as it is read.
    """
    try:
        code = leaf_script(recipe, params)
    except LeafRefused as refused:
        return str(refused), False
    tmp = tempfile.mkdtemp(prefix="leaf-")
    try:
        made = _built(code, tmp, deadline, room, children, config, budget, seen)
    finally:
        try:
            shutil.rmtree(tmp)
        except OSError as left:
            made = f"its directory could not be removed: {left}", False
    return made


def _built(
    code: str,
    tmp: str,
    deadline: float,
    room: _Room,
    children: _Children,
    config: Settings | None,
    budget: int | None,
    seen: dict | None = None,
) -> tuple[bytes | str, bool]:
    """:func:`_build_leaf` once the recipe is gated, in the directory ``tmp``."""
    seen = {} if seen is None else seen
    out = os.path.join(tmp, "out")
    os.mkdir(out)
    try:
        channel = _LeafChannel(code) if _HOLDS else None
    except OSError as refused:
        return f"its recipe cannot be handed to its child: {refused}", False
    try:
        if channel is None:
            code_file = write_script(tmp, code)
        with children.running():
            # Read once its turn has come: the settle that stops a turn coming
            # can take a while.
            wall = deadline - time.monotonic()
            if wall <= 0:
                return "the build's clock ran out before this leaf was reached", True
            ran = _run_child(
                leaf_arguments(code_file if channel is None else channel.recipe, out),
                wall=wall,
                check=None,
                kinds=LEAF_KINDS,
                tmp=tmp,
                config=config,
                leaf_memory=budget if channel is not None else None,
                channel=channel,
            )
        if channel is not None:
            seen["peak"] = channel.peak
        if not ran.ok:
            said = ran.error or "the leaf did not build"
            # A leaf at its limit ends either way, by which allocation met it:
            # the kernel's, which the system answers with a signal, or the
            # interpreter's, which raises. Both are told with the same numbers.
            out_of_memory = channel is not None and (channel.signalled or _OUT_OF_MEMORY in said)
            if out_of_memory and not ran.timed_out:
                seen["memory"] = True
                said += _memory_said(channel.peak, budget)
            return said, ran.timed_out
        try:
            if channel is not None:
                held = channel.solid()
                if held is not None:
                    try:
                        with room.lock:
                            data = _read_sealed(held, room.left)
                            room.left -= len(data)
                    finally:
                        os.close(held)
                    return data, False
            elif SOLID_FILE in os.listdir(out):
                held = hold(Path(out))
                try:
                    with room.lock:
                        data = read_file(held, SOLID_FILE, max(room.left, 0))
                        room.left -= len(data)
                    return data, False
                finally:
                    os.close(held)
        # The child could reach its own output, so what it left there may be
        # gone or unreadable: that fails this leaf, not the closure.
        except (StagingRefused, OSError) as refused:
            seen["room"] = True
            return f"its solid cannot be sent with the closure: {refused}", False
        if ran.part_count != 1:
            return f"a leaf leaves exactly one solid; this one left {ran.part_count}", False
        return (
            "a leaf leaves exactly one solid, within the caps on a build's files; "
            "this one left none it could keep",
            False,
        )
    finally:
        if channel is not None:
            channel.close()


def _memory_said(
    peak: int | None,
    budget: int | None,
    root: str = "/sys/fs/cgroup",
    own: str = "/proc/self/cgroup",
) -> str:
    """What is added to the report of a leaf a signal ended, of its memory: the most
    it held, what a leaf may take, and what this worker is given in all.

    A leaf past its own limit and one the system killed for the worker's end
    alike, and neither says which it was. So the numbers are said: whoever
    sizes the worker reads which of the two the leaf had reached. Nothing where
    its holder said no peak, as off Linux.
    """
    if peak is None:
        return ""
    said = f"; it had reached {peak // _MIB} MiB of memory"
    if budget is not None:
        said += f", where a leaf may take {budget // _MIB} MiB past the kernel it loads"
    caps = []
    at = where = _own_cgroup(root, own)
    while True:
        cap = _cgroup_value(os.path.join(at, "memory.max"))
        if isinstance(cap, int):
            caps.append(cap)
        above = os.path.dirname(at)
        if os.path.normpath(at) == os.path.normpath(root) or above == at or not where:
            break
        at = above
    if caps:
        said += f" and this worker is given {min(caps) // _MIB} MiB in all"
    return said


_MIB = 1024 * 1024

#: What a leaf's report holds where the interpreter could not allocate.
_OUT_OF_MEMORY = "MemoryError"

#: Whether a build's child runs held by :mod:`cadless._held`, which stops all it
#: starts: Linux's, where a process can hold what its descendants orphan.
_HOLDS = sys.platform == "linux"

#: How long past a build's clock the holder is given to end: its own clock ends
#: the build, stopping what it started takes up to the reaper's grace, and the
#: rest is for its own start and the child's kill on a loaded host. Past this
#: the holder is taken to be stuck and is killed, which is what a clock of the
#: child's own would do to the child.
_HELD_SLACK_SECS = reaper.GRACE + 20.0


def _run_child(
    args: list[str],
    *,
    wall: float,
    check: CheckRequest | None,
    kinds,
    tmp: str,
    config: Settings | None = None,
    memory_limited: bool = False,
    leaf_memory: int | None = None,
    channel: _LeafChannel | None = None,
    module: str | None = None,
) -> ExecResult:
    """Run the child with ``args`` on the clock ``wall``, under the limits every run has.

    ``module`` names another module of the engine to run in the build child's
    place, one that runs no code and reports as :func:`_whole_read` reads: it
    is started with ``args`` and the clock, held and limited as the child is.

    The check request and the kinds asked for follow ``args`` wherever the
    child's mode reads them, and the request's file is written into ``tmp``.
    Where there is a ``config``, its caps on one file and on a run's files hold
    the child while it writes, rather than only once it has: what is checked
    after is already on the disk. ``memory_limited`` says the child holds itself
    to a memory limit, which changes what a signal that ended it says;
    ``leaf_memory``, the data a closure's leaf holds itself to past its kernel, is one.
    ``channel`` is a leaf's, which the child and its holder are handed.

    Where a holder runs the child, it sets the child's limits, so they are not
    set between this process's fork and the child's start, which Python
    documents as unsafe while other threads run, and a closure's leaves are run
    from threads. Off Linux, where there is no holder, they are still set so,
    as they were before leaves were built from threads; there only one runs at
    a time.
    """
    memory_limited = memory_limited or leaf_memory is not None
    cpu = _cpu_secs(wall)
    if module is None:
        cmd = child_command([*args, str(wall)], held_leaf=channel is not None)
    else:
        cmd = [sys.executable, "-m", module, *args, str(wall)]
    if check is not None:
        # A file rather than an argument: a request grows with the number of
        # parts, and how long one argument may be is the system's to set.
        # Named only where there is one, so the child is run as it always
        # was where nothing is asked.
        check_file = os.path.join(tmp, "check.json")
        with open(check_file, "w", encoding="utf-8") as fh:
            json.dump(asdict(check), fh)
        cmd.append(check_file)
    if kinds is not None:
        # After the request file's place, left empty where there is none. In
        # the argument itself: what was read is a few of the registry's
        # names, never as long as what a caller may have handed over.
        if check is None:
            cmd.append("")
        cmd.append(json.dumps(list(kinds)))
    file_bytes = None if config is None else file_size_limit(config.worker_file_max_bytes)
    env = child_environment(
        None if config is None else config.worker_run_max_bytes, leaf_memory=leaf_memory
    )
    preexec = None
    timeout = wall
    if _HOLDS:
        # Run through a process that holds what the build starts and keeps its
        # clock, since a kill from here would end that process and leave what
        # the build detached running. This clock is only for one that cannot.
        cmd = [sys.executable, "-m", "cadless._held", str(wall), *cmd]
        timeout = wall + _HELD_SLACK_SECS
        transport = {_held.LIMITS: f"{cpu},{'' if file_bytes is None else file_bytes}"}
        if channel is not None:
            transport.update(channel.environment())
        env = with_transport(env, transport)
    elif os.name == "posix":
        preexec = _limit_resources(cpu, file_bytes)
    ran_out = ExecResult(
        ok=False, timed_out=True, error=f"execution exceeded {wall:g}s wall-clock limit"
    )
    try:
        proc = _ran(cmd, env=env, timeout=timeout, preexec=preexec, channel=channel)
    except subprocess.TimeoutExpired:
        return ran_out
    if _HOLDS and proc.returncode == _held.RAN_OUT:
        return ran_out
    if _HOLDS and proc.returncode in (_held.SHORT, _held.UNHELD):
        # Its reason goes to the log alone: it can name this host's paths.
        logger.warning("a build's holder ended with %d: %s", proc.returncode, proc.stderr[-500:])
        if proc.returncode == _held.UNHELD:
            # Nothing was started, and no script could change that.
            return ExecResult(
                ok=False,
                unavailable=True,
                error="a build could not be started under its holder on this host",
            )
        return ExecResult(
            ok=False, error="what the build started could not all be held to it and stopped"
        )

    # A leaf's result is the one on its socket: its stdout is a pipe another
    # process could have opened before the leaf was undumpable.
    payload = channel.result() if channel is not None else _parse_payload(proc.stdout)
    if channel is not None:
        channel.signalled = proc.returncode < 0
    ended = (
        ended_on_signal(proc.returncode, memory_limited=memory_limited)
        if proc.returncode < 0
        else None
    )
    if payload is None:
        if ended is not None:
            return ExecResult(ok=False, error=ended[0], timed_out=ended[1])
        stderr = (proc.stderr or "").strip()
        if stderr:
            # The person is told which file it names; the server's log, where.
            logger.warning("a build's process ended before it reported: %r", stderr[-TOLD_MOST:])
        return ExecResult(ok=False, error=_last_words(stderr) or "no result emitted")
    if payload.get("ok") is True and proc.returncode != 0:
        # The child exits 0 after reporting a success. One that did not end
        # cleanly after its line is no success, whatever the line says.
        if ended is None:
            said = f"the build's process ended with code {proc.returncode} after reporting success"
        else:
            said = f"the build's process reported success, then ended: {ended[0]}"
        return ExecResult(ok=False, error=said, timed_out=ended is not None and ended[1])
    if module is not None:
        return _whole_read(payload)
    return _read_result(payload, _repair_context_from_payload(payload))


def _ran(
    cmd: list[str],
    *,
    env: dict[str, str],
    timeout: float,
    preexec: Callable[[], None] | None,
    channel: _LeafChannel | None,
) -> subprocess.CompletedProcess:
    """Run ``cmd`` to its end on ``timeout``, its output read as text.

    A leaf's ``channel`` is told the process started, the holder whose messages
    on it are believed; its run ends when the holder does, and only the last of
    its output is read. Raises ``subprocess.TimeoutExpired`` past ``timeout``,
    the process killed and its output unread.
    """
    # The kernel's own C code writes to these pipes too, past Python's
    # encoding, so a byte that is not UTF-8 is replaced rather than raised.
    text = {"encoding": "utf-8", "errors": "replace"}
    if channel is None:
        return subprocess.run(
            cmd,
            capture_output=True,
            timeout=timeout,
            preexec_fn=preexec,  # noqa: PLW1509 - intentional resource limiting
            env=env,
            **text,
        )
    # Files with no name rather than pipes: a pipe is read to its end, which
    # whatever else holds it -- what the build left, or a sibling that opened it
    # before the leaf was undumpable -- can put off as long as it likes, and
    # the result the leaf already sent would be dropped at the clock. A file is
    # read once the holder has ended, whoever else still holds it.
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        with subprocess.Popen(
            cmd, stdout=out, stderr=err, env=env, pass_fds=channel.passed()
        ) as proc:
            channel.started(proc.pid)
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                raise
        stdout, stderr = (_tail(held).decode(**text) for held in (out, err))
    return subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)


#: The most of a leaf's stdout or stderr read: what is said of it is its last words.
_TAIL_MOST = 64 * 1024


def _tail(held) -> bytes:
    """The last :data:`_TAIL_MOST` bytes written to the file ``held``."""
    size = os.fstat(held.fileno()).st_size
    return os.pread(held.fileno(), min(size, _TAIL_MOST), max(0, size - _TAIL_MOST))


def _read_asked(check, kinds):
    """The check request and export kinds as read, or the refusal of one that cannot be used.

    Read before anything is started, the same way on every path, so a request
    no worker could use fails the run rather than the run failing on it.
    """
    if check is not None:
        if isinstance(check, CheckRequest):
            # Its fields as they are, for the reader to refuse or take: copied
            # deeply first, one holding what cannot be copied raised here instead.
            check = {field.name: getattr(check, field.name) for field in fields(check)}
        try:
            check = read_check_request(check)
        except ValueError as refused:
            return ExecResult(
                ok=False, error=f"the assembly check's request cannot be used: {refused}"
            )
    if kinds is not None:
        try:
            kinds = read_kinds(kinds)
        except ValueError as refused:
            return ExecResult(ok=False, error=f"the run's export kinds cannot be used: {refused}")
    return check, kinds


def _held_to_its_order(result: ExecResult, check: CheckRequest | None) -> ExecResult:
    """``result``, with an order that binds read as not established where nothing answers for it.

    A worker of a release that takes no request ignores one and searches. What
    it finds is then an order nobody declared, or parts called trapped by a
    search the caller did not ask for, and handed on as it came either would
    stand as the answer to a question that was never put. So a result that
    carries no record of a binding order -- none at all, or one saying the
    order did not bind -- keeps what it measured of the pairs and loses what it
    says of the order, with the reason in its place.
    """
    if check is None or check.order is None or not check.binds or not result.ok:
        return result
    measured = result.assembly
    unposed = _ruled_without_its_pose(measured, check)
    if (
        measured is not None
        and measured.declared is not None
        and measured.declared["binds"]
        and unposed is None
    ):
        return result
    measured = measured or AssemblyMeasurements()
    why = unposed or (
        "the declared order was not checked: the worker that ran the build takes no request"
    )
    unanswered = replace(
        measured,
        order=None,
        trapped=[],
        releases=[],
        freed_without_overlaps=None,
        declared=None,
        unchecked=[
            *measured.unchecked,
            f"{_ORDER_UNCHECKED_PREFIX} {why}",
        ],
    )
    return replace(result, assembly=unanswered)


def _ruled_without_its_pose(
    measured: AssemblyMeasurements | None, check: CheckRequest
) -> str | None:
    """Why a result does not answer for the poses ``check`` declared, or ``None`` where it does.

    A worker of a release that takes no poses rules every step with the parts
    as built. A part it finds in the way at a step with a pose says nothing of
    that pose, and neither does an order it confirms: a step blocked where the
    parts were to stand would pass. So where poses were sent, a part blocked at
    a step that has one, and an order confirmed, stand only on a record saying
    it was ruled at them.
    """
    declared = measured.declared if measured is not None else None
    if declared is None or declared.get("posed") is True:
        return None
    poses = check.poses or []
    outcome = declared.get("outcome")
    if outcome == "confirmed" and any(poses):
        at = "at the poses declared for it"
    elif outcome == "blocked" and declared["part"] < len(poses) and poses[declared["part"]]:
        at = f"at the pose declared for part {declared['part'] + 1}"
    else:
        return None
    return f"the declared order was not checked {at}: the worker that ran the build takes no poses"


#: The statuses a gateway in front of the worker answers with when the worker
#: itself gave no answer -- or, for 503, that the worker refused before the build
#: started. Any other error status came from a worker that took the build, which
#: may have run and failed for the script's own reasons.
_NO_ANSWER_STATUSES = frozenset({502, 503, 504})

#: The routes a worker of an earlier release does not have. Asked of one, it
#: answers that it has no such route, which says nothing of the job: there is
#: no worker here to do it. Every worker has ``/run``, so a build is not one.
_LATER_ROUTES = frozenset({"/measure", "/items", "/leaves", "/measures", "/whole"})

#: How the answer opens where the worker has no such route.
_EARLIER_RELEASE = "the worker is of a release that cannot do this"


def of_an_earlier_release(result: ExecResult) -> bool:
    """Whether ``result`` is what came of asking a worker for a route it does not have:
    a worker of a release from before the route, which no waiting changes."""
    return result.unavailable and (result.error or "").startswith(_EARLIER_RELEASE)


#: The routes whose requests carry solids, a measurement's and a closure's: the
#: worker reads no more of one than :func:`solids_request_cap`.
SOLIDS_ROUTES = frozenset({"/measure", "/items", "/leaves", "/measures", "/whole"})

#: The route a kit's whole STEP is written by, of the solids its request carries.
WHOLE_ROUTE = "/whole"


def solids_request_cap(cfg: Settings, route: str | None = None) -> int:
    """The most bytes of a request carrying solids the worker reads, and the api sends.

    ``route`` is the route asked: a whole's request (:data:`WHOLE_ROUTE`)
    carries every distinct solid of a kit, and is read to a cap of its own,
    ``worker_whole_max_bytes``; every other to a measurement's.

    The cap's solid bytes in base64, a third larger, and a kilobyte a part, for
    as many parts as a build may have, for each part's names, groups, colour and
    placement and for the request's other fields. A kit of that many whose
    parts take more on average, written out, is refused, and so is one whose
    recipes or params take what its solids leave.
    """
    solids = cfg.worker_whole_max_bytes if route == WHOLE_ROUTE else cfg.worker_measure_max_bytes
    return solids * 4 // 3 + MAX_PARTS * 1024


class _Turn:
    """One wait for a slot: who waits, and how long it may hold the slot once it has it,
    where it is one of a kit's requests."""

    def __init__(self, lasting: float | None) -> None:
        self.given = threading.Event()
        self.lasting = lasting
        self.taker = threading.get_ident()


class _TurnSlots:
    """``size`` slots, each handed to whoever has waited longest.

    In the order they asked, where a plain semaphore hands a freed slot to
    whichever thread runs first: an import sends the worker request after
    request of leaves from one thread, and would take the slot back each time
    ahead of a build that had waited through the job before. In turn, a build
    waits behind at most the one job running when it asked, and behind those
    that asked before it.

    A kit's request says how long it may hold a slot (``lasting``). Any other
    build that finds such requests ahead of it, holding or waiting, has its
    wait lengthened by what they may still hold: its own clock is short, a
    leaf's is minutes, and without that every build sent while a leaf ran was
    refused as busy for as long as the import went on. So an import slows a
    build by the leaves ahead of it, one where one kit is rebuilt at a time,
    and never has it refused. A slot a kit's request took is given back by
    the thread that took it.
    """

    def __init__(self, size: int) -> None:
        self._free = size
        self._size = size
        self._lock = threading.Lock()
        self._waiting: deque[_Turn] = deque()
        #: When each kit's request holding a slot must have given it back, by its thread.
        self._lasting: dict[int, float] = {}

    def acquire(self, timeout: float | None = None) -> bool:
        """Take a slot, waiting up to ``timeout`` seconds for a turn; whether one was taken."""
        return self.take(timeout) is not None

    def take(self, timeout: float | None = None, *, lasting: float | None = None) -> float | None:
        """Take a slot, waiting for a turn up to ``timeout`` seconds and, for any but a
        kit's request, as long again as the kit's requests ahead may hold one.

        The seconds the wait was lengthened by, 0.0 where by none; ``None``
        where no slot was taken in time. ``lasting``, given, says this is a
        kit's request, and the most seconds it holds the slot.
        """
        with self._lock:
            # None is free while anyone waits: a slot given back goes to them.
            if self._free > 0:
                self._free -= 1
                if lasting is not None:
                    self._lasting[threading.get_ident()] = time.monotonic() + lasting
                return 0.0
            turn = _Turn(lasting)
            behind = 0.0 if lasting is not None else self._ahead()
            self._waiting.append(turn)
        if turn.given.wait(None if timeout is None else timeout + behind):
            return behind
        with self._lock:
            # Handed the slot between the wait ending and the lock: it is taken.
            if turn.given.is_set():
                return behind
            self._waiting.remove(turn)
            return None

    def _ahead(self) -> float:
        """The seconds the kit's requests holding or awaiting a slot may still hold one."""
        now = time.monotonic()
        held = sum(max(until - now, 0.0) for until in self._lasting.values())
        return held + sum(turn.lasting for turn in self._waiting if turn.lasting is not None)

    def release(self) -> None:
        """Give a slot back: to the one who has waited longest, or to no one yet."""
        with self._lock:
            self._lasting.pop(threading.get_ident(), None)
            if self._waiting:
                turn = self._waiting.popleft()
                if turn.lasting is not None:
                    self._lasting[turn.taker] = time.monotonic() + turn.lasting
                turn.given.set()
                return
            if self._free >= self._size:
                raise ValueError("a slot given back that was not taken")
            self._free += 1


#: One gate per cap, shared by every build in this process, so the cap holds
#: across threads, turns and requests rather than per settings snapshot.
_SLOTS: dict[int, _TurnSlots] = {}
_SLOTS_LOCK = threading.Lock()


def _slots(size: int) -> _TurnSlots:
    with _SLOTS_LOCK:
        gate = _SLOTS.get(size)
        if gate is None:
            gate = _SLOTS[size] = _TurnSlots(size)
        return gate


def _asked_of(body: dict, check: CheckRequest | None, kinds: tuple[str, ...] | None) -> dict:
    """``body`` with the check request and export kinds added, each only where one was asked.

    So a worker is sent what it always was where nothing is.
    """
    if check is not None:
        body = {**body, "check": asdict(check)}
    if kinds is not None:
        body = {**body, "kinds": list(kinds)}
    return body


def _delegate(
    route: str,
    body: dict,
    export_dir: str | int | None,
    cfg: Settings,
    wall: float,
    *,
    kit: bool = False,
    taken: Callable[[ExecResult, Path], ExecResult] | None = None,
) -> ExecResult:
    """Hand the job at ``route`` to the worker once one of its slots is free, and the worker with it.

    ``taken``, given, takes what the worker wrote out of the request's staging
    directory in place of the one taking a build's files into ``export_dir``,
    for a request whose files are several directories'.

    The wait is taken here, before the request is made, so time spent waiting
    never counts against how long the request may take. It lasts at most the
    build's own clock: every caller has one, while not every caller has a turn
    whose budget could bound it instead. A worker that answers it is running
    another build is asked again within that same wait, since a worker runs one
    build at a time whatever the cap here says.

    ``kit`` marks one of a kit's requests, which holds its slot for up to
    :func:`_kit_holds`. A build that is not one, and finds such a request
    ahead of it, waits that much longer than its own clock: for the request
    to end, and then its turn comes before the kit's next request, which asks
    after it. So a build sent during an import is slowed by one of its
    requests and not refused for it.

    A request to a route in :data:`SOLIDS_ROUTES` already larger than the
    worker reads, before its directory and clock are added, is refused without
    waiting: it would be refused however long it waited, and a wait that ran
    out would read as a busy worker.
    """
    if route in SOLIDS_ROUTES:
        refused = _too_large(len(_request(body, None, wall)), cfg, route)
        if refused is not None:
            return refused
    arrived = time.monotonic()
    # Named only where there is one: a build's own files are taken as they always were.
    taking = {} if taken is None else {"taken": taken}
    # A socket names one worker, which runs one build at a time: a second request
    # sent while one runs could only be answered by something a build left at
    # the socket's path, so over a socket the cap is one whatever is set. For
    # the same reason a build that brought nothing back holds it a moment
    # longer (``_settle``).
    size = 1 if cfg.worker_url.startswith(_SOCKET) else cfg.worker_max_builds
    if size <= 0:
        return _run_remote(route, body, export_dir, cfg, wall, waits_until=arrived + wall, **taking)
    gate = _slots(size)
    behind = gate.take(wall, lasting=_kit_holds(wall) if kit else None)
    if behind is None:
        waited = time.monotonic() - arrived
        return ExecResult(
            ok=False,
            unavailable=True,
            busy=True,
            error=f"every build slot stayed busy for {waited:.3g}s, so this build never started",
        )
    try:
        return _run_remote(
            route, body, export_dir, cfg, wall, waits_until=arrived + wall + behind, **taking
        )
    finally:
        gate.release()


def _kit_holds(wall: float) -> float:
    """The most seconds one of a kit's requests on the clock ``wall`` holds its slot.

    Its clock on the worker and the grace its answer is given; before that, as
    long as its clock again where the worker was busy with a build another
    process sent, which is asked again until then; and the moment a slot is
    held after a build that brought nothing back.
    """
    return 2 * wall + _REPLY_GRACE_SECS + _SETTLE_SECS


#: How long a build waits before asking a busy worker again.
_BUSY_POLL_SECS = 1.0


class _Busy(Exception):
    """The worker is running another build, and asked to be sent this one again."""


def _run_remote(
    route: str,
    body: dict,
    export_dir: str | int | None,
    cfg: Settings,
    wall: float,
    *,
    waits_until: float,
    taken: Callable[[ExecResult, Path], ExecResult] | None = None,
) -> ExecResult:
    """Send ``body`` to the worker's ``route`` and take back what it wrote.

    The worker never sees ``export_dir``. Where files are asked for, the build is
    given a fresh directory of its own in staging, the one part of storage api
    and worker share; once the worker answers, its files are taken out of it once
    into ``export_dir`` and the paths it reported are moved onto that copy. A
    path it reported that was not taken is dropped, so nothing after this reads
    staging, or anything a reply names. ``wall`` is the clock the job runs on
    there, sent so the worker keeps the api's choice. A worker busy with another
    job is asked again until ``waits_until``; it refused before touching the
    directory, so the same one is sent each time.

    A request to a route in :data:`SOLIDS_ROUTES` larger than the worker reads
    of one, :func:`solids_request_cap`, is refused with nothing sent: sent, the
    worker would cut it off unread, which reads as no worker at all. Measured
    here as it is sent, this is what refuses one that only its directory and
    clock take past the cap.
    """
    run_dir, real = None, None
    # A descriptor asks for files whatever its number; a path, where it names one.
    if isinstance(export_dir, int) or export_dir:
        if not isinstance(export_dir, int):
            # Resolved before the worker is asked, as run_code resolves it before
            # its child runs: a caller may name the directory through a link,
            # and one put in its place after this is then met, and refused.
            # A held directory's name is not resolved: it is taken as the
            # directory held, which is already what no link can redirect.
            held = is_named(export_dir)
            real = Path(export_dir) if held else Path(os.path.realpath(export_dir))
        try:
            run_dir = open_run(cfg.worker_staging_root)
        except OSError as exc:
            return ExecResult(
                ok=False, unavailable=True, error=f"no staging directory could be made: {exc}"
            )
    try:
        payload = _request(body, run_dir, wall)
        refused = _too_large(len(payload), cfg, route) if route in SOLIDS_ROUTES else None
        if refused is not None:
            return refused
        while True:
            try:
                result, answered = _ask_the_worker(route, payload, cfg, wall)
                break
            except _Busy:
                left = waits_until - time.monotonic()
                if left <= 0:
                    return ExecResult(
                        ok=False,
                        unavailable=True,
                        busy=True,
                        error=(
                            f"the worker was still running another build after {wall:g}s, "
                            "so this build never started"
                        ),
                    )
                time.sleep(min(_BUSY_POLL_SECS, left))
        # Taken only from a worker that answered with a result: it has stopped
        # everything the build started before answering, so nothing is writing
        # staging while it is read. Without an answer the build may still be
        # running, and what it left is not read at all.
        if not answered:
            _settle(cfg)
            return result
        if taken is not None:
            return taken(result, run_dir)
        return _taken(result, run_dir, export_dir, cfg, real)
    finally:
        if run_dir is not None:
            remove_run(run_dir)


#: How long the slot over a socket stays held after a build that brought no
#: result back. A worker that could not stop what a build started exits without
#: answering, and its container ends what was left a moment later; until it
#: does, what was left can hold the socket's path and answer the next build in
#: the worker's place. Held this long, the next build finds the container gone.
_SETTLE_SECS = 1.0


def _settle(cfg: Settings) -> None:
    """Hold the slot a moment after a build over a socket brought nothing back."""
    if cfg.worker_url.startswith(_SOCKET):
        time.sleep(_SETTLE_SECS)


def _said(refusal, deadline: float) -> str:
    """What a worker's refusal says of itself, as the end of a sentence, or nothing."""
    try:
        detail = json.loads(_read_bounded(refusal, deadline, _SAID_MAX_BYTES).decode()).get(
            "detail"
        )
    except (OSError, ValueError, AttributeError, RecursionError, _ReplyRefused):
        return ""  # a gateway's page, or no body: nothing of the worker's to repeat
    return f" ({detail})" if isinstance(detail, str) else ""


#: How a worker address names a Unix socket rather than a host: ``unix:`` and
#: the socket's path.
_SOCKET = "unix:"


def _shut(sock: socket.socket) -> None:
    """End every read still waiting on ``sock``."""
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass  # already closed: nothing is waiting on it


class _SocketConnection(http.client.HTTPConnection):
    """An HTTP connection made over a Unix socket rather than to a host and port.

    Shut at ``deadline``. Each read waits at most the timeout, and anything at
    the socket's path can answer: one that sends a byte just inside it, the
    status line and headers included, would otherwise hold the exchange, and
    the build's one slot, for as long as it kept sending.
    """

    def __init__(self, host: str, *, path: str, deadline: float, cutoffs: list, **kwargs) -> None:
        super().__init__(host, **kwargs)
        self._path = path
        self._deadline = deadline
        self._cutoffs = cutoffs

    def connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            if self.timeout is not socket._GLOBAL_DEFAULT_TIMEOUT:
                sock.settimeout(self.timeout)
            sock.connect(self._path)
        except OSError:
            sock.close()
            raise
        self.sock = sock
        cutoff = threading.Timer(max(0.0, self._deadline - time.monotonic()), _shut, (sock,))
        cutoff.daemon = True
        cutoff.start()
        self._cutoffs.append(cutoff)


class _SocketHandler(urllib.request.HTTPHandler):
    """Sends every ``http`` request over one Unix socket, whatever host it names."""

    def __init__(self, path: str, deadline: float, cutoffs: list) -> None:
        super().__init__()
        self._path = path
        self._deadline = deadline
        self._cutoffs = cutoffs

    def http_open(self, req):
        return self.do_open(
            _SocketConnection, req, path=self._path, deadline=self._deadline, cutoffs=self._cutoffs
        )


def _send(
    req: urllib.request.Request,
    cfg: Settings,
    timeout: float,
    deadline: float,
    cutoffs: list,
):
    """Send ``req`` to the worker at the configured address, over its socket where it names one.

    Over a socket the request goes there and nowhere else. No proxy named in
    the environment is consulted: it would rewrite the request into the form a
    proxy takes, which the worker does not route, and the build would be
    reported as failed. No redirect an answer names is followed, since anything
    at the socket's path can answer and the api has a network where the worker
    has none; an answer that redirects is reported as the worker failing. The
    exchange there ends at ``deadline`` however the answer arrives, by a timer
    added to ``cutoffs`` for the caller to cancel once it has read what it reads.
    """
    if not cfg.worker_url.startswith(_SOCKET):
        return urllib.request.urlopen(req, timeout=timeout)
    opener = urllib.request.OpenerDirector()
    for handler in (
        _SocketHandler(cfg.worker_url.removeprefix(_SOCKET), deadline, cutoffs),
        urllib.request.HTTPDefaultErrorHandler(),
        urllib.request.HTTPErrorProcessor(),
    ):
        opener.add_handler(handler)
    return opener.open(req, timeout=timeout)


#: The most of a result taken from a worker. Room for the pairwise lists of an
#: assembly at the most parts the engine keeps; a result past it -- one carrying
#: a script's own enormous error, say -- is reported unavailable rather than
#: repaired. Parsed, a reply can take many times its size, so the cap is held
#: well below what the api can spare.
_REPLY_MAX_BYTES = 16 * 1024 * 1024

#: The most of a refusal's body read for what the worker said of it.
_SAID_MAX_BYTES = 64 * 1024

#: How long past the build's own clock the api waits for the worker's answer:
#: the worker's start, its measuring and the reply's way back.
_REPLY_GRACE_SECS = 15.0


class _ReplyRefused(Exception):
    """A worker's reply that is too long, or too slow, to be read."""


_PAST_THE_CLOCK = "the worker's reply was still arriving past the build's clock"


def _read_bounded(resp, deadline: float, most: int) -> bytes:
    """A reply's body, read only up to ``most`` bytes and the build's deadline.

    Each read waits at most the request's timeout, so a reply trickled a little
    at a time would otherwise hold the build for as long as it kept trickling.
    """
    chunks, size = [], 0
    while chunk := resp.read1(1 << 16):
        size += len(chunk)
        if size > most:
            raise _ReplyRefused(f"the worker's reply ran past {most} bytes")
        if time.monotonic() > deadline:
            raise _ReplyRefused(_PAST_THE_CLOCK)
        chunks.append(chunk)
    return b"".join(chunks)


def _too_large(size: int, cfg: Settings, route: str | None = None) -> ExecResult | None:
    """The refusal of a request carrying solids of ``size`` bytes to ``route``, or ``None``
    where the worker reads it."""
    cap = solids_request_cap(cfg, route)
    if size <= cap:
        return None
    return ExecResult(
        ok=False, error=f"the request is {size} bytes, past the {cap} the worker reads"
    )


def _request(body: dict, run_dir: Path | None, wall: float) -> bytes:
    """``body`` as the worker is sent it: with the build's directory and clock, as JSON."""
    body = {
        **body,
        "export_dir": str(run_dir) if run_dir is not None else None,
        "timeout": wall,
    }
    return json.dumps(body).encode()


def _ask_the_worker(
    route: str, payload: bytes, cfg: Settings, wall: float
) -> tuple[ExecResult, bool]:
    """The worker's result for the build sent as ``payload``, and whether it answered with one."""
    deadline = time.monotonic() + wall + _REPLY_GRACE_SECS
    # Over a socket the host is a placeholder the request needs, never looked up.
    base = "http://worker" if cfg.worker_url.startswith(_SOCKET) else cfg.worker_url.rstrip("/")
    req = urllib.request.Request(
        base + route,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    cutoffs: list[threading.Timer] = []
    try:
        return _exchanged(req, route, cfg, wall, deadline, cutoffs)
    finally:
        for cutoff in cutoffs:
            cutoff.cancel()


def _exchanged(
    req: urllib.request.Request,
    route: str,
    cfg: Settings,
    wall: float,
    deadline: float,
    cutoffs: list[threading.Timer],
) -> tuple[ExecResult, bool]:
    """Send ``req`` for ``route`` and read the worker's answer, refusal or silence into a result.

    The route as asked rather than read off the request's address, which a
    worker reached under a path of its own begins with that path.
    """
    try:
        with _send(req, cfg, wall + _REPLY_GRACE_SECS, deadline, cutoffs) as resp:
            data = json.loads(_read_bounded(resp, deadline, _REPLY_MAX_BYTES).decode())
    except _ReplyRefused as exc:
        return ExecResult(ok=False, unavailable=True, error=str(exc)), False
    except urllib.error.HTTPError as exc:
        # Only a busy answer -- a 503 with Retry-After -- asks to be sent again;
        # any other 503, a stopped worker's or a refused directory's, is final.
        if exc.code == 503 and (exc.headers or {}).get("Retry-After") is not None:
            raise _Busy from None
        if exc.code in _NO_ANSWER_STATUSES:
            return (
                ExecResult(
                    ok=False,
                    unavailable=True,
                    error=f"the worker gave no answer: {exc}{_said(exc, deadline)}",
                ),
                False,
            )
        if exc.code == 404 and route in _LATER_ROUTES:
            return (
                ExecResult(
                    ok=False,
                    unavailable=True,
                    error=f"{_EARLIER_RELEASE}: {exc}",
                ),
                False,
            )
        return ExecResult(ok=False, error=f"the worker failed: {exc}"), False
    except Exception as exc:  # noqa: BLE001 - network/worker failure
        if time.monotonic() > deadline:
            # Cut at the deadline before a whole answer came.
            return ExecResult(ok=False, unavailable=True, error=_PAST_THE_CLOCK), False
        return ExecResult(ok=False, unavailable=True, error=f"worker unreachable: {exc}"), False
    if not isinstance(data, dict):
        return (
            ExecResult(ok=False, unavailable=True, error="the worker's reply is not a result"),
            False,
        )
    if route in ("/leaves", "/measures"):
        failed = data.get("ok") is not True
        return (
            ExecResult(
                ok=not failed,
                error=(_text(data.get("error")) or "unknown error") if failed else None,
                timed_out=data.get("timed_out") is True,
                solids=_leaves_reported(data.get("solids"), data.get("release"), again=True)
                if route == "/leaves"
                else None,
                measured=_records(data.get("measured")) if route == "/measures" else None,
            ),
            True,
        )
    if route == WHOLE_ROUTE:
        return _whole_read(data), True
    rc = data.get("repair_context")
    result = _read_result(
        data,
        _repair_context_from_payload(rc, "last_traceback") if isinstance(rc, dict) else None,
        leaves=route == "/items",
        levels=route == "/measure",
        toolchain=route == "/run",
    )
    return result, True


#: The fields of a result that name a file the build wrote. Read off the result
#: rather than listed, so a kind added to it is moved onto the copy or dropped
#: like the rest, never handed on naming staging.
_FILE_FIELDS = tuple(field.name for field in fields(ExecResult) if field.name.endswith("_path"))

#: The most files one build's run is taken with: every kind of every part the
#: engine keeps, the whole-assembly files, and every kind kept of each distinct
#: solid, of which there are no more than there are parts.
_MOST_FILES = MAX_PARTS * (len(PART_KINDS) + len(SOLID_KINDS)) + len(ASSEMBLY_FILES)


def _run_caps(cfg: Settings) -> dict[str, int]:
    """The caps a build's files are held to, one set for both ways a build runs."""
    return {
        "cap": cfg.worker_file_max_bytes,
        "max_files": _MOST_FILES,
        "max_bytes": cfg.worker_run_max_bytes,
    }


def _taken(
    result: ExecResult,
    run_dir: Path | None,
    export_dir: str | int | None,
    cfg: Settings,
    real: Path | None = None,
) -> ExecResult:
    """``result`` with the build's files taken out of staging and its paths moved onto them.

    A reported path is kept only where it names a file in the build's own staging
    directory that was taken; it then names the copy. Every other path is
    dropped, a run with no directory keeping none, since whatever it names was
    not copied and is not the api's to read. A build that failed has only a
    closure's leaves taken. Taken into a descriptor of a directory held open, a
    copy is named by its name alone: the descriptor is the directory's only name
    here that cannot have been swapped for another. Taken into a directory
    named, it goes into ``real``, where the name was resolved, and is named
    under the name as given, as the caller reads what it gave against it.
    """
    if run_dir is None:
        return replace(result, **dict.fromkeys(_FILE_FIELDS))
    dest = export_dir if isinstance(export_dir, int) else (real or Path(export_dir))
    try:
        taken = take_run(
            run_dir,
            dest,
            **_run_caps(cfg),
            leaves_only=not result.ok,
            # A solid past this is one the store refuses to measure.
            solid_cap=cfg.worker_measure_max_bytes,
        )
    except StagingRefused as refused:
        return ExecResult(ok=False, error=f"the build's files were refused: {refused}")
    except OSError as exc:
        return ExecResult(
            ok=False,
            unavailable=True,
            error=f"the build's files could not be copied out of staging: {exc}",
        )

    def moved(reported: str | None) -> str | None:
        if reported is None:
            return None
        path = Path(reported)
        if path.parent != run_dir or path.name not in taken:
            return None
        return path.name if isinstance(dest, int) else str(Path(export_dir) / path.name)

    return replace(result, **{field: moved(getattr(result, field)) for field in _FILE_FIELDS})


def _parse_payload(stdout: str) -> dict | None:
    """The child's result line as an object, or ``None`` where there is none.

    Anything the parser raises on is none either: a child that went wrong, or a
    worker on another engine build, can send any line, and one nested past the
    parser's depth, or holding an integer past its length, raised out of the
    call rather than failing it.
    """
    for line in reversed(stdout.splitlines()):
        if line.startswith(SENTINEL):
            try:
                payload = json.loads(line[len(SENTINEL) :].strip())
            except (ValueError, RecursionError):
                return None
            return payload if isinstance(payload, dict) else None
    return None
