"""Turning an exported mesh into the G-code a printer will accept.

A printer does not read STL. Between the mesh this project exports and the job
the device runs sits a slicer, and this module is the whole of that step: find
the binary, run it over a file, and report what came back. What machine it is
being run for lives in :mod:`cadless.printer_profile`, and whether the model
fits that machine in :mod:`cadless.print_fit`, or for a model in parts in
:mod:`cadless.print_plate` -- all answered before anything here starts, and none
needs a subprocess.

The slicer is a separate process rather than a library, which is what keeps its
licence its own. It is expected to be on ``PATH`` -- the API image installs it,
so the ordinary Docker run needs nothing from the user. A checkout run outside
that image may not have it, and :attr:`SliceOutcome.missing` is that case
reported on its own rather than folded into a generic failure, because the
answer to it is an install rather than a retry.

**On the trust boundary.** The mesh handed to the slicer was produced by code
this project treats as untrusted -- a catalogue item can arrive from elsewhere
and is executable -- and the slicer is a large C++ mesh parser. It runs in the
API process's container rather than behind the execution sandbox, so the CPU
and file-size rlimits below and the caller's concurrency gate are what bound
it. That is a weaker boundary than the one generated code runs behind, and it
is recorded in ``docs/architecture.md`` rather than left implicit.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import selectors
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from cadless.binary_stl import FACETS_AT, facet_blocks, facet_count
from cadless.config import file_size_limit, settings
from cadless.held_files import create, held_dir
from cadless.plain_file import open_plain
from cadless.printer_profile import DEFAULT_PROFILE, BuildVolume, fmt
from cadless.server_paths import told
from cadless.worker import _cpu_secs, _limit_resources, ended_on_signal

#: Names the binary goes by. Debian ships ``prusa-slicer``; the upstream builds
#: and the macOS bundle use the capitalised form.
SLICER_NAMES = ("prusa-slicer", "PrusaSlicer", "prusa-slicer-console")

#: What to tell someone who has not got it. Named here so the API, the UI and
#: the tests all quote the same sentence.
INSTALL_HINT = (
    "No slicer was found. The Docker image ships one, so `make up` needs nothing "
    "extra; running the backend straight from a checkout needs PrusaSlicer on your "
    "PATH (Debian/Ubuntu: `apt install prusa-slicer`, macOS: "
    "`brew install --cask prusaslicer`)."
)

DEFAULT_TIMEOUT = 300.0

#: How much of the finished file to read back for the slicer's own summary.
#: Generous because the summary is not the last thing written -- see
#: :func:`read_stats`.
STATS_TAIL_BYTES = 512 * 1024

#: The block PrusaSlicer appends after its summary. Everything worth reading is
#: before it.
CONFIG_BLOCK = "prusaslicer_config = begin"

#: Written while slicing, renamed on success. A half-written file under the
#: final name would be indistinguishable from a finished one.
PART_SUFFIX = ".part"

#: What PrusaSlicer writes beside the path it is given, which here is the
#: part-file: the G-code, then the G-code its post-processing rewrites, which
#: replaces the first before that is renamed onto the path. A slicer stopped
#: part-way leaves either or both.
SLICER_TMP_SUFFIXES = (".tmp", ".tmp.postprocess")

#: Written beside a finished job, naming the profile it was sliced under.
#:
#: Beside rather than inside: these bytes are streamed to a printer, and the one
#: thing this file must not do is change what the printer receives.
PROFILE_SUFFIX = ".profile"


@dataclass(frozen=True)
class SliceOutcome:
    """What came of running the slicer.

    ``missing`` is separate from ``ok`` because the two failures want different
    answers from whoever is reading: a missing binary is installed, a rejected
    model is fixed.
    """

    ok: bool
    detail: str = ""
    gcode_path: str = ""
    missing: bool = False
    stats: dict[str, Any] = field(default_factory=dict)
    #: What the slicer said about the print while still producing one.
    #:
    #: It writes these on a *successful* run and exits zero, so nothing here used
    #: to read them. A table scaled to a tenth is thin legs under a floating top
    #: — the print most likely to come off the bed — and the slicer says so.
    #: That matters most when the tool is the one that proposed the scale.
    warning: str = ""


def find_slicer() -> str | None:
    """Return the slicer's path, or ``None`` when there is not one."""
    for name in SLICER_NAMES:
        found = shutil.which(name)
        if found:
            return found
    return None


def build_command(
    binary: str,
    mesh_path: str,
    out_path: str,
    profile: dict[str, str],
    *,
    fit_to: BuildVolume | None = None,
    rotate_degrees: float = 0.0,
    arrange: bool = True,
    center: tuple[float, float] | None = None,
) -> list[str]:
    """The argument vector, as a list so nothing goes through a shell.

    Kept separate from :func:`slice_mesh` so a test can assert on what would be
    run without running it, and so the profile is visible as data rather than
    buried in a call.

    ``fit_to`` shrinks the model until it fits the volume given. The slicer does
    that arithmetic against the **mesh**, which is always millimetres, rather
    than against the bounding box the version records — so the shrinking itself
    is unit-correct once it is asked for. What asks for it is
    :func:`too_big_for`'s bounding-box check, so a model whose box was filed in
    another unit than the millimetre is never offered this either.

    ``rotate_degrees`` turns it about Z, only ever :data:`QUARTER_TURN`, for a
    model that fits turned and not as it stands or one whose offered size assumes
    that orientation.

    **The order of the two is load-bearing.** ``--rotate`` is emitted first, and
    PrusaSlicer applies the transforms in that order, so a model turned and then
    fitted comes out at a different size than one fitted and then turned.
    :func:`scale_offer` promises the first of those, so reordering these two
    blocks would break the promise with every test still green.

    ``arrange=False`` keeps every object where the input file put it, for a
    plate whose layout was decided and checked before the slicer was asked.

    ``center`` puts the model's middle at that point of the bed. Left to arrange,
    the slicer can put a large model at the bed's corner, with its skirt off the
    bed, whatever the bed's size; otherwise the two place a model alike.
    """
    argv = [binary, "--export-gcode", "--output", out_path]
    for key, value in profile.items():
        argv += [f"--{key}", value]
    if rotate_degrees:
        argv += ["--rotate", fmt(rotate_degrees)]
    if fit_to is not None:
        argv += [
            "--scale-to-fit",
            f"{fmt(fit_to.width)},{fmt(fit_to.depth)},{fmt(fit_to.height)}",
        ]
    if not arrange:
        argv.append("--dont-arrange")
    if center is not None:
        argv += ["--center", f"{fmt(center[0])},{fmt(center[1])}"]
    argv.append(mesh_path)
    return argv


#: PrusaSlicer writes its own summary into the file as comments. Reading them
#: back beats re-deriving the numbers here.
_STAT_PATTERNS = {
    "estimated_time": re.compile(r"estimated printing time[^=]*=\s*(.+)"),
    "filament_grams": re.compile(r"filament used \[g\][^=]*=\s*([\d.]+)"),
    "filament_mm": re.compile(r"filament used \[mm\][^=]*=\s*([\d.]+)"),
}


def read_stats(gcode_path: str) -> dict[str, Any]:
    """Pull the slicer's own summary out of the finished file.

    Only the tail is read: a sliced model runs to tens of megabytes and nothing
    here needs it in memory. The window is large, and anything after the
    configuration block is dropped before searching, because the summary is
    **not** the last thing in the file -- PrusaSlicer appends a multi-kilobyte
    dump of every setting after it, and a window sized for "the last few lines"
    lands inside that dump and finds nothing.
    """
    stats: dict[str, Any] = {}
    try:
        size = os.path.getsize(gcode_path)
        with open(gcode_path, "rb") as handle:
            handle.seek(max(0, size - STATS_TAIL_BYTES))
            tail = handle.read().decode("utf-8", "replace")
    except OSError:
        return stats
    head, sep, _ = tail.partition(CONFIG_BLOCK)
    searchable = head if sep else tail
    for name, pattern in _STAT_PATTERNS.items():
        found = pattern.search(searchable)
        if found:
            stats[name] = found.group(1).strip()
    return stats


def profile_fingerprint(profile: Mapping[str, str]) -> str:
    """A stable short digest of the profile a job was sliced under.

    Exists because the profile stopped being a constant. While it was one, "the
    mesh has not changed" meant "this job was built for this printer"; now the
    user can correct their bed between slicing and sending, and the refusal this
    module produces tells them to do exactly that. Without a fingerprint the
    stale job goes to the machine, and its moves leave the bed.

    Sorted before hashing so the digest is a property of the values rather than
    of dict ordering.

    **What it does not cover**: the arithmetic that sizes a scaled model, and
    where a model is placed on the bed, are not part of the profile, so a job
    sliced under one answer stays servable after either is edited. That takes a
    source change rather than anything a user can do, so it is written down
    rather than guarded.
    """
    payload = json.dumps(dict(sorted(profile.items())), separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


#: Where the slicer's advice starts, and the shape of the progress lines that
#: surround it. Its own output interleaves the two. Matched without regard to
#: case because nothing promises which the slicer uses, and the prefix is
#: dropped from what is returned -- the reader wants the sentence, not the label.
_WARNING_START = re.compile(r"print warning:", re.IGNORECASE)

_PROGRESS_LINE = re.compile(r"^\s*\d+ =>")


def _advice_in(text: str) -> str:
    """Every warning block in one stream, joined, with the prefixes dropped.

    A block runs from ``print warning:`` to the next progress line, and there can
    be more than one -- the slicer says its piece, carries on slicing, and says
    another. Taking only the first dropped advice about a print that was made.

    **One limit, deliberately left.** Advice whose own text is shaped like a
    progress line (``100 => ...``) ends the block early. Nothing in the output
    distinguishes the two, so the alternative is reading progress lines to the
    reader as though they were advice, which is the worse of the two errors.
    """
    blocks: list[str] = []
    said: list[str] = []
    for raw in text.splitlines():
        found = _WARNING_START.search(raw)
        if found:
            if said:
                blocks.append(" ".join(said))
            said = []
            rest = raw[found.end() :].strip()
            if rest:
                said.append(rest)
            continue
        if not said:
            continue
        if _PROGRESS_LINE.match(raw):
            blocks.append(" ".join(said))
            said = []
            continue
        line = raw.strip()
        if line:
            said.append(line)
    if said:
        blocks.append(" ".join(said))
    return " ".join(blocks)


def _warning_from(done: subprocess.CompletedProcess) -> str:
    """The slicer's advice about a print it nonetheless produced.

    Its output interleaves progress lines with the warning block, so the last few
    lines -- which is what :func:`_what_it_said` takes -- are usually progress
    rather than the thing worth reading. This reads the blocks instead.

    **One stream at a time, and this is load-bearing.** Searching the two joined
    let a block that ran to the end of stdout continue straight into stderr,
    where this container's ``libGL`` and ``Gtk-Message`` noise lives -- and what
    comes back here is rendered to the reader verbatim. Whichever stream holds
    the advice, it also holds its end.
    """
    for stream in (done.stdout or "", done.stderr or ""):
        found = _advice_in(stream)
        if found:
            return told(found)
    return ""


def _what_it_said(done: subprocess.CompletedProcess) -> str:
    """The last few lines the slicer wrote, or ``""`` when it said nothing.

    One helper for both failure branches. They quote the same thing for the same
    reason -- the slicer is what knows why -- and two copies eight lines apart is
    one place for the next person to change and one to forget.
    """
    said = (done.stderr or done.stdout or "").strip().splitlines()
    return told(" ".join(line.strip() for line in said[-3:]))


#: How much of each of the slicer's streams is kept: its first and its last this
#: many bytes. What a reader is told is its last few lines, and its advice runs
#: from where it starts to a progress line; a slicer that writes more than twice
#: this has the middle dropped. What a stream costs the API is then about four
#: times this, the two ends and one read, however much the slicer writes.
KEEP_BYTES = 64 * 1024

#: How much one read of a stream takes from its pipe.
_READ_BYTES = 64 * 1024

#: How often the slicer is looked at while its streams are read. A program it
#: started can hold the streams open after it exits: its exit is what kills its
#: group, and the read ends when the streams close.
_LOOK_EVERY_SECS = 0.05

#: A whole terminal escape sequence: a control sequence such as a colour, begun
#: by ``ESC [`` or the one-character CSI, or an operating-system command such as
#: a window title, begun by ``ESC ]`` or OSC and ended by BEL or ST. Taken out
#: before the controls below, which would drop its escape and leave the rest as
#: text.
_ESCAPE = re.compile(
    r"(?:\x1b\[|\x9b)[0-?]*[ -/]*[@-~]|(?:\x1b\]|\x9d)[^\x07\x1b\x9c]*(?:\x07|\x1b\\|\x9c)"
)

#: Every line break but ``\n``, as ``str.splitlines`` reads them. Read as a
#: ``\n``, so the lines they part stay apart.
_LINE_BREAK = re.compile(r"\r\n|[\r\x0b\x0c\x1c-\x1e\x85\u2028\u2029]")

#: Control characters other than a newline and a tab, C1 controls among them,
#: and the characters that reorder text. What the slicer writes reaches a
#: person, and a NUL or a right-to-left override in it is never its sentence.
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]")


class _Kept:
    """The head and the tail of one stream, everything between them read and dropped."""

    def __init__(self) -> None:
        self.head = bytearray()
        self.tail = bytearray()
        self.dropped = False
        #: Whether the tail starts where a line does: the last byte dropped
        #: before it ended a line.
        self.at_line_start = False

    def take(self, chunk: bytes) -> None:
        room = KEEP_BYTES - len(self.head)
        if room > 0:
            self.head += chunk[:room]
            chunk = chunk[room:]
        self.tail += chunk
        over = len(self.tail) - KEEP_BYTES
        if over > 0:
            self.at_line_start = self.tail[over - 1] == ord("\n")
            del self.tail[:over]
            self.dropped = True

    def text(self) -> str:
        """What was kept, as text: bytes that are not UTF-8 replaced rather than
        raised, terminal escapes dropped, line breaks read as ``\\n`` and every
        other control character but a tab dropped.

        Where the middle was dropped, the head and the tail are decoded apart and
        put on lines of their own, so a character cut at either edge is not read
        as running on into the other. Unless the middle ended a line, the tail then
        starts after its first line end: what comes before it is what was left of
        a line cut in two, which a warning block still open at the end of the
        head would read on as advice. That is decided on the text as it is read,
        so where nothing but whitespace, line ends and escapes follows that line
        end, the tail is all the end of one long line, and is kept whole: that
        end is the slicer's last words. Where nothing was dropped, they are one
        stream and are decoded as one.
        """
        if not self.dropped:
            return _plain(self.head + self.tail)
        tail = _plain(self.tail)
        if not self.at_line_start:
            cut = tail.find("\n")
            if 0 <= cut < len(tail.rstrip()):
                tail = tail[cut + 1 :]
        return _plain(self.head) + "\n" + tail


def _plain(kept: bytes | bytearray) -> str:
    """``kept`` as text: see :meth:`_Kept.text`."""
    raw = bytes(kept).decode("utf-8", errors="replace")
    return _CONTROL.sub("", _LINE_BREAK.sub("\n", _ESCAPE.sub("", raw)))


class _NotStarted(Exception):
    """The slicer could not be started: the :class:`OSError` its start raised."""


#: The slicers running now, so that a server shutting down can end them: see
#: :func:`end_running`. Taken out under the lock before this process reaps a
#: slicer, so its group's ID is not signalled once it could be another's. Where
#: SIGCHLD is ignored the kernel reaps it unasked, while it may still be here;
#: nothing in the API ignores SIGCHLD.
_running: set[subprocess.Popen] = set()
_running_lock = threading.Lock()


def _end_group(proc: subprocess.Popen) -> None:
    """Kill every process left in the slicer's process group, the slicer among them.

    Nothing left to kill is not an error. Where the group holds only the slicer,
    exited and not yet reaped, Linux answers that with ``ESRCH`` and macOS with
    ``EPERM``; neither is a slice that failed.
    """
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(proc.pid, signal.SIGKILL)


def end_running() -> None:
    """Kill the process group of every slicer running now.

    A slicer runs in a worker thread, where an interrupt never arrives, and in a
    session of its own, which the terminal's SIGINT does not reach: without
    this, a server shutting down waited on each slice, up to its clock. Each
    slice so ended reads as a slicer that was killed.
    """
    with _running_lock:
        for proc in _running:
            if proc.returncode is None:
                _end_group(proc)


def _has_exited(proc: subprocess.Popen) -> bool:
    """Whether the slicer has exited, without reaping it.

    Left unreaped, its process ID cannot be handed to another process, so its
    group is still its own to kill. Where this Python cannot look without
    reaping, it is reaped, and its group killed by an ID that is then free.
    Where it is not this process's to ask after -- SIGCHLD ignored, so the
    kernel reaped it -- it has exited.
    """
    if not hasattr(os, "waitid"):
        # Under the lock, as every reaping is: see :data:`_running`.
        with _running_lock:
            return proc.poll() is not None
    try:
        return os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None
    except ChildProcessError:
        return True


def _run_bounded(
    argv: list[str], *, timeout: float, preexec_fn: Callable[[], None] | None
) -> subprocess.CompletedProcess:
    """Run the slicer and read back what it wrote, keeping only the head and the
    tail of each stream (see :data:`KEEP_BYTES`) as text (see :meth:`_Kept.text`).

    It was run with ``capture_output=True, text=True``, which held all of both
    streams, and raised on the first byte that was not UTF-8. The slicer is a
    native program fed an untrusted mesh, so what it writes is its own to
    choose: held whole, a flood of it took the API process's memory, and a byte
    that was not UTF-8 turned its refusal into a 500.

    It runs in a process group of its own, which is killed once it exits and on
    every way out of here: anything it started that still holds its streams is
    ended with it, rather than read for as long as it writes or left behind.
    Something it moved into a group of its own is not reached. Both streams are
    read in this thread, until the slicer has exited and they are closed, and
    on one clock: past ``timeout`` the group is killed, the slicer reaped and
    :class:`subprocess.TimeoutExpired` raised.

    While it runs it is one of :data:`_running`, for :func:`end_running` to
    end. Under uvicorn that runs at the lifespan's shutdown, which comes after
    the requests in flight, a slice among them, once the graceful-shutdown
    timeout the API is served with cancels them; a forced quit skips it, and a
    slicer then left running is bounded by its CPU limit alone.

    An :class:`OSError` from starting it is raised as :class:`_NotStarted`, so
    that only that one reads as a slicer that is not there; one from reading it
    back is raised as it comes. :class:`subprocess.SubprocessError` from
    starting it is raised as it comes.
    """
    deadline = time.monotonic() + timeout
    try:
        proc = subprocess.Popen(  # noqa: S603 - argv built by the caller; never a shell string
            argv,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            preexec_fn=preexec_fn,  # noqa: PLW1509 - intentional resource limiting
            start_new_session=True,
        )
    except OSError as exc:
        raise _NotStarted(str(exc)) from exc
    with _running_lock:
        _running.add(proc)
    out, err = _Kept(), _Kept()
    kept = {proc.stdout.fileno(): out, proc.stderr.fileno(): err}
    try:
        with selectors.DefaultSelector() as reading:
            for fd in kept:
                os.set_blocking(fd, False)
                reading.register(fd, selectors.EVENT_READ)
            exited = False
            while reading.get_map():
                left = deadline - time.monotonic()
                if left <= 0:
                    raise subprocess.TimeoutExpired(argv, timeout)
                for key, _ in reading.select(min(left, _LOOK_EVERY_SECS)):
                    try:
                        chunk = os.read(key.fd, _READ_BYTES)
                    except BlockingIOError:
                        continue
                    if chunk:
                        kept[key.fd].take(chunk)
                    else:
                        reading.unregister(key.fd)
                if not exited and _has_exited(proc):
                    # What it started goes with it; what they wrote is read
                    # until the streams close, which their ending closes.
                    exited = True
                    _end_group(proc)
        # Streams it closed before exiting end the read first: its exit is
        # still waited for on the clock, and its group killed, before it is
        # reaped and the group's ID let go.
        while not (exited or _has_exited(proc)):
            if time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired(argv, timeout)
            time.sleep(_LOOK_EVERY_SECS)
        _end_group(proc)
        _reap(proc)
    except BaseException:
        # Whatever the cleanup meets, the slicer is reaped and what was raised
        # here is what is raised.
        try:
            with contextlib.suppress(OSError):
                _end_group(proc)
        finally:
            _reap(proc)
        raise
    finally:
        proc.stdout.close()
        proc.stderr.close()
    return subprocess.CompletedProcess(argv, proc.returncode, out.text(), err.text())


def _reap(proc: subprocess.Popen) -> None:
    """Stop offering the slicer to :func:`end_running`, then reap it."""
    with _running_lock:
        _running.discard(proc)
    proc.wait()


def _discard(path: str) -> None:
    """Remove a file, ignoring the case where it does not exist."""
    with contextlib.suppress(OSError):
        os.unlink(path)


def _slicer_files(part_path: str) -> tuple[str, ...]:
    """The part-file and every file the slicer writes before renaming onto it."""
    return (part_path, *(part_path + suffix for suffix in SLICER_TMP_SUFFIXES))


def _centred(mesh_path: str, into: str) -> str | None:
    """A copy of a binary STL in ``into``, under its own name, with its footprint's
    middle moved to its file's origin, or ``None`` where it is not a binary STL
    this can read or the copy cannot be written.

    Turned, the slicer turns a model about its file's origin, and one lying far
    from it was printed away from the point it was centred on, or off the bed.
    Centred first, the turn leaves it in place. Only its footprint is moved: its
    height is the slicer's to set on the bed. The header, normals and attributes
    go unchanged, so the slicer reads the copy as it reads the file.

    The mesh is a build's, so it is read twice, a block of facets at a time, once
    for its footprint and once to write the copy, rather than held whole: this
    runs in the API process, whose memory every request shares.
    """
    copy = os.path.join(into, os.path.basename(mesh_path))
    try:
        with open_plain(mesh_path) as given:
            opening = given.read(FACETS_AT)
            count = facet_count(opening, os.fstat(given.fileno()).st_size)
            if not count:
                return None
            low, high = np.full(2, np.inf), np.full(2, -np.inf)
            for block in facet_blocks(given, count):
                corners = block["corners"]
                if not np.isfinite(corners).all():
                    return None
                footprint = corners[..., :2].reshape(-1, 2)
                low = np.minimum(low, footprint.min(axis=0))
                high = np.maximum(high, footprint.max(axis=0))
            middle = (low + high) / 2
            given.seek(FACETS_AT)
            name = os.path.basename(copy)
            with held_dir(into) as held:
                made = create(held, name)
                try:
                    with made as written:
                        written.write(opening)
                        for block in facet_blocks(given, count):
                            # Every corner is moved by the one middle, so a
                            # corner two facets share stays one point; in double
                            # precision, so it is rounded to single only once.
                            corners = block["corners"].astype(np.float64)
                            corners[..., :2] -= middle
                            block["corners"] = corners
                            written.write(block.tobytes())
                except BaseException:
                    # Taken back through the directory held, never by its path,
                    # which a link put in the directory's place would follow.
                    with contextlib.suppress(FileNotFoundError):
                        os.unlink(name, dir_fd=held)
                    raise
    except (OSError, ValueError):
        # ValueError: the mesh is not a plain file, or it ended before its
        # header's count while being read.
        return None
    return copy


def _discard_part(part_path: str) -> None:
    """Remove the part-file and what the slicer writes before renaming onto it."""
    for path in _slicer_files(part_path):
        _discard(path)


def _stopped_by_cap(done: subprocess.CompletedProcess, part_path: str, cap: int) -> bool:
    """Whether the file-size limit one byte past ``cap`` stopped the slicer.

    A program that does not ignore the limit's signal ends on it; one that
    does fails the write and exits, its file at the limit, past the cap.
    """
    if hasattr(signal, "SIGXFSZ") and done.returncode == -signal.SIGXFSZ:
        return True
    return any(
        os.path.exists(path) and os.path.getsize(path) > cap for path in _slicer_files(part_path)
    )


def _absolute(path: str) -> str:
    """``path`` joined to the working directory where it is relative, as it is."""
    return path if os.path.isabs(path) else os.path.join(os.getcwd(), path)


def sliced_under(gcode_path: str) -> str:
    """The fingerprint recorded beside a job, or ``""`` when there is none.

    Empty for a job sliced before this existed. The caller decides what that
    means -- refusing every job an older build left behind would turn an upgrade
    into a re-slice of everything, for a mismatch nobody has evidence of.
    """
    try:
        with open(gcode_path + PROFILE_SUFFIX) as handle:
            return handle.read().strip()
    except OSError:
        return ""


def slice_mesh(
    mesh_path: str,
    out_path: str,
    *,
    profile: dict[str, str] | None = None,
    fit_to: BuildVolume | None = None,
    rotate_degrees: float = 0.0,
    arrange: bool = True,
    center: tuple[float, float] | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    max_bytes: int | None = None,
) -> SliceOutcome:
    """Slice ``mesh_path`` into ``out_path``.

    Both are made absolute first, so a path the slicer echoes is one
    :func:`~cadless.server_paths.told` cuts: a data directory given relative to where the server
    started would otherwise reach the reader whole.

    Failure is returned rather than raised, matching the printer client: a
    handler should be able to report a model the slicer would not take without
    that becoming a 500.

    The slicer writes to a part-file that is renamed only once it has exited
    cleanly and left something behind. Without that, a timeout -- which kills
    the slicer part-way through writing -- leaves a truncated file under the
    final name, and the only thing standing between that and a printer is a
    caller checking whether the path exists.

    The G-code is held to ``max_bytes``, the setting's cap unless given, while
    the slicer writes it: the file-size limit it runs under is one byte past the
    cap, so a file of the cap's size is whole, and one the limit stopped is
    refused as past the cap, whichever way the slicer then ended.

    Turned, the model is given to the slicer as a copy centred in its file, made
    beside ``out_path`` and removed once the slicer has run: see :func:`_centred`.
    A mesh that is not a binary STL, or that no copy could be made of, is given
    as it is.
    """
    # Joined to where the server runs rather than resolved: `..` past a symlink
    # names a different file once it is folded away. Only a relative path asks
    # where that is, which fails once the directory was removed.
    mesh_path = _absolute(mesh_path)
    out_path = _absolute(out_path)
    cap = settings.slicer_max_bytes if max_bytes is None else max_bytes
    binary = find_slicer()
    if binary is None:
        return SliceOutcome(False, INSTALL_HINT, missing=True)
    try:
        open_plain(mesh_path).close()
    except FileNotFoundError:
        return SliceOutcome(False, "The model file to print is missing from disk.")
    except ValueError:
        # Never handed to the slicer: it would read through a link, and wait on
        # a pipe until ``timeout``.
        return SliceOutcome(False, "The model file to print is not a plain file.")
    except OSError:
        return SliceOutcome(False, "The model file to print could not be opened.")

    part_path = out_path + PART_SUFFIX
    _discard_part(part_path)
    turning: str | None = None
    given = mesh_path
    try:
        if rotate_degrees:
            # Where the centred copy goes; with nowhere to put it, the model is
            # given as it is.
            with contextlib.suppress(OSError):
                turning = tempfile.mkdtemp(dir=os.path.dirname(out_path))
            if turning is not None:
                given = _centred(mesh_path, turning) or mesh_path
        argv = build_command(
            binary,
            given,
            part_path,
            profile or DEFAULT_PROFILE,
            fit_to=fit_to,
            rotate_degrees=rotate_degrees,
            arrange=arrange,
            center=center,
        )
        done = _run_bounded(
            argv,
            timeout=timeout,
            # The mesh is untrusted input to a large C++ parser. The clock ends
            # it, and a CPU limit past what it can spend in that time backs the
            # clock; a file-size limit at the slicer's own cap stops it filling
            # the disk in the time it has.
            preexec_fn=_limit_resources(_cpu_secs(timeout), file_bytes=file_size_limit(cap)),
        )
    except subprocess.TimeoutExpired:
        _discard_part(part_path)
        return SliceOutcome(False, f"The slicer did not finish within {timeout:.0f}s.")
    except _NotStarted as exc:  # the binary vanished between the check and the run
        _discard_part(part_path)
        return SliceOutcome(
            False, f"The slicer could not be started: {told(str(exc))}", missing=True
        )
    except OSError as exc:
        # It started: what failed is reading it back, and no install answers that.
        _discard_part(part_path)
        return SliceOutcome(False, f"The slicer could not be run: {told(str(exc))}")
    except subprocess.SubprocessError as exc:
        # Its limits could not be set: a process already held to a lower hard
        # limit cannot raise it for the child.
        _discard_part(part_path)
        return SliceOutcome(
            False, f"The slicer could not be started under its limits: {told(str(exc))}"
        )
    finally:
        # The whole directory, so a copy cut short by any fault goes with it.
        if turning is not None:
            shutil.rmtree(turning, ignore_errors=True)

    if _stopped_by_cap(done, part_path, cap):
        _discard_part(part_path)
        return SliceOutcome(
            False,
            f"The slicer stopped: its G-code passed the {cap}-byte cap this deployment "
            "holds it to (CADLESS_SLICER_MAX_BYTES).",
        )
    if done.returncode != 0:
        _discard_part(part_path)
        if done.returncode < 0:
            # A slicer a signal ended did not refuse the model: it crashed, ran
            # into the CPU limit it runs under or was killed, and the model may
            # be fine.
            said, _ = ended_on_signal(done.returncode)
            words = _what_it_said(done)
            return SliceOutcome(
                False, f"The slicer stopped: {said}" + (f": {words}" if words else "")
            )
        # The slicer's own words are the useful part -- it is the thing that
        # knows the model is too tall or the mesh is not manifold.
        tail = _what_it_said(done) or f"exit code {done.returncode}"
        return SliceOutcome(False, f"The slicer refused this model: {tail}")

    if not os.path.exists(part_path) or os.path.getsize(part_path) == 0:
        _discard_part(part_path)
        # It exited zero and wrote nothing, which happens when every object is
        # outside the print volume -- and it says so on stderr before doing it.
        # Reading that only on the non-zero branch turned a precise explanation
        # into "wrote no G-code", which names nothing the reader can act on.
        tail = _what_it_said(done)
        if tail:
            return SliceOutcome(False, f"The slicer produced no G-code: {tail}")
        return SliceOutcome(False, "The slicer reported success but wrote no G-code.")

    try:
        os.replace(part_path, out_path)
    except OSError as exc:
        _discard_part(part_path)
        return SliceOutcome(False, f"The sliced file could not be put in place: {told(str(exc))}")

    # After the rename, never before: a fingerprint sitting beside a job that
    # does not exist would answer for the next one written under that name.
    _discard(out_path + PROFILE_SUFFIX)
    with contextlib.suppress(OSError):
        with open(out_path + PROFILE_SUFFIX, "w") as handle:
            handle.write(profile_fingerprint(profile or DEFAULT_PROFILE))

    return SliceOutcome(
        True,
        "",
        gcode_path=out_path,
        stats=read_stats(out_path),
        warning=_warning_from(done),
    )
