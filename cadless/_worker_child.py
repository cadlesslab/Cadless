"""Child process that executes one generated build123d script, or measures solids it is sent.

Invoked as a subprocess by :mod:`cadless.worker`. Reads a code file, runs it
through the gate and the restricted namespace of :mod:`cadless.script_runtime`,
computes a geometry summary, optionally exports artifacts, and prints a single
``__VTRESULT__ {json}`` line to stdout -- the only thing it writes there: run as
a program, it points everything else written to stdout at stderr. Kept
dependency-light, and side-effect free apart from the optional export — which
writes one file per solid for each kind asked, every kind unless the caller
names fewer, removing what an earlier build left of a kind in the same
directory before it writes that kind, and what it left of every kind it does
not write; plus, for a build of several parts, the whole as one GLB and one
STEP where those kinds are written, clearing an earlier build's pair by exact
name.

Given ``--measure`` first, it runs no script: it decodes the kit a file holds,
puts its parts together as their build had them, and puts that through the same
summary, measurement and export.

A closure's leaf is run as a build is, with :data:`LEAF_SOLID` naming a socket:
it is made undumpable as it starts, so no other process of its user can open
what it holds past that moment, and sends its result and its solid there, the
solid in a memory file it seals itself, rather than where another process
could reach them.

Run: python -m cadless._worker_child <code_file> [<export_dir>] [<export_scale>]
     [<check_assembly>] [<wall_secs>] [<check_file>] [<kinds>]
     python -m cadless._worker_child --measure <kit_file> [<export_dir>] [<scale>]
     <memory_bytes> [<levels>] [<wall_secs>] [<check_file>] [<kinds>]
"""

from __future__ import annotations

import contextlib
import copy
import functools
import json
import math
import os
import sys
import time
import traceback
from typing import TextIO

SENTINEL = "__VTRESULT__"

#: The first argument that runs the child as a measurement of solids it is sent.
MEASURE = "--measure"

#: Where the parent names the most this run's files may hold in all, in bytes.
RUN_BYTES = "CADLESS_CHILD_RUN_BYTES"

#: Where the parent names the data a closure's leaf may hold past its loaded
#: kernel, in bytes; unset for any other build.
LEAF_MEMORY = "CADLESS_CHILD_LEAF_MEMORY"

#: Where the parent names the socket a closure's leaf sends its solid on; unset
#: for any other build.
LEAF_SOLID = "CADLESS_CHILD_LEAF_SOLID"

#: The seals a solid sent on :data:`LEAF_SOLID` carries: nothing can change it.
SEALED = 0x0008 | 0x0004 | 0x0002  # F_SEAL_WRITE | F_SEAL_GROW | F_SEAL_SHRINK

#: ``PR_SET_DUMPABLE`` from ``<linux/prctl.h>``.
_PR_SET_DUMPABLE = 4

# The socket a leaf sends its solid on, once read from the environment.
_solid_socket: int | None = None

#: The module a build's child runs as.
CHILD_MODULE = "cadless._worker_child"

#: How a held leaf's child starts, before its own module is loaded: the
#: interpreter and the little this runs load first, so for the moment that
#: takes another process of its user can still open what it holds -- read its
#: sealed recipe, write on its output -- though not change its recipe, its
#: solid or the result it reports. It first asks the OOM killer to end it before
#: a process that asks less, which helps where a leaf is not hostile: one can
#: ask otherwise again, so it is no guarantee. It has to be asked first: once
#: undumpable, the process cannot ask it.
UNREACHABLE = (
    "import ctypes\n"
    "with open('/proc/self/oom_score_adj', 'w') as fh:\n    fh.write('1000')\n"
    "ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)\n"
)
LEAF_START = (
    UNREACHABLE
    + f"import runpy\nrunpy.run_module({CHILD_MODULE!r}, run_name='__main__', alter_sys=True)\n"
)

#: The largest scale parts are put together at: the most millimetres any
#: authoring unit is (``cadless.catalog.domains.MOST_MM_PER_UNIT``), written out
#: here since this child imports only what the runtime it is keyed by covers.
MOST_EXPORT_SCALE = 1000.0


#: Where the parent names the engine files a key can hold, as :func:`runtime_here`
#: works them out.
RUNTIME = "CADLESS_CHILD_RUNTIME"

# Where the result line goes: stdout, unless the program's entry point below has
# kept stdout for it alone.
_result_stream: TextIO | None = None

# When this process started: the parent's wall clock runs from about here, so
# the time left to it is measured from here too.
_STARTED = time.monotonic()

# Filename used when compiling the generated script; lets us pick its frames out
# of a traceback so we can anchor the error on a line of the user's code.
_GENERATED_FILE = "<generated>"


def _emit(payload: dict) -> None:
    """Write the child's result line where the parent reads it.

    A leaf also sends it on its socket, which is where its parent reads it: its
    stdout is a file another process could have opened and written on before
    the leaf was undumpable, and so says nothing the parent believes.
    """
    stream = _result_stream if _result_stream is not None else sys.stdout
    line = json.dumps(payload)
    stream.write(f"{SENTINEL} {line}\n")
    stream.flush()
    if _solid_socket is not None:
        import socket  # noqa: PLC0415 - only a leaf needs it

        try:
            with socket.socket(fileno=os.dup(_solid_socket)) as sock:
                sock.send(b"result " + _sent_result(payload, line).encode("utf-8"))
        except OSError as unsent:
            # The parent then finds no result, and fails the leaf for it.
            print(f"a leaf's result could not be sent: {unsent}", file=sys.stderr)


#: The most of a result a leaf sends on its socket: one message, well within
#: what a socket's send buffer lets one hold.
_SENT_MOST = 64 * 1024
#: The most of a failed leaf's error sent where its result is past
#: :data:`_SENT_MOST`: the parent keeps less of it than this.
_SENT_ERROR_MOST = 4000


def _sent_result(payload: dict, line: str) -> str:
    """``line``, the result ``payload`` written, as a leaf sends it on its socket.

    One past :data:`_SENT_MOST` would not be sent at all, and the leaf would be
    failed for sending none: a failure is sent as its error cut short instead,
    and anything else as a failure saying the result was too long to send.
    """
    if len(line) <= _SENT_MOST:
        return line
    error = payload.get("error") if payload.get("ok") is False else None
    if not isinstance(error, str):
        error = f"the leaf's result was {len(line)} characters, too long to send"
    return json.dumps({"ok": False, "error": error[:_SENT_ERROR_MOST]})


def _keep_stdout_for_the_result() -> TextIO:
    """Point fd 1 at stderr, and keep the real stdout for the result line alone.

    The kernel writes its messages to fd 1 itself, and a message can carry text
    a script chose. Left on stdout, such a line could stand where the parent
    reads the result -- or after it, from a finalizer run at exit.
    """
    sys.stdout.flush()
    result = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)
    return result


def _refusal_payload(reasons: list[str]) -> dict:
    """A refused script, reported as the pipeline reports its own refusals."""
    text = "; ".join(reasons)
    return {
        "ok": False,
        "error": f"validation: {text}",
        "error_type": "ValidationError",
        "message": text,
    }


def _not_a_shape_payload(result) -> dict:
    """A ``result`` the child will not measure, reported so a repair can fix it.

    A builder assigned in place of what it built is the usual way to get here,
    so it is named with the attribute that holds the shape.
    """
    kind = type(result).__name__
    built = getattr(type(result), "_obj_name", None)
    if isinstance(built, str) and kind.startswith("Build"):
        message = f"`result` is the {kind} builder, not a shape: assign its .{built} to `result`"
    else:
        message = f"`result` is a {kind}, not a shape: assign the model to it"
    return {"ok": False, "error": message, "error_type": "TypeError", "message": message}


def _error_payload(exc: BaseException, code: str, *, prefix: str = "") -> dict:
    """Build the structured failure payload for one execution exception.

    Captures the full formatted traceback and maps the last frame that belongs
    to the generated script back to its source line, so the repair prompt can be
    line-anchored.
    """
    tb_text = traceback.format_exc()
    offending_line = _offending_line(exc, code)
    message = f"{prefix}{type(exc).__name__}: {exc}"
    return {
        "ok": False,
        "error": message,
        "error_type": type(exc).__name__,
        "message": str(exc),
        "offending_line": offending_line,
        "traceback": tb_text,
    }


def _offending_line(exc: BaseException, code: str) -> str | None:
    """Return the generated-script source line of the last user frame, or None."""
    lines = code.splitlines()
    lineno = None
    for frame in traceback.extract_tb(exc.__traceback__):
        if frame.filename == _GENERATED_FILE:
            lineno = frame.lineno
    # SyntaxError carries its location on the exception, not in the traceback.
    if lineno is None and isinstance(exc, SyntaxError) and exc.lineno:
        lineno = exc.lineno
    if lineno is None or not (1 <= lineno <= len(lines)):
        return None
    return lines[lineno - 1].strip()


def _degenerate(summary: dict) -> str | None:
    """Why the summarised result is no solid to hand on, or ``None`` where it is one.

    A volume that is no finite number measured nothing. A part placed where a
    coordinate is NaN or infinite has no volume of its own, so the whole keeps
    its neighbours' and passes on volume alone, with a box no reader can use --
    the assembly measurement among them, which the kernel can hold inside one
    call past its budget.
    """
    volume = summary["volume"]
    if not math.isfinite(volume):
        return "volume is not a finite number"
    if volume <= 0:
        return "volume <= 0"
    if not all(math.isfinite(side) for side in summary["bbox"]):
        return (
            "its bounding box is not finite numbers: a part sits where a coordinate is "
            "NaN or infinite"
        )
    return None


def _volume(result) -> float:
    """The volume of the solids in ``result``, read from the list its parts are.

    Solids alone: a part is a solid, and the kit a measurement is made again
    from carries nothing else, so a shell's volume, closed or not, is one no
    measurement could give back, and a result with no solid has no volume and
    is refused as no solid. Read from ``solids()``, as the parts, their count and
    the kit are, rather than from build123d's volume of a compound, which reads
    no deeper than the compounds directly in it -- and its ``Part`` is a compound
    around its solid, so one group of them was already too deep. A build then
    reports the volume its measurement made again gives back, however its parts
    are grouped, and a solid put in twice counts once, as its kit carries it.
    A sum, not the space the parts fill together: parts that overlap count in
    each, as parts side by side under no group always have.
    """
    return float(sum(solid.volume for solid in result.solids()))


def _summarise(result, *, soundness: bool = False) -> dict:
    bbox = result.bounding_box()
    size = bbox.size
    return {
        "volume": _volume(result),
        "bbox": [float(size.X), float(size.Y), float(size.Z)],
        # Cheap, deterministic metrics for post-condition assertions.
        # min_wall_thickness is deliberately omitted: a robust OCCT thickness probe
        # is too heavy/unreliable for the PoC, so it stays absent and assertions
        # against it are skipped (never spuriously failed) downstream.
        "part_count": _part_count(result),
        "manifold": _is_manifold(result),
        "valid": _is_sound(result) if soundness else None,
    }


def _part_count(result) -> int:
    """Number of disjoint solids in the result."""
    return len(result.solids())


def _one_solid_alone(result) -> bool:
    """Whether ``result``, every compound in it opened, is one solid and nothing else."""
    from OCP.TopAbs import TopAbs_SOLID  # noqa: PLC0415 - lazy, as the tree is

    return _held_inside(result) == [TopAbs_SOLID]


def _solids_alone(result, count: int) -> bool:
    """Whether ``result``, every compound in it opened, is ``count`` solids and nothing else."""
    from OCP.TopAbs import TopAbs_SOLID  # noqa: PLC0415 - lazy, as the tree is

    return _held_inside(result) == [TopAbs_SOLID] * count


def _held_inside(result) -> list:
    """The kind of each shape ``result`` holds once every compound in it is opened."""
    from OCP.TopAbs import TopAbs_COMPOUND  # noqa: PLC0415 - lazy, as the tree is
    from OCP.TopoDS import TopoDS_Iterator  # noqa: PLC0415 - lazy, as the tree is

    found, ahead = [], [result.wrapped]
    while ahead:
        shape = ahead.pop()
        if shape.ShapeType() != TopAbs_COMPOUND:
            found.append(shape.ShapeType())
            continue
        inside = TopoDS_Iterator(shape)
        while inside.More():
            ahead.append(inside.Value())
            inside.Next()
    return found


def _read_tree(result, scale: float):
    """The build read as a tree of named parts.

    A shape whose solids cannot be read never reaches here: its volume, read
    from them first, fails the build as a post-process error. Nothing is caught
    here either: a part that cannot be baked or scaled fails the build the same
    way, as a result that cannot be scaled does.
    """
    from cadless.assembly_tree import build_tree  # noqa: PLC0415 - lazy, as the exporters are

    return build_tree(result, scale)


def _parts_to_export(result, tree, scale: float) -> list:
    """The pieces to write as separate files: the tree's parts, or the result scaled.

    The whole is scaled only here, where it is the piece written: for a build
    of several parts a scaled copy of it would be read by nothing, and at a
    scale other than 1 it is a copy of every part. About the world origin: left
    to itself, ``scale`` anchors at the shape's own Location, which would leave
    a placed result's position in authoring units while its parts -- baked
    first, then scaled -- move to millimetres.

    A one-part build exports the shape it was handed rather than the part read
    back out of it. They are the same geometry, and passing the original through
    keeps a single-part export identical to what it was before parts existed --
    which is what the upgrade path rests on. A build of several parts exports
    each part with its placement already in its geometry, so no reader of a
    part's file has a Location to compose. Those parts are what is measured and
    what a kind that reads no mesh is written from; a kind that reads one is
    written from the same parts as the export meshed them, a list beside this
    one in the same order.
    """
    if len(tree.parts) < 2:
        return [result if scale == 1.0 else _scaled(result, scale)]
    return [part.solid for part in tree.parts]


#: The deepest a shape may hold shapes and still be written at a scale: far past
#: any build's nesting, and short of where the writers, which walk the same
#: shapes by recursion, run out of stack.
MOST_HELD_DEEP = 64


def _scaled(shape, scale: float):
    """``shape`` scaled about the world origin, and every shape it holds with it.

    A writer reads a shape two ways: its own geometry, and the shapes it holds,
    each placed by its Location under the one that holds it. So every shape of
    the tree is scaled on its own, and the same way: what it is at no Location
    is scaled about the origin, and it is put back at its Location with the
    move scaled and the turn kept -- which is the shape scaled about the world
    origin wherever it sits, under whatever holds it. Its files are then those
    of the build at no scale with every length multiplied.

    Rejected: build123d's ``scale`` on the whole, which leaves the shapes it
    holds as they were, so a writer that walks them writes them at no scale;
    and handing a scaled copy its scaled children, which makes the Compound
    anew from them at no Location, so a holder that was moved or turned is
    written where it was before.

    A geometry two shapes place is scaled once and placed twice, so a file that
    held it once still does. The copy's shapes are its own and ``shape`` is
    left as it was: what a build keeps is read from it afterwards. Raises
    ``ValueError`` for a tree deeper than :data:`MOST_HELD_DEEP`, and for one
    that reaches a shape twice or whose copy shares a shape with it: a walk of
    the first two need not end, and the last would scale the build's own.
    """
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform  # noqa: PLC0415 - lazy, as the tree is
    from OCP.gp import gp_Pnt, gp_Trsf, gp_Vec  # noqa: PLC0415 - lazy, as the tree is
    from OCP.TopAbs import TopAbs_Orientation  # noqa: PLC0415 - lazy, as the tree is
    from OCP.TopLoc import TopLoc_Location  # noqa: PLC0415 - lazy, as the tree is

    about_origin = gp_Trsf()
    about_origin.SetScale(gp_Pnt(0, 0, 0), scale)
    made: dict[int, list] = {}  # each geometry met with its scaled one, by its hash

    def at_scale(wrapped):
        bare = wrapped.Located(TopLoc_Location()).Oriented(TopAbs_Orientation.TopAbs_FORWARD)
        known = made.setdefault(hash(bare), [])
        built = next((kept for met, kept in known if met.IsSame(bare)), None)
        if built is None:
            built = BRepBuilderAPI_Transform(bare, about_origin, True).Shape()
            known.append((bare, built))
        built = built.Oriented(wrapped.Orientation())
        if wrapped.Location().IsIdentity():
            # Left with no Location, as it was: one of no move is still one to a writer.
            return built
        placed = wrapped.Location().Transformation()
        placed.SetTranslationPart(gp_Vec(placed.TranslationPart().Multiplied(scale)))
        return built.Located(TopLoc_Location(placed))

    scaled = copy.copy(shape)
    walked: set[int] = set()
    ahead = [(shape, scaled, 0)]
    while ahead:
        node, twin, depth = ahead.pop()
        if depth > MOST_HELD_DEEP:
            raise ValueError(
                f"the result holds shapes more than {MOST_HELD_DEEP} deep, "
                "which is not written at a scale"
            )
        for one in (node, twin):
            if id(one) in walked:
                raise ValueError(
                    "the result holds one shape in two places, which is not written at a scale"
                )
            walked.add(id(one))
        twin.wrapped = at_scale(node.wrapped)
        held = getattr(node, "children", ()) or ()
        copies = getattr(twin, "children", ()) or ()
        ahead.extend((a, b, depth + 1) for a, b in zip(held, copies, strict=True))
    return scaled


def _clear_previous(export_dir: str, kind: str) -> None:
    """Delete this kind's files from an earlier build in the same directory.

    An export directory may already hold an earlier build's files: callers reuse
    one. Left in place, a two-part build followed by a one-solid one leaves
    ``model.stl`` and ``model_p*.stl`` side by side, and nothing in either name
    says which build is current -- whoever reads the directory has to guess.
    Cleared, it holds one shape at a time and the question never arises.

    Failures are not swallowed: a file that cannot be removed would leave exactly
    the mixed directory this exists to prevent, and the export is better abandoned
    loudly than completed into one.
    """
    from pathlib import Path

    directory = Path(export_dir)
    if not directory.is_dir():
        return
    for stale in [directory / f"model.{kind}", *directory.glob(f"model_p*.{kind}")]:
        # ``exists`` follows a link, so a dangling one would be left for the
        # export to write through.
        if stale.is_symlink() or stale.exists():
            stale.unlink()


def _is_manifold(result) -> bool | None:
    """Whether the result is a single closed (watertight) manifold, or None.

    Uses build123d's ``is_manifold`` property; returns None when unavailable so a
    manifold assertion is skipped rather than failed on an unknown value.
    """
    try:
        return bool(result.is_manifold)
    except Exception:  # noqa: BLE001 - metric is best-effort; None -> skipped
        return None


class PastTheCap(Exception):
    """A file, or a run's files in all, passed the cap its parent set."""


class _Budget:
    """What the parent's caps leave for the files a run has still to write, held as each is.

    The hard limit on a file's size is read as one byte past the cap on one
    file, and the cap on the run's files from :data:`RUN_BYTES`; either may be
    absent. Before each block of writes the soft limit is lowered to one byte
    past what the run's cap leaves, so no file passes it by more than that byte;
    a block of several files can each reach it, and the run then fails as the
    block ends. A file that reaches a limit was cut there, so it fails the
    build, naming the cap it passed, whatever the writer made of the failed
    write: some writers report it only as a file they could not write, and some
    not at all.
    """

    def __init__(self) -> None:
        try:
            import resource  # noqa: PLC0415 - POSIX, as the limit is
        except ImportError:
            resource = None
        self._resource = resource
        named = os.environ.get(RUN_BYTES)
        self.run = int(named) if named else None
        self.left = self.run
        hard = None if resource is None else self._hard()
        self.file = None if hard is None or hard == resource.RLIM_INFINITY else hard - 1

    def _hard(self) -> int:
        return self._resource.getrlimit(self._resource.RLIMIT_FSIZE)[1]

    @contextlib.contextmanager
    def writing(self, *paths):
        """Hold what is written inside the block to the caps, ``paths`` being every file it may write.

        Raises :class:`PastTheCap` where one of them reached a limit, whether
        the block failed for it or finished as if nothing was wrong. A glb's
        writer writes its data beside it first, so that is the file a cap cuts,
        and it is held with the glb.
        """
        glbs = [os.fspath(path) for path in paths if os.fspath(path).endswith(".glb")]
        paths = [*paths, *(os.path.splitext(glb)[0] + ".bin.tmp" for glb in glbs)]
        self._ahead()
        try:
            yield
        except Exception:
            self._spend(paths)
            raise
        self._spend(paths)

    def _ahead(self) -> None:
        """Lower the limit on the next file to what the run's cap leaves of it."""
        if self.left is None or self._resource is None:
            return
        hard = self._hard()
        soft = self.left + 1
        if hard != self._resource.RLIM_INFINITY:
            soft = min(soft, hard)
        self._resource.setrlimit(self._resource.RLIMIT_FSIZE, (soft, hard))

    def _spend(self, paths) -> None:
        """Count those of ``paths`` that were written, raising :class:`PastTheCap` where one passed a cap."""
        for path in paths:
            try:
                size = os.path.getsize(path)
            except FileNotFoundError:
                continue
            if self.file is not None and size > self.file:
                # The glTF writer's data is cut first, and is named for its glb.
                shown = os.path.basename(path).replace(".bin.tmp", ".glb")
                raise PastTheCap(f"{shown} passed the cap of {self.file} bytes on one file")
            if self.left is not None:
                self.left -= size
                if self.left < 0:
                    raise PastTheCap(f"the build's files passed the run's cap of {self.run} bytes")

    def kept_if_it_fits(self, writes) -> bool:
        """Run each ``(path, write)`` of ``writes`` in turn, ``write`` writing the file
        ``path`` names, each held to the caps; whether they were all kept.

        Where one of them reached a limit, none after it is written, every one is
        removed again and what they took of the run's cap is given back, so the run
        stands as if they had never been asked for. For files a build may do
        without, which must never fail it.
        """
        paths = [path for path, _ in writes]
        left = self.left
        try:
            for path, write in writes:
                with self.writing(path):
                    write()
        except PastTheCap:
            for path in paths:
                for written in (path, os.path.splitext(os.fspath(path))[0] + ".bin.tmp"):
                    with contextlib.suppress(FileNotFoundError):
                        os.unlink(written)
            self.left = left
            return False
        return True

    def fits(self, size: int) -> bool:
        """Whether a file of ``size`` bytes fits both caps as they stand."""
        return self.all_fit([size])

    def all_fit(self, sizes: list[int]) -> bool:
        """Whether files of ``sizes`` bytes, each within the cap on one file, fit the run's in all."""
        within_file = self.file is None or all(size <= self.file for size in sizes)
        return within_file and (self.left is None or sum(sizes) <= self.left)


def _solid_files(prepared, kinds) -> list[tuple[int, str]]:
    """Each kept file of ``prepared``'s solids, as ``(number, kind)``, in the order written."""
    return [(number, kind) for number in range(len(prepared.definitions)) for kind in kinds]


def _is_sound(result) -> bool | None:
    """Whether every solid of the result would be read back to be measured again.

    ``None`` where the result holds no solid: there is nothing to measure again.
    The test is the one a solid read back is held to, so a build says whether
    what it made could be measured again; its own verdict stands either way.
    """
    from cadless.solid_bytes import sound  # noqa: PLC0415 - lazy: the kernel's, once built

    solids = result.solids()
    return all(sound(solid) for solid in solids) if solids else None


def _place_parts(summary: dict, prepared) -> None:
    """Say in each part of ``summary`` which of ``prepared``'s solids it places, and where."""
    from cadless import exporters  # noqa: PLC0415 - lazy, as the exporters are

    for place, part in enumerate(summary["parts"]):
        part["solid"] = prepared.owner[place]
        part["location"] = exporters.location_numbers(prepared, place)


def _finish(
    result,
    *,
    code: str,
    export_dir: str | None,
    export_scale: float,
    measure_scale: float,
    check_assembly: bool,
    request,
    kinds,
    wall_secs: float,
    keeps_solid: bool,
    levels: bool = False,
    soundness: bool = False,
    solid_files: bool = False,
) -> int:
    """Measure, export and report ``result``: what every run does once it has a shape.

    ``levels`` writes the coarser meshes of the one part beside its glb once
    every other file is written, and reports them as ``levels``. ``soundness``
    reports whether every solid would be read back to be measured again: a
    build's question, which a measurement, having read its solids back already,
    does not pay the kernel's checker again to answer. ``solid_files`` keeps a
    build of several parts that is its solids alone in its solids: each
    distinct solid once, at its own origin, each part saying which it places
    and where, and no file of any part in the world frame -- the whole build's
    files and the kept solids are then every file of it. A build's question,
    which a stored solid measured again, kept by the store as it is, does not
    ask.

    One function for a build and for a measurement made again, so a verdict made
    again is made exactly as the build's was. ``export_scale`` scales the parts
    before they are measured against each other and written; ``measure_scale``
    is what they were scaled by from the units the measurement reports overlaps
    in, which differ where the solids arrive already scaled. The volume and box
    are reported in the build's own units whichever way the shape arrived, so
    a verdict made again reads as the build's did.
    """
    try:
        summary = _summarise(result, soundness=soundness)
        # What ``result`` already carries of the scale: nothing for a build, all
        # of it for solids that arrive in millimetres.
        arrived = measure_scale / export_scale
        if arrived != 1.0:
            summary["volume"] /= arrived**3
            summary["bbox"] = [side / arrived for side in summary["bbox"]]
        problem = _degenerate(summary)
        if problem is not None:
            _emit({"ok": False, "error": f"degenerate solid ({problem})"})
            return 1
        # Scaled before either reader. The export writes millimetres and the
        # assembly checks are against a build volume in millimetres, so measuring
        # the unscaled result would compare authoring units to millimetres and
        # never refuse a model authored in metres. Each part is scaled about the
        # world origin after its placement is baked in, as is a whole exported
        # as it stands.
        tree = _read_tree(result, export_scale)
        summary["parts"] = tree.as_payload()["parts"]
        parts = _parts_to_export(result, tree, export_scale)
        # What is asked of the measurement, and the asking, are beside this file
        # rather than in it: they shape no solid, and are no part of a leaf's key.
        # Handed the parts as a tuple, so code no key covers cannot add to, drop
        # from or reorder what is exported and kept below.
        from cadless._child_check import assembly_measured  # noqa: PLC0415 - lazy

        assembly = assembly_measured(
            tuple(parts),
            [part.name for part in tree.parts],
            request=request,
            check_assembly=check_assembly,
            wall_secs=wall_secs,
            elapsed=time.monotonic() - _STARTED,
            scale=measure_scale,
        )
        if assembly is not None:
            summary["assembly"] = assembly
        if export_dir:
            from pathlib import Path  # noqa: PLC0415 - lazy, as below

            from cadless import exporters  # lazy: only when export requested
            from cadless.artifact_kinds import (  # noqa: PLC0415 - lazy
                KIT_FILE,
                LEVEL_FILES,
                SOLID_FILE,
                SOLID_KINDS,
                earlier_part_solid,
                earlier_solid_file,
                part_solid_file,
                solid_file,
            )

            # The solid a build of one part made, for the solid store, which
            # files it under the script's key: so it is the shape as the build
            # placed it, its placement baked in, and not scaled, since nothing
            # in the key says what scale its exports were written at. Encoded
            # before any export, since meshing a shape keeps the mesh on it and
            # it would be encoded with it, so its bytes would follow the kinds
            # asked. Cleared first, as every file here is, so a build that
            # leaves none never leaves an earlier one's. Only a build that is
            # its one solid and nothing else: its part is the solid alone, so
            # one beside a face or an edge would stand for a build it is not.
            # Written last, only where it fits what the files before it leave
            # of the caps, as staging takes it: the solid is the store's alone,
            # and a build that fits without it is not failed for it.
            stored_solid = Path(export_dir) / SOLID_FILE
            if stored_solid.is_symlink() or stored_solid.exists():
                stored_solid.unlink()
            for earlier in Path(export_dir).glob("solid_*"):
                if earlier_part_solid(earlier.name) or earlier_solid_file(earlier.name):
                    earlier.unlink()
            kit_file = Path(export_dir) / KIT_FILE
            if kit_file.is_symlink() or kit_file.exists():
                kit_file.unlink()
            solid = None
            if keeps_solid and len(tree.parts) == 1 and _one_solid_alone(result):
                from cadless.assembly_tree import bake  # noqa: PLC0415 - lazy, as above
                from cadless.solid_bytes import encode  # noqa: PLC0415 - lazy, as above

                solid = encode(bake(tree.parts[0].placed, 1.0))
            # A build of several parts leaves each solid it places once, at no
            # location and not scaled, and its layout -- where each part places
            # which -- for the solid store to keep part by part. Under the same terms as the
            # build of one part: the build must be its solids and nothing else,
            # and they are written last, all or none. From a tree read at no
            # scale where the export's is scaled: its parts are in millimetres.
            # Past the most parts a layout may hold, nothing is left: these
            # files are for the store alone, and must never fail a build.
            from cadless.assembly_tree import (  # noqa: PLC0415 - lazy, as above
                MAX_PARTS,
                layout_bytes,
            )

            kit = None
            if (
                keeps_solid
                and 1 < len(tree.parts) <= MAX_PARTS
                and _solids_alone(result, len(tree.parts))
            ):
                from cadless.solid_bytes import encode_kit  # noqa: PLC0415 - lazy, as above

                kit = encode_kit(tree if export_scale == 1.0 else _read_tree(result, 1.0))
            budget = _Budget()
            registry = exporters.EXPORTERS
            writers = registry if kinds is None else {kind: registry[kind] for kind in kinds}
            # A kind the caller did not ask for is cleared all the same: the
            # directory is reused, and whoever reads it next files what it finds
            # with this build. Nothing to do where every kind is written, each
            # being cleared below as it always was.
            for kind in registry:
                if kind not in writers:
                    _clear_previous(export_dir, kind)
            # A build of several parts is grouped by the solid each part places,
            # and each solid meshed once, before any file is written. Every kind
            # that reads a mesh is then written from that one whatever else the
            # run writes, and a solid that cannot be meshed fails the build with
            # no file of it written. The tree's own parts are left bare: they are
            # what was measured, and what every other kind is written from.
            several = len(tree.parts) > 1
            # Kept in its solids: a build of several parts that is its solids and
            # nothing else, asked for its meshes, keeps each distinct solid once
            # at its own origin, and writes no file of any part in the world
            # frame. Every reader of a part's file reads the solid it places
            # instead, placed where the part says. A build asked for no glb, or
            # holding a face or an edge beside its solids, writes its parts'
            # files as it always did: neither can be drawn from its solids.
            kept = [kind for kind, written in SOLID_KINDS.items() if written in writers]
            in_solids = (
                solid_files
                and "solid_glb" in kept
                and 1 < len(tree.parts) <= MAX_PARTS
                and _solids_alone(result, len(tree.parts))
            )
            prepared = None
            if several:
                reads_a_mesh = in_solids or any(kind in exporters.MESHED_KINDS for kind in writers)
                prepared = exporters.prepare(tree, mesh=reads_a_mesh)
            for kind, export in writers.items():
                _clear_previous(export_dir, kind)
                if in_solids:
                    continue
                handed = parts
                if prepared is not None and kind in exporters.MESHED_KINDS:
                    handed = prepared.meshed
                paths = []
                for i, part in enumerate(handed):
                    name = exporters.part_name(i, len(parts))
                    with budget.writing(Path(export_dir) / f"{name}.{kind}"):
                        paths.append(export(part, export_dir, name))
                # The scalar stays the first part. For a one-solid build that is
                # the whole model, which is what every reader of it was written
                # against; for an assembly it is a *fragment*, so anything that
                # renders or judges the one file is looking at part 0 alone.
                # Said here because nothing in the name says it. Multiplicity is
                # read off the directory rather than carried beside this: a
                # second field would be a second place for the two to disagree.
                summary[f"{kind}_path"] = paths[0]
            # By exact name: ``assembly.json`` beside them is the pipeline's
            # motion file, not this build's to clear. A level is cleared whatever
            # was asked, so a run that writes none never leaves an earlier one's
            # to be read as its own.
            for name in (*exporters.ASSEMBLY_FILES.values(), *LEVEL_FILES):
                stale = Path(export_dir) / name
                if stale.is_symlink() or stale.exists():
                    stale.unlink()
            # A whole file that cannot be written fails the build, as a part file
            # would, rather than reporting a build of several parts with its
            # whole files missing and nothing said.
            if several:
                every = [Path(export_dir) / name for name in exporters.ASSEMBLY_FILES.values()]
                with budget.writing(*every):
                    whole = exporters.export_assembly(tree, export_dir, kinds, prepared=prepared)
                for kind, path in whole.items():
                    summary[f"{kind}_path"] = path
            # The kept solids of a build kept in them are its part files now: held
            # to the caps as those were, a file at a time, so the first past them
            # fails the build before another is written; and written before the
            # store's files, which no build is failed for.
            if in_solids:
                for number, kind in _solid_files(prepared, kept):
                    with budget.writing(Path(export_dir) / solid_file(kind, number)):
                        exporters.export_solid(prepared, number, kind, export_dir)
                _place_parts(summary, prepared)
            # From the very part just measured and written as the glb, so the
            # meshes stored with a solid are of the solid its verdict is of.
            if levels:
                with budget.writing(*(Path(export_dir) / name for name in LEVEL_FILES)):
                    summary["levels"] = exporters.export_levels(parts[0], export_dir)
            if solid is not None and budget.fits(len(solid)):
                if _solid_socket is not None:
                    _send_solid(solid)
                else:
                    stored_solid.parent.mkdir(parents=True, exist_ok=True)
                    with budget.writing(stored_solid):
                        stored_solid.write_bytes(solid)
            if kit is not None:
                # The layout last of them: a reader that finds it finds every
                # solid it places already written.
                written = [Path(export_dir) / part_solid_file(n) for n in range(len(kit["solids"]))]
                contents = [*kit["solids"], layout_bytes(kit["parts"])]
                if budget.all_fit([len(data) for data in contents]):
                    with budget.writing(*written, kit_file):
                        for path, data in zip([*written, kit_file], contents, strict=True):
                            path.write_bytes(data)
            # A build of several parts that is its solids alone but was asked
            # for no glb still keeps the STEP of each solid where it fits, beside
            # its parts' files: those hold every part, so it is never failed for
            # these, and they are written after the store's files, which are the
            # ones kept near the cap. A build of one part keeps none: its model
            # files are already its one solid, and meshing it a second time
            # would cost every such build for nothing read.
            if (
                not in_solids
                and solid_files
                and kept
                and 1 < len(tree.parts) <= MAX_PARTS
                and _solids_alone(result, len(tree.parts))
            ):
                # No GLB among them: one asked for keeps the build in its solids.
                solids = prepared or exporters.prepare(tree, mesh=False)
                writes = [
                    (
                        Path(export_dir) / solid_file(kind, number),
                        functools.partial(exporters.export_solid, solids, number, kind, export_dir),
                    )
                    for number, kind in _solid_files(solids, kept)
                ]
                if budget.kept_if_it_fits(writes):
                    _place_parts(summary, solids)
    except BaseException as exc:  # noqa: BLE001
        _emit(_error_payload(exc, code, prefix="post-process: "))
        return 1

    _emit({"ok": True, **summary})
    return 0


def _asked(check_file: str, kinds_text: str):
    """The check request and export kinds a caller asked for, as ``(request, kinds)``.

    Each ``None`` where nothing was asked. ``None`` in place of the pair where
    either cannot be used, once that has been reported: a request nobody could
    act on is the caller's fault and is said as that, before anything is paid for.
    """
    request = None
    if check_file:
        from cadless._child_check import read_request  # noqa: PLC0415 - lazy, as below

        try:
            request = read_request(check_file)
        except (OSError, ValueError, RecursionError) as refused:
            _emit({"ok": False, "error": f"the assembly check's request cannot be used: {refused}"})
            return None
    # Text in the argument rather than a file: it names a few of the registry's
    # kinds however many parts a run has.
    kinds = None
    if kinds_text:
        from cadless.exporters import read_kinds  # noqa: PLC0415 - lazy, as below

        try:
            kinds = read_kinds(json.loads(kinds_text))
        except (ValueError, RecursionError) as refused:
            _emit({"ok": False, "error": f"the run's export kinds cannot be used: {refused}"})
            return None
    return request, kinds


def _processors(quota_file: str = "/sys/fs/cgroup/cpu.max") -> int:
    """The processors this process is given: those it may run on, held to its cgroup's quota.

    The quota rather than the processors alone: a container held to two of a
    machine's sixty-four may run on any of them, two at a time. Where the quota
    cannot be read, or there is none, the processors it may run on. Only Linux
    names those; elsewhere the machine's are counted, or one where they cannot
    be.
    """
    if hasattr(os, "sched_getaffinity"):
        count = len(os.sched_getaffinity(0))
    else:
        count = os.cpu_count() or 1
    try:
        with open(quota_file, encoding="ascii") as fh:
            quota, period = fh.read().split()
        held = count if quota == "max" else math.ceil(int(quota) / int(period))
    except (OSError, ValueError, ZeroDivisionError):
        return count  # no quota of its own to read, as outside a container
    return min(count, max(1, held))


def _limit_memory(budget: int, *, fixed: bool = False) -> None:
    """Hold this process to the data it has now and ``budget`` more, writing no core.

    Set once everything measuring loads is loaded and the kernel's threads are
    started, so ``budget`` is what the work itself may take whatever those
    reserve, which differs from machine to machine with its processors. Past it
    an allocation fails, which the kernel does not always survive: the process
    may end on a signal instead, read by the parent as a measurement that
    failed. The data limit rather than the address space: the kernel reserves
    far more address space than it touches, so a limit on that refuses work
    that would fit. A lower limit already set stays: this only ever narrows.
    ``fixed`` sets the hard limit to it as well, so the process cannot raise it
    again.

    Raises ``OSError`` where the memory held cannot be read: measuring without
    the limit is not the fallback.
    """
    import resource  # noqa: PLC0415 - POSIX, and only for a measurement

    try:
        with open("/proc/self/status", encoding="ascii") as fh:
            held = next(int(line.split()[1]) * 1024 for line in fh if line.startswith("VmData:"))
    except (OSError, StopIteration, ValueError, IndexError) as unread:
        raise OSError(f"the memory this process holds cannot be read ({unread!r})") from None
    limit = held + budget
    soft, hard = resource.getrlimit(resource.RLIMIT_DATA)
    for already in (soft, hard):
        if already != resource.RLIM_INFINITY:
            limit = min(limit, already)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_DATA, (limit, limit if fixed else hard))


def _load_kernel() -> None:
    """Load everything a build or a measurement runs on, and start the kernel's threads.

    For a process about to hold itself to a memory budget: what is loaded here
    is the kernel's, and the budget is for the work.
    """
    import build123d  # noqa: PLC0415 - the kernel, loaded before the limit
    from OCP.BRepMesh import BRepMesh_IncrementalMesh  # noqa: PLC0415 - as above
    from OCP.OSD import OSD_ThreadPool  # noqa: PLC0415 - as above

    import cadless._child_check  # noqa: F401, PLC0415 - loaded before the limit
    import cadless.assembly_measure  # noqa: F401, PLC0415 - loaded before the limit
    import cadless.assembly_tree  # noqa: F401, PLC0415 - loaded before the limit
    import cadless.exporters  # noqa: F401, PLC0415 - loaded before the limit

    # The kernel keeps a pool of threads, one for each processor of the
    # machine unless told otherwise, and each runs work that takes memory of
    # its own: on a machine of many processors a measurement would need more
    # than on one of few. So the pool is made only as large as the processors
    # this process is given. The kernel starts its threads as its parallel work
    # first asks for them, no more than a job has items; started under the
    # limit, their stacks would come out of the budget. So all of them are
    # started here, by a mesh of more boxes than the pool has threads.
    threads = OSD_ThreadPool.DefaultPool_s(_processors()).NbThreads()
    boxes = [build123d.Pos(2 * at, 0, 0) * build123d.Box(1, 1, 1) for at in range(threads + 1)]
    BRepMesh_IncrementalMesh(build123d.Compound(boxes).wrapped, 0.5, False, 0.5, True)


def _hold_leaf(budget: int) -> None:
    """Hold this process, a closure's leaf, to ``budget`` bytes of data past its loaded kernel.

    The kernel is loaded first, so ``budget`` is what the build itself may
    take, whatever the kernel holds on this machine; a limit the leaf cannot
    raise. The same budget whether the leaf is built alone or beside others:
    a recipe that asks for more than it has fails, or catches the failure, the
    same way either way, so its key names one solid. Data counts the private
    memory a process maps writable, touched or not; memory it shares -- a
    shared mapping, a memory file -- is outside it, and the worker's cgroup is
    what holds that, ending whichever process it chooses once past its cap.

    Raises ``OSError`` where its memory cannot be read.
    """
    _load_kernel()
    _limit_memory(budget, fixed=True)


def _undumpable() -> None:
    """Make this process undumpable: no other process of its user can then open
    its descriptors or memory through /proc, nor trace it.

    Raises ``OSError`` where the kernel refuses, or where there is no such call.
    """
    import ctypes  # noqa: PLC0415 - only a leaf needs it

    try:
        prctl = ctypes.CDLL(None, use_errno=True).prctl
    except (AttributeError, OSError):
        raise OSError("this host has no prctl to make a leaf undumpable") from None
    if prctl(_PR_SET_DUMPABLE, 0, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "a leaf could not be made undumpable")


def _send_solid(solid: bytes) -> None:
    """Send ``solid`` on the leaf's socket, in a memory file sealed so nothing can change it.

    Made here, once this process is undumpable, so no other process holds it.
    """
    import fcntl  # noqa: PLC0415 - only a leaf needs it
    import socket  # noqa: PLC0415 - as above

    held = os.memfd_create("leaf-solid", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
    try:
        view = memoryview(solid)
        while view:
            view = view[os.write(held, view) :]
        fcntl.fcntl(held, fcntl.F_ADD_SEALS, SEALED | fcntl.F_SEAL_SEAL)
        with socket.socket(fileno=os.dup(_solid_socket)) as sock:
            socket.send_fds(sock, [b"solid"], [held])
    finally:
        os.close(held)


def measure(argv: list[str]) -> int:
    """Measure and export the kit a caller sends.

    ``--measure kit export_dir scale memory levels wall check kinds``. The
    verdict that enters the store is measured again here, from the solids the
    caller sends rather than the process that built them (ADR-0011 rule 3).
    Nothing in this mode runs code: the kit is decoded and put together as its
    build had it, then put through the measurement and export a build's result
    goes through. The solids arrive in millimetres; ``scale`` is the build's, so
    what is reported in its units is reported in them again. ``memory`` is the
    data the work may take past what is loaded before it starts, and nothing
    sent -- the kit, the check asked -- is read before the process is held to it.
    ``levels`` reads ``levels`` where the coarser meshes of a stored solid are
    asked for beside its glb, and is empty where they are not.
    """
    parts_file = argv[2]
    export_dir = argv[3] if len(argv) > 3 and argv[3] else None
    scale = float(argv[4]) if len(argv) > 4 and argv[4] else 1.0
    memory = int(argv[5]) if len(argv) > 5 and argv[5] else 0
    levels = len(argv) > 6 and argv[6] == "levels"
    wall_secs = float(argv[7]) if len(argv) > 7 and argv[7] else 0.0
    if not math.isfinite(scale) or scale <= 0:
        _emit({"ok": False, "error": f"scale {argv[4]!r} is not a positive finite number"})
        return 1
    if memory <= 0:
        _emit({"ok": False, "error": "a measurement needs a limit on its memory, and none was set"})
        return 1
    # Everything measuring loads, loaded before the limit: the budget is for the
    # work, not for the modules it runs.
    import base64  # noqa: PLC0415 - lazy, as below

    from cadless.solid_bytes import decode_kit  # noqa: PLC0415 - lazy: the kernel

    _load_kernel()
    try:
        _limit_memory(memory)
    except (OSError, ValueError) as unset:
        _emit({"ok": False, "error": f"a measurement's memory cannot be limited: {unset}"})
        return 1
    try:
        asked = _asked(argv[8] if len(argv) > 8 else "", argv[9] if len(argv) > 9 else "")
    except MemoryError:
        _emit({"ok": False, "error": "the check asked needs more memory than a measurement has"})
        return 1
    if asked is None:
        return 1
    request, kinds = asked
    # The levels are cut beside the glb a stored solid is written as, so a
    # request that writes none has nothing to put them beside.
    if levels and (export_dir is None or (kinds is not None and "glb" not in kinds)):
        _emit({"ok": False, "error": "levels are written beside a glb, and none is written"})
        return 1
    try:
        with open(parts_file, encoding="utf-8") as fh:  # trusted path from parent
            kit = json.load(fh)
        # The scale a closure's parts are put together at, their solids being in
        # the build's units; none for solids that arrive in millimetres.
        export_scale = float(kit.pop("export_scale", 1.0))
        if not math.isfinite(export_scale) or not 0 < export_scale <= MOST_EXPORT_SCALE:
            raise ValueError(
                f"the scale {export_scale!r} is not a number above zero and at most "
                f"{MOST_EXPORT_SCALE:g}"
            )
        # A stored solid is one part's: the levels describe one solid, not a build.
        if levels and len(kit["parts"]) != 1:
            _emit({"ok": False, "error": "levels are made of one part's solid, not of a build"})
            return 1
        solids = kit["solids"]
        if not isinstance(solids, list) or not all(isinstance(data, str) for data in solids):
            raise ValueError("the solids are not each a solid's bytes in base64")
        kit["solids"] = [base64.b64decode(data, validate=True) for data in solids]
        result = decode_kit(kit)
        # The bytes, twice over, are done with once decoded: what the budget
        # holds is for the measurement.
        del kit, solids
    except (OSError, ValueError, KeyError, TypeError, RecursionError) as refused:
        _emit({"ok": False, "error": f"the parts sent cannot be measured: {refused}"})
        return 1
    except MemoryError:
        _emit({"ok": False, "error": "the parts sent need more memory than a measurement has"})
        return 1
    return _finish(
        result,
        code="",
        export_dir=export_dir,
        export_scale=export_scale,
        measure_scale=scale,
        check_assembly=True,
        request=request,
        kinds=kinds,
        wall_secs=wall_secs,
        keeps_solid=False,
        levels=levels,
    )


def _hold_apart() -> bool:
    """Take a leaf's socket, where its parent names one, and make this process
    undumpable; whether it could be. Once only: the result goes on that socket
    from then on, so a refusal at the entry point reaches the parent too."""
    global _solid_socket
    leaf_socket = os.environ.get(LEAF_SOLID)
    if leaf_socket is None or _solid_socket is not None:
        return True
    # First of all: until it is undumpable, another process of its user can
    # open what it holds. Its parent made it so already, before this module
    # was loaded; made so again here, it is so however it was started.
    try:
        _solid_socket = int(leaf_socket)
        _undumpable()
    except (OSError, ValueError) as refused:
        _emit({"ok": False, "error": f"a leaf cannot be held apart: {refused}"})
        return False
    return True


def main(argv: list[str]) -> int:
    if not _hold_apart():
        return 1
    # numpy and scipy each load a copy of the linear algebra (OpenBLAS), and
    # each copy starts a pool as it loads: a thread for each processor this
    # process may run on, whatever quota it is held to, each holding data of
    # its own and costing CPU to start. Neither a build nor a measurement, as a
    # rule, asks enough of them to use them, so they are held to one thread,
    # here, before either loads.
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    if len(argv) > 1 and argv[1] == MEASURE:
        return measure(argv)
    code_file = argv[1]
    export_dir = argv[2] if len(argv) > 2 and argv[2] else None
    # Authoring-units -> mm factor applied to *exports only* (issue #18/#20);
    # the geometry summary always stays in the script's authoring units.
    export_scale = float(argv[3]) if len(argv) > 3 and argv[3] else 1.0
    # Off unless the caller will read the measurement: measuring the relations
    # between parts costs the same wall clock the build is running on.
    check_assembly = bool(len(argv) > 4 and argv[4])
    # The parent's wall clock, so the assembly measurement can take a share of
    # it rather than a fixed number of seconds. A clock that runs out up here
    # returns no summary at all, so the measurement has to stop before it, and
    # a constant only does that at one particular timeout.
    wall_secs = float(argv[5]) if len(argv) > 5 and argv[5] else 0.0
    if not math.isfinite(export_scale) or export_scale <= 0:
        # Before the script runs: a negative scale exported a mirrored model as a
        # success, NaN held the kernel inside the export or passed where nothing
        # was exported, and zero or infinity failed in the kernel as if the model
        # were at fault.
        error = f"export scale {argv[3]!r} is not a positive finite number"
        _emit({"ok": False, "error": error})
        return 1
    # What the caller asks of the assembly measurement, read before the script
    # runs: a request nobody could act on is the caller's fault and is said as
    # that, rather than found after a build was paid for, and a script has run
    # nothing by the time what is asked of its build is settled.
    asked = _asked(argv[6] if len(argv) > 6 else "", argv[7] if len(argv) > 7 else "")
    if asked is None:
        return 1
    request, kinds = asked
    budget = os.environ.get(LEAF_MEMORY)
    if budget is not None:
        # Before the script is read or run: nothing it does is outside the budget.
        try:
            _hold_leaf(int(budget))
        except (OSError, ValueError) as unset:
            _emit({"ok": False, "error": f"a leaf's memory cannot be limited: {unset}"})
            return 1
    code = open(code_file).read()  # noqa: S108,SIM115 - trusted path from parent

    # Lazy, as the exporters are: the parent imports this module for SENTINEL.
    from cadless.script_runtime import ScriptRefused, run_script  # noqa: PLC0415

    # BaseException, here and below: whatever ends a build early is reported,
    # rather than ending the process before it can say so.
    try:
        ns = run_script(code, _GENERATED_FILE)
    except ScriptRefused as refused:
        _emit(_refusal_payload(refused.reasons))
        return 1
    except BaseException as exc:  # noqa: BLE001
        _emit(_error_payload(exc, code))
        return 1

    if "result" not in ns:
        _emit({"ok": False, "error": "missing `result`"})
        return 1

    result = ns["result"]
    from build123d.topology import Shape  # noqa: PLC0415 - lazy, as above

    if not isinstance(result, Shape):
        # Everything below reads the result by duck typing, so an object the
        # script put together itself would report whatever it chose to.
        _emit(_not_a_shape_payload(result))
        return 1
    return _finish(
        result,
        code=code,
        export_dir=export_dir,
        export_scale=export_scale,
        measure_scale=export_scale,
        check_assembly=check_assembly,
        request=request,
        kinds=kinds,
        wall_secs=wall_secs,
        keeps_solid=True,
        soundness=True,
        solid_files=True,
    )


def runtime_here() -> str:
    """The digest, as the runtime part of a toolchain is taken, of every engine file a
    leaf key can hold -- the run-and-bake files, every helper's sources and the
    shipped fonts -- as they sit beside this file as it was imported: the engine
    this process runs, whichever copy of it that is."""
    import hashlib  # noqa: PLC0415 - only the entry point and the parent need it
    from pathlib import Path  # noqa: PLC0415 - as above

    from cadless.item_key import (  # noqa: PLC0415
        FONTS_DIR,
        HELPER_SOURCES,
        RUN_AND_BAKE_FILES,
        SHIPPED_FONTS,
        runtime_digest,
    )

    here = Path(__file__).absolute().parent
    keyed = {
        *RUN_AND_BAKE_FILES,
        *(name for files in HELPER_SOURCES.values() for name in files),
        *(f"{FONTS_DIR}/{file}" for file in SHIPPED_FONTS.values()),
    }
    return runtime_digest(
        {name: hashlib.sha256((here / name).read_bytes()).hexdigest() for name in sorted(keyed)}
    )


def started_otherwise() -> bool:
    """Whether this process was started otherwise than the launch starts a child:
    as :data:`CHILD_MODULE` by ``-m``, or by ``-c`` with :data:`LEAF_START`.

    What the interpreter ran before this module is outside its own file, so the
    child holds itself to the two starts this file names rather than trusting
    the process that started it: one that ran other code first could have
    changed what a script builds.
    """
    return sys.orig_argv[1:3] not in (["-m", CHILD_MODULE], ["-c", LEAF_START])


def interpreter_unsettled() -> list[str]:
    """The interpreter settings this process runs under that can change what a script
    builds, each described, where they are not the ones every build runs under.

    A leaf's key holds this file and not the code that started the process, so
    the child holds itself to them rather than trusting whoever started it: a
    string hash seed of 0 (a set of strings is iterated in its order), no
    optimisation (which strips an ``assert``), UTF-8 mode (the script is read in
    it), the default digit limit (which decides whether ``str()`` of a large
    integer raises), no warning filters or byte warnings (either can make a
    warning an error) and no development mode (which changes the filters too).
    """
    unsettled = []
    if sys.flags.hash_randomization:
        unsettled.append("a string hash seed other than 0")
    if sys.flags.optimize:
        unsettled.append("optimisation on")
    if not sys.flags.utf8_mode:
        unsettled.append("UTF-8 mode off")
    if sys.get_int_max_str_digits() != sys.int_info.default_max_str_digits:
        unsettled.append("another integer digit limit")
    if sys.warnoptions:
        unsettled.append("warning filters")
    if sys.flags.bytes_warning:
        unsettled.append("byte warnings")
    if sys.flags.dev_mode:
        unsettled.append("development mode")
    return unsettled


if __name__ == "__main__":
    _result_stream = _keep_stdout_for_the_result()
    if not _hold_apart():
        sys.exit(1)
    unsettled = interpreter_unsettled()
    if unsettled:
        # Before anything is read or run: under these, the same script under the
        # same key could build another solid.
        _emit({"ok": False, "error": f"the build was started with {', '.join(unsettled)}"})
        sys.exit(1)
    if started_otherwise():
        # After the settings, whose refusal says more where an option was added.
        _emit({"ok": False, "error": "the build was started otherwise than its launch starts it"})
        sys.exit(1)
    if os.environ.get(RUNTIME) is None:
        # Started otherwise than the launch starts a child: nothing says which
        # engine files the parent keys with.
        _emit({"ok": False, "error": "the build was started without naming its engine files"})
        sys.exit(1)
    if os.environ[RUNTIME] != runtime_here():
        # The parent keys with its own engine files; a child that imported a
        # copy of the engine differing in any file a key can hold would build
        # under the parent's key with its own.
        _emit({"ok": False, "error": "the build was started from other engine files than its own"})
        sys.exit(1)
    sys.exit(main(sys.argv))
