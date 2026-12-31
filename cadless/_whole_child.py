"""The process that writes a kit's whole STEP from its stored solids. It runs no code.

``python -m cadless._whole_child kit directory memory wall``. A kit of more
parts than one process measures (:mod:`cadless.catalog.leafwise`) still has its
whole written: the kit's distinct solids, as the solid store keeps them, each
read once and placed as often as the kit's parts place it, so the file holds a
solid's geometry once however many parts there are. Nothing is measured here
and no file of any part is written, which is what makes a kit of hundreds of
parts cost what its distinct solids cost.

A module of its own rather than a mode of the build's child: that file is one a
leaf's key covers whole, so a mode added to it would move every key, for work
that builds no solid. What it needs of that child -- the memory limit, the
kernel loaded before it, the caps held as a file is written, the scaled copy --
it calls there, so the two are held the same way.

The kit is ``kit``, a JSON file ``{"name", "solids", "parts", "scale"}``:
``solids`` the number of solids, each in a file beside it named by its place
(:func:`solid_name`); ``parts`` as :func:`cadless.solid_bytes.encode_kit`
writes a kit's, each placing one solid in the kit's own units; ``scale`` the
millimetres one of those units is. The solids are in the kit's units and the
file is written in millimetres. ``memory`` is the data the work may take past
what is loaded before it starts, and nothing sent is read before the process is
held to it. Whatever is sent is read as a stranger's: every part and solid is
checked as a measurement checks a kit's, and a kit that does not read is
refused with nothing written.
"""

from __future__ import annotations

import json
import math
import os
import sys

from cadless._worker_child import MOST_EXPORT_SCALE, SENTINEL

#: The name this module is run under.
MODULE = "cadless._whole_child"

#: The file the kit is described in, beside its solids.
KIT = "kit.json"

#: The most of an error the kernel raised that is said: its text can run long.
_SAID_MOST = 500

#: The bytes kept back for saying why the work failed.
_RESERVE_BYTES = 4 * 1024 * 1024


def solid_name(place: int) -> str:
    """The name of the file holding the solid at ``place`` among the kit's, beside the kit's file."""
    return f"solid-{place}.brep"


class _Refused(ValueError):
    """The kit sent is not one a whole is written of; why, in a sentence."""


#: What is said of a name no build gives a part. The name is not repeated: it
#: is whatever the caller sent, and is refused for what it holds.
_NO_NAME = "a name in it is not one a build gives a part"


def _read(kit_file: str) -> tuple[str, int, list[dict], float]:
    """The kit ``kit_file`` describes, as its name, how many solids it has, its parts
    and its scale. Raises :class:`_Refused` for one that does not read."""
    from cadless.assembly_tree import (  # noqa: PLC0415 - lazy: the kernel's
        MAX_PARTS,
        NAME_MAX,
        readable,
    )

    with open(kit_file, encoding="utf-8") as fh:  # trusted path from parent
        kit = json.load(fh)
    if not isinstance(kit, dict):
        raise _Refused("the kit is not an object")
    name, solids, parts, scale = (kit.get(key) for key in ("name", "solids", "parts", "scale"))
    if not isinstance(name, str) or len(name) > NAME_MAX:
        raise _Refused(f"the kit's name is not text of at most {NAME_MAX} characters")
    if name and not readable(name):
        raise _Refused(_NO_NAME)
    if isinstance(scale, bool) or not isinstance(scale, int | float):
        raise _Refused(f"the scale {scale!r} is not a number")
    if not math.isfinite(scale) or not 0 < scale <= MOST_EXPORT_SCALE:
        raise _Refused(
            f"the scale {scale!r} is not a number above zero and at most {MOST_EXPORT_SCALE:g}"
        )
    if isinstance(solids, bool) or not isinstance(solids, int) or not isinstance(parts, list):
        raise _Refused("the kit names no solids and parts")
    if not 0 < solids <= MAX_PARTS or len(parts) > MAX_PARTS:
        raise _Refused(f"the kit has no solid, or more than {MAX_PARTS} parts or solids")
    if len(parts) < 2 or not all(isinstance(part, dict) for part in parts):
        raise _Refused("a whole is of several parts, each an object")
    return name, solids, parts, float(scale)


def _put_together(directory: str, name: str, count: int, parts: list[dict], scale: float):
    """The kit as a tree of its parts and what places each, for the whole's writer.

    Each solid is read once, as :func:`cadless.solid_bytes.decode` reads one,
    and grown once to millimetres; each part is that one shape where the part
    places it, at ``scale`` times the move. Handed to the writer as a
    preparation, so a solid several parts place goes into the file once, with
    no copy of it baked for any part: the tree's own solid of a part is the
    placed shape itself.
    """
    from build123d import Solid  # noqa: PLC0415 - the kernel, only once there is a kit
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform  # noqa: PLC0415 - lazy, as above
    from OCP.gp import gp_Pnt, gp_Trsf, gp_Vec  # noqa: PLC0415 - lazy, as above
    from OCP.TopLoc import TopLoc_Location  # noqa: PLC0415 - lazy, as above

    from cadless.assembly_tree import BuildTree, PartNode, readable  # noqa: PLC0415 - lazy
    from cadless.exporters import Prepared  # noqa: PLC0415 - lazy, as above
    from cadless.solid_bytes import (  # noqa: PLC0415 - lazy, as above
        _named,
        _part,
        _transformation,
        decode,
    )

    read = [_part(index, part) for index, part in enumerate(parts)]
    # Held to what a build's own labels are, as well as to their length: each
    # is written into the file as a product's name, and the route is not only
    # a kit's to call.
    if not all(readable(label) for part_name, path, *_ in read for label in (part_name, *path)):
        raise _Refused(_NO_NAME)
    placing: dict[int, list[str]] = {}
    for (part_name, *_), part in zip(read, parts, strict=True):
        solid = part.get("solid")
        if isinstance(solid, bool) or not isinstance(solid, int) or not 0 <= solid < count:
            raise _Refused(f"{part_name}: it places no solid that was sent")
        placing.setdefault(solid, []).append(part_name)
    grow = gp_Trsf()
    if scale != 1.0:
        grow.SetScale(gp_Pnt(0, 0, 0), scale)
    definitions = []
    for place in range(count):
        if place not in placing:
            raise _Refused(f"solid {place} is placed by no part")
        names = _named(placing[place])
        with open(os.path.join(directory, solid_name(place)), "rb") as fh:  # the parent's own
            data = fh.read()
        try:
            solid = decode(data)
        except ValueError as refused:
            raise _Refused(f"{names}: {refused}") from None
        del data
        if not solid.wrapped.Location().IsIdentity():
            raise _Refused(f"{names}: its solid was sent placed, where only a part places one")
        # A copy either way, as a preparation's solids are: the file is written
        # from shapes nothing else holds.
        definitions.append(BRepBuilderAPI_Transform(solid.wrapped, grow, True).Shape())
    nodes, owner, where = [], [], []
    for index, ((part_name, path, ids, color), part) in enumerate(zip(read, parts, strict=True)):
        try:
            at = _transformation(part.get("location"))
        except ValueError as refused:
            raise _Refused(f"{part_name}: {refused}") from None
        at.SetTranslationPart(gp_Vec(at.TranslationPart().Multiplied(scale)))
        location = TopLoc_Location(at)
        owner.append(part["solid"])
        where.append(location)
        nodes.append(
            PartNode(
                index=index,
                name=part_name,
                path=path,
                color=color,
                solid=Solid(definitions[part["solid"]].Located(location)),
                group_ids=ids,
            )
        )
    tree = BuildTree(name=name, parts=nodes, groups=[])
    return tree, Prepared(tree, definitions, owner, where, None)


def _at_its_memory() -> bool:
    """Whether the data this process holds is within an eighth of the limit it holds
    itself to. The kernel's writers do not all raise where an allocation fails:
    one that ran out of memory can end as a writer that wrote no file, and it is
    said as the memory it is where the process is found this close to its
    limit. ``False`` where there is no limit, or what is held cannot be read."""
    import resource  # noqa: PLC0415 - POSIX, as the limit is

    limit = resource.getrlimit(resource.RLIMIT_DATA)[0]
    if limit == resource.RLIM_INFINITY:
        return False
    try:
        with open("/proc/self/status", encoding="ascii") as fh:
            held = next(int(line.split()[1]) * 1024 for line in fh if line.startswith("VmData:"))
    except (OSError, StopIteration, ValueError, IndexError):
        return False
    return held >= limit - limit // 8


_PAST_ITS_MEMORY = (
    "the kit's whole needs more memory than a whole is given (CADLESS_WORKER_WHOLE_MEMORY_BYTES)"
)


def main(argv: list[str]) -> int:
    from cadless import _worker_child as child  # noqa: PLC0415 - its limits, held the same way

    stream = child._keep_stdout_for_the_result()

    def emit(payload: dict) -> None:
        stream.write(f"{SENTINEL} {json.dumps(payload)}\n")
        stream.flush()

    # Held from before the limit and let go at the first failure, so that a
    # process with no memory left still has what saying why takes.
    reserve = [bytearray(_RESERVE_BYTES)]

    def refused(why: str) -> int:
        reserve.clear()
        emit({"ok": False, "error": why})
        return 1

    def failed(what: str) -> int:
        """Refuse for ``what`` failed, said as the memory it is where the process is at
        its limit: there the kernel's checker fails a sound solid, and its
        writer writes no file, as readily as either raises."""
        reserve.clear()
        if _at_its_memory():
            return refused(f"{_PAST_ITS_MEMORY}; at its limit, {what[:_SAID_MOST]}")
        return refused(what)

    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    if len(argv) < 4 or not argv[2]:
        return refused("a whole is written of a kit into a directory, and one was not named")
    kit_file, export_dir = argv[1], argv[2]
    try:
        memory = int(argv[3])
    except ValueError:
        memory = 0
    if memory <= 0:
        return refused("a whole needs a limit on its memory, and none was set")
    # Everything the work loads, loaded before the limit: the budget is for the
    # work, not for the modules it runs.
    from cadless import exporters, solid_bytes  # noqa: F401, PLC0415 - loaded before the limit
    from cadless.artifact_kinds import ASSEMBLY_FILES  # noqa: PLC0415 - as above

    child._load_kernel()
    try:
        child._limit_memory(memory, fixed=True)
    except (OSError, ValueError) as unset:
        return refused(f"a whole's memory cannot be limited: {unset}")
    written = os.path.join(export_dir, ASSEMBLY_FILES["assembly_step"])
    try:
        try:
            name, count, parts, scale = _read(kit_file)
            tree, prepared = _put_together(os.path.dirname(kit_file), name, count, parts, scale)
        except (OSError, ValueError, KeyError, TypeError, RecursionError) as unread:
            return failed(f"the kit sent cannot be written as a whole: {unread}")
        budget = child._Budget()
        try:
            with budget.writing(written):
                exporters.export_assembly(tree, export_dir, ("step",), prepared=prepared)
        except child.PastTheCap as past:
            return refused(f"the whole's STEP was not written: {past}")
        except MemoryError:
            raise
        except Exception as unwritten:  # noqa: BLE001 - the kernel's own exception types
            said = f"{type(unwritten).__name__}: {unwritten}"[:_SAID_MOST]
            return failed(f"the whole's STEP was not written: {said}")
    except MemoryError:
        return refused(_PAST_ITS_MEMORY)
    emit({"ok": True, "assembly_step_path": written, "part_count": len(parts), "solids": count})
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
