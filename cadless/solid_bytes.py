"""A part's solid as bytes and back, and a build's parts as a kit, so they can be measured again.

The verdict that enters the store is measured again where no item script runs,
from the solid the API holds (ADR-0011 rule 3), so the solid travels to the
measuring side as bytes. OCCT's binary BREP carries it exactly: what is decoded
is the solid that was encoded, and written again it is the same bytes.
Rejected: STEP, which reads back through a repairing reader with tolerances of
its own, so the solid measured could differ from the one served.

A build of several parts travels as a kit: each solid once, and per part its
name, its groups, its colour and where it places its solid. Measured again from
that, the build's tree comes back whole -- names, groups, colours, and which
parts place one solid -- so what is written from it is what the build wrote,
rather than every part grey, flat and meshed apart.
"""

from __future__ import annotations

import io
import math
import re

from OCP.BinTools import BinTools
from OCP.TopAbs import TopAbs_SOLID
from OCP.TopoDS import TopoDS_Shape

# Each section of the format opens with its name and the number of entries that
# follow, as text. The reader makes room for each entry the count promises
# before it finds the bytes have run out. Whitespace and a sign as the reader
# itself would skip them.
_SECTION = re.compile(
    rb"(Locations|Curve2ds|Curves|Polygon3D|PolygonOnTriangulations|Surfaces"
    rb"|Triangulations|TShapes)\s+\+?(\d{1,20})"
)


def _check_counts(data: bytes) -> None:
    """Refuse a section that promises more entries than there are bytes left to hold them.

    Every place a section's name is followed by a count is checked, not the
    first: one written earlier in the bytes cannot stand in for the one the
    reader reads. An entry is at least a byte, which is all that is assumed of
    it. What an entry says of its own size is past what this can see: the
    memory the measurement runs in bounds that.
    """
    for found in _SECTION.finditer(data):
        count, left = int(found.group(2)), len(data) - found.end()
        if count > left:
            raise ValueError(
                f"the bytes are not a solid's: {found.group(1).decode()} claims {count} "
                f"entries with {left} bytes left"
            )


def encode(solid) -> bytes:
    """The bytes of ``solid``, a build123d shape."""
    stream = io.BytesIO()
    BinTools.Write_s(solid.wrapped, stream)
    return stream.getvalue()


def decode(data: bytes):
    """The one solid ``data`` holds, as a build123d ``Solid``.

    Raises ``ValueError`` where the bytes are not a solid's, or hold anything
    but one solid: a part is one solid, so anything else was not written as one.
    A count no bytes could hold is refused before the kernel reads any of them.
    Raises it too where the solid is not closed and valid -- a defect the
    kernel's checker finds, or an edge not between exactly two faces. The
    kernel gives such a solid a volume all the same, of space it does not
    enclose, so measured it would enter the store as a verdict on nothing.
    Both are asked because the checker does not hold a solid to be manifold.
    A build keeps such a solid and its own verdict on it; only what is measured
    again is held to this.
    """
    from build123d import Solid  # noqa: PLC0415 - the kernel, only once there is a solid

    _check_counts(data)
    shape = TopoDS_Shape()
    try:
        BinTools.Read_s(shape, io.BytesIO(data))
    except MemoryError:
        # Not the bytes' fault as far as anyone can tell: said as what it is.
        raise
    except Exception as unread:  # noqa: BLE001 - the kernel's own exception types
        raise ValueError(f"the bytes are not a solid's: {type(unread).__name__}") from None
    if shape.IsNull():
        raise ValueError("the bytes are not a solid's: nothing was read")
    if shape.ShapeType() != TopAbs_SOLID:
        raise ValueError(f"the bytes hold a {shape.ShapeType().name}, not one solid")
    solid = Solid(shape)
    if not solid.is_valid or solid.is_manifold is not True:
        raise ValueError("not a valid closed solid")
    return solid


def encode_kit(tree) -> dict:
    """``tree``'s parts as a kit to measure again: each solid once, and where each part places it.

    ``{"name", "solids", "parts"}``. ``solids`` as :func:`encode` writes them,
    each at no location; per part, in the tree's order, its ``name``, ``path``,
    ``group_ids`` and ``color`` as the tree holds them, the ``solid`` it places
    by its place in ``solids``, and the ``location`` it places it at, as the
    twelve numbers of a transformation's three rows. In millimetres, as the
    files are written: the solids are the ones the files are written from, so
    one that several parts place is sent once and placed by each of them again.
    """
    from build123d import Solid  # noqa: PLC0415 - the kernel, only once there is a solid

    from cadless.exporters import prepare  # noqa: PLC0415 - lazy, as the kernel is

    prepared = prepare(tree, mesh=False)
    sent: dict[int, int] = {}
    solids: list[bytes] = []
    parts: list[dict] = []
    for place, part in enumerate(tree.parts):
        definition = prepared.owner[place]
        if definition not in sent:
            sent[definition] = len(solids)
            solids.append(encode(Solid(prepared.definitions[definition])))
        at = prepared.where[place].Transformation()
        parts.append(
            {
                "name": part.name,
                "path": list(part.path),
                "group_ids": list(part.group_ids),
                "color": list(part.color) if part.color is not None else None,
                "solid": sent[definition],
                "location": [at.Value(row, column) for row in (1, 2, 3) for column in (1, 2, 3, 4)],
            }
        )
    return {"name": tree.name, "solids": solids, "parts": parts}


def _number(value) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _transformation(values):
    """The transformation twelve numbers give as three rows, or ``ValueError``."""
    from OCP.gp import gp_Trsf  # noqa: PLC0415 - lazy, as the kernel is

    if not isinstance(values, list) or len(values) != 12 or not all(map(_number, values)):
        raise ValueError("its location is not twelve finite numbers")
    transformation = gp_Trsf()
    try:
        transformation.SetValues(*(float(value) for value in values))
    except Exception:  # noqa: BLE001 - the kernel's own exception types
        raise ValueError("its location is no transformation") from None
    return transformation


def _part(index: int, part) -> tuple[str, tuple[str, ...], tuple[int, ...], tuple | None]:
    """A sent part's name, path, group ids and colour, or ``ValueError`` naming it."""
    if not isinstance(part, dict) or not isinstance(part.get("name"), str):
        raise ValueError(f"part {index} has no name")
    name, path, ids = part["name"], part.get("path"), part.get("group_ids")
    color = part.get("color")
    if not isinstance(path, list) or not all(isinstance(label, str) for label in path):
        raise ValueError(f"{name}: its path is not a list of names")
    if (
        not isinstance(ids, list)
        or len(ids) != len(path)
        or not all(isinstance(i, int) and not isinstance(i, bool) and i >= 0 for i in ids)
    ):
        raise ValueError(f"{name}: its group ids are not one count for each name of its path")
    if color is not None and (
        not isinstance(color, list)
        or len(color) != 4
        or not all(_number(c) and 0 <= c <= 1 for c in color)
    ):
        raise ValueError(f"{name}: its colour is not four numbers from 0 to 1")
    return name, tuple(path), tuple(ids), None if color is None else tuple(map(float, color))


def decode_kit(kit: dict):
    """The shape a kit :func:`encode_kit` wrote stands for, put together again to measure.

    ``kit`` as it wrote it, its solids as bytes. Each solid is decoded once, as
    :func:`decode` decodes it, and every part that places it places that one
    shape, so the parts are found to share it as the build's were. Several parts
    are put together under their groups as the whole assembly file puts a
    build's together, and one part with no group is the shape itself, as a build
    of one solid is: either way the tree read off the result is the build's.

    Raises ``ValueError`` naming what cannot be used: a part that places no
    solid sent, or whose path, group ids, colour or location do not read; a
    solid no part places, or one sent placed, since a kit's solids are at no
    location and only its parts place them.
    """
    from build123d import Color, Solid  # noqa: PLC0415 - the kernel, only once there is a solid
    from OCP.TopLoc import TopLoc_Location  # noqa: PLC0415 - lazy, as above

    from cadless.assembly_tree import BuildTree, PartNode, bake  # noqa: PLC0415 - lazy, as above
    from cadless.exporters import assembly_compound, prepare  # noqa: PLC0415 - lazy, as above

    name, sent, parts = kit["name"], kit["solids"], kit["parts"]
    if not isinstance(name, str):
        raise ValueError("the kit's name is not text")
    if not isinstance(sent, list) or not isinstance(parts, list) or not parts:
        raise ValueError("no parts were sent")
    read = [_part(index, part) for index, part in enumerate(parts)]
    placing: dict[int, list[str]] = {}
    for (part_name, *_), part in zip(read, parts, strict=True):
        solid = part.get("solid")
        if isinstance(solid, bool) or not isinstance(solid, int) or not 0 <= solid < len(sent):
            raise ValueError(f"{part_name}: it places no solid that was sent")
        placing.setdefault(solid, []).append(part_name)
    solids = []
    for index, data in enumerate(sent):
        if index not in placing:
            raise ValueError(f"solid {index} is placed by no part")
        names = ", ".join(placing[index])
        try:
            solid = decode(data)
        except ValueError as refused:
            raise ValueError(f"{names}: {refused}") from None
        if not solid.wrapped.Location().IsIdentity():
            raise ValueError(f"{names}: its solid was sent placed, where only a part places one")
        solids.append(solid)
    nodes = []
    for index, ((part_name, path, ids, color), part) in enumerate(zip(read, parts, strict=True)):
        try:
            at = _transformation(part.get("location"))
        except ValueError as refused:
            raise ValueError(f"{part_name}: {refused}") from None
        placed = Solid(solids[part["solid"]].wrapped.Located(TopLoc_Location(at)))
        nodes.append(
            PartNode(
                index=index,
                name=part_name,
                path=path,
                color=color,
                solid=bake(placed, 1.0),
                group_ids=ids,
                placed=placed,
                scale=1.0,
            )
        )
    if len(nodes) == 1 and not nodes[0].path:
        only = nodes[0].placed
        only.label = name
        if nodes[0].color is not None:
            only.color = Color(*nodes[0].color)
        return only
    tree = BuildTree(name=name, parts=nodes, groups=[])
    return assembly_compound(tree, prepare(tree, mesh=False))
