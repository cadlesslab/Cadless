"""A part's solid as bytes and back, and a build's parts as a kit, so they can be measured again.

The verdict that enters the store is measured again where no item script runs,
from the solid the API holds (ADR-0011 rule 3), so the solid travels to the
measuring side as bytes. OCCT's binary BREP carries it exactly: what is decoded
is the solid that was encoded, and written again it is the same bytes.
Rejected: STEP, which reads back through a repairing reader with tolerances of
its own, so the solid measured could differ from the one served.

Every measurement travels as a kit: each solid once, and per part its name,
its groups, its colour and where it places its solid. Measured again from
that, the build's tree comes back whole -- names, groups, colours, and which
parts place one solid -- so what is written from it is the model the build
wrote, rather than every part grey, flat and meshed apart. The same model, not
the same bytes: a build whose result was a bare solid wrote it as that, where
it is written again as a compound of one, and the numbers written can differ in
their last digits.
"""

from __future__ import annotations

import io
import math
import re

from OCP.BinTools import BinTools
from OCP.TopAbs import TopAbs_SOLID
from OCP.TopoDS import TopoDS_Shape

from cadless.assembly_tree import MAX_DEPTH, MAX_PARTS, NAME_MAX, unnamed

# Each section of the format opens with its name and the number of entries that
# follow, as text. The reader makes room for each entry the count promises
# before it finds the bytes have run out. Whitespace, a sign and leading zeros
# as the reader itself would skip them, and every digit, as it reads them all.
_SECTION = re.compile(
    rb"(Locations|Curve2ds|Curves|Polygon3D|PolygonOnTriangulations|Surfaces"
    rb"|Triangulations|TShapes)\s+\+?0*(\d*)"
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
        section, digits = found.group(1).decode(), found.group(2)
        left = len(data) - found.end()
        # A count of more digits than the number of bytes left has is past them,
        # and is never made a number: a long enough run of digits is slow to.
        if len(digits) > len(str(left)):
            raise ValueError(
                f"the bytes are not a solid's: {section} claims a count of "
                f"{len(digits)} digits with {left} bytes left"
            )
        if int(digits or b"0") > left:
            raise ValueError(
                f"the bytes are not a solid's: {section} claims {int(digits)} "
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
    Raises it too where the kernel's checker finds the solid is not valid -- a
    face missing, or some of its faces turned inward -- or where its volume is
    not more than nothing, as a solid turned inside out whole is, which the
    checker passes. The kernel gives either a volume all the same, of space it
    does not enclose or less than none, so measured it would enter the store as
    a verdict on nothing, or take from the parts beside it. The checker rather
    than build123d's test of an edge between exactly two faces, which counts a
    pole or an apex as an edge of one and so refuses every sphere and pointed
    cone. A build keeps such a solid and its own verdict on it; only what is
    measured again is held to this.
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
    if not solid.is_valid or not solid.volume > 0:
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


#: How far from the origin a part may be placed, in millimetres: a kilometre.
#: Far past any build's size, and well inside where a placed solid's
#: coordinates would lose the precision its volume and box are measured to --
#: past which a placement could report a solid of another size.
_FARTHEST = 1.0e6

#: How far the product of two of a placement's rows may be from a turn's -- one
#: for a row with itself, nought for two rows -- as near as a turn a build
#: worked out in doubles is, and far short of any scale or shear.
_TURN_PRECISION = 1.0e-9


def _transformation(values):
    """The rigid motion twelve numbers give as three rows, or ``ValueError``.

    Only a turn and a move: the kernel takes a scale or a mirror in a placement
    as readily, and quietly makes a shear into a turn, so either would measure
    a solid of another size or shape than the one sent -- a scale nobody but
    the engine may set. A build places a part by a turn and a move alone, the
    scale of its files baked into the solids.
    """
    from OCP.gp import gp_Trsf  # noqa: PLC0415 - lazy, as the kernel is

    if not isinstance(values, list) or len(values) != 12 or not all(map(_number, values)):
        raise ValueError("its location is not twelve finite numbers")
    rows = [[float(value) for value in values[at : at + 4]] for at in (0, 4, 8)]
    for i, row in enumerate(rows):
        for j, other in enumerate(rows):
            dot = sum(a * b for a, b in zip(row[:3], other[:3], strict=True))
            if abs(dot - (i == j)) > _TURN_PRECISION:
                raise ValueError("its location does more than turn and move what it places")
    if any(abs(row[3]) > _FARTHEST for row in rows):
        raise ValueError(f"its location is past {_FARTHEST:g} mm from the origin")
    transformation = gp_Trsf()
    # Rows checked as a turn's cannot be the singular matrix the kernel refuses.
    transformation.SetValues(*(value for row in rows for value in row))
    if transformation.IsNegative():
        raise ValueError("its location mirrors what it places")
    return transformation


def _part(index: int, part) -> tuple[str, tuple[str, ...], tuple[int, ...], tuple | None]:
    """A sent part's name, path, group ids and colour, or ``ValueError`` naming it."""
    if not isinstance(part, dict) or not isinstance(part.get("name"), str):
        raise ValueError(f"part {index} has no name")
    name, path, ids = part["name"], part.get("path"), part.get("group_ids")
    color = part.get("color")
    if not 0 < len(name) <= NAME_MAX:
        raise ValueError(f"part {index}: its name is not of 1 to {NAME_MAX} characters")
    if not isinstance(path, list) or not all(
        isinstance(label, str) and 0 < len(label) <= NAME_MAX for label in path
    ):
        raise ValueError(f"{name}: its path is not a list of names")
    if len(path) > MAX_DEPTH:
        raise ValueError(f"{name}: it is under more than {MAX_DEPTH} groups")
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


def _named(names: list[str]) -> str:
    """The parts a refusal names: the first few, and how many more, so it stays short."""
    shown = ", ".join(names[:3])
    return shown if len(names) <= 3 else f"{shown} and {len(names) - 3} more"


def decode_kit(kit: dict):
    """The shape a kit :func:`encode_kit` wrote stands for, put together again to measure.

    ``kit`` as it wrote it, its solids as bytes. Each solid is decoded once, as
    :func:`decode` decodes it, and every part that places it places that one
    shape, so the parts are found to share it as the build's were. The parts are
    put together as the build's result held them: a named kit whose parts are
    under no group was a result with no parts of its own, the solid itself or a
    leaf of several, and is rebuilt as one; any other is put together under its
    groups as the whole assembly file puts a build's together. Either way the
    tree read off the result must be the kit's -- the same names, groups and
    colours in the same order -- or the kit is refused: a kit that does not read
    back as it was sent describes no build, and what was measured would be
    written under names it was not sent with.

    Raises ``ValueError`` naming what cannot be used: more parts or solids than
    a build may have; a part that places no solid sent, or whose name, path,
    group ids, colour or location do not read, or whose location does more than
    turn and move; a solid no part places, or one sent placed, since a kit's
    solids are at no location and only its parts place them; parts that read
    back otherwise.
    """
    from build123d import Color, Compound, Solid  # noqa: PLC0415 - the kernel, only once needed
    from OCP.TopLoc import TopLoc_Location  # noqa: PLC0415 - lazy, as above

    from cadless.assembly_tree import (  # noqa: PLC0415 - lazy, as above
        BuildTree,
        PartNode,
        bake,
        build_tree,
    )
    from cadless.exporters import assembly_compound, prepare  # noqa: PLC0415 - lazy, as above

    name, sent, parts = kit["name"], kit["solids"], kit["parts"]
    if not isinstance(name, str) or len(name) > NAME_MAX:
        raise ValueError(f"the kit's name is not text of at most {NAME_MAX} characters")
    if not isinstance(sent, list) or not isinstance(parts, list) or not parts:
        raise ValueError("no parts were sent")
    if len(parts) > MAX_PARTS or len(sent) > MAX_PARTS:
        raise ValueError(f"more than {MAX_PARTS} parts or solids were sent")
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
        names = _named(placing[index])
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
    # An unnamed kit of one unnamed part is a shape of one solid or a bare root
    # holding one: read the same, and taken as the first, which most builds are.
    # A shape built of solids is a compound of them, one or many, so it is
    # rebuilt as one: written, it is then the model its build wrote.
    bare = not name and len(nodes) == 1 and nodes[0].name == unnamed(0)
    if (name or bare) and not any(node.path for node in nodes):
        whole = Compound([node.placed for node in nodes])
        whole.label = name
        if nodes[0].color is not None:
            whole.color = Color(*nodes[0].color)
    else:
        tree = BuildTree(name=name, parts=nodes, groups=[])
        whole = assembly_compound(tree, prepare(tree, mesh=False))
    back = build_tree(whole)
    if back.name != name or _canonical(back.parts) != _canonical(nodes):
        raise ValueError("its parts do not read back as they were sent: no build has these")
    return whole


def _canonical(parts) -> list[tuple]:
    """Each part's name, path, group ids and colour, its ids renumbered as they first appear.

    A build numbers every named group it walks, one holding no solid among
    them, and a kit holds only the groups its parts are in: the numbers differ
    by those gaps where the groups they stand for do not. Renumbered, one group
    named two ways, or one group's parts split apart, still differ.
    """
    seen: dict[int, int] = {}
    return [
        (
            part.name,
            part.path,
            tuple(seen.setdefault(i, len(seen)) for i in part.group_ids),
            part.color,
        )
        for part in parts
    ]
