"""One plate holding one of each part of a version built in several parts.

A printer takes one job, and the exporter writes each part in the position it
holds in the assembly, so a part can sit anywhere, including well past the bed.
Here each part is moved onto the bed and the parts are laid out side by side.

The layout is decided here rather than left to the slicer's own arranging, so
that parts which cannot share one plate are refused in a sentence before the
slicer runs, and the plate the slicer receives is the one that was checked.

The 3MF is written from the parts' STL meshes with the standard library rather
than through build123d's ``Mesher``. ``Mesher`` meshes build123d shapes, which
would mean reading every part's STEP with OpenCascade in this process, while the
meshes the slicer needs already exist. The reader takes binary STL only, which is
what the exporter writes, and refuses anything else rather than guessing at it.
"""

from __future__ import annotations

import itertools
import math
import os
import struct
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from xml.sax.saxutils import quoteattr

from cadless.printer_profile import BuildVolume

#: The space kept between neighbouring parts, so the nozzle's travel and the
#: slicer's skirt never join two of them.
GAP_MM = 5.0

#: The most triangles one plate may hold. The meshes are read in this process,
#: so a plate is bounded before any of it is read.
MOST_TRIANGLES = 1_000_000

_HEADER = 80
_COUNT = struct.Struct("<I")
_RECORD = struct.Struct("<12fH")
#: Slack for a part whose size equals the bed's, measured in float32 meshes.
_SLACK = 1e-6

_MODEL_NS = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
_CONTENT_TYPES = (
    '<?xml version="1.0" encoding="UTF-8"?>'
    '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
    '<Default Extension="rels" '
    'ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
    '<Default Extension="model" '
    'ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
    "</Types>"
)
_RELS = (
    '<?xml version="1.0" encoding="UTF-8"?>'
    '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
    '<Relationship Target="/3D/3dmodel.model" Id="rel0" '
    'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>'
    "</Relationships>"
)

Point = tuple[float, float, float]


class PlateError(ValueError):
    """Why the parts cannot become one plate, worded for the person printing."""


@dataclass(frozen=True)
class PartMesh:
    """A part's mesh with each shared corner held once, and its bounds."""

    name: str
    points: tuple[Point, ...]
    triangles: tuple[tuple[int, int, int], ...]
    low: Point
    high: Point

    @property
    def size(self) -> Point:
        return (
            self.high[0] - self.low[0],
            self.high[1] - self.low[1],
            self.high[2] - self.low[2],
        )


@dataclass(frozen=True)
class Slot:
    """Where a part's footprint starts on the bed, and whether it is turned.

    A turned part is turned a quarter about Z, anticlockwise seen from above:
    a proper rotation, so its triangles keep their winding.
    """

    x: float
    y: float
    turned: bool


def _mm(value: float) -> str:
    return f"{round(value, 1):g}"


def read_stl(path: str, name: str) -> PartMesh:
    """Read one binary STL, refusing what is not one in a sentence naming ``name``.

    A file whose length disagrees with the triangle count in its header is not
    read as anything, so neither an ASCII STL nor a truncated binary one gets
    through.
    """
    with open(path, "rb") as handle:
        data = handle.read()
    if len(data) < _HEADER + _COUNT.size:
        raise PlateError(f"The mesh of {name} is not a binary STL, so it cannot go on a plate.")
    (count,) = _COUNT.unpack_from(data, _HEADER)
    if len(data) != _HEADER + _COUNT.size + count * _RECORD.size:
        raise PlateError(f"The mesh of {name} is not a binary STL, so it cannot go on a plate.")
    if count == 0:
        raise PlateError(f"The mesh of {name} holds no triangles, so it cannot go on a plate.")
    if count > MOST_TRIANGLES:
        raise PlateError(
            f"The mesh of {name} holds {count:,} triangles; one plate takes at most "
            f"{MOST_TRIANGLES:,}."
        )
    index: dict[Point, int] = {}
    points: list[Point] = []
    triangles: list[tuple[int, int, int]] = []
    for record in _RECORD.iter_unpack(memoryview(data)[_HEADER + _COUNT.size :]):
        corners = []
        for start in (3, 6, 9):
            point = record[start : start + 3]
            at = index.get(point)
            if at is None:
                at = index[point] = len(points)
                points.append(point)
            corners.append(at)
        triangles.append((corners[0], corners[1], corners[2]))
    if not all(map(math.isfinite, itertools.chain.from_iterable(points))):
        raise PlateError(f"The mesh of {name} holds a point that is not a number.")
    low = (min(p[0] for p in points), min(p[1] for p in points), min(p[2] for p in points))
    high = (max(p[0] for p in points), max(p[1] for p in points), max(p[2] for p in points))
    return PartMesh(name, tuple(points), tuple(triangles), low, high)


def lay_out(sizes: Sequence[Point], names: Sequence[str], volume: BuildVolume) -> list[Slot]:
    """Each part's slot on the bed, in part order, or a :class:`PlateError`.

    A part keeps the orientation it was modelled in and is turned a quarter only
    where that is the one way it fits the bed. The parts are then set in rows,
    deepest first, left to right with :data:`GAP_MM` between them, and the whole
    block is centred on the bed. Rows rather than a closer packing because the
    question asked of a plate is whether one of each part fits, and a layout a
    reader can predict makes a refusal one they can check.
    """
    width, depth, height = volume.width, volume.depth, volume.height
    footprints: list[tuple[float, float, bool]] = []
    for (w, d, h), name in zip(sizes, names, strict=True):
        if h > height + _SLACK:
            raise PlateError(
                f"{name} is {_mm(h)} mm tall, and the printer builds {_mm(height)} mm high."
            )
        if w <= width + _SLACK and d <= depth + _SLACK:
            footprints.append((w, d, False))
        elif d <= width + _SLACK and w <= depth + _SLACK:
            footprints.append((d, w, True))
        else:
            raise PlateError(
                f"{name} is {_mm(w)} x {_mm(d)} mm, larger than the {_mm(width)} x "
                f"{_mm(depth)} mm bed either way round."
            )

    placed: dict[int, tuple[float, float]] = {}
    x = y = row = block_width = 0.0
    for i in sorted(range(len(footprints)), key=lambda i: -footprints[i][1]):
        w, d, _ = footprints[i]
        if x > 0 and x + w > width + _SLACK:
            y, x, row = y + row + GAP_MM, 0.0, 0.0
        placed[i] = (x, y)
        block_width = max(block_width, x + w)
        x, row = x + w + GAP_MM, max(row, d)
    block_depth = y + row
    if block_depth > depth + _SLACK:
        raise PlateError(
            f"The {len(footprints)} parts need more than one plate: laid out they take "
            f"{_mm(block_width)} x {_mm(block_depth)} mm, and the bed is {_mm(width)} x "
            f"{_mm(depth)} mm."
        )
    left, front = (width - block_width) / 2, (depth - block_depth) / 2
    return [
        Slot(left + placed[i][0], front + placed[i][1], footprints[i][2])
        for i in range(len(footprints))
    ]


def _placed(part: PartMesh, slot: Slot) -> list[Point]:
    """The part's points moved into its slot and set down on the bed."""
    x0, y0, z0 = part.low
    y1 = part.high[1]
    if slot.turned:
        return [(slot.x + y1 - y, slot.y + x - x0, z - z0) for x, y, z in part.points]
    return [(slot.x + x - x0, slot.y + y - y0, z - z0) for x, y, z in part.points]


def write_3mf(parts: Sequence[PartMesh], slots: Sequence[Slot], path: str) -> None:
    """Write the parts, each in its slot, as one 3MF with one named object apiece.

    The placement is baked into the vertices and every build item is left
    untransformed, so the file says where each part is in one place only.
    """
    body = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<model unit="millimeter" xml:lang="en-US" xmlns="{_MODEL_NS}"><resources>',
    ]
    for number, (part, slot) in enumerate(zip(parts, slots, strict=True), start=1):
        vertices = "".join(
            f'<vertex x="{x:.6f}" y="{y:.6f}" z="{z:.6f}"/>' for x, y, z in _placed(part, slot)
        )
        triangles = "".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in part.triangles)
        body.append(
            f'<object id="{number}" name={quoteattr(part.name)} type="model"><mesh>'
            f"<vertices>{vertices}</vertices><triangles>{triangles}</triangles></mesh></object>"
        )
    body.append("</resources><build>")
    body.extend(f'<item objectid="{number}"/>' for number in range(1, len(parts) + 1))
    body.append("</build></model>")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", _CONTENT_TYPES)
        archive.writestr("_rels/.rels", _RELS)
        archive.writestr("3D/3dmodel.model", "".join(body))


def make_plate(
    paths: Sequence[str], names: Sequence[str], volume: BuildVolume, out_path: str
) -> str | None:
    """Write the plate to ``out_path``, or return why the parts cannot share one.

    Nothing is written when the answer is a refusal, so a refusal never leaves a
    plate behind for anything to pick up.
    """
    try:
        total = sum(
            max(0, (os.path.getsize(path) - _HEADER - _COUNT.size) // _RECORD.size)
            for path in paths
        )
        if total > MOST_TRIANGLES:
            raise PlateError(
                f"The parts' meshes hold {total:,} triangles together; one plate takes at "
                f"most {MOST_TRIANGLES:,}."
            )
        parts = [read_stl(path, name) for path, name in zip(paths, names, strict=True)]
        slots = lay_out([part.size for part in parts], names, volume)
    except PlateError as refusal:
        return str(refusal)
    write_3mf(parts, slots, out_path)
    return None
