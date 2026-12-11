"""One plate holding one of each part of a version built in several parts.

A printer takes one job, and a part's mesh can sit anywhere, including well past
the bed. Here each part is moved onto the bed and the parts are laid out side by
side.

The layout is decided here rather than left to the slicer's own arranging, so
that parts which cannot share one plate are refused in a sentence before the
slicer runs, and the plate the slicer receives is the one that was checked.

The 3MF is written from the parts' STL meshes rather than through build123d's
``Mesher``, which meshes build123d shapes: that would mean reading every part's
STEP with OpenCascade in this process, while the meshes the slicer needs already
exist. The reader is strict rather than forgiving, because what it accepts goes
on to a printer: binary STL only, its length agreeing with its header, every
point a number. Anything else is refused rather than guessed at.

This runs in the API process, which serves everything else too, so a plate is
bounded before any of it is read: the triangles are counted from the file sizes
first, no read goes past what the cap allows, the meshes are held as packed
arrays, and the 3MF is streamed into its archive rather than built as one string.
"""

from __future__ import annotations

import logging
import os
import re
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from typing import IO
from xml.sax.saxutils import quoteattr

import numpy as np

from cadless.binary_stl import FACET, FACETS_AT, facet_count, length_of
from cadless.plain_file import open_plain
from cadless.print_fit import (
    SKIRT_REACH_MM,
    SLACK_MM,
    fits,
    footprint_against,
    last_layer_against,
    last_layer_top,
    mm,
    mm_against,
    mm_within,
    printer_size,
    reach_said,
    room,
    within_reach,
)
from cadless.printer_profile import BuildVolume

logger = logging.getLogger(__name__)

#: The space kept between neighbouring parts, so that no two of them print
#: joined. The skirt does not run between them: it goes once round the block.
GAP_MM = 5.0

#: The most triangles one plate may hold, which is what bounds the memory and
#: time a plate costs this process.
MOST_TRIANGLES = 500_000


#: Rows formatted at a time on their way into the archive.
_ROWS = 20_000

#: Characters XML 1.0 cannot carry. A name holding one would leave the plate
#: unreadable, so that part goes by its number instead.
_NOT_XML = re.compile("[^\t\n\r\x20-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]")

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

Size = tuple[float, float, float]

#: A part's width and depth as laid on the bed, and whether it is turned to lie so.
Footprint = tuple[float, float, bool]


class PlateError(ValueError):
    """Why the parts cannot become one plate, worded for the person printing."""


@dataclass(frozen=True, eq=False)
class PartMesh:
    """A part's mesh with each shared corner held once.

    ``points`` is an ``(n, 3)`` array of millimetres and ``triangles`` an
    ``(m, 3)`` array of indices into it.
    """

    name: str
    points: np.ndarray
    triangles: np.ndarray

    @property
    def size(self) -> Size:
        width, depth, height = (self.points.max(axis=0) - self.points.min(axis=0)).tolist()
        return (width, depth, height)


@dataclass(frozen=True)
class Slot:
    """Where a part's footprint starts on the bed, and whether it is turned.

    A turned part is turned a quarter about Z, anticlockwise seen from above:
    a proper rotation, so its triangles keep their winding.
    """

    x: float
    y: float
    turned: bool


def _as_modelled(w: float, d: float, width: float, depth: float) -> Footprint:
    return (w, d, False) if fits(w, d, width, depth) else (d, w, True)


def _shorter_along_x(w: float, d: float, width: float, depth: float) -> Footprint:
    turned = (d, w, True)
    if d < w and fits(d, w, width, depth):
        return turned
    return (w, d, False) if fits(w, d, width, depth) else turned


def _rows(
    footprints: Sequence[Footprint], width: float
) -> tuple[list[tuple[float, float]], float, float]:
    """Each footprint's corner set in rows, deepest first, and the block's width and depth."""
    placed: dict[int, tuple[float, float]] = {}
    x = y = row = block_width = 0.0
    for i in sorted(range(len(footprints)), key=lambda i: -footprints[i][1]):
        w, d, _ = footprints[i]
        if x > 0 and x + w > width + SLACK_MM:
            y, x, row = y + row + GAP_MM, 0.0, 0.0
        placed[i] = (x, y)
        block_width = max(block_width, x + w)
        x, row = x + w + GAP_MM, max(row, d)
    return [placed[i] for i in range(len(footprints))], block_width, y + row


def _most_bytes() -> int:
    return length_of(MOST_TRIANGLES)


def _listed_triangles(path: str) -> int:
    """The triangles a binary STL as long as ``path`` would hold. A link is weighed
    itself, not what it points at: the read refuses a link, and weighing its target
    could refuse the plate first, as too large or as unreadable."""
    return max(0, (os.lstat(path).st_size - FACETS_AT) // FACET.itemsize)


def read_stl(path: str, name: str) -> PartMesh:
    """Read one binary STL, refusing what is not one in a sentence naming ``name``.

    Never reads more than a byte past what :data:`MOST_TRIANGLES` allows. A file
    whose length disagrees with the triangle count in its header is not read as
    anything, so neither an ASCII STL nor a truncated binary one gets through. A
    link, or anything but a plain file, is refused as not one without being
    waited on.
    """
    try:
        handle = open_plain(path)
    except ValueError:
        raise PlateError(
            f"The mesh of {name} is not a binary STL, so it cannot go on a plate."
        ) from None
    with handle:
        data = handle.read(_most_bytes() + 1)
    if len(data) > _most_bytes():
        raise PlateError(
            f"The mesh of {name} is larger than one plate takes, which is "
            f"{MOST_TRIANGLES:,} triangles."
        )
    count = facet_count(data, len(data))
    if count is None:
        raise PlateError(f"The mesh of {name} is not a binary STL, so it cannot go on a plate.")
    if count == 0:
        raise PlateError(f"The mesh of {name} holds no triangles, so it cannot go on a plate.")
    facets = np.frombuffer(data, dtype=FACET, count=count, offset=FACETS_AT)
    corners = facets["corners"].reshape(-1, 3)
    if not np.isfinite(corners).all():
        raise PlateError(f"The mesh of {name} holds a point that is not a number.")
    points, index = np.unique(corners, axis=0, return_inverse=True)
    return PartMesh(name, points.astype(np.float64), index.reshape(-1, 3))


def lay_out(sizes: Sequence[Size], names: Sequence[str], volume: BuildVolume) -> list[Slot]:
    """Each part's slot on the bed, in part order, or a :class:`PlateError`.

    The parts are set in rows, deepest first, left to right with
    :data:`GAP_MM` between them, and the whole block is centred on the bed.
    The block is held to the width and depth of :func:`~cadless.print_fit.room`
    rather than to the bed, since the slicer draws one skirt round the whole of
    it, and each part's last layer to the build height. They are laid out first
    as modelled, each turned a quarter only where that is the one way it fits
    the room, and where that overruns the room, once more with each part's
    shorter side along the bed's width where it fits that way, which stands
    narrow parts side by side. A refusal names the size of each layout tried.
    Each part is also held to the reach the slicer fills from a part's middle,
    which is the part's own and not the block's, since each is its own object.
    Rows rather than a closer packing because the question asked of a plate is
    whether one of each part fits, and a layout a reader can predict makes a
    refusal one they can check.
    """
    space = room(volume)
    width, depth, height = space.width, space.depth, volume.height
    bed = f"{printer_size(volume.width, volume.depth)} mm bed"
    skirt = f"the skirt the slicer draws {mm(SKIRT_REACH_MM)} mm round the parts"
    sides: list[tuple[float, float]] = []
    for (w, d, h), name in zip(sizes, names, strict=True):
        if h > height + SLACK_MM:
            tall, _ = mm_against(h, height, exact=True)
            raise PlateError(
                f"{name} is {tall} mm tall, and the printer builds {printer_size(height)} mm high."
            )
        if last_layer_top(h, volume.first_layer, volume.layer) > height + SLACK_MM:
            tall, ends = last_layer_against(h, volume)
            raise PlateError(
                f"{name} is {tall} mm tall, and sliced in layers its last one would end at "
                f"{ends} mm, above the {printer_size(height)} mm the printer builds."
            )
        if not (fits(w, d, width, depth) or fits(d, w, width, depth)):
            part, most = footprint_against(w, d, width, depth)
            raise PlateError(
                f"{name} is {part[0]} x {part[1]} mm, larger either way round than the "
                f"{most[0]} x {most[1]} mm a part can take of the {bed}, which keeps room "
                f"for {skirt}."
            )
        if not within_reach(w, d):
            far, most = reach_said(w, d)
            raise PlateError(
                f"{name} is {mm(w)} x {mm(d)} mm, and its corners lie {far} mm from its "
                f"middle; the slicer cannot fill a part reaching more than {most} mm from "
                "its middle."
            )
        sides.append((w, d))

    layouts = [[_as_modelled(w, d, width, depth) for w, d in sides]]
    narrow = [_shorter_along_x(w, d, width, depth) for w, d in sides]
    if narrow != layouts[0]:
        layouts.append(narrow)
    tried: list[tuple[float, float]] = []
    for footprints in layouts:
        corners, block_width, block_depth = _rows(footprints, width)
        if block_depth <= depth + SLACK_MM:
            left = (volume.width - block_width) / 2
            front = (volume.depth - block_depth) / 2
            return [
                Slot(left + x, front + y, turned)
                for (x, y), (_, _, turned) in zip(corners, footprints, strict=True)
            ]
        tried.append((block_width, block_depth))
    # The room's depth as finely as the nearest overrun needs it.
    nearest = min(block_depth for _, block_depth in tried)
    _, most_depth = mm_against(nearest, depth)
    taken = [f"{mm_against(w, width)[0]} x {mm_against(d, depth)[0]} mm" for w, d in tried]
    said = (
        taken[0]
        if len(taken) == 1
        else f"{taken[0]}, and {taken[1]} with each part's shorter side along the bed's "
        "width where it fits that way"
    )
    raise PlateError(
        f"The {len(sides)} parts need more than one plate: laid out in rows they take "
        f"{said}, and one plate holds at most {mm_within(width)} x {most_depth} mm of the {bed}, "
        f"which keeps room for {skirt}."
    )


def _placed(part: PartMesh, slot: Slot) -> np.ndarray:
    """The part's points moved into its slot and set down on the bed."""
    local = part.points - part.points.min(axis=0)
    if slot.turned:
        deepest = float(local[:, 1].max())
        return np.column_stack((slot.x + deepest - local[:, 1], slot.y + local[:, 0], local[:, 2]))
    return local + (slot.x, slot.y, 0.0)


def _write_rows(stream: IO[bytes], row: str, values: np.ndarray) -> None:
    for start in range(0, len(values), _ROWS):
        block = values[start : start + _ROWS]
        stream.write((row * len(block) % tuple(block.ravel().tolist())).encode())


def write_3mf(parts: Sequence[PartMesh], slots: Sequence[Slot], path: str) -> None:
    """Write the parts, each in its slot, as one 3MF with one named object apiece.

    The placement is baked into the vertices and every build item is left
    untransformed, so the file says where each part is in one place only.
    """
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", _CONTENT_TYPES)
        archive.writestr("_rels/.rels", _RELS)
        with archive.open("3D/3dmodel.model", "w") as stream:
            stream.write(
                (
                    '<?xml version="1.0" encoding="UTF-8"?>'
                    f'<model unit="millimeter" xml:lang="en-US" xmlns="{_MODEL_NS}"><resources>'
                ).encode()
            )
            for number, (part, slot) in enumerate(zip(parts, slots, strict=True), start=1):
                stream.write(
                    f'<object id="{number}" name={quoteattr(part.name)} type="model">'
                    "<mesh><vertices>".encode()
                )
                _write_rows(stream, '<vertex x="%.6f" y="%.6f" z="%.6f"/>', _placed(part, slot))
                stream.write(b"</vertices><triangles>")
                _write_rows(stream, '<triangle v1="%d" v2="%d" v3="%d"/>', part.triangles)
                stream.write(b"</triangles></mesh></object>")
            stream.write(b"</resources><build>")
            stream.write(
                "".join(f'<item objectid="{n}"/>' for n in range(1, len(parts) + 1)).encode()
            )
            stream.write(b"</build></model>")


def make_plate(
    paths: Sequence[str], names: Sequence[str], volume: BuildVolume, out_path: str
) -> str | None:
    """Write the plate to ``out_path``, or return why the parts cannot share one.

    Nothing is written when the answer is a refusal, so a refusal never leaves a
    plate behind for anything to pick up.
    """
    names = [
        f"part {number}" if _NOT_XML.search(name) else name
        for number, name in enumerate(names, start=1)
    ]
    try:
        total = sum(_listed_triangles(path) for path in paths)
        if total > MOST_TRIANGLES:
            raise PlateError(
                f"The parts' meshes hold {total:,} triangles together; one plate takes at "
                f"most {MOST_TRIANGLES:,}."
            )
        parts: list[PartMesh] = []
        for path, name in zip(paths, names, strict=True):
            parts.append(read_stl(path, name))
            # Counted again as read: a file replaced after its size was taken
            # is still held to the same cap.
            total = sum(len(part.triangles) for part in parts)
            if total > MOST_TRIANGLES:
                raise PlateError(
                    f"The parts' meshes hold more than {MOST_TRIANGLES:,} triangles together, "
                    "which is the most one plate takes."
                )
        slots = lay_out([part.size for part in parts], names, volume)
    except PlateError as refusal:
        return str(refusal)
    except OSError as error:
        # A part replaced or removed after the caller listed it: said as a
        # sentence to slice again, not a server error, and logged for whoever
        # runs this, since the sentence leaves the reason out.
        logger.warning("a plate could not read a part's mesh: %s", error)
        return "A part's mesh could not be read from disk, so no plate was made. Slice it again."
    write_3mf(parts, slots, out_path)
    return None
