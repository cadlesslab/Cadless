"""A part's solid as bytes and back, so it can be measured again apart from its build.

The verdict that enters the store is measured again where no item script runs,
from the solid the API holds (ADR-0011 rule 3), so the solid travels to the
measuring side as bytes. OCCT's binary BREP carries it exactly: what is decoded
is the solid that was encoded, and written again it is the same bytes.
Rejected: STEP, which reads back through a repairing reader with tolerances of
its own, so the solid measured could differ from the one served.
"""

from __future__ import annotations

import io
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
