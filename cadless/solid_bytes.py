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

from OCP.BinTools import BinTools
from OCP.TopAbs import TopAbs_SOLID
from OCP.TopoDS import TopoDS_Shape


def encode(solid) -> bytes:
    """The bytes of ``solid``, a build123d shape."""
    stream = io.BytesIO()
    BinTools.Write_s(solid.wrapped, stream)
    return stream.getvalue()


def decode(data: bytes):
    """The one solid ``data`` holds, as a build123d ``Solid``.

    Raises ``ValueError`` where the bytes are not a solid's, or hold anything
    but one solid: a part is one solid, so anything else was not written as one.
    Raises it too where the solid is not closed and valid -- a defect the
    kernel's checker finds, or an edge not between exactly two faces. The
    kernel gives such a solid a volume all the same, of space it does not
    enclose, so measured it would enter the store as a verdict on nothing.
    Both are asked because the checker does not hold a solid to be manifold.
    A build keeps such a solid and its own verdict on it; only what is measured
    again is held to this.
    """
    from build123d import Solid  # noqa: PLC0415 - the kernel, only once there is a solid

    shape = TopoDS_Shape()
    try:
        BinTools.Read_s(shape, io.BytesIO(data))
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
