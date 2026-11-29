"""A closed box written as a binary STL.

The plate is built from the parts' STL files, so a test of it needs files a
strict reader accepts: the right length for their triangle count, triangles
wound outward, and a shape whose size is known.
"""

from __future__ import annotations

import struct
from pathlib import Path


def box_stl(
    path: Path, origin: tuple[float, float, float], size: tuple[float, float, float]
) -> str:
    """Write a box with its lowest corner at ``origin`` and return the path."""
    (x0, y0, z0), (w, d, h) = origin, size
    corner = [(x0 + i * w, y0 + j * d, z0 + k * h) for k in (0, 1) for j in (0, 1) for i in (0, 1)]
    faces = [(0, 2, 1), (1, 2, 3), (4, 5, 6), (5, 7, 6), (0, 1, 4), (1, 5, 4)]
    faces += [(2, 6, 3), (3, 6, 7), (0, 4, 2), (2, 4, 6), (1, 3, 5), (3, 7, 5)]
    body = b"".join(
        struct.pack("<12fH", 0, 0, 0, *corner[a], *corner[b], *corner[c], 0) for a, b, c in faces
    )
    path.write_bytes(b"\0" * 80 + struct.pack("<I", len(faces)) + body)
    return str(path)
