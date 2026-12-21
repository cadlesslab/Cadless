"""Meshes as triangles, read from a stored GLB and written as STL, OBJ or 3MF.

A mesh here is two arrays: ``points``, ``(n, 3)`` millimetres in the build's
frame, Z up, and ``triangles``, ``(m, 3)`` indices into them, each wound
anticlockwise seen from outside. That is what a build's mesh is before it is
written as a GLB, and what every other format is written from, so a mesh read
back off the GLB a build kept can be written as any of them without the kernel:
this module imports none of it, and serves the process that answers requests.

A stored GLB is a build's product and is read as untrusted input, by the reader
the scene meshes are read with (:mod:`cadless.scene_mesh`): its walk is bounded
and refuses a node met twice, every accessor is checked inside the file, and
anything but finite triangles is refused. Here the file is held to a size before
any of it is read, its JSON to a few MiB, and its triangles are counted from
the JSON before any of its binary is decoded.
"""

from __future__ import annotations

import os
import re
import zipfile
from collections.abc import Sequence
from typing import IO

import numpy as np

from cadless.binary_stl import COUNT, FACET, HEADER
from cadless.plain_file import open_plain

#: JSON a stored GLB may take for each triangle its reader may build. The
#: kernel's writer gives each face of a solid a primitive, an accessor and a
#: view, some four hundred bytes of JSON, and each face is a triangle at least,
#: so a solid within a caller's triangle bound is within this of JSON.
JSON_BYTES_A_TRIANGLE = 1024
#: The most JSON read, whatever the bound: parsing it costs the process serving
#: requests several times its size. A solid past it is past any a print or a
#: drawing takes whole, and is read from its part files while they are kept.
MOST_JSON_BYTES = 64 << 20
#: Points a mesh may build for each triangle it may: three, its corners, once
#: a use of it, as an unshared mesh holds them. A file's points need not be
#: the corners of its triangles, so its triangles alone bound nothing of them.
POINTS_A_TRIANGLE = 3


class MeshUnread(ValueError):
    """A file is not a mesh this module reads, said without quoting it."""


class MeshTooLarge(ValueError):
    """Meshes would build more than their reader was allowed to.

    ``held`` is how many ``what`` -- triangles or points -- they would build,
    counted before any was built, and ``most`` the bound they passed, so a
    refusal can say both. Where ``at_least``, ``held`` is a floor: a file of
    more faces than the bound has triangles, each face at least one, and its
    walk stops at the bound rather than count past it.
    """

    def __init__(
        self, held: int, most: int, what: str = "triangles", *, at_least: bool = False
    ) -> None:
        said = f"more than {most:,} {what}" if at_least else f"{held:,} {what}"
        super().__init__(f"{said}, past the {most:,} allowed")
        self.held = held
        self.most = most
        self.what = what
        self.at_least = at_least


def glb_bytes(path: str | os.PathLike, most_bytes: int) -> bytes:
    """The bytes of the GLB at ``path``, held to ``most_bytes`` by the size of the file
    opened, before any of it is read; a link in its place is refused
    (``ValueError``), and ``OSError`` raised where it cannot be read."""
    with open_plain(path) as held:
        size = os.fstat(held.fileno()).st_size
        data = held.read(most_bytes + 1) if size <= most_bytes else b""
    if size > most_bytes or len(data) > most_bytes:
        raise MeshUnread(f"{os.path.basename(path)} is past {most_bytes} bytes")
    return data


def drawn_counts(data: bytes, *, most_triangles: int) -> tuple[int, int]:
    """``(triangles, points)`` a GLB's bytes draw, read from its JSON alone, its JSON
    and its primitive uses held to what ``most_triangles`` allows; raises
    :class:`MeshUnread` where they are no GLB this reads."""
    from cadless import scene_mesh  # noqa: PLC0415 - kept off import

    _hold_json(data, most_triangles)
    try:
        return scene_mesh.drawn_counts(data, most_uses=max(most_triangles, 1))
    except scene_mesh.UsesPast as past:
        raise MeshTooLarge(past.most + 1, most_triangles, at_least=True) from None
    except (ValueError, ArithmeticError) as unread:
        raise MeshUnread(f"not a mesh this reads: {unread}") from None


def glb_mesh(data: bytes, *, most_triangles: int) -> tuple:
    """The mesh a GLB's bytes hold, as ``(points, triangles)`` in the build's frame.

    Every mesh the file's scene draws, each where its nodes place it, in one
    pair of arrays. Its triangles and points are counted first, from its JSON,
    and past ``most_triangles`` triangles, or :data:`POINTS_A_TRIANGLE` times
    as many points, it raises :class:`MeshTooLarge` before any of its binary is
    decoded; :class:`MeshUnread` where it is no GLB of triangles this reads.
    """
    from cadless import scene_mesh  # noqa: PLC0415 - kept off import

    triangles, _points = drawn_counts(data, most_triangles=most_triangles)
    if triangles > most_triangles:
        raise MeshTooLarge(triangles, most_triangles)
    most_points = POINTS_A_TRIANGLE * most_triangles
    try:
        return scene_mesh.drawn_mesh(
            data, most_uses=max(most_triangles, 1), most_points=most_points
        )
    except scene_mesh.DrawnTooLarge as past:
        raise MeshTooLarge(past.held, past.most, "points") from None
    except (ValueError, ArithmeticError) as unread:
        raise MeshUnread(f"not a mesh this reads: {unread}") from None


def _hold_json(data: bytes, most_triangles: int) -> None:
    """Refuse a GLB whose JSON chunk says it is longer than ``most_triangles`` allows,
    before any of it is parsed."""
    from cadless import scene_mesh  # noqa: PLC0415 - kept off import

    try:
        length = scene_mesh.json_length(data)
    except ValueError as unread:
        raise MeshUnread(f"not a mesh this reads: {unread}") from None
    most = min(JSON_BYTES_A_TRIANGLE * max(most_triangles, 1), MOST_JSON_BYTES)
    if length > most:
        raise MeshUnread(f"its JSON is {length} bytes, past {most}")


def placed(points: np.ndarray, location: Sequence[float]) -> np.ndarray:
    """``points`` moved by ``location``: twelve numbers, three rows of a turn and a move."""
    rows = np.asarray(location, dtype=np.float64).reshape(3, 4)
    return points @ rows[:, :3].T + rows[:, 3]


def write_stl(path: str | os.PathLike, points: np.ndarray, triangles: np.ndarray) -> None:
    """Write the mesh as a binary STL, each facet's normal worked out from its corners."""
    corners = points[triangles]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, lengths, out=np.zeros_like(normals), where=lengths > 0)
    facets = np.zeros(len(triangles), dtype=FACET)
    facets["normal"] = normals
    facets["corners"] = corners
    with open(path, "wb") as fh:
        fh.write(b"\0" * HEADER)
        fh.write(COUNT.pack(len(facets)))
        fh.write(facets.tobytes())


def write_obj(
    path: str | os.PathLike, points: np.ndarray, triangles: np.ndarray, name: str
) -> None:
    """Write the mesh as a Wavefront OBJ: the minimal ``v``/``f`` form, indices from one."""
    with open(path, "w") as fh:
        fh.write(f"# Cadless export: {name}\n")
        for x, y, z in points.tolist():
            fh.write(f"v {x:.6g} {y:.6g} {z:.6g}\n")
        for a, b, c in triangles.tolist():
            fh.write(f"f {a + 1} {b + 1} {c + 1}\n")


#: Rows formatted at a time on their way into an archive.
_ROWS = 20_000

#: Characters XML 1.0 cannot carry.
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


def xml_name(name: str, number: int) -> str:
    """``name`` as a 3MF object may carry it, or ``part <number>`` where XML cannot:
    a name holding such a character would leave the file unreadable."""
    return f"part {number}" if _NOT_XML.search(name) else name


def _write_rows(stream: IO[bytes], row: str, values: np.ndarray) -> None:
    for start in range(0, len(values), _ROWS):
        block = values[start : start + _ROWS]
        stream.write((row * len(block) % tuple(block.ravel().tolist())).encode())


def write_3mf(
    path: str | os.PathLike, objects: Sequence[tuple[str, np.ndarray, np.ndarray]]
) -> None:
    """Write ``objects``, each ``(name, points, triangles)``, as one 3MF with one named
    object apiece, in millimetres.

    Each object's place is in its points and every build item is left
    untransformed, so the file says where each object is in one place only. The
    mesh is streamed into the archive rather than built as one string.
    """
    from xml.sax.saxutils import quoteattr  # noqa: PLC0415 - only once a 3MF is written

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
            for number, (name, points, triangles) in enumerate(objects, start=1):
                stream.write(
                    f'<object id="{number}" name={quoteattr(xml_name(name, number))} '
                    'type="model"><mesh><vertices>'.encode()
                )
                _write_rows(stream, '<vertex x="%.6f" y="%.6f" z="%.6f"/>', points)
                stream.write(b"</vertices><triangles>")
                _write_rows(stream, '<triangle v1="%d" v2="%d" v3="%d"/>', triangles)
                stream.write(b"</triangles></mesh></object>")
            stream.write(b"</resources><build>")
            stream.write(
                "".join(f'<item objectid="{n}"/>' for n in range(1, len(objects) + 1)).encode()
            )
            stream.write(b"</build></model>")
