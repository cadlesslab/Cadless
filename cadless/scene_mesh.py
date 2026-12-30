"""The stored meshes as a viewer reads them: their bounds, and an assembly's merged coarse mesh.

Pure Python over the binary glTF the store keeps, with no kernel: the API reads
and writes these, and it never loads the kernel for a mesh.

**Frames.** A placement -- a member's pose, or a matrix in a scene document --
is in the build's frame: its own units, Z up, millimetres where its scale is
one. A stored mesh is a glTF scene, Y up, in glTF metres, one of which is a
thousand of the build's units: the kernel's writer reads the build's units as
millimetres and turns Z up to Y up in the file's own nodes. So a placement is
carried into a mesh's frame by :data:`_TO_GLTF` on its way in, a mesh's bounds
are carried back by its inverse, and the merged mesh is written in the same
frame as the meshes it is made of: a viewer draws it as it draws any of them.

**Untrusted bytes.** A stored file is read as anyone's: every shape the reader
meets is checked before it is used, every way it can fail is a ``ValueError``,
and what a merge will hold is counted from the files' own accessor counts
before any array is decoded, so a file's claims bound the memory it can take.
"""

from __future__ import annotations

import json
import math
import os
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

#: A pose, ``(x, y, z, qx, qy, qz, qw)``, in the build's units.
Pose = Sequence[float]
#: A box as its least and greatest corners, ``((x, y, z), (x, y, z))``, in the build's units.
Box = tuple[tuple[float, float, float], tuple[float, float, float]]

_GLB_HEADER = struct.Struct("<4sII")
_CHUNK = struct.Struct("<II")
#: How much of a file's start holds its header and the head of its JSON chunk.
HEAD_BYTES = _GLB_HEADER.size + _CHUNK.size
_JSON, _BIN = 0x4E4F534A, 0x004E4942
_TRIANGLES = 4
_FLOAT = 5126
_UINT32 = 5125
_INDEX_TYPES = {5121: np.uint8, 5123: np.uint16, _UINT32: np.uint32}
#: glTF's buffer view targets: vertex attributes, and the indices into them.
_ARRAY_BUFFER, _ELEMENT_ARRAY_BUFFER = 34962, 34963
#: Room for the merged file's header and its JSON, which names three accessors
#: and three views: far more than they take, so the size worked out before a
#: merge is never short of the file written.
_GLB_OVERHEAD = 1024
#: Bytes a merged vertex takes, with its normal and without, and an index.
_WITH_NORMAL, _BARE, _INDEX = 24, 12, 4
#: The most nodes a file may hold, and the most its node lists may name
#: altogether. A coarse mesh is one shape's handful; past this a file is no
#: mesh the store wrote. Only nodes a list names are walked, each once, so this
#: also bounds the walk and the uses of a mesh it draws.
MOST_NODES = 4096
#: The most primitives a file may draw over all its uses of its meshes. The
#: kernel's writer gives each face of a shape a primitive, and a coarse mesh is
#: drawn once, so a stored leaf's coarsest mesh holds as many as the shape has
#: faces. Set well past the faces of the largest kind of part the catalogs
#: hold, which a test draws whole, so real parts pass with room; a file past it
#: is no mesh the store wrote, and walking it would cost every scene that boxes it.
MOST_PRIMITIVE_USES = 16384
#: Largest magnitude a number in a file is read as: far past any length a build
#: places, and small enough that no product of two overflows a double.
_FARTHEST = 1e150

#: The build's frame as a mesh's: Z up turned to Y up, ``(x, y, z) -> (x, z, -y)``,
#: a thousand units made one glTF metre.
_TO_GLTF = np.array(
    [
        [0.001, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.001, 0.0],
        [0.0, -0.001, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
)
_FROM_GLTF = np.linalg.inv(_TO_GLTF)


class MergeTooLarge(ValueError):
    """A merge would be past what it may be: refused before any of it was put together."""


class UsesPast(ValueError):
    """A file draws more primitives over its uses of its meshes than its walk takes.

    ``most`` is the bound it passed: it draws at least one more, and how many
    more is not counted, since counting them is the walk refused.
    """

    def __init__(self, most: int) -> None:
        super().__init__(f"a glTF draws more than {most} primitives")
        self.most = most


class DrawnTooLarge(ValueError):
    """A mesh would build more points than asked: refused before any was decoded.

    ``held`` is how many it would build and ``most`` the bound it passed.
    """

    def __init__(self, held: int, most: int) -> None:
        super().__init__(f"{held:,} points to build, past the {most:,} allowed")
        self.held = held
        self.most = most


@dataclass(frozen=True)
class _Triangles:
    """One primitive's triangles in its file's scene frame: positions, normals, indices."""

    positions: np.ndarray
    normals: np.ndarray | None
    indices: np.ndarray


@dataclass(frozen=True)
class _Counted:
    """What one file's meshes draw, from its accessor counts alone: every use counted."""

    vertices: int
    indices: int
    normals: bool


def pose_matrix(pose: Pose) -> np.ndarray:
    """``pose`` as a 4x4 matrix in the build's frame.

    Raises ``ValueError`` unless it is seven finite numbers of a size a build
    places, the last four a turn of more than nought length.
    """
    if not isinstance(pose, list | tuple) or len(pose) != 7 or not all(map(_number, pose)):
        raise ValueError(f"a pose is seven finite numbers, not {pose!r}"[:300])
    x, y, z, qx, qy, qz, qw = (float(v) for v in pose)
    length = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if length == 0:
        raise ValueError("a pose's turn has no length")
    qx, qy, qz, qw = qx / length, qy / length, qz / length, qw / length
    return np.array(
        [
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw), x],
            [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw), y],
            [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy), z],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )


def column_major(matrix: np.ndarray) -> list[float]:
    """``matrix`` as the sixteen numbers glTF and three.js read, column by column."""
    return [float(v) for v in np.asarray(matrix).T.reshape(16)]


def json_length(head: bytes) -> int:
    """How long the JSON chunk is of the file whose first :data:`HEAD_BYTES` are ``head``.

    Raises ``ValueError`` where they are no binary glTF 2.0's.
    """
    if len(head) < HEAD_BYTES:
        raise ValueError("too short to be a binary glTF")
    magic, version, _length = _GLB_HEADER.unpack_from(head)
    size, kind = _CHUNK.unpack_from(head, _GLB_HEADER.size)
    if magic != b"glTF" or version != 2 or kind != _JSON:
        raise ValueError("no binary glTF 2.0")
    return size


def bounds(data: bytes) -> Box | None:
    """The box the binary glTF ``data`` draws in, in the build's frame; ``None`` for nothing.

    Read from each drawn position accessor's own ``min`` and ``max``, which glTF
    requires, the box of each draw's placed by its node: so ``data`` need hold only the file's header
    and JSON chunk. Raises ``ValueError`` where it is no binary glTF this reads.
    """
    document, _binary = _chunks(data, need_binary=False)
    accessors = _list(document, "accessors")
    corners: list[np.ndarray] = []
    for world, mesh in _drawn(document):
        lows, highs = [], []
        for primitive in _list(mesh, "primitives"):
            accessor = _item(accessors, _position_of(primitive), "accessor")
            low, high = accessor.get("min"), accessor.get("max")
            if not (_three_numbers(low) and _three_numbers(high)):
                raise ValueError("a position accessor has no bounds")
            lows.append(low)
            highs.append(high)
        if not lows:
            continue
        # One box a draw, placed once: a part's faces are its primitives, and
        # placing each one's box on its own would cost a matrix product a face.
        (x0, y0, z0), (x1, y1, z1) = np.min(lows, axis=0), np.max(highs, axis=0)
        box = np.array([[x, y, z, 1.0] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)])
        with np.errstate(over="ignore", invalid="ignore"):  # refused below, not warned of
            corners.append((_FROM_GLTF @ world @ box.T).T[:, :3])
    if not corners:
        return None
    every = np.vstack(corners)
    # Each number read is bounded, but not their product down a chain of nodes.
    if not np.isfinite(every).all():
        raise ValueError("a glTF's placed bounds are not finite numbers")
    return _as_box(every.min(axis=0), every.max(axis=0))


def placed_box(box: Box, matrix: np.ndarray) -> Box:
    """``box`` placed by ``matrix``, in the build's frame: the box of its eight corners moved."""
    (x0, y0, z0), (x1, y1, z1) = box
    corners = np.array([[x, y, z, 1.0] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)])
    moved = (matrix @ corners.T).T[:, :3]
    return _as_box(moved.min(axis=0), moved.max(axis=0))


def union(boxes: Sequence[Box]) -> Box | None:
    """The box holding every one of ``boxes``; ``None`` where there are none."""
    if not boxes:
        return None
    lows = np.array([low for low, _ in boxes]).min(axis=0)
    highs = np.array([high for _, high in boxes]).max(axis=0)
    return _as_box(lows, highs)


def merge(
    parts: Sequence[tuple[str, np.ndarray]], meshes: Mapping[str, bytes], *, most_bytes: int
) -> bytes:
    """One binary glTF drawing ``meshes[key]`` for each ``(key, matrix)`` of ``parts``, as one mesh.

    Each matrix places its mesh in the build's frame (:func:`pose_matrix`,
    composed down the tree). Every triangle is carried into one primitive, its
    positions and -- where every mesh has them -- its normals, so the whole
    draws as one mesh with one material, the viewer's own. The file is written
    in one order whatever the order of ``meshes``, so a merge of the same parts
    is the same file wherever the same arithmetic runs.

    Raises :class:`MergeTooLarge` where the merge would be past
    ``most_bytes``, worked out from the meshes' accessor counts before any of
    them is decoded; and ``ValueError`` where a mesh is no binary glTF of
    triangles this reads, nothing is drawn, or a placed position is not finite.
    Each distinct mesh is decoded once, however often it is placed.
    """
    used = list(dict.fromkeys(key for key, _ in parts))
    if any(key not in meshes for key in used):
        raise ValueError("a part names a mesh it was not given")
    counted = {key: _counted(meshes[key]) for key in used}
    vertices = sum(counted[key].vertices for key, _ in parts)
    indices = sum(counted[key].indices for key, _ in parts)
    if not indices:
        raise ValueError("the parts draw no triangles")
    with_normals = all(counted[key].normals for key in used)
    size = _GLB_OVERHEAD + vertices * (_WITH_NORMAL if with_normals else _BARE) + indices * _INDEX
    if size > most_bytes:
        raise MergeTooLarge(f"the merged mesh would be {size} bytes, past {most_bytes}")
    decoded = {key: _triangles(meshes[key]) for key in used}
    positions, normals, faces, base = [], [], [], 0
    for key, matrix in parts:
        placed = _TO_GLTF @ matrix @ _FROM_GLTF
        turn = np.linalg.inv(placed[:3, :3]).T
        for t in decoded[key]:
            # Each primitive's positions are already in its file's scene frame.
            positions.append((placed[:3, :3] @ t.positions.T).T + placed[:3, 3])
            if with_normals:
                normals.append(_unit((turn @ t.normals.T).T))
            faces.append(t.indices + base)
            base += len(t.positions)
    every = np.vstack(positions)
    if not np.isfinite(every).all() or np.abs(every).max() > np.finfo(np.float32).max:
        raise ValueError("a placed position is not a finite number")
    return _written(
        every.astype(np.float32),
        np.vstack(normals).astype(np.float32) if with_normals else None,
        np.concatenate(faces).astype(np.uint32),
    )


#: The turn the kernel's writer gives a file's root node: the build's Z up to
#: glTF's Y up, a quarter turn about X. Under it a file's positions are in the
#: build's own frame, in metres.
_ROOT_TURN = [-0.7071067811865475, 0.0, 0.0, 0.7071067811865475]
_METRES = 0.001


class InstancedTooLarge(ValueError):
    """The whole would be a larger file than its caller writes."""


def write_instanced(
    path: str | os.PathLike,
    solids: Sequence[str | os.PathLike],
    parts: Sequence[Mapping],
    *,
    most_bytes: int,
) -> int:
    """Write the binary glTF of a build kept in solids to ``path``; return its size.

    ``solids`` are the build's kept GLBs in the solids' order, each a solid at
    its own origin as the kernel's writer leaves one; ``parts`` its parts in
    part order, each ``{"name", "path", "group_ids", "color", "solid",
    "location"}``, the location twelve numbers in millimetres. The file is laid
    out as the kernel's writer lays out a whole build: a root turning Z up to Y
    up, under it a node for each part and for each group, named as the parts
    name them, and each solid's mesh data held once however many parts place
    it. A part with a colour draws its solid with a material of that colour.

    No kernel and no mesh decoded: each solid's binary chunk is copied as it
    is, one file at a time, so the memory held is the largest solid's and the
    document's. Raises :class:`InstancedTooLarge`, with nothing written, where
    the file would be past ``most_bytes`` -- before the document is put
    together, where the solids' mesh data and what the parts add at the least
    already say so -- and ``ValueError`` where a solid is no binary glTF this
    reads or a part places none of them.
    """
    # The solids' mesh data is copied whole, so its size is the least the file
    # can be: read from each file's two headers, before any is read further.
    least = _GLB_HEADER.size + 2 * _CHUNK.size + sum(_binary_chunk(solid)[1] for solid in solids)
    if least > most_bytes:
        raise InstancedTooLarge(f"the whole would be {least} bytes or more, past {most_bytes}")
    document: dict = {
        "asset": {"version": "2.0", "generator": "cadless instanced assembly"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"children": [], "rotation": list(_ROOT_TURN)}],
        "meshes": [],
        "accessors": [],
        "bufferViews": [],
        "buffers": [{"byteLength": 0}],
    }
    materials: list[dict] = []
    # For each solid: where its binary chunk lies in its file, and what it draws,
    # each a mesh of the whole and the matrix placing it under a part's node.
    chunks: list[tuple[int, int]] = []
    draws: list[list[tuple[np.ndarray, int]]] = []
    offset = 0
    for solid in solids:
        chunk, drawn = _taken(document, solid, offset)
        chunks.append(chunk)
        draws.append(drawn)
        offset += chunk[1]
    # What the parts add to the document at the least, before any of it is
    # made: a part of a colour draws its solid with primitives of its own, so
    # many coloured parts of a solid of many faces are that many times its
    # primitives, which held as objects is far more than the file would be.
    for part in parts:
        solid = part.get("solid")
        if type(solid) is not int or not 0 <= solid < len(draws):
            continue  # refused below, as the part it is
        least += _NODE_LEAST
        if part.get("color") is not None:
            least += _PRIMITIVE_LEAST * sum(
                len(document["meshes"][mesh]["primitives"]) for _, mesh in draws[solid]
            )
        if least > most_bytes:
            raise InstancedTooLarge(f"the whole would be {least} bytes or more, past {most_bytes}")
    document["buffers"][0]["byteLength"] = offset

    def node_of(part: Mapping) -> int:
        solid = part.get("solid")
        if type(solid) is not int or not 0 <= solid < len(draws):
            raise ValueError(f"a part places solid {solid!r}, which is not kept")
        rows = [float(v) for v in part["location"]]
        if len(rows) != 12 or not all(math.isfinite(v) for v in rows):
            raise ValueError("a part's location is not twelve finite numbers")
        placed = np.array([rows[0:4], rows[4:8], rows[8:12], [0.0, 0.0, 0.0, 1.0]])
        placed[:3, 3] *= _METRES
        node: dict = {"name": str(part.get("name", "")), "matrix": column_major(placed)}
        tint = None
        if part.get("color") is not None:
            rgba = [float(c) for c in part["color"]]
            tint = len(materials)
            materials.append({"pbrMetallicRoughness": {"baseColorFactor": rgba}})
        uses = []
        for local, mesh in draws[solid]:
            if tint is not None:
                painted = [
                    {**primitive, "material": tint}
                    for primitive in document["meshes"][mesh]["primitives"]
                ]
                document["meshes"].append({"primitives": painted})
                mesh = len(document["meshes"]) - 1
            uses.append((local, mesh))
        if len(uses) == 1 and np.allclose(uses[0][0], np.eye(4), atol=1e-12):
            node["mesh"] = uses[0][1]
        else:
            at = len(document["nodes"])
            node["children"] = list(range(at + 1, at + 1 + len(uses)))
            document["nodes"].append(node)
            document["nodes"].extend(
                {"matrix": column_major(local), "mesh": mesh} for local, mesh in uses
            )
            return at
        document["nodes"].append(node)
        return len(document["nodes"]) - 1

    def gather(members: list[Mapping], depth: int) -> list[int]:
        """The nodes of ``members`` under their groups from ``depth`` down, as the
        kernel's whole groups a build's parts: a group is one run of parts."""
        children: list[int] = []
        start = 0
        while start < len(members):
            part = members[start]
            ids = list(part.get("group_ids") or ())
            if len(ids) <= depth:
                children.append(node_of(part))
                start += 1
                continue
            end = start
            while end < len(members):
                other = list(members[end].get("group_ids") or ())
                if len(other) <= depth or other[depth] != ids[depth]:
                    break
                end += 1
            inner = gather(list(members[start:end]), depth + 1)
            names = list(part.get("path") or ())
            document["nodes"].append(
                {"name": str(names[depth]) if depth < len(names) else "", "children": inner}
            )
            children.append(len(document["nodes"]) - 1)
            start = end
        return children

    document["nodes"][0]["children"] = gather(list(parts), 0)
    if not document["nodes"][0]["children"]:
        raise ValueError("the parts draw nothing")
    if materials:
        document["materials"] = materials
    text = json.dumps(document, separators=(",", ":"), allow_nan=False).encode()
    text += b" " * (-len(text) % 4)
    total = _GLB_HEADER.size + 2 * _CHUNK.size + len(text) + offset
    if total > most_bytes:
        raise InstancedTooLarge(f"the whole would be {total} bytes, past {most_bytes}")
    with open(path, "xb") as out:
        out.write(_GLB_HEADER.pack(b"glTF", 2, total))
        out.write(_CHUNK.pack(len(text), _JSON))
        out.write(text)
        out.write(_CHUNK.pack(offset, _BIN))
        for solid, (at, length) in zip(solids, chunks, strict=True):
            with open(solid, "rb") as held:
                held.seek(at)
                left = length
                while left:
                    block = held.read(min(left, 1 << 20))
                    if not block:
                        raise ValueError("a solid's binary chunk ends before its length")
                    out.write(block)
                    left -= len(block)
    return total


#: The fewest bytes a part's node takes in the whole's JSON, its name empty and
#: each of its matrix's numbers as short as one is written; and a primitive
#: drawn with a material, naming no attribute.
_NODE_LEAST = 80
_PRIMITIVE_LEAST = 38


def _binary_chunk(solid: str | os.PathLike) -> tuple[int, int]:
    """Where the binary chunk of the binary glTF at ``solid`` lies in its file, and its
    length, read from the file's headers alone."""
    with open(solid, "rb") as held:
        size = json_length(held.read(HEAD_BYTES))
        held.seek(HEAD_BYTES + size)
        head = held.read(_CHUNK.size)
    if len(head) < _CHUNK.size:
        raise ValueError("a binary glTF holds no binary chunk")
    length, kind = _CHUNK.unpack(head)
    if kind != _BIN or length % 4:
        raise ValueError("a binary glTF holds no binary chunk a whole can copy")
    return HEAD_BYTES + size + _CHUNK.size, length


def _taken(
    document: dict, solid: str | os.PathLike, offset: int
) -> tuple[tuple[int, int], list[tuple[np.ndarray, int]]]:
    """Take the solid at ``solid`` into ``document``, its mesh data to lie ``offset``
    bytes into the whole's: where its binary chunk lies in its own file and
    that chunk's length, and what it draws, each a mesh of ``document`` and the
    matrix placing it under a part's node."""
    at, length = _binary_chunk(solid)
    with open(solid, "rb") as held:
        own, _ = _chunks(held.read(at - _CHUNK.size), need_binary=False)
    views, accessors = len(document["bufferViews"]), len(document["accessors"])
    own_views, own_accessors = len(_list(own, "bufferViews")), len(_list(own, "accessors"))
    for view in _list(own, "bufferViews"):
        if not isinstance(view, dict) or view.get("buffer", 0) != 0:
            raise ValueError("a solid's mesh data is not in its one binary chunk")
        end = _offset(view.get("byteOffset", 0)) + _offset(view.get("byteLength"))
        if end > length:
            raise ValueError("a buffer view runs past its binary chunk")
        moved = {**view, "buffer": 0, "byteOffset": offset + _offset(view.get("byteOffset", 0))}
        document["bufferViews"].append(moved)
    for accessor in _list(own, "accessors"):
        if not isinstance(accessor, dict) or "sparse" in accessor:
            raise ValueError("an accessor is not one a whole can copy")
        moved = dict(accessor)
        if "bufferView" in moved:
            moved["bufferView"] = views + _below(moved["bufferView"], own_views)
        document["accessors"].append(moved)
    from_root = np.linalg.inv(pose_matrix([0.0, 0.0, 0.0, *_ROOT_TURN]))
    drawn: list[tuple[np.ndarray, int]] = []
    copied: dict[int, int] = {}
    for world, mesh in _drawn(own):
        if id(mesh) not in copied:
            copied[id(mesh)] = len(document["meshes"])
            document["meshes"].append(
                {
                    "primitives": [
                        _moved_primitive(p, accessors, own_accessors)
                        for p in _list(mesh, "primitives")
                    ]
                }
            )
        drawn.append((from_root @ world, copied[id(mesh)]))
    return (at, length), drawn


def check_instanced(solid: str | os.PathLike) -> None:
    """Raise ``ValueError`` where :func:`write_instanced` could not take the solid at
    ``solid`` into a whole: no binary glTF it reads, or one drawing more than it
    places. For a caller that has the solids one at a time, long before the
    whole is written."""
    _taken({"bufferViews": [], "accessors": [], "meshes": []}, solid, 0)


def _below(value: object, count: int) -> int:
    if type(value) is not int or not 0 <= value < count:
        raise ValueError("a file names something it does not hold")
    return value


def _moved_primitive(primitive: object, accessors: int, held: int) -> dict:
    """``primitive`` naming its accessors, of the ``held`` its file holds, as the whole
    numbers them from ``accessors`` on; its material left out."""
    if not isinstance(primitive, dict) or not isinstance(primitive.get("attributes"), dict):
        raise ValueError("a primitive is not an object with attributes")
    if primitive.get("mode", _TRIANGLES) != _TRIANGLES:
        raise ValueError("a mesh draws something other than triangles")
    moved: dict = {
        "attributes": {
            str(name): accessors + _below(at, held) for name, at in primitive["attributes"].items()
        },
        "mode": _TRIANGLES,
    }
    if "indices" in primitive:
        moved["indices"] = accessors + _below(primitive["indices"], held)
    return moved


def drawn_counts(data: bytes, *, most_uses: int) -> tuple[int, int]:
    """``(triangles, points)`` the binary glTF ``data`` draws over every use of its
    meshes, counted from its JSON alone: nothing of its binary is decoded.

    A point is counted once a use of its primitive, as :func:`drawn_mesh` builds
    them. The walk is held to ``most_uses`` primitive uses in place of
    :data:`MOST_PRIMITIVE_USES`, so a caller whose bound is on triangles can
    take a solid of as many faces as that bound, each face at least a
    triangle. Raises ``ValueError`` where it is no binary glTF of triangles
    this reads.
    """
    counted = _counted(data, most_uses=most_uses)
    return counted.indices // 3, counted.vertices


def drawn_mesh(data: bytes, *, most_uses: int, most_points: int) -> tuple[np.ndarray, np.ndarray]:
    """Every triangle ``data`` draws, once per use of its meshes, as one mesh in the build's frame.

    ``(points, triangles)``: an ``(n, 3)`` array of the build's units, Z up,
    and an ``(m, 3)`` array of indices into it, each draw's indices offset by
    the points before it. Read as :func:`merge` reads a mesh, so a file is held
    to the same walk and the same checks, its primitive uses to ``most_uses``.
    Raises :class:`DrawnTooLarge` where it would build more than
    ``most_points`` points, counted before any of its binary is decoded: a
    file's points need not be the corners of its triangles, so bounding its
    triangles alone does not bound them. ``ValueError`` where it is no binary
    glTF of triangles this reads, or a point placed by its nodes is not a
    finite number.
    """
    counted = _counted(data, most_uses=most_uses)
    if counted.vertices > most_points:
        raise DrawnTooLarge(counted.vertices, most_points)
    points, faces, base = [], [], 0
    for drawn in _triangles(data, most_uses=most_uses):
        points.append(drawn.positions)
        faces.append(drawn.indices.reshape(-1, 3) + base)
        base += len(drawn.positions)
    if not points:
        return np.empty((0, 3)), np.empty((0, 3), dtype=np.int64)
    with np.errstate(over="ignore", invalid="ignore"):  # refused below, not warned of
        built = np.vstack(points) @ _FROM_GLTF[:3, :3].T
    if not np.isfinite(built).all():
        raise ValueError("a placed position is not a finite number")
    return built, np.vstack(faces)


def _unit(vectors: np.ndarray) -> np.ndarray:
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    lengths[lengths == 0] = 1.0
    return vectors / lengths


def _written(positions: np.ndarray, normals: np.ndarray | None, indices: np.ndarray) -> bytes:
    """One primitive's arrays as a binary glTF, its JSON written in one order whatever made it."""
    blobs = [positions.astype("<f4").tobytes()]
    attributes = {"POSITION": 0}
    accessors = [
        {
            "bufferView": 0,
            "componentType": _FLOAT,
            "count": len(positions),
            "type": "VEC3",
            "min": [float(v) for v in positions.min(axis=0)],
            "max": [float(v) for v in positions.max(axis=0)],
        }
    ]
    if normals is not None:
        blobs.append(normals.astype("<f4").tobytes())
        attributes["NORMAL"] = 1
        accessors.append(
            {"bufferView": 1, "componentType": _FLOAT, "count": len(normals), "type": "VEC3"}
        )
    blobs.append(indices.astype("<u4").tobytes())
    accessors.append(
        {
            "bufferView": len(blobs) - 1,
            "componentType": _UINT32,
            "count": len(indices),
            "type": "SCALAR",
        }
    )
    views, offset = [], 0
    for at, blob in enumerate(blobs):
        target = _ELEMENT_ARRAY_BUFFER if at == len(blobs) - 1 else _ARRAY_BUFFER
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(blob), "target": target})
        offset += len(blob)  # each a multiple of four bytes: floats and 32-bit indices
    document = {
        "asset": {"version": "2.0", "generator": "cadless merged coarse mesh"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [
            {
                "primitives": [
                    {"attributes": attributes, "indices": len(accessors) - 1, "mode": _TRIANGLES}
                ]
            }
        ],
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": offset}],
    }
    text = json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    text += b" " * (-len(text) % 4)
    binary = b"".join(blobs)
    total = _GLB_HEADER.size + 2 * _CHUNK.size + len(text) + len(binary)
    return b"".join(
        [
            _GLB_HEADER.pack(b"glTF", 2, total),
            _CHUNK.pack(len(text), _JSON),
            text,
            _CHUNK.pack(len(binary), _BIN),
            binary,
        ]
    )


def _chunks(data: bytes, *, need_binary: bool = True) -> tuple[dict, bytes]:
    """``data``'s JSON, and its binary chunk where it holds one whole.

    Where ``need_binary`` is false, ``data`` may stop at the JSON chunk's end,
    as a file's head read for its bounds does.
    """
    size = json_length(data)
    if HEAD_BYTES + size > len(data):
        raise ValueError("a binary glTF's JSON runs past what was read")
    try:
        document = json.loads(data[HEAD_BYTES : HEAD_BYTES + size])
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
        raise ValueError("a binary glTF's JSON does not read") from None
    if not isinstance(document, dict):
        raise ValueError("a binary glTF's JSON is not an object")
    at = HEAD_BYTES + size
    binary = b""
    if at + _CHUNK.size <= len(data):
        length, kind = _CHUNK.unpack_from(data, at)
        if kind == _BIN and at + _CHUNK.size + length <= len(data):
            binary = data[at + _CHUNK.size : at + _CHUNK.size + length]
    if need_binary and not binary:
        raise ValueError("a binary glTF holds no binary chunk")
    return document, binary


def _drawn(document: dict, most_uses: int = MOST_PRIMITIVE_USES) -> list[tuple[np.ndarray, dict]]:
    """Each use of a mesh the default scene draws, with the matrix placing it in the scene's frame.

    A node met twice -- a cycle, or a node shared, which glTF forbids -- is
    refused, so a file cannot hold the walk. So, before anything is walked, is
    a file of more than :data:`MOST_NODES` nodes; as each list is met, lists
    naming more than that many altogether; and as it is walked, a file drawing
    more than :data:`MOST_PRIMITIVE_USES` primitives over all its uses of its
    meshes, since each use of a mesh is each of its primitives again; or than
    ``most_uses``, where a caller names its own.
    """
    nodes, meshes, scenes = (_list(document, name) for name in ("nodes", "meshes", "scenes"))
    if len(nodes) > MOST_NODES:
        raise ValueError(f"a glTF holds more than {MOST_NODES} nodes")
    scene = _item(scenes, document.get("scene", 0), "scene") if scenes else {"nodes": []}
    drawn: list[tuple[np.ndarray, dict]] = []
    seen: set[int] = set()
    uses = 0
    listed = _Listed()
    ahead = [(at, np.eye(4)) for at in reversed(listed(scene, "nodes"))]
    while ahead:
        at, parent = ahead.pop()
        node = _item(nodes, at, "node")
        if at in seen:
            raise ValueError("a glTF's nodes are not a tree")
        seen.add(at)
        world = parent @ _local(node)
        if "mesh" in node:
            mesh = _item(meshes, node["mesh"], "mesh")
            uses += len(_list(mesh, "primitives"))
            if uses > most_uses:
                raise UsesPast(most_uses)
            drawn.append((world, mesh))
        ahead.extend((child, world) for child in reversed(listed(node, "children")))
    return drawn


class _Listed:
    """The node lists of one walk, refused once they list more than a file's nodes.

    Counted over the scene's list and every node's ``children`` together: in a
    tree each node is listed once, so a valid file lists fewer than it holds,
    and a file listing more -- an index again and again, over many nodes --
    would have the walk queue far more than it can visit.
    """

    def __init__(self) -> None:
        self.total = 0

    def __call__(self, holder: dict, name: str) -> list:
        found = _list(holder, name)
        self.total += len(found)
        if self.total > MOST_NODES:
            raise ValueError(f"a glTF's node lists name more than {MOST_NODES} nodes")
        return found


def _local(node: dict) -> np.ndarray:
    if "matrix" in node:
        values = node["matrix"]
        if not (isinstance(values, list) and len(values) == 16 and all(map(_number, values))):
            raise ValueError("a node's matrix is not sixteen numbers")
        return np.array(values, dtype=float).reshape(4, 4).T
    t = node.get("translation", [0.0, 0.0, 0.0])
    r = node.get("rotation", [0.0, 0.0, 0.0, 1.0])
    s = node.get("scale", [1.0, 1.0, 1.0])
    if not (_three_numbers(t) and _three_numbers(s)):
        raise ValueError("a node's placement is not numbers")
    if not (isinstance(r, list) and len(r) == 4 and all(map(_number, r))):
        raise ValueError("a node's rotation is not four numbers")
    turned = pose_matrix([*t, *r]) if any(r[:3]) or r[3] != 1 else _moved(t)
    return turned @ np.diag([float(s[0]), float(s[1]), float(s[2]), 1.0])


def _moved(t: Sequence[float]) -> np.ndarray:
    matrix = np.eye(4)
    matrix[:3, 3] = [float(v) for v in t]
    return matrix


def _primitives(
    document: dict, most_uses: int = MOST_PRIMITIVE_USES
) -> list[tuple[np.ndarray, dict]]:
    """Each triangle primitive the default scene draws, once per use, with its placing matrix."""
    out = []
    for world, mesh in _drawn(document, most_uses):
        for primitive in _list(mesh, "primitives"):
            if not isinstance(primitive, dict):
                raise ValueError("a primitive is not an object")
            if primitive.get("mode", _TRIANGLES) != _TRIANGLES:
                raise ValueError("a mesh draws something other than triangles")
            out.append((world, primitive))
    return out


def _counted(data: bytes, most_uses: int = MOST_PRIMITIVE_USES) -> _Counted:
    """What ``data`` draws, counted from its JSON alone: nothing of its binary is decoded."""
    document, _binary = _chunks(data)
    accessors = _list(document, "accessors")
    vertices = indices = 0
    normals = True
    for _world, primitive in _primitives(document, most_uses):
        count = _count(_item(accessors, _position_of(primitive), "accessor"))
        vertices += count
        if "indices" in primitive:
            indices += _count(_item(accessors, primitive["indices"], "accessor"))
        else:
            indices += count
        normals = normals and "NORMAL" in primitive["attributes"]
    return _Counted(vertices, indices, normals)


def _triangles(data: bytes, most_uses: int = MOST_PRIMITIVE_USES) -> list[_Triangles]:
    """Every triangle primitive ``data`` draws, once per use, carried into its scene's frame."""
    document, binary = _chunks(data)
    accessors, views = _list(document, "accessors"), _list(document, "bufferViews")
    out = []
    for world, primitive in _primitives(document, most_uses):
        positions = _read(accessors, views, binary, _position_of(primitive), "VEC3")
        attributes = primitive["attributes"]
        normals = (
            _read(accessors, views, binary, attributes["NORMAL"], "VEC3")
            if "NORMAL" in attributes
            else None
        )
        if normals is not None and len(normals) != len(positions):
            raise ValueError("a primitive's normals are not one a position")
        if "indices" in primitive:
            indices = _read(accessors, views, binary, primitive["indices"], "SCALAR")
            indices = indices.astype(np.int64)
        else:
            indices = np.arange(len(positions), dtype=np.int64)
        if len(indices) % 3:
            raise ValueError("a primitive's indices are not whole triangles")
        if len(indices) and (indices.min() < 0 or indices.max() >= len(positions)):
            raise ValueError("a primitive's indices reach past its positions")
        moved = (world[:3, :3] @ positions.T).T + world[:3, 3]
        turned = None if normals is None else (np.linalg.inv(world[:3, :3]).T @ normals.T).T
        out.append(_Triangles(moved, turned, indices))
    return out


def _read(accessors: list, views: list, binary: bytes, at: object, kind: str) -> np.ndarray:
    """The accessor ``at`` of ``binary``, refused where it reaches past its view or its buffer."""
    accessor = _item(accessors, at, "accessor")
    if accessor.get("type") != kind or "sparse" in accessor:
        raise ValueError(f"an accessor is not a plain {kind}")
    width = 3 if kind == "VEC3" else 1
    component = accessor.get("componentType")
    if kind == "VEC3":
        if component != _FLOAT:
            raise ValueError("a position or normal is not floats")
        dtype = np.dtype("<f4")
    elif component in _INDEX_TYPES:
        dtype = np.dtype(_INDEX_TYPES[component]).newbyteorder("<")
    else:
        raise ValueError("an index is not a whole number")
    count = _count(accessor)
    view = _item(views, accessor.get("bufferView"), "buffer view")
    if view.get("buffer", 0) != 0:
        raise ValueError("an accessor reads another buffer than the file's own")
    begins = _offset(view.get("byteOffset", 0))
    start = begins + _offset(accessor.get("byteOffset", 0))
    item = dtype.itemsize * width
    stride = _offset(view.get("byteStride", item)) or item
    if stride < item:
        raise ValueError("a buffer view's stride is shorter than what it holds")
    end = start + (stride * (count - 1) + item if count else 0)
    if end > begins + _offset(view.get("byteLength")) or end > len(binary):
        raise ValueError("an accessor reaches past its buffer")
    if not count:
        return np.zeros((0, width) if width > 1 else (0,), dtype=float)
    raw = np.frombuffer(binary, dtype=np.uint8, count=end - start, offset=start)
    rows = np.lib.stride_tricks.as_strided(raw, shape=(count, item), strides=(stride, 1))
    values = np.ascontiguousarray(rows).view(dtype).reshape(count, width)
    if kind == "VEC3":
        values = values.astype(float)
        if not np.isfinite(values).all():
            raise ValueError("a position or normal is not finite")
        return values
    return values.reshape(count)


def _position_of(primitive: object) -> object:
    if not isinstance(primitive, dict) or not isinstance(primitive.get("attributes"), dict):
        raise ValueError("a primitive has no attributes")
    if "POSITION" not in primitive["attributes"]:
        raise ValueError("a primitive has no positions")
    return primitive["attributes"]["POSITION"]


def _list(holder: dict, name: str) -> list:
    """``holder[name]``, a list where it is there, ``[]`` where it is not."""
    found = holder.get(name, [])
    if not isinstance(found, list):
        raise ValueError(f"a glTF's {name} is not a list")
    return found


def _item(items: object, at: object, what: str) -> dict:
    if not isinstance(items, list) or type(at) is not int or not 0 <= at < len(items):
        raise ValueError(f"a {what} is named that the file does not hold")
    found = items[at]
    if not isinstance(found, dict):
        raise ValueError(f"a {what} is not an object")
    return found


def _count(accessor: dict) -> int:
    count = accessor.get("count")
    if type(count) is not int or count < 0:
        raise ValueError("an accessor's count is not a count")
    return count


def _offset(value: object) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("an offset or length is not a count")
    return value


def _number(value: object) -> bool:
    """A finite number of a size this reads: a huge whole number or float is refused,
    never converted, as converting one past a double's range raises otherwise."""
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return -_FARTHEST < value < _FARTHEST
    return isinstance(value, float) and math.isfinite(value) and abs(value) < _FARTHEST


def _three_numbers(value: object) -> bool:
    return isinstance(value, list) and len(value) == 3 and all(map(_number, value))


def _as_box(low: np.ndarray, high: np.ndarray) -> Box:
    return (
        (float(low[0]), float(low[1]), float(low[2])),
        (float(high[0]), float(high[1]), float(high[2])),
    )
