"""A version's scene document: its tree of placements over each distinct item once.

What a viewer needs to draw a nested build without one whole-assembly file: the
items by key, each with the meshes it can be fetched by and a box to stand in
for it until they arrive, and the nodes placing them, each relative to its
parent. Worked out from the store's rows alone, so it is small and needs no
mesh but each leaf's coarsest.

The shape, version :data:`SCENE`::

    {"scene": 1, "unit": "mm", "scale": 1.0, "up": "z", "root": 0,
     "items": {key: {"name", "kind", "bbox", "mesh": {lod: {"bytes"}}}},
     "nodes": [{"item", "name", "children"?, "m"?, "use"?}]}

``nodes[root]`` is the version's own item, unplaced. Every other node is a
placement: ``m`` the sixteen numbers of its matrix, column by column, relative
to its parent; ``use`` the member's own, a whole ``unit`` unless the parent
opens it. A members item's node lists its ``children`` by index. ``bbox`` is
the least and greatest corners in the item's own frame, or ``None`` where no
mesh of it reads.

**Frames.** ``m`` and ``bbox`` are in the build's frame: Z up, in the units the
build was written in, which a stored solid keeps; ``scale`` takes those units
to millimetres, so an item authored in metres reads ``1000.0``. A mesh is a
glTF scene, Y up, one glTF metre a thousand of the build's units, the frame
:mod:`cadless.scene_mesh` describes: a viewer turns each mesh into the build's
frame once, places it by ``m``, and scales the whole by ``scale``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

from cadless.scene_mesh import Box, column_major, placed_box, pose_matrix, union
from cadless.solid_store import LEVELS, MERGED_LOD
from cadless.store import StoredNode

#: The scene document's own version, which a reader checks before reading on.
SCENE = 1
#: The lods a mesh is served at, each by the file of an entry it names.
LOD_FILES = {f"lod{level}": file for level, file in enumerate(LEVELS)}
_KINDS = {"solid": "leaf", "members": "assembly", "opaque": "opaque"}
_UNIT = "unit"
#: Decimals a matrix and a box are written to: a pose is canonical to six, and a
#: matrix's turn, worked out from it, is held to a few more so it stays a turn.
_MATRIX_DECIMALS, _BOX_DECIMALS = 9, 6


def item_meshes(node: StoredNode) -> dict[str, dict]:
    """The lods ``node`` can be fetched at, each with its size: every level of a leaf's,
    and of a members node, the merged coarse mesh where it has one."""
    meshes = {}
    for blob in node.blobs:
        if blob.kind != "glb" or not blob.lod:
            continue
        if node.kind == "members":
            if blob.lod == MERGED_LOD:
                meshes["lod2"] = {"bytes": blob.bytes}
            continue
        for lod, file in LOD_FILES.items():
            if blob.path.endswith(f"/{file}"):
                meshes[lod] = {"bytes": blob.bytes}
    return dict(sorted(meshes.items()))


def scene_document(
    root: str,
    nodes: Mapping[str, StoredNode],
    *,
    name: str,
    scale: float,
    leaf_box: Callable[[StoredNode], Box | None],
    most: int,
) -> dict:
    """The scene document of the tree under ``root``, whose nodes by key are ``nodes``.

    ``name`` names the root, every other item named by the first placement
    of it met, depth first; ``scale`` takes the build's units to millimetres.
    ``leaf_box`` gives a leaf's box, or ``None``; a
    members item's is its members' boxes placed, ``None`` where none of them
    has one. Raises ``OverflowError`` past ``most`` placements, before any more
    are made: a node shared down a tree multiplies what it places.
    """
    items: dict[str, dict] = {}
    boxes = _boxes(root, nodes, leaf_box)

    def item(key: str, called: str) -> None:
        if key in items:
            return
        node = nodes.get(key)
        items[key] = {
            "name": called,
            "kind": "missing" if node is None else _KINDS.get(node.kind, node.kind),
            "bbox": _written_box(boxes.get(key)),
            "mesh": {} if node is None else item_meshes(node),
        }

    item(root, name)
    placed: list[dict] = [{"item": root, "name": name}]
    ahead = [(0, member) for member in reversed(_members(nodes.get(root)))]
    if root in nodes and nodes[root].kind == "members":
        placed[0]["children"] = []
    while ahead:
        parent, member = ahead.pop()
        if len(placed) > most:
            raise OverflowError(f"the scene places more than {most} nodes")
        key = member["key"]
        item(key, member["name"])
        node = {
            "item": key,
            "name": member["name"],
            "m": [round(v, _MATRIX_DECIMALS) for v in column_major(pose_matrix(member["pose"]))],
            "use": member.get("use", _UNIT),
        }
        placed[parent]["children"].append(len(placed))
        child = nodes.get(key)
        if child is not None and child.kind == "members":
            node["children"] = []
            ahead.extend((len(placed), m) for m in reversed(_members(child)))
        placed.append(node)
    return {
        "scene": SCENE,
        "unit": "mm",
        "scale": scale,
        "up": "z",
        "root": 0,
        "items": items,
        "nodes": placed,
    }


def _members(node: StoredNode | None) -> list[dict]:
    if node is None or node.kind != "members":
        return []
    return list(node.doc.get("members", []))


def _boxes(
    root: str, nodes: Mapping[str, StoredNode], leaf_box: Callable[[StoredNode], Box | None]
) -> dict[str, Box | None]:
    """Each item's box under ``root``, members after what they place: each worked out once."""
    boxes: dict[str, Box | None] = {}
    ahead: list[tuple[str, bool]] = [(root, False)]
    while ahead:
        key, ready = ahead.pop()
        if key in boxes:
            continue
        node = nodes.get(key)
        if node is None:
            boxes[key] = None
        elif node.kind != "members":
            boxes[key] = leaf_box(node)
        elif not ready:
            ahead.append((key, True))
            ahead.extend((m["key"], False) for m in _members(node) if m["key"] not in boxes)
        else:
            placed = [
                placed_box(boxes[m["key"]], pose_matrix(m["pose"]))
                for m in _members(node)
                if boxes.get(m["key"]) is not None
            ]
            boxes[key] = union(placed)
    return boxes


def _written_box(box: Box | None) -> list[list[float]] | None:
    if box is None:
        return None
    return [[round(v, _BOX_DECIMALS) for v in corner] for corner in box]
