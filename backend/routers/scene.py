"""A version's scene document, and the stored meshes it names, by key.

The scene is read through its version, as the version is. A mesh is addressed
by its key alone, so one key is one cached file whichever version or project
draws it. Its bytes are not promised never to change -- a damaged entry is
replaced, a retired key built again -- so a cache keeps it but asks again,
and its digest answers whether it is unchanged. The key is no capability on
its own: a mesh is served only where a version the caller can read holds its
node, and otherwise answered exactly as a key nothing is stored under, so the
route says nothing of keys the caller could only have learnt elsewhere. That
is asked before any cached copy is confirmed, and ``private`` with ``Vary``
keeps a shared cache from handing one reader's answer to another.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from collections.abc import Iterator
from typing import BinaryIO

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import Response, StreamingResponse

from backend.deps import get_store
from cadless.assembly_tree import MAX_PARTS
from cadless.catalog.pack import KEY_SHAPE
from cadless.members import MAX_NODES
from cadless.scene import LOD_FILES, scene_document
from cadless.scene_mesh import Box, bounds
from cadless.scoped_store import ScopedStore
from cadless.solid_store import MERGED, SolidStore, coarsest_mesh
from cadless.store import StoredNode

logger = logging.getLogger(__name__)
router = APIRouter(tags=["scene"])

#: The most distinct items one scene reads: every node a build may make, and
#: every distinct solid of its parts.
MOST_ITEMS = MAX_NODES + MAX_PARTS
#: The most placements one scene describes: each part and each group of a
#: build, with room to spare. A tree sharing nodes may place far more than it
#: holds, and a document past this is refused rather than written.
MOST_PLACEMENTS = 2 * MOST_ITEMS
#: The most of a leaf's mesh's JSON read for its box; one past this has no box.
#: The kernel's writer spends a few hundred bytes of JSON a face, so this holds
#: a file of as many primitives as the reader takes (``MOST_PRIMITIVE_USES``):
#: no mesh it reads is left without a box.
_HEAD_MOST = 8 * 1024 * 1024
#: The most leaf JSON one scene reads for its boxes, all leaves together. Each
#: GET reads every distinct leaf's head again, and a build may place thousands:
#: past this the remaining leaves have no box, drawn once their meshes arrive,
#: so no one request costs more than a few of the largest heads.
_HEADS_MOST = 8 * _HEAD_MOST
_CACHE = {"Cache-Control": "private, no-cache", "Vary": "Cookie, Authorization"}
_NOT_FOUND = "mesh not found"
_CHUNK = 256 * 1024


@router.get("/versions/{version_id}/scene")
async def get_scene(version_id: int, store: ScopedStore = Depends(get_store)) -> dict:
    """The scene document of the version's stored tree.

    404 where the version is not the caller's to read, or its solid is not
    stored; 409 where its tree is past what one document describes.
    """
    try:
        found = await store.version_nodes(version_id, most=MOST_ITEMS)
    except OverflowError as past:
        raise HTTPException(status_code=409, detail=str(past)) from None
    if found is None:
        raise HTTPException(status_code=404, detail="no stored tree for this version")
    root, nodes = found
    version = await store.get_version(version_id)
    project = await store.get_project(version.project_id) if version else None
    solids = SolidStore.for_settings()
    try:
        # Off the event loop: a tree of thousands of nodes is worked out here.
        return await asyncio.to_thread(
            _scene,
            solids,
            root,
            nodes,
            project.name if project else "",
            version.export_scale if version and version.export_scale else 1.0,
        )
    except OverflowError as past:
        raise HTTPException(status_code=409, detail=str(past)) from None


@router.get("/meshes/{key}/{lod}.glb")
async def get_mesh(
    key: str, lod: str, request: Request, store: ScopedStore = Depends(get_store)
) -> Response:
    """The mesh of ``key`` at ``lod``, as stored.

    404 alike for a key unknown and one not the caller's; 304 where the
    caller's copy is the one stored, asked only once the mesh is theirs.
    """
    if not KEY_SHAPE.match(key) or lod not in LOD_FILES:
        raise HTTPException(status_code=404, detail=_NOT_FOUND)
    file = LOD_FILES[lod]
    blob = await store.readable_mesh(key, file)
    if blob is None:
        raise HTTPException(status_code=404, detail=_NOT_FOUND)
    tag = f'"{blob.sha256}"'
    headers = {**_CACHE, "ETag": tag}
    if _matches(request.headers.get("if-none-match", ""), tag):
        return Response(status_code=304, headers=headers)
    solids = SolidStore.for_settings()
    reader = await asyncio.to_thread(solids.open_mesh, key, file, blob.sha256)
    if reader is None:
        raise HTTPException(status_code=404, detail=_NOT_FOUND)
    return StreamingResponse(
        _chunks(reader, blob.sha256),
        media_type="model/gltf-binary",
        headers={**headers, "Content-Length": str(blob.bytes)},
    )


def _matches(header: str, tag: str) -> bool:
    """Whether ``If-None-Match`` names ``tag``, weakly or not, or is ``*``."""
    named = {value.strip() for value in header.split(",")}
    return "*" in named or tag in named or f"W/{tag}" in named


class MeshChanged(RuntimeError):
    """A mesh's bytes changed under it while it was served: the response is cut short."""


def _chunks(reader: BinaryIO, sha256: str) -> Iterator[bytes]:
    """``reader`` a chunk at a time, closed once read or once the response is dropped.

    Hashed again as it is sent: the file was checked before, but a writer of
    the data directory could rewrite it in place between the two, and a reader
    is never handed bytes other than the ones its row names. The last chunk is
    held back until the whole is found to be them, so a changed mesh ends the
    response short rather than complete.
    """
    digest = hashlib.sha256()
    with reader:
        held = b""
        while chunk := reader.read(_CHUNK):
            digest.update(chunk)
            if held:
                yield held
            held = chunk
        if digest.hexdigest() != sha256:
            raise MeshChanged("the mesh changed while it was served")
        if held:
            yield held


def _scene(
    solids: SolidStore, root: str, nodes: dict[str, StoredNode], name: str, scale: float
) -> dict:
    boxes = _leaf_boxes(solids, nodes)
    return scene_document(
        root,
        nodes,
        name=name,
        scale=scale,
        leaf_box=lambda node: boxes.get(node.key),
        most=MOST_PLACEMENTS,
    )


def _leaf_boxes(solids: SolidStore, nodes: dict[str, StoredNode]) -> dict[str, Box | None]:
    """Each leaf's box, from its coarsest mesh's head alone: a stand-in to draw until a
    mesh arrives, not a measurement, so no triangle is read or hashed for it.

    Within :data:`_HEADS_MOST` read for the whole scene: each head is read only
    where what is left of it holds the head's JSON, and a leaf past it has no box.
    """
    boxes: dict[str, Box | None] = {}
    left = _HEADS_MOST
    for node in nodes.values():
        if node.kind != "solid" or coarsest_mesh(node.blobs) is None:
            continue
        head = solids.mesh_head(node.key, MERGED, min(_HEAD_MOST, left)) if left > 0 else None
        if head is None:
            boxes[node.key] = None
            continue
        left -= len(head)
        try:
            boxes[node.key] = bounds(head)
        except ValueError as unread:
            logger.warning("the mesh %s stored under %s has no box: %s", MERGED, node.key, unread)
            boxes[node.key] = None
    return boxes
