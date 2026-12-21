"""A distinct part's files, by the key of its stored solid or by its number in a version.

A kit placing one wheel four times is four parts and one solid. Each solid is
offered once: as its STEP, or as a mesh written on request from its kept GLB,
at the solid's own origin -- the same bytes wherever and however often the
part is placed. Z stays up as the solid was modelled, the way a plate lays a
part out, turned about Z alone.

By key, a solid is served only where a version the caller can read holds its
node, and otherwise answered exactly as a key nothing is stored under, as a
mesh by key is (``backend/routers/scene.py``). By number, it is a file the
version itself keeps, behind the version's own gate.
"""

from __future__ import annotations

import os

from fastapi import APIRouter, Depends, HTTPException
from fastapi import Path as PathParam
from fastapi.responses import FileResponse, Response

from backend.catalog_state import preview_refusal
from backend.deps import get_store
from backend.routers.artifacts import SQLITE_MAX_INT, VersionId, derived_response
from cadless import exporters, print_plate
from cadless.catalog.pack import KEY_SHAPE
from cadless.config import settings
from cadless.scoped_store import ScopedStore
from cadless.solid_store import SolidStore

router = APIRouter(tags=["items"])

#: The kinds a distinct part is offered in: its exact solid, and the meshes a
#: slicer takes.
PART_FILE_KINDS = ("step", "stl", "3mf")
_MEDIA = {"step": "application/step", "stl": "model/stl", "3mf": "model/3mf"}
#: Where a solid's own file places it: no turn and no move.
_OWN_ORIGIN = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]
_NOT_FOUND = "item file not found"


def _derive(kind: str, mesh: str, scratch: str, name: str) -> str:
    """``kind`` written into ``scratch`` from the one solid's GLB at ``mesh``, at its
    own origin; the path written."""
    return exporters.derive(
        kind,
        None,
        [mesh],
        [{"name": name, "solid": 0, "location": _OWN_ORIGIN}],
        scratch,
        name,
        most_triangles=print_plate.MOST_TRIANGLES,
    )


async def _derived(kind: str, mesh: str, name: str) -> Response:
    """``kind`` written on request from the one solid's GLB at ``mesh``."""
    return await derived_response(
        lambda scratch: _derive(kind, mesh, scratch, name), kind, f"{name}.{kind}"
    )


@router.get("/items/{key}/file/{kind}")
async def get_item_file(key: str, kind: str, store: ScopedStore = Depends(get_store)):
    """The stored solid of ``key`` as a file of ``kind``: its STEP, or an STL or 3MF
    written from its mesh. 404 alike for a key unknown and one not the caller's."""
    if not KEY_SHAPE.match(key) or kind not in PART_FILE_KINDS:
        raise HTTPException(status_code=404, detail=_NOT_FOUND)
    file = "model.step" if kind == "step" else "model.glb"
    blob = await store.readable_blob(key, file)
    if blob is None:
        raise HTTPException(status_code=404, detail=_NOT_FOUND)
    # Refused by its row before a byte is read: a file past what a derive reads is
    # one no file is written from.
    most = settings.worker_file_max_bytes
    if blob.bytes > most:
        raise HTTPException(
            status_code=409, detail=f"This part's file is past the {most} bytes one is served from."
        )
    solids = SolidStore.for_settings()
    name = f"item_{key[:12]}"

    def write(scratch: str) -> str:
        data = solids.read_file(key, file, blob.sha256, most)
        if data is None:
            raise FileNotFoundError(f"the {file} stored under the key cannot be read")
        path = os.path.join(scratch, os.path.basename(file))
        with open(path, "xb") as out:
            out.write(data)
        return path if kind == "step" else _derive(kind, path, scratch, name)

    return await derived_response(write, kind, f"{name}.{kind}")


@router.get("/versions/{version_id}/solids/{solid}/file/{kind}")
async def get_solid_file(
    version_id: VersionId,
    kind: str,
    solid: int = PathParam(ge=0, lt=SQLITE_MAX_INT),
    store: ScopedStore = Depends(get_store),
):
    """The version's kept solid ``solid`` as a file of ``kind``: its kept STEP, or an
    STL or 3MF written from its kept GLB. 404 where the version keeps no such solid."""
    if kind not in PART_FILE_KINDS:
        raise HTTPException(status_code=404, detail=f"unknown part file kind {kind!r}")
    refused = await preview_refusal(store, version_id, "downloaded")
    if refused is not None:
        raise HTTPException(status_code=409, detail=refused)
    held = await store.get_artifact_part(
        version_id, "solid_step" if kind == "step" else "solid_glb", solid
    )
    if held is None or not os.path.exists(held.path):
        raise HTTPException(status_code=404, detail=f"solid {solid} has no {kind} file")
    name = f"model_{version_id}_solid{solid}"
    if kind == "step":
        return FileResponse(held.path, media_type=_MEDIA[kind], filename=f"{name}.step")
    return await _derived(kind, held.path, name)
