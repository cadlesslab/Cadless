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

import asyncio
import os
import shutil
import tempfile

from fastapi import APIRouter, Depends, HTTPException
from fastapi import Path as PathParam
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

from backend.catalog_state import preview_refusal
from backend.deps import get_store
from backend.routers.artifacts import SQLITE_MAX_INT, derived_response
from cadless import exporters, print_plate
from cadless.catalog.pack import KEY_SHAPE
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


def _derived(kind: str, mesh: str, name: str) -> FileResponse:
    """``kind`` written from the one solid's GLB at ``mesh``, at its own origin."""
    return derived_response(
        lambda scratch: exporters.derive(
            kind,
            None,
            [mesh],
            [{"name": name, "solid": 0, "location": _OWN_ORIGIN}],
            scratch,
            name,
            most_triangles=print_plate.MOST_TRIANGLES,
        ),
        kind,
        f"{name}.{kind}",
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
    solids = SolidStore.for_settings()
    data = await asyncio.to_thread(solids.read_file, key, file, blob.sha256)
    if data is None:
        raise HTTPException(status_code=404, detail=_NOT_FOUND)
    name = f"item_{key[:12]}"
    scratch = tempfile.mkdtemp(prefix="cadless-item-")
    path = os.path.join(scratch, os.path.basename(file))
    try:
        with open(path, "xb") as out:
            out.write(data)
        if kind == "step":
            return FileResponse(
                path,
                media_type=_MEDIA[kind],
                filename=f"{name}.step",
                background=BackgroundTask(shutil.rmtree, scratch, ignore_errors=True),
            )
        response = await asyncio.to_thread(_derived, kind, path, name)
    except BaseException:
        shutil.rmtree(scratch, ignore_errors=True)
        raise
    shutil.rmtree(scratch, ignore_errors=True)
    return response


@router.get("/versions/{version_id}/solids/{solid}/file/{kind}")
async def get_solid_file(
    version_id: int,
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
    return await asyncio.to_thread(_derived, kind, held.path, name)
