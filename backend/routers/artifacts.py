"""Artifact serving: STEP/STL/OBJ download, GLB, thumbnail and assembly fetch."""

from __future__ import annotations

import os

from fastapi import APIRouter, Depends, HTTPException
from fastapi import Path as PathParam
from fastapi.responses import FileResponse

from backend.catalog_state import preview_refusal
from backend.deps import get_store
from cadless.artifact_kinds import PART_KINDS, SOLID_KINDS, parts_held
from cadless.exporters import ASSEMBLY_FILES
from cadless.scoped_store import ScopedStore

router = APIRouter(prefix="/versions/{version_id}/artifacts", tags=["artifacts"])

_MEDIA = {
    "step": "application/step",
    "glb": "model/gltf-binary",
    "stl": "model/stl",
    "obj": "model/obj",
    "thumbnail": "image/png",
    # A drawing of how the parts go together. Served like a thumbnail and, like
    # one, absent from EXPORTERS: it is not a format the model was exported to.
    "guide": "image/png",
    # The order and headings an assembly is played from. Data for the viewport
    # rather than a file for the user, and for the same reason as the guide not
    # an exported format.
    "assembly": "application/json",
    # The whole build as one file of each. One per build rather than one per
    # part, so not in EXPORTERS either, and not served by part number below.
    "assembly_glb": "model/gltf-binary",
    "assembly_step": "application/step",
    # Each distinct solid once, at its own origin, served by its number below:
    # a part says which it places and where.
    "solid_glb": "model/gltf-binary",
    "solid_step": "application/step",
}


#: Kinds a browser consumes in place rather than saving: the viewport loads a
#: mesh and reads an assembly's motion, and an ``<img>`` tag loads a thumbnail.
#: Named here rather than left to each route, so every route serves a given
#: kind the same way.
_INLINE = {"glb", "thumbnail", "guide", "assembly", "assembly_glb", "solid_glb"}

#: The largest value SQLite stores as an integer. Anything above it raises out of
#: the driver at bind time rather than answering, so it is refused at the edge.
SQLITE_MAX_INT = 2**63


def _serve(path: str, kind: str, filename: str) -> FileResponse:
    if kind in _INLINE:
        return FileResponse(path, media_type=_MEDIA[kind], content_disposition_type="inline")
    return FileResponse(path, media_type=_MEDIA[kind], filename=filename)


async def _not_a_preview(store: ScopedStore, version_id: int) -> None:
    """Refuse a preview's files here: they are served only from their own route."""
    refused = await preview_refusal(store, version_id, "downloaded")
    if refused is not None:
        raise HTTPException(
            status_code=409,
            detail=refused + f" A viewer draws it from /versions/{version_id}/preview.",
        )


async def _resolve(store: ScopedStore, version_id: int, kind: str) -> str:
    artifact = await store.get_artifact(version_id, kind)
    if not artifact or not os.path.exists(artifact.path):
        raise HTTPException(status_code=404, detail=f"{kind} artifact not found")
    return artifact.path


async def _download(version_id: int, kind: str, store: ScopedStore) -> FileResponse:
    """The version's one file of ``kind``.

    A part kind held in several pieces, one per part, is refused rather than
    served: any one piece, handed back as the model, would be a fragment with
    nothing to say it is one. The refusal names where each piece is instead.

    The parts are counted from everything that records them, not from this
    kind's files alone: a version whose build named two parts, or wrote two
    files of another kind, and kept one file of this kind is a model with a part
    missing from it, and that one file is not the model either.
    """
    await _not_a_preview(store, version_id)
    if kind in PART_KINDS:
        artifacts = await store.list_artifacts(version_id)
        parts = sorted(a.part for a in artifacts if a.kind == kind)
        version = await store.get_version(version_id)
        held = parts_held(version.parts if version else None, [a.kind for a in artifacts])
        if parts and len(parts) < held:
            raise HTTPException(
                status_code=409,
                detail=(
                    f"This model is in {held} parts, but {kind} files are kept for only "
                    f"{len(parts)} of them, so no one {kind} file holds it and none is served."
                ),
            )
        if len(parts) > 1:
            listed = f"{', '.join(str(part) for part in parts[:-1])} and {parts[-1]}"
            raise HTTPException(
                status_code=409,
                detail=(
                    f"This model is in {len(parts)} pieces, so no one {kind} file holds it. "
                    f"Download each piece by its number: /versions/{version_id}/artifacts/"
                    f"{kind}/{listed}."
                ),
            )
    path = await _resolve(store, version_id, kind)
    return _serve(path, kind, f"model_{version_id}.{kind}")


@router.get("/step")
async def get_step(version_id: int, store: ScopedStore = Depends(get_store)):
    return await _download(version_id, "step", store)


@router.get("/stl")
async def get_stl(version_id: int, store: ScopedStore = Depends(get_store)):
    return await _download(version_id, "stl", store)


@router.get("/obj")
async def get_obj(version_id: int, store: ScopedStore = Depends(get_store)):
    return await _download(version_id, "obj", store)


@router.get("/glb")
async def get_glb(version_id: int, store: ScopedStore = Depends(get_store)):
    return await _download(version_id, "glb", store)


@router.get("/thumbnail")
async def get_thumbnail(version_id: int, store: ScopedStore = Depends(get_store)):
    """The baked catalog thumbnail PNG (#21)."""
    return await _download(version_id, "thumbnail", store)


@router.get("/assembly")
async def get_assembly(version_id: int, store: ScopedStore = Depends(get_store)):
    """How a checked assembly's parts go together, as the viewport plays them.

    A fixed address rather than a part of ``/{kind}/{part}``: a version has one
    of these or none, so a part number would only be one more thing to get wrong.
    """
    return await _download(version_id, "assembly", store)


async def _whole(version_id: int, kind: str, suffix: str, store: ScopedStore) -> FileResponse:
    await _not_a_preview(store, version_id)
    path = await _resolve(store, version_id, kind)
    return _serve(path, kind, f"model_{version_id}_assembly.{suffix}")


@router.get("/assembly_glb")
async def get_assembly_glb(version_id: int, store: ScopedStore = Depends(get_store)):
    """The whole build as one GLB."""
    return await _whole(version_id, "assembly_glb", "glb", store)


@router.get("/assembly_step")
async def get_assembly_step(version_id: int, store: ScopedStore = Depends(get_store)):
    """The whole build as one STEP."""
    return await _whole(version_id, "assembly_step", "step", store)


@router.get("/{kind}/{part}")
async def get_part(
    version_id: int,
    kind: str,
    # The floor is the ordinal's own: parts are counted from 0, so a negative
    # one is a malformed address rather than a miss.
    part: int = PathParam(ge=0, lt=SQLITE_MAX_INT),
    store: ScopedStore = Depends(get_store),
):
    """One numbered file of a kind, for a model that comes in several pieces.

    Two segments, so it shadows none of the fixed routes above — but unlike
    them, ``kind`` arrives from the URL. Reading its media type straight out of
    the table would raise on a typo instead of answering, which turns a mistyped
    address into a server error, so an unknown kind is refused as not found.

    The whole-build files are refused here too: a version has one of each or
    none, and served by number they would download under a part file's name.
    """
    if kind not in _MEDIA:
        raise HTTPException(status_code=404, detail=f"unknown artifact kind {kind!r}")
    if kind in ASSEMBLY_FILES:
        raise HTTPException(status_code=404, detail=f"{kind} has no numbered parts")
    await _not_a_preview(store, version_id)
    artifact = await store.get_artifact_part(version_id, kind, part)
    if not artifact or not os.path.exists(artifact.path):
        raise HTTPException(status_code=404, detail=f"{kind} part {part} not found")
    if kind in SOLID_KINDS:
        return _serve(artifact.path, kind, f"model_{version_id}_solid{part}.{SOLID_KINDS[kind]}")
    return _serve(artifact.path, kind, f"model_{version_id}_p{part}.{kind}")
