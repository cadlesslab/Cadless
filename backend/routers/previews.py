"""An unverified preview's files, apart from the routes the engine's own files are on.

ADR-0011 rule 2: a package's own files reach a browser only as a preview, from a
route of its own, after a format check and under a size cap. A preview is for
looking at, so only what a viewer draws is here -- the model, the whole build,
its motion and its picture -- and nothing a person downloads or prints. The
artifact routes refuse a preview, and these refuse anything that is not one, so
neither route can be used to reach the other's files.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import Iterator
from typing import BinaryIO

from fastapi import APIRouter, Depends, HTTPException
from fastapi import Path as PathParam
from fastapi.responses import Response, StreamingResponse

from backend.catalog_state import is_preview_version
from backend.deps import get_store
from backend.routers.artifacts import SQLITE_MAX_INT
from cadless import preview_files
from cadless.assembly_motion import MAX_MOTION_BYTES, read_motion
from cadless.preview_files import PreviewRefused, check_glb, check_png, check_size
from cadless.scoped_store import ScopedStore
from cadless.store import Artifact

router = APIRouter(prefix="/versions/{version_id}/preview", tags=["previews"])

#: What a preview serves, by kind, and the media type each goes out as. The
#: engine names the type; nothing the package says about its files is used.
MEDIA = {
    "glb": "model/gltf-binary",
    "assembly_glb": "model/gltf-binary",
    "assembly": "application/json",
    "thumbnail": "image/png",
}

# Nothing served here is a page. Should a browser render one anyway, the policy
# lets it load and run nothing, as the fixed type and nosniff keep it from
# being taken for one.
_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Content-Security-Policy": "default-src 'none'; sandbox",
    "Cache-Control": "no-store",
}
_CHUNK = 64 * 1024


async def _artifacts(store: ScopedStore, version_id: int) -> list[Artifact]:
    if not await is_preview_version(store, version_id):
        raise HTTPException(
            status_code=404,
            detail=(
                f"Version {version_id} is not an unverified preview. Its files are at "
                f"/versions/{version_id}/artifacts."
            ),
        )
    artifacts = await store.list_artifacts(version_id)
    held = await asyncio.to_thread(_held_bytes, artifacts)
    most = preview_files.PREVIEW_VERSION_MOST_BYTES
    if held > most:
        raise HTTPException(
            status_code=409,
            detail=(
                f"This preview's files are {held} bytes together, more than the "
                f"{most} one preview may be."
            ),
        )
    return artifacts


def _held_bytes(artifacts: list[Artifact]) -> int:
    total = 0
    for artifact in artifacts:
        if artifact.kind in MEDIA:
            try:
                total += os.stat(artifact.path).st_size
            except OSError:
                continue
    return total


async def _serve(
    store: ScopedStore, version_id: int, kind: str, part: int | None = None
) -> Response:
    artifacts = await _artifacts(store, version_id)
    found = [a for a in artifacts if a.kind == kind and (part is None or a.part == part)]
    if part is None and len(found) > 1:
        raise HTTPException(
            status_code=409,
            detail=f"This preview is in {len(found)} pieces; ask for each by its number.",
        )
    if not found:
        raise HTTPException(status_code=404, detail=f"this preview has no {kind}")
    if kind == "assembly":
        parts = sorted(a.part for a in artifacts if a.kind == "glb")
        return await asyncio.to_thread(_motion, found[0].path, parts)
    fh, size = await asyncio.to_thread(_checked, found[0].path, kind)
    return StreamingResponse(
        _stream(fh),
        media_type=MEDIA[kind],
        headers={**_HEADERS, "Content-Length": str(size)},
    )


def _opened(path: str) -> tuple[BinaryIO, int]:
    try:
        fh = open(path, "rb")  # noqa: SIM115 - handed to the response, which closes it
    except OSError as exc:
        raise HTTPException(status_code=404, detail="this preview's file is gone") from exc
    return fh, os.fstat(fh.fileno()).st_size


def _checked(path: str, kind: str) -> tuple[BinaryIO, int]:
    """The open file, checked, and rewound to be served as it was read."""
    fh, size = _opened(path)
    try:
        check_size(size)
        if kind == "thumbnail":
            check_png(fh, size)
        else:
            check_glb(fh, size)
        fh.seek(0)
    except PreviewRefused as exc:
        fh.close()
        raise HTTPException(
            status_code=409, detail=f"This preview's {kind} is not served: {exc}."
        ) from exc
    except BaseException:
        fh.close()
        raise
    return fh, size


def _motion(path: str, parts: list[int]) -> Response:
    fh, size = _opened(path)
    with fh:
        try:
            check_size(size, most=MAX_MOTION_BYTES)
            raw = fh.read()
            read_motion(raw, parts)
        except ValueError as exc:  # PreviewRefused is one
            raise HTTPException(
                status_code=409, detail=f"This preview's motion is not served: {exc}."
            ) from exc
    return Response(raw, media_type=MEDIA["assembly"], headers=_HEADERS)


def _stream(fh: BinaryIO) -> Iterator[bytes]:
    with fh:
        while chunk := fh.read(_CHUNK):
            yield chunk


@router.get("/glb")
async def get_glb(version_id: int, store: ScopedStore = Depends(get_store)):
    return await _serve(store, version_id, "glb")


@router.get("/glb/{part}")
async def get_glb_part(
    version_id: int,
    part: int = PathParam(ge=0, lt=SQLITE_MAX_INT),
    store: ScopedStore = Depends(get_store),
):
    return await _serve(store, version_id, "glb", part)


@router.get("/assembly_glb")
async def get_assembly_glb(version_id: int, store: ScopedStore = Depends(get_store)):
    return await _serve(store, version_id, "assembly_glb")


@router.get("/assembly")
async def get_assembly(version_id: int, store: ScopedStore = Depends(get_store)):
    return await _serve(store, version_id, "assembly")


@router.get("/thumbnail")
async def get_thumbnail(version_id: int, store: ScopedStore = Depends(get_store)):
    return await _serve(store, version_id, "thumbnail")
