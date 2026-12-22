"""Artifact serving: STEP/STL/OBJ/3MF download, GLB, thumbnail and assembly fetch.

A version kept in solids keeps no file of any part in the world frame: its
whole is served from its whole-assembly files where it keeps one of the kind
asked, and otherwise written on request from its kept meshes, never kept.
"""

from __future__ import annotations

import asyncio
import functools
import os
import shutil
import tempfile
import weakref
from collections.abc import AsyncIterator, Callable
from typing import Annotated, BinaryIO

from fastapi import APIRouter, Depends, HTTPException
from fastapi import Path as PathParam
from fastapi.responses import FileResponse, Response, StreamingResponse

from backend.catalog_state import preview_refusal
from backend.deps import get_store
from cadless import exporters, mesh_files, print_plate
from cadless.artifact_kinds import PART_KINDS, SOLID_KINDS, parts_held, placements
from cadless.exporters import ASSEMBLY_FILES, DERIVED_KINDS
from cadless.scoped_store import ScopedStore
from cadless.store import Artifact

router = APIRouter(prefix="/versions/{version_id}/artifacts", tags=["artifacts"])

_MEDIA = {
    "step": "application/step",
    "glb": "model/gltf-binary",
    "stl": "model/stl",
    "obj": "model/obj",
    "3mf": "model/3mf",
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
#: A version's id as a path names it: an id SQLite can hold, so one past it is a
#: 422 rather than an overflow inside a query.
VersionId = Annotated[int, PathParam(ge=1, lt=SQLITE_MAX_INT)]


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


#: What a version kept in solids is served from for a part kind it keeps no file
#: of: its whole-assembly file of that format.
_WHOLE_OF = {"step": "assembly_step", "glb": "assembly_glb"}


def kept_meshes(
    parts: list | None, artifacts: list[Artifact], done: str = "served"
) -> list[str] | None:
    """The kept GLB of each solid ``parts`` place, in the solids' order, or ``None``
    where the parts say nothing of solids. A 404 where one is not on disk, saying
    the model is not ``done``: a version kept in solids has no other mesh of the
    part placing it."""
    placed = placements(parts)
    if placed is None:
        return None
    meshes = {a.part: a.path for a in artifacts if a.kind == "solid_glb"}
    wanted = sorted({solid for solid, _ in placed})
    missing = [
        solid for solid in wanted if solid not in meshes or not os.path.exists(meshes[solid])
    ]
    if wanted != list(range(len(wanted))) or missing:
        raise HTTPException(
            status_code=404,
            detail=(
                "This model is kept as the solids its parts place, and the mesh of "
                f"{'a solid' if len(missing) <= 1 else 'some solids'} it places is missing, "
                f"so it is not {done}."
            ),
        )
    return [meshes[solid] for solid in wanted]


#: How many files are written on request at once, across every route that writes
#: one: each holds up to a plate's meshes in memory and a thread while it runs.
MOST_DERIVING = 2
#: How long a request waits for a place to write before it is told to ask again.
DERIVE_WAIT_SECS = 30.0
_RETRY_AFTER_SECS = 10
#: How much of a file written on request one read sends.
STREAM_CHUNK = 1024 * 1024
#: The places to write, one set per event loop: an asyncio semaphore belongs to
#: the loop it first waits on, and the app's loop is not the only one that runs
#: these routes.
_DERIVING: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.BoundedSemaphore] = (
    weakref.WeakKeyDictionary()
)


def _places() -> asyncio.BoundedSemaphore:
    return _DERIVING.setdefault(asyncio.get_running_loop(), asyncio.BoundedSemaphore(MOST_DERIVING))


def _written(write: Callable[[str], str]) -> BinaryIO:
    """What ``write`` writes into a directory made for it, open at its start; the
    directory is gone once this returns, however it returns.

    Made, written, opened and removed in one thread, so nothing outlives the
    call on disk: not a request cancelled while it runs, which leaves this to
    finish on its own, nor a response that is never sent. The file is read
    through the handle after its name is gone, a chunk at a time, so an open
    connection holds a chunk of it rather than the whole.
    """
    scratch = tempfile.mkdtemp(prefix="cadless-derived-")
    try:
        return open(write(scratch), "rb")  # noqa: SIM115 - closed by the response
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def _settled(places: asyncio.BoundedSemaphore, task: asyncio.Future) -> None:
    """Free a place to write, and read out any failure, once a write has ended."""
    places.release()
    if not task.cancelled():
        task.exception()


def _closed_unsent(task: asyncio.Future) -> None:
    """Close the file a write opened for a request gone before it was handed back."""
    if not task.cancelled() and task.exception() is None:
        task.result().close()


async def _chunks(handle: BinaryIO) -> AsyncIterator[bytes]:
    """``handle`` a chunk at a time, read off the event loop, closed however the
    sending ends; a response never sent leaves it to be closed as it is collected."""
    try:
        while chunk := await asyncio.to_thread(handle.read, STREAM_CHUNK):
            yield chunk
    finally:
        handle.close()


async def derived_response(
    write: Callable[[str], str], kind: str, filename: str
) -> StreamingResponse:
    """Serve what ``write(scratch)`` writes of ``kind``, never kept.

    A 409 where the meshes hold more than a plate takes, or would copy more
    points than that allows, or more bytes than a derive reads, counted before
    any is decoded, or cannot be read. A write holds one of
    :data:`MOST_DERIVING` places until its thread ends, even once the request
    that asked for it is gone; one that waits past :data:`DERIVE_WAIT_SECS` for
    a place is a 503, to be asked again.
    """
    places = _places()
    try:
        await asyncio.wait_for(places.acquire(), DERIVE_WAIT_SECS)
    except TimeoutError:
        raise HTTPException(
            status_code=503,
            detail=f"Every place to write a {kind.upper()} on request is taken; ask again.",
            headers={"Retry-After": str(_RETRY_AFTER_SECS)},
        ) from None
    try:
        task = asyncio.ensure_future(asyncio.to_thread(_written, write))
    except BaseException:
        places.release()
        raise
    task.add_done_callback(functools.partial(_settled, places))
    try:
        handle = await asyncio.shield(task)
    except asyncio.CancelledError:
        task.add_done_callback(_closed_unsent)
        raise
    except mesh_files.MeshTooLarge as past:
        raise HTTPException(
            status_code=409,
            detail=f"This model's meshes are past what a {kind.upper()} is written from on request: {past}.",
        ) from None
    except (OSError, ValueError):
        raise HTTPException(
            status_code=409,
            detail=f"A {kind.upper()} could not be written from the meshes this model keeps.",
        ) from None
    return StreamingResponse(
        _chunks(handle),
        media_type=_MEDIA[kind],
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Content-Length": str(os.fstat(handle.fileno()).st_size),
        },
    )


async def _kept_whole(
    version_id: int, kind: str, parts: list | None, artifacts: list[Artifact]
) -> Response | None:
    """The whole of a version kept in solids as a file of ``kind``, or ``None`` where it
    is not kept in solids.

    Whatever part files it also keeps, as a build that wrote both did: each is
    one part, and the whole is its whole-assembly file of ``kind``, or a file
    written from its solids. Only the files ``kind`` is served from are looked
    for, so a whole file is served with a solid's mesh gone.
    """
    if placements(parts) is None:
        return None
    filename = f"model_{version_id}.{kind}"
    whole = _WHOLE_OF.get(kind)
    if whole is not None:
        found = next((a for a in artifacts if a.kind == whole), None)
        if found is None or not os.path.exists(found.path):
            raise HTTPException(status_code=404, detail=f"{kind} artifact not found")
        return _serve(found.path, kind, filename)
    if kind not in DERIVED_KINDS:
        return None
    solids = kept_meshes(parts, artifacts)
    return await derived_response(
        lambda scratch: exporters.derive(
            kind,
            None,
            solids,
            parts,
            scratch,
            f"model_{version_id}",
            most_triangles=print_plate.MOST_TRIANGLES,
        ),
        kind,
        filename,
    )


async def _download(version_id: int, kind: str, store: ScopedStore) -> Response:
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
    if kind in PART_KINDS or kind in DERIVED_KINDS:
        artifacts = await store.list_artifacts(version_id)
        version = await store.get_version(version_id)
        kept = await _kept_whole(version_id, kind, version.parts if version else None, artifacts)
        if kept is not None:
            return kept
    if kind in PART_KINDS:
        parts = sorted(a.part for a in artifacts if a.kind == kind)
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
async def get_step(version_id: VersionId, store: ScopedStore = Depends(get_store)):
    return await _download(version_id, "step", store)


@router.get("/stl")
async def get_stl(version_id: VersionId, store: ScopedStore = Depends(get_store)):
    return await _download(version_id, "stl", store)


@router.get("/obj")
async def get_obj(version_id: VersionId, store: ScopedStore = Depends(get_store)):
    return await _download(version_id, "obj", store)


@router.get("/glb")
async def get_glb(version_id: VersionId, store: ScopedStore = Depends(get_store)):
    return await _download(version_id, "glb", store)


@router.get("/3mf")
async def get_3mf(version_id: VersionId, store: ScopedStore = Depends(get_store)):
    """The whole of a version kept in solids as a 3MF, each part an object of its
    own, written on request; 404 for any other version, which keeps none."""
    return await _download(version_id, "3mf", store)


@router.get("/thumbnail")
async def get_thumbnail(version_id: VersionId, store: ScopedStore = Depends(get_store)):
    """The baked catalog thumbnail PNG (#21)."""
    return await _download(version_id, "thumbnail", store)


@router.get("/assembly")
async def get_assembly(version_id: VersionId, store: ScopedStore = Depends(get_store)):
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
async def get_assembly_glb(version_id: VersionId, store: ScopedStore = Depends(get_store)):
    """The whole build as one GLB."""
    return await _whole(version_id, "assembly_glb", "glb", store)


@router.get("/assembly_step")
async def get_assembly_step(version_id: VersionId, store: ScopedStore = Depends(get_store)):
    """The whole build as one STEP."""
    return await _whole(version_id, "assembly_step", "step", store)


@router.get("/{kind}/{part}")
async def get_part(
    version_id: VersionId,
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
