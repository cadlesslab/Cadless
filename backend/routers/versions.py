"""Version history API: list / get / re-run / set-current.

The parametric script is the source of truth, so a version can be deterministically
re-executed (re-run) to refresh its artifacts.
"""

from __future__ import annotations

import logging
import math
import os
import shutil
import uuid
from array import array
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from backend import artifact_io
from backend.assembly import assembly_findings, assembly_spec_for
from backend.catalog_state import (
    authoring_units,
    is_preview,
    is_unverified,
    is_unverified_copy,
    reject_if_catalog,
)
from backend.deps import get_store
from backend.schemas import VersionOut
from backend.version_solid import keep_solid
from cadless.binary_stl import FACETS_AT, facet_blocks, facet_count
from cadless.catalog.domains import MM_PER_UNIT
from cadless.catalog.manifest import StepGeometry
from cadless.exporters import EXPORTERS
from cadless.mesh_text import coordinates, obj_vertices
from cadless.params import apply_param_overrides
from cadless.pipeline import rebuild
from cadless.plain_file import open_plain
from cadless.scoped_store import ScopedStore
from cadless.worker import run_code  # monkeypatchable in tests

router = APIRouter(tags=["versions"])
logger = logging.getLogger(__name__)


class SetCurrentRequest(BaseModel):
    version_id: int


class RerunResponse(BaseModel):
    ok: bool
    error: str | None = None
    version: VersionOut


class ReparametrizeRequest(BaseModel):
    params: dict[str, Any]


class AssemblyFindingsOut(BaseModel):
    failures: list[str]
    unchecked: list[str]


class ReparametrizeResponse(BaseModel):
    ok: bool
    error: str | None = None
    version: VersionOut
    # What the assembly check found wrong with the rebuild, in the chat's shape,
    # or None where it found nothing: the panel has no turn to show them in.
    assembly_findings: AssemblyFindingsOut | None = None


async def _version_out(store: ScopedStore, vid: int) -> VersionOut:
    version = await store.get_version(vid)
    return VersionOut.of(
        version,
        await store.list_artifacts(vid),
        unverified=await is_unverified(store, version),
    )


@router.get("/projects/{project_id}/versions", response_model=list[VersionOut])
async def list_versions(project_id: int, store: ScopedStore = Depends(get_store)):
    if not await store.get_project(project_id):
        raise HTTPException(status_code=404, detail="project not found")
    item = await is_preview(store, project_id)
    out = []
    for v in await store.list_versions(project_id):
        unverified = item or is_unverified_copy(v)
        out.append(VersionOut.of(v, await store.list_artifacts(v.id), unverified=unverified))
    return out


@router.get("/versions/{version_id}", response_model=VersionOut)
async def get_version(version_id: int, store: ScopedStore = Depends(get_store)):
    version = await store.get_version(version_id)
    if not version:
        raise HTTPException(status_code=404, detail="version not found")
    return VersionOut.of(
        version,
        await store.list_artifacts(version_id),
        unverified=await is_unverified(store, version),
    )


@router.get("/versions/{version_id}/candidates", response_model=list[VersionOut])
async def list_candidates(version_id: int, store: ScopedStore = Depends(get_store)):
    """The forge best-of-N losers recorded against a winning version.

    Returns the non-current candidate rows flagged with this version as their
    ``candidate_of_version_id`` (empty for a normal, non-raced version), so a UI
    can show the race behind a winning model.
    """
    winner = await store.get_version(version_id)
    if not winner:
        raise HTTPException(status_code=404, detail="version not found")
    item = await is_preview(store, winner.project_id)
    return [
        VersionOut.of(v, await store.list_artifacts(v.id), unverified=item or is_unverified_copy(v))
        for v in await store.list_candidate_versions(version_id)
    ]


_UNIT_UNREAD = (
    "The unit this copy's catalog item was written in cannot be read: the copy can no "
    "longer be traced to that item, or the catalog cannot be read. It was not run again; "
    "building it again makes a new version that is this engine's own."
)
_NOT_AS_SERVED = (
    "This model's files could not be matched to a rebuild at the scale of any unit it "
    "could be written in, so nothing was written."
)
#: How far a served mesh's extent may stray from a rebuild's at the scale it was
#: made at and still be it: meshes of one shape at one scale differ only by their
#: tessellation, far less than the factor between two units.
_SAME_SCALE = 0.1


#: What a rerun reads of an OBJ at most. One is read only where no STL can be, and
#: parsed as text, so one past this is left to the filed size rather than hold the
#: rerun for seconds more.
_MOST_OBJ_BYTES = 64 << 20

#: Bytes of an OBJ parsed at a time.
_OBJ_BLOCK = 1 << 22

#: The longest line a rerun reads of an OBJ: far past the ``v x y z`` an exporter
#: writes, and short enough that what is carried from one block to the next stays
#: small.
_LONGEST_OBJ_LINE = 512


def _span(lows: np.ndarray, highs: np.ndarray) -> float:
    """The longest side of the box from ``lows`` to ``highs``, of a mesh whose points
    are all finite: one that is not is unreadable, so another mesh or the filed size
    decides rather than a size no unit's scale could match."""
    sides = highs - lows
    if not np.isfinite(sides).all():
        raise ValueError("it holds a point that is not finite")
    return float(sides.max())


def _stl_extent(path: str | Path) -> float:
    """The longest side of the box the binary STL at ``path`` spans, read a block at
    a time rather than mapped: a rerun of the same version may be writing it over,
    and a mapped file cut short under its reader takes the process down with it,
    where a read cut short is only a short read."""
    with open_plain(path) as fh:
        count = facet_count(fh.read(FACETS_AT), os.fstat(fh.fileno()).st_size)
        if not count:
            raise ValueError("it is not a binary STL holding triangles")
        lows, highs = np.full(3, np.inf), np.full(3, -np.inf)
        for facets in facet_blocks(fh, count):
            points = facets["corners"].reshape(-1, 3)
            lows = np.minimum(lows, points.min(axis=0))
            highs = np.maximum(highs, points.max(axis=0))
    return _span(lows, highs)


#: Bytes of a block looked over at a time for a line too long, so that what is held
#: to find one does not grow with the number of lines in the block.
_LINE_SLICE = 1 << 16


def _holds_a_long_line(text: bytes) -> bool:
    """Whether a line of ``text``, ending at \\n, \\r\\n or \\r as an OBJ's are read,
    is longer than :data:`_LONGEST_OBJ_LINE`.

    Looked for a slice at a time, each running on past the next by the longest line
    allowed, so that more than that of a line too long lies in the slice it starts in.
    """
    held = np.frombuffer(text, dtype=np.uint8)
    for start in range(0, held.size, _LINE_SLICE):
        part = held[start : start + _LINE_SLICE + _LONGEST_OBJ_LINE]
        ends = np.flatnonzero((part == ord("\n")) | (part == ord("\r")))
        if np.diff(ends, prepend=-1, append=part.size).max() > _LONGEST_OBJ_LINE + 1:
            return True
    return False


def _obj_extent(path: str | Path) -> float:
    """The longest side of the box the OBJ at ``path``'s vertices span, read a block
    at a time: each block up to its last line ending, the rest carried to the next."""
    lows, highs = np.full(3, np.inf), np.full(3, -np.inf)
    with open_plain(path) as fh:
        if os.fstat(fh.fileno()).st_size > _MOST_OBJ_BYTES:
            raise ValueError("it is larger than a rerun reads")
        carried, read = b"", 0
        while True:
            block = fh.read(_OBJ_BLOCK)
            read += len(block)
            if read > _MOST_OBJ_BYTES:
                raise ValueError("it is larger than a rerun reads")
            text = carried + block
            cut = max(text.rfind(b"\n"), text.rfind(b"\r")) + 1 if block else len(text)
            text, carried = text[:cut], text[cut:]
            if len(carried) > _LONGEST_OBJ_LINE or _holds_a_long_line(text):
                raise ValueError("it holds a line longer than an exporter writes")
            points = array("d")
            for line in obj_vertices(text):
                points.extend(coordinates(line))
            if points:
                held = np.frombuffer(points, dtype=np.float64).reshape(-1, 3)
                lows = np.minimum(lows, held.min(axis=0))
                highs = np.maximum(highs, held.max(axis=0))
            if not block:
                break
    if lows[0] == np.inf:
        raise ValueError("it holds no vertices")
    return _span(lows, highs)


#: The meshes a rerun measures, in the order it trusts them: both are written from
#: the same scaled result, in the same frame.
_EXTENTS = {"stl": _stl_extent, "obj": _obj_extent}


def _measured(kind: str, path: str | Path) -> float | None:
    """The extent of the mesh of ``kind`` at ``path``, or ``None``, logged, where it
    cannot be read."""
    try:
        return _EXTENTS[kind](path)
    except (OSError, ValueError) as exc:
        logger.warning("a rerun could not measure the %s at %s: %s", kind.upper(), path, exc)
        return None


def _scale_of(was: float, now: float, scale: float) -> float | None:
    """The unit's scale a mesh spanning ``was`` was exported at, beside one spanning
    ``now`` exported at ``scale``, or ``None``, logged, where no unit's fits."""
    found = was / now * scale if now > 0 else math.inf
    fits = next(
        (
            s
            for s in sorted(set(MM_PER_UNIT.values()))
            if math.isclose(found, s, rel_tol=_SAME_SCALE)
        ),
        None,
    )
    if fits is None:
        logger.warning("a rerun's files are at %.4g, which is no unit's scale", found)
    return fits


def _served_scale(
    served: Sequence[Any],
    rebuilt: Mapping[str, Sequence[Path]],
    scale: float,
    filed: Sequence[float] | None,
) -> float | None:
    """The scale the files ``served`` were exported at, judged against the meshes
    just rebuilt at ``scale``: one of the units' scales, or ``None`` where no unit's
    scale fits or nothing can be measured, each logged.

    The first mesh measured on both sides decides. Where none is, the size ``filed``
    for the version stands in for the served one: a rerun is how a lost file is
    written again, and refusing for want of the very file it would restore would
    leave the version unable to get it back. That size is in the frame its files
    were made in for every version but two copies of an item in another unit: one
    filed before sizes were kept in millimetres, which then reads as made at 1.0, as
    every rerun took it before, and one an earlier rerun rewrote at 1.0 without
    refiling, which reads as made at its item's scale and is written back to it."""
    now_size = None
    for kind in _EXTENTS:
        now = rebuilt.get(kind)
        now_here = _measured(kind, now[0]) if now else None
        if now_here is None:
            continue
        now_size = now_size if now_size is not None else now_here
        was = next((a.path for a in served if a.kind == kind), None)
        was_here = _measured(kind, was) if was is not None else None
        if was_here is not None:
            return _scale_of(was_here, now_here, scale)
    if now_size is None:
        logger.warning("a rerun rebuilt no mesh it could measure")
        return None
    if not filed:
        logger.warning("a rerun has neither a mesh it serves nor a filed size to go by")
        return None
    return _scale_of(max(filed), now_size, scale)


async def _rebuilt_in(staging: Path, code: str, scale: float) -> tuple[Any, dict[str, list[Path]]]:
    """Run ``code`` at ``scale`` into ``staging``: the result, and each kind's files.
    Raises a 409 where the model rebuilds in several pieces.

    Never the version's own directory. The export step clears a kind's earlier
    files before writing that kind, so a rebuild landing there deletes what the
    version is currently serving -- and where the rebuild comes back in more
    pieces than the rows recorded, every one of those rows is left pointing at a
    file that is gone while the response still reads ok.
    """
    staging.mkdir(parents=True)
    res = await run_in_threadpool(run_code, code, export_dir=str(staging), export_scale=scale)
    if not res.ok:
        return res, {}
    rebuilt = {kind: artifact_io.exported_parts(staging, kind) for kind in EXPORTERS}
    if any(len(paths) > 1 for paths in rebuilt.values()):
        # The row count before the run cannot see this one. A version built
        # before a build could hold several files of a kind has exactly one row
        # per kind whatever its geometry, so a model that was always several
        # solids only declares itself here, after rebuilding.
        raise HTTPException(
            status_code=409,
            detail=(
                "This model rebuilds in several pieces. Re-running one is not "
                "supported yet, so nothing was re-exported."
            ),
        )
    return res, rebuilt


@router.post("/versions/{version_id}/rerun", response_model=RerunResponse)
async def rerun_version(version_id: int, store: ScopedStore = Depends(get_store)):
    version = await store.get_version(version_id)
    if not version:
        raise HTTPException(status_code=404, detail="version not found")
    # Re-running would re-export in place, clobbering the item's baked
    # artifacts (#31).
    await reject_if_catalog(store, version.project_id, "re-run its code")
    if not version.code:
        raise HTTPException(status_code=400, detail="version has no code to re-run")
    # A version held in several pieces is declined before anything executes. The
    # re-export below writes one file per kind, so it matches none of the pieces
    # already recorded: the fresh file would be filed as one more piece holding
    # the whole model, or skipped while every recorded piece stayed stale.
    # Neither is an answer, and choosing between them here would be inventing a
    # contract rather than reading one.
    recorded = await store.list_artifacts(version_id)
    if len(recorded) > len({a.kind for a in recorded}):
        raise HTTPException(
            status_code=409,
            detail=(
                "This model is in several pieces. Re-running one is not supported yet, "
                "so nothing was re-exported."
            ),
        )

    # A copy's files are the catalog's, made from a script written in its item's
    # unit; a version built since in the same project may be made at 1.0. Rebuilt
    # at the other scale, a model in metres comes back a thousand times smaller
    # or larger than the files it serves. A marked copy holds only the catalog's:
    # it is rebuilt at its item's scale, and not at all where that unit cannot be
    # read, rather than at a guess. Said as lasting, since it mostly is: an item
    # removed or imported again leaves its copies pointing at a row that never
    # comes back.
    project = await store.get_project(version.project_id)
    units = await authoring_units(store, project) if project is not None else None
    marked = is_unverified_copy(version)
    if units is None and marked:
        raise HTTPException(status_code=409, detail=_UNIT_UNREAD)
    # Any other version is rebuilt at the scale its served files were made at,
    # which its meshes show against a rebuild's, or its filed size does where
    # neither can be read. The first build is at its line's unit where that can
    # be read, else at 1.0. One serving no files has none to keep, and
    # one whose line is in millimetres has only the one scale.
    scale = 1.0 if units is None or not (marked or recorded) else MM_PER_UNIT[units]
    check = not marked and bool(recorded) and (units is None or scale != 1.0)

    staging = Path(store.artifacts_dir) / "_staging" / uuid.uuid4().hex
    try:
        res, rebuilt = await _rebuilt_in(staging / "1", version.code, scale)
        if res.ok and check:
            served = await store.list_artifacts(version_id)
            found = await run_in_threadpool(_served_scale, served, rebuilt, scale, version.bbox)
            if found is not None and found != scale:
                scale = found
                res, rebuilt = await _rebuilt_in(staging / "2", version.code, scale)
                if res.ok:
                    found = await run_in_threadpool(
                        _served_scale, served, rebuilt, scale, version.bbox
                    )
            if res.ok and found != scale:
                raise HTTPException(status_code=409, detail=_NOT_AS_SERVED)
        if res.ok:
            # Re-read rather than reusing the list the guard above took. This one
            # decides whether a row is written, and pinning that decision to a
            # snapshot taken before a subprocess ran is the shape of bug that
            # survives every test until something changes underneath it.
            existing = {a.kind for a in await store.list_artifacts(version_id)}
            dest = Path(store.version_artifact_dir(version_id))
            for kind, paths in rebuilt.items():
                if not paths:
                    continue
                # Refreshed in place, as before -- re-running is for getting the
                # files rebuilt, not only for filling in a kind that was missing.
                target = dest / paths[0].name
                shutil.copy(paths[0], target)
                if kind not in existing:
                    await store.add_artifact(version_id, kind, str(target))
            written = {kind: str(dest / paths[0].name) for kind, paths in rebuilt.items() if paths}
            # A build measures in the script's unit, and a version keeps millimetres.
            measured = StepGeometry(volume=res.volume, bbox=res.bbox).in_millimetres(scale)
            if written and marked:
                # A copy of a package's files is this engine's once they are
                # rebuilt: its sizes become the ones just measured, and every
                # file the rebuild did not write -- the package's own picture or
                # motion, or a mesh filed under another name -- goes with the mark.
                await store.mark_rebuilt(
                    version_id, volume=measured.volume, bbox=measured.bbox, files=written
                )
            elif written and scale != 1.0:
                # Filed again as measured: a copy made before sizes were kept in
                # millimetres holds them in its item's unit.
                await store.refile_sizes(version_id, volume=measured.volume, bbox=measured.bbox)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return RerunResponse(ok=res.ok, error=res.error, version=await _version_out(store, version_id))


@router.post("/versions/{version_id}/reparametrize", response_model=ReparametrizeResponse)
async def reparametrize_version(
    version_id: int,
    body: ReparametrizeRequest,
    request: Request,
    store: ScopedStore = Depends(get_store),
):
    """Re-run a version with overridden dimensions — deterministic, no LLM call.

    The override values are spliced into the version's ``params`` block and the
    edited script is executed via the same sandbox path; the result is persisted
    as a new version under the same project.
    """
    version = await store.get_version(version_id)
    if not version:
        raise HTTPException(status_code=404, detail="version not found")
    await reject_if_catalog(store, version.project_id, "edit its parameters")
    if not version.code:
        raise HTTPException(status_code=400, detail="version has no code to re-run")
    if not version.parameters:
        raise HTTPException(status_code=400, detail="version has no parameters to override")
    try:
        new_code = apply_param_overrides(version.code, body.params)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    merged = {**version.parameters, **body.params}
    # Judged as the chat judges the same edit: a model built as an assembly is
    # held to every check against the printer saved now, any other to the parts
    # checks alone.
    spec = await assembly_spec_for(version.built_as_assembly)
    staging = Path(store.artifacts_dir) / "_staging" / uuid.uuid4().hex
    staging.mkdir(parents=True, exist_ok=True)
    try:
        # Motion only: a guide is read in the chat, and this edit has no turn.
        rb = await run_in_threadpool(
            rebuild, new_code, export_dir=str(staging), assembly=spec, describe=False
        )
        res = rb.result
        new_version = await store.add_version(
            version.project_id,
            version.prompt,
            new_code,
            rb.ok,
            rb.error,
            res.volume,
            res.bbox,
            parameters=merged,
            parent_version_id=version.id,
            # Re-parametrising rebuilds the same model with different numbers, so
            # it is the same model: dropping this would leave it in pieces with no
            # record of why, and the next edit would lose the bed it was split
            # for. The agent's own set_parameters tool already carries it; this is
            # the panel route reaching the same store method.
            built_as_assembly=version.built_as_assembly,
            parts=res.parts,
        )
        if rb.ok:
            await artifact_io.copy_and_register(store, new_version.id, staging)
            await store.set_current_version(version.project_id, new_version.id)
            await keep_solid(
                request.app.state.solid_tasks, store, new_version.id, staging, new_code
            )
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return ReparametrizeResponse(
        ok=rb.ok,
        error=rb.error,
        version=await _version_out(store, new_version.id),
        assembly_findings=assembly_findings(rb.assembly),
    )


@router.post("/projects/{project_id}/current", response_model=dict)
async def set_current(
    project_id: int, body: SetCurrentRequest, store: ScopedStore = Depends(get_store)
):
    # 404 ahead of 403, as the other gated routes do. A deleted project can
    # outlive its ledger entry (see the stale-entry note in routers/catalog.py),
    # and a project that is gone should read as gone rather than as protected.
    if not await store.get_project(project_id):
        raise HTTPException(status_code=404, detail="project or version not found")
    # Moving current is the one mutation that strands a catalog item's baked
    # thumbnail on a version nothing points at.
    await reject_if_catalog(store, project_id, "change which version is current")
    if not await store.set_current_version(project_id, body.version_id):
        raise HTTPException(status_code=404, detail="project or version not found")
    return {"current_version_id": body.version_id}
