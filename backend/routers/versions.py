"""Version history API: list / get / re-run / set-current.

The parametric script is the source of truth, so a version can be deterministically
re-executed (re-run) to refresh its artifacts.
"""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path
from typing import Any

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
from cadless.catalog.domains import MM_PER_UNIT
from cadless.catalog.manifest import StepGeometry
from cadless.exporters import EXPORTERS
from cadless.params import apply_param_overrides
from cadless.pipeline import rebuild
from cadless.scoped_store import ScopedStore
from cadless.worker import run_code  # monkeypatchable in tests

router = APIRouter(tags=["versions"])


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


@router.post("/versions/{version_id}/rerun", response_model=RerunResponse)
async def rerun_version(version_id: int, store: ScopedStore = Depends(get_store)):
    version = await store.get_version(version_id)
    if not version:
        raise HTTPException(status_code=404, detail="version not found")
    # Re-running would re-export in place at scale 1.0, clobbering baked
    # artifacts produced at the domain export_scale (#31).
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

    # A copy's files and sizes are the catalog's, in millimetres, made from a
    # script written in its item's unit. Rebuilt at scale 1.0, a script in metres
    # comes back a thousand times smaller than it was filed, and the mark that
    # kept it a preview is then cleared: so it is rebuilt at its lineage's scale,
    # and not at all where that unit cannot be read, rather than at a guess. Said
    # as lasting, since it mostly is: an item removed or imported again leaves
    # its copies pointing at a row that never comes back.
    scale = 1.0
    if is_unverified_copy(version):
        project = await store.get_project(version.project_id)
        units = await authoring_units(store, project) if project is not None else None
        if units is None:
            raise HTTPException(
                status_code=409,
                detail=(
                    "The unit this copy's catalog item was written in cannot be read: the "
                    "copy can no longer be traced to that item, or the catalog cannot be "
                    "read. It was not run again; building it again makes a new version "
                    "that is this engine's own."
                ),
            )
        scale = MM_PER_UNIT[units]

    # Never export into the version's own directory. The export step clears a
    # kind's earlier files before writing that kind, so a rebuild landing there
    # deletes what this version is currently serving -- and where the rebuild
    # comes back in more pieces than the rows recorded, every one of those rows
    # is left pointing at a file that is gone while the response still reads ok.
    staging = Path(store.artifacts_dir) / "_staging" / uuid.uuid4().hex
    staging.mkdir(parents=True, exist_ok=True)
    try:
        res = await run_in_threadpool(
            run_code, version.code, export_dir=str(staging), export_scale=scale
        )
        if res.ok:
            rebuilt = {kind: artifact_io.exported_parts(staging, kind) for kind in EXPORTERS}
            if any(len(paths) > 1 for paths in rebuilt.values()):
                # The row count above cannot see this one. A version built before
                # a build could hold several files of a kind has exactly one row
                # per kind whatever its geometry, so a model that was always
                # several solids only declares itself here, after rebuilding.
                raise HTTPException(
                    status_code=409,
                    detail=(
                        "This model rebuilds in several pieces. Re-running one is not "
                        "supported yet, so nothing was re-exported."
                    ),
                )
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
            if written and is_unverified_copy(version):
                # A copy of a package's files is this engine's once they are
                # rebuilt: its sizes become the ones just measured, and every
                # file the rebuild did not write -- the package's own picture or
                # motion, or a mesh filed under another name -- goes with the mark.
                # A build measures in the script's unit, and a version keeps
                # millimetres.
                measured = StepGeometry(volume=res.volume, bbox=res.bbox).in_millimetres(scale)
                await store.mark_rebuilt(
                    version_id, volume=measured.volume, bbox=measured.bbox, files=written
                )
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
                request.app.state.solid_tasks,
                store,
                new_version.id,
                staging,
                new_code,
                built_on=rb.result.toolchain,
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
