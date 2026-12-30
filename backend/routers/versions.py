"""Version history API: list / get / re-run / set-current.

The parametric script is the source of truth, so a version can be deterministically
re-executed (re-run) to refresh its artifacts.
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
from array import array
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel

from backend import artifact_io, node_edits
from backend.assembly import AssemblyFindingsOut, assembly_findings, assembly_spec_for
from backend.catalog_state import (
    authoring_units,
    built_scale,
    holds_its_items_code,
    is_preview,
    is_unverified,
    is_unverified_copy,
    read_catalog,
    reject_if_catalog,
    scale_unread,
)
from backend.deps import get_store
from backend.node_jobs import JOB_ANSWER, answered_or_job, answers
from backend.run_dir import in_thread, made_run
from backend.schemas import KeptPartsOut, VersionOut
from backend.version_solid import keep_solid
from cadless import scene_mesh
from cadless.artifact_kinds import SOLID_KINDS
from cadless.binary_stl import FACETS_AT, facet_blocks, facet_count
from cadless.catalog.domains import MM_PER_UNIT
from cadless.catalog.manifest import StepGeometry
from cadless.exporters import EXPORTERS, solid_files
from cadless.mesh_text import coordinates, obj_vertices
from cadless.params import apply_param_overrides
from cadless.pipeline import rebuild
from cadless.plain_file import open_plain
from cadless.scoped_store import ScopedStore
from cadless.store import Project, ScriptVersion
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


@answers("rerun")
async def _rerun_answer(store: ScopedStore, changed: node_edits.Changed) -> RerunResponse:
    """What a re-run of a tree answers: the version it wrote."""
    return RerunResponse(ok=True, version=await _version_out(store, changed.version.id))


@router.get("/projects/{project_id}/versions", response_model=list[VersionOut])
async def list_versions(project_id: int, store: ScopedStore = Depends(get_store)):
    if not await store.get_project(project_id):
        raise HTTPException(status_code=404, detail="project not found")
    item = await is_preview(store, project_id)
    out = []
    for v in await store.list_versions(project_id):
        unverified = item or is_unverified_copy(v)
        out.append(
            VersionOut.of(
                v, await store.list_artifacts(v.id), unverified=unverified, in_a_list=True
            )
        )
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


@router.get("/versions/{version_id}/kept-parts", response_model=KeptPartsOut)
async def list_kept_parts(
    version_id: int,
    start: int = Query(0, ge=0, le=1_000_000),
    store: ScopedStore = Depends(get_store),
):
    """The parts of a version kept in solids from the ``start``-th on: as many
    as one answer lists, and how many there are in all. A version's own answer
    lists the first of them; this is where the rest are read."""
    version = await store.get_version(version_id)
    if not version:
        raise HTTPException(status_code=404, detail="version not found")
    return KeptPartsOut.of(
        version,
        await store.list_artifacts(version_id),
        unverified=await is_unverified(store, version),
        start=start,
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
        VersionOut.of(
            v,
            await store.list_artifacts(v.id),
            unverified=item or is_unverified_copy(v),
            in_a_list=True,
        )
        for v in await store.list_candidate_versions(version_id)
    ]


_SCALE_UNREAD = scale_unread("Its parameters were not edited.")
_RERUN_SCALE_UNREAD = scale_unread("Nothing was written.")


def _from_tree(version: ScriptVersion) -> str:
    """Why ``version``, which a node edit wrote, is not built or edited from its script, and what will do."""
    said = (
        "This version was changed part by part, and its script does not hold that "
        "change: building or editing the script would undo it. "
    )
    if version.root_key is not None:
        return said + f"Change it part by part instead, under /versions/{version.id}/nodes."
    return said + (
        "Its parts are not kept with it, so edit the version it was made from, or "
        "generate the model again."
    )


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


def _stl_box(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """The lowest and highest corners of the box the binary STL at ``path`` spans,
    read a block at a time rather than mapped: a rerun of the same version may be writing it over,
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
    return lows, highs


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


def _obj_box(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """The lowest and highest corners of the box the OBJ at ``path``'s vertices span,
    read a block at a time: each block up to its last line ending, the rest carried
    to the next."""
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
    return lows, highs


#: The most a solid's GLB may spend on its JSON chunk for its box to be read: as
#: much as a scene reads of a leaf's.
_MOST_GLB_HEAD = 8 * 1024 * 1024


def _glb_box(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """The lowest and highest corners of the box the binary glTF at ``path`` draws,
    read from its header and JSON chunk alone (each accessor's own bounds)."""
    with open_plain(path) as fh:
        head = fh.read(scene_mesh.HEAD_BYTES)
        size = scene_mesh.json_length(head)
        if size > _MOST_GLB_HEAD:
            raise ValueError("its JSON is larger than a rerun reads")
        box = scene_mesh.bounds(head + fh.read(size))
    if box is None:
        raise ValueError("it draws nothing")
    return np.array(box[0], dtype=float), np.array(box[1], dtype=float)


#: The kinds a rerun measures, in turn. A solid's GLB stands at its own origin,
#: not where the model places it, but every solid of a build is scaled about its
#: own origin by the build's one scale, so the box around them all scales with it.
_EXTENTS = {"stl": _stl_box, "obj": _obj_box, "solid_glb": _glb_box}


def _measured(kind: str, paths: Sequence[str | Path]) -> float | None:
    """The extent of the meshes of ``kind`` at ``paths`` together, or ``None`` where
    there are none, or, logged, where one cannot be read. Together because the
    pieces of a model in several are written in its one frame, so the box around
    them all is the model's, where any one piece's is only that piece's."""
    lows, highs = np.full(3, np.inf), np.full(3, -np.inf)
    for path in paths:
        try:
            low, high = _EXTENTS[kind](path)
        except (OSError, ValueError) as exc:
            logger.warning("could not measure the %s at %s: %s", kind.upper(), path, exc)
            return None
        lows, highs = np.minimum(lows, low), np.maximum(highs, high)
    if not paths:
        return None
    try:
        return _span(lows, highs)
    except ValueError as exc:
        logger.warning("could not measure the %ss at %s: %s", kind.upper(), paths, exc)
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
        logger.warning("files measured at %.4g, which is no unit's scale", found)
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

    The first kind of mesh measured on both sides decides, every file of that
    kind on each side measured together. Where none is, the size ``filed``
    for the version stands in for the served one: a rerun is how a lost file is
    written again, and refusing for want of the very file it would restore would
    leave the version unable to get it back. That size is in the frame its files
    were made in for every version but two copies of an item in another unit: one
    filed before sizes were kept in millimetres, which then reads as made at 1.0, as
    every rerun took it before, and one an earlier rerun rewrote at 1.0 without
    refiling, which reads as made at its item's scale and is written back to it."""
    now_size = None
    for kind in _EXTENTS:
        now_here = _measured(kind, rebuilt.get(kind, ()))
        if now_here is None:
            continue
        now_size = now_size if now_size is not None else now_here
        was_here = _measured(kind, [a.path for a in served if a.kind == kind])
        if was_here is not None:
            return _scale_of(was_here, now_here, scale)
    if now_size is None:
        logger.warning("a rebuild made no mesh that could be measured")
        return None
    if not filed:
        logger.warning("neither a mesh served nor a filed size to measure a rebuild against")
        return None
    return _scale_of(max(filed), now_size, scale)


async def _built_in(
    staging: Path, code: str, scale: float, *, assembly_turn: bool = False
) -> tuple[Any, dict[str, list[Path]]]:
    """Run ``code`` at ``scale`` into ``staging``: the result, and each kind's files,
    none where the run failed. ``assembly_turn`` gives it the time an assembly's
    build is given."""
    res = await in_thread(
        run_code,
        code,
        export_dir=str(staging),
        export_scale=scale,
        assembly_turn=assembly_turn,
    )
    if not res.ok:
        return res, {}
    files = {kind: artifact_io.exported_parts(staging, kind) for kind in EXPORTERS}
    return res, files | {kind: solid_files(staging, kind) for kind in SOLID_KINDS}


class ScaleUnmeasured(Exception):
    """The build of a version's own code made to measure the scale its files were
    made at failed: that says nothing of its unit, so it is not refused as one
    whose scale cannot be told."""


async def scale_to_build(
    store: ScopedStore, project: Project, version: ScriptVersion
) -> float | None:
    """The scale an edit of ``version``'s script is built at, or ``None`` where it
    cannot be told.

    As :func:`built_scale` tells it. Where nothing recorded it and its line cannot
    tell it, it is built as its files show against a build of its own code at 1.0:
    its meshes, a model in pieces measured whole, or its filed size where none can
    be read. Not a version marked unverified, whose files may be a package's rather
    than made from its code, and whose mark does not say its code is its item's: a
    model built since in a copy that kept no times is marked as well, and its
    item's unit could build it a thousand times over. Nor one holding neither a
    mesh nor a size: both are refused before anything is built.

    A scale found that way is recorded, so it is measured once, unless the catalog
    ledger cannot be read: the line may then reach an item that would tell it once
    the ledger can be, and a record is never replaced. A recorded scale no unit has
    is not overruled. Raises :class:`ScaleUnmeasured` where the build fails.
    """
    known = await built_scale(store, project, version)
    if known is not None or version.export_scale is not None or not version.code:
        return known
    # Read here and held, and the line asked again with it: whether a scale found
    # may be recorded turns on the ledger, which the walk above may have met
    # unreadable a moment ago.
    catalog = await read_catalog(store)
    if catalog is not None:
        known = await built_scale(store, project, version, catalog=catalog)
        if known is not None:
            return known
    if is_unverified_copy(version):
        logger.warning("version %d's scale cannot be told: it is marked unverified", version.id)
        return None
    served = await store.list_artifacts(version.id)
    if not version.bbox and not any(a.kind in _EXTENTS for a in served):
        logger.warning(
            "version %d's scale cannot be measured: it holds no mesh or size", version.id
        )
        return None
    with made_run(store.artifacts_dir) as staging:
        # As long as an edit of it is given: a measure cut short refuses the edit.
        res, rebuilt = await _built_in(
            staging, version.code, 1.0, assembly_turn=bool(version.built_as_assembly)
        )
        if not res.ok:
            logger.warning(
                "version %d's scale cannot be measured: its code did not build: %s",
                version.id,
                res.error,
            )
            raise ScaleUnmeasured(
                "This version's scale is measured from a build of its own code, and "
                "that build failed, so nothing was built from it."
            )
        found = await in_thread(_served_scale, served, rebuilt, 1.0, version.bbox)
    if found is None:
        return None
    if catalog is None:
        logger.warning(
            "version %d's scale, measured from its files, is %g; not recorded while the "
            "catalog ledger cannot be read",
            version.id,
            found,
        )
    else:
        await store.set_version_scale(version.id, found)
        logger.info("version %d's scale, measured from its files, is %g", version.id, found)
    return found


async def _rebuilt_in(
    staging: Path, code: str, scale: float, *, assembly_turn: bool = False
) -> tuple[Any, dict[str, list[Path]]]:
    """Run ``code`` at ``scale`` into ``staging``, made here: the result, and each
    kind's files. Raises a 409 where the model rebuilds in several pieces. ``assembly_turn`` is
    as :func:`_built_in` takes it.

    Never the version's own directory. The export step clears a kind's earlier
    files before writing that kind, so a rebuild landing there deletes what the
    version is currently serving -- and where the rebuild comes back in more
    pieces than the rows recorded, every one of those rows is left pointing at a
    file that is gone while the response still reads ok.
    """
    # Made here, and refused where something is at the name already.
    staging.mkdir()
    res, rebuilt = await _built_in(staging, code, scale, assembly_turn=assembly_turn)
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


@router.post("/versions/{version_id}/rerun", response_model=RerunResponse, responses=JOB_ANSWER)
async def rerun_version(request: Request, version_id: int, store: ScopedStore = Depends(get_store)):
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
    in_pieces = len(recorded) > len({a.kind for a in recorded})
    if version.root_key is not None and (version.from_tree or in_pieces):
        # One that records its tree is rebuilt from it instead, its stored
        # pieces read rather than run, into a new version: its pieces' files
        # come from the tree, so none is matched against what is recorded. One
        # a node edit wrote is rebuilt from it always, as its script does not
        # hold the edit; any other only where the scale it is built at can be
        # told, which the rebuild writes its files at and refuses otherwise.
        project = await store.get_project(version.project_id)
        if version.from_tree or (
            project is not None and await built_scale(store, project, version) is not None
        ):
            # In a place among the changes made at once, and as a job where it
            # outlasts the wait: it builds and writes a tree as a node edit does.
            async def rebuilt() -> node_edits.Changed:
                return await node_edits.rerun(store, version_id)

            return await answered_or_job(request, store, rebuilt, "rerun")
    if version.from_tree:
        raise HTTPException(status_code=409, detail=_from_tree(version))
    if in_pieces:
        raise HTTPException(
            status_code=409,
            detail=(
                "This model is in several pieces. Re-running one is not supported yet, "
                "so nothing was re-exported."
            ),
        )

    # A copy's files are the catalog's, made from a script written in its item's
    # unit; a version built since in the same project may be made at 1.0.
    # Rebuilt at the other scale, a model in metres comes back a thousand times
    # smaller or larger than the files it serves. A marked version holding its
    # item's code is taken to be the catalog's: it is rebuilt at its item's
    # scale. One holding other code is read as any other version is, since the
    # mark says its files may be a package's, not that its code is. Any marked
    # version is refused where its item's unit cannot be read, rather than built
    # at a guess: the line may no longer reach the item, and then nothing tells
    # whose code it holds. Said as lasting, since it mostly is: an item removed
    # or imported again leaves its copies pointing at a row that never comes
    # back.
    project = await store.get_project(version.project_id)
    units = await authoring_units(store, project) if project is not None else None
    marked = is_unverified_copy(version)
    if units is None and marked:
        raise HTTPException(status_code=409, detail=_UNIT_UNREAD)
    as_item = marked and await holds_its_items_code(store, project, version)
    # Rebuilt at the scale its code was built at where that can be told, whatever
    # its files show: a rerun before reruns read their scale rewrote a copy's at
    # 1.0, and a copy filed before sizes were kept in millimetres reads as 1.0 by
    # its size. Where it cannot, at the scale its served files were made at,
    # which its meshes show against a rebuild's, or its filed size does where
    # neither can be read -- which leaves its files as they are. That first build
    # is at its line's unit where that can be read, else at 1.0. One serving no
    # files is measured against the size filed for it, as an edit is, where it
    # has one; one with neither has nothing to keep, and one whose line is in
    # millimetres has only the one scale.
    known = await built_scale(store, project, version) if project is not None else None
    if known is not None:
        scale, check = known, False
    else:
        told = bool(recorded) or bool(version.bbox)
        scale = 1.0 if units is None or not (as_item or told) else MM_PER_UNIT[units]
        check = not as_item and told and (units is None or scale != 1.0)

    with made_run(store.artifacts_dir) as staging:
        res, rebuilt = await _rebuilt_in(
            staging / "1", version.code, scale, assembly_turn=bool(version.built_as_assembly)
        )
        stale = False
        if res.ok and known is not None and not marked:
            # Built at the scale its line says, not at the one its files show; they
            # are measured all the same, since sizes filed beside files made at
            # another scale are as far off as the files were. A marked one files
            # the sizes it measured whatever its files show.
            served = await store.list_artifacts(version_id)
            found = await in_thread(_served_scale, served, rebuilt, scale, version.bbox)
            stale = found is not None and found != scale
        if res.ok and check:
            served = await store.list_artifacts(version_id)
            found = await in_thread(_served_scale, served, rebuilt, scale, version.bbox)
            if found is not None and found != scale:
                scale = found
                res, rebuilt = await _rebuilt_in(
                    staging / "2",
                    version.code,
                    scale,
                    assembly_turn=bool(version.built_as_assembly),
                )
                if res.ok:
                    found = await in_thread(_served_scale, served, rebuilt, scale, version.bbox)
            if res.ok and found != scale:
                # One serving no files has none its rebuild failed to match.
                refusal = _NOT_AS_SERVED if recorded else _RERUN_SCALE_UNREAD
                raise HTTPException(status_code=409, detail=refusal)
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
                target = await in_thread(artifact_io.refile, paths[0], dest)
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
            elif written and (scale != 1.0 or stale):
                # Filed again as measured: a copy made before sizes were kept in
                # millimetres holds them in its item's unit, and one whose files
                # were made at another scale holds sizes made with them.
                await store.refile_sizes(version_id, volume=measured.volume, bbox=measured.bbox)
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
    if version.from_tree:
        raise HTTPException(status_code=409, detail=_from_tree(version))
    if not version.code:
        raise HTTPException(status_code=400, detail="version has no code to re-run")
    if not version.parameters:
        raise HTTPException(status_code=400, detail="version has no parameters to override")
    try:
        # Off the loop: a script of a megabyte is seconds of parsing.
        new_code = await asyncio.to_thread(apply_param_overrides, version.code, body.params)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    merged = {**version.parameters, **body.params}
    # The edited script is the version's with other numbers, in the same unit,
    # so it is built at the scale the version's files were made at: a script
    # copied from an item written in metres is still in metres.
    project = await store.get_project(version.project_id)
    try:
        scale = await scale_to_build(store, project, version) if project is not None else None
    except ScaleUnmeasured as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if scale is None:
        raise HTTPException(status_code=409, detail=_SCALE_UNREAD)
    # Judged as the chat judges the same edit: a model built as an assembly is
    # held to every check against the printer saved now, any other to the parts
    # checks alone.
    spec = await assembly_spec_for(version.built_as_assembly)
    # The order the version's parts were proved to go together in, handed on as a
    # hint: the same model with other numbers mostly goes together the same way,
    # and confirming an order costs a ruling a part where finding one is a search.
    motion = await artifact_io.stored_motion(store, version.id)
    with made_run(store.artifacts_dir) as staging:
        # Motion only: a guide is read in the chat, and this edit has no turn.
        rb = await in_thread(
            rebuild,
            new_code,
            export_dir=str(staging),
            assembly=spec,
            describe=False,
            export_scale=scale,
            motion=motion,
        )
        res = rb.result
        # A build measures in the script's unit, and a version keeps millimetres.
        measured = StepGeometry(volume=res.volume, bbox=res.bbox).in_millimetres(scale)
        new_version = await store.add_version(
            version.project_id,
            version.prompt,
            new_code,
            rb.ok,
            rb.error,
            measured.volume,
            measured.bbox,
            parameters=merged,
            parent_version_id=version.id,
            # Re-parametrising rebuilds the same model with different numbers, so
            # it is the same model: dropping this would leave it in pieces with no
            # record of why, and the next edit would lose the bed it was split
            # for. The agent's own set_parameters tool already carries it; this is
            # the panel route reaching the same store method.
            built_as_assembly=version.built_as_assembly,
            parts=res.parts,
            export_scale=scale,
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
