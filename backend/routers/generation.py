"""Generation endpoint: NL prompt -> pipeline -> persisted version.

POST /projects/{id}/generate runs the full generate->validate->execute->repair
pipeline, stores a new ScriptVersion plus its STEP/GLB artifacts, and (on success)
marks it the project's current version.
"""

from __future__ import annotations

import asyncio
import functools
import json
import logging

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field, model_validator
from sse_starlette.sse import EventSourceResponse

from backend import artifact_io
from backend.catalog_state import is_unverified, reject_if_catalog, scale_unread
from backend.deps import get_store
from backend.routers.versions import ScaleUnmeasured, scale_to_build
from backend.run_dir import in_thread, made_run
from backend.schemas import VersionOut
from backend.solid_tasks import SolidTasks
from backend.sse import SSE_HEADERS
from backend.version_solid import keep_solid
from cadless.catalog.manifest import StepGeometry
from cadless.pipeline import generate_cad  # monkeypatched in tests
from cadless.scoped_store import ScopedStore
from cadless.server_paths import told
from cadless.store import ScriptVersion

logger = logging.getLogger(__name__)
router = APIRouter(tags=["generation"])


class GenerateRequest(BaseModel):
    """Fresh generation (``prompt``) or refinement of a prior version.

    Refinement mode is selected by supplying ``prior_version_id`` together with
    ``delta_prompt`` (the change request, e.g. "make the hole 8 mm").
    """

    prompt: str | None = Field(default=None, min_length=1)
    prior_version_id: int | None = None
    delta_prompt: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _require_a_mode(self) -> GenerateRequest:
        if self.prior_version_id is not None:
            if not self.delta_prompt:
                raise ValueError("delta_prompt is required when prior_version_id is set")
        elif not self.prompt:
            raise ValueError("prompt is required")
        return self


class GenerateResponse(BaseModel):
    ok: bool
    attempt_count: int
    version: VersionOut


async def persist_generation(
    store: ScopedStore,
    project_id: int,
    intent: str,
    on_progress=None,
    *,
    solid_tasks: SolidTasks,
    prior_code: str | None = None,
    parent_version_id: int | None = None,
    built_as_assembly: bool = False,
    export_scale: float = 1.0,
) -> tuple[ScriptVersion, int]:
    """Run the pipeline (in a worker thread) and persist version + artifacts.

    ``intent`` is the request that produced this version — the user prompt for a
    fresh generation, or the delta instruction for a refinement (``prior_code``
    set). Exports go to a run directory under the artifacts directory rather than
    a local tempdir: a delegated build's files are copied into it out of staging,
    and the version's artifacts are filed from it. The build's solid is kept in a
    task of ``solid_tasks``, which this returns without waiting for.

    ``export_scale`` is the scale ``prior_code`` was built at, which a refinement
    keeps, since it keeps the script's unit; a fresh model is the engine's, at 1.0.
    """
    # Persist the in-flight conversation turn up-front so a reload mid-generation
    # shows the pending turn (the assistant message settles to ok/error below).
    session = await store.get_or_create_session(project_id)
    await store.add_message(session.id, "user", intent)
    assistant = await store.add_message(session.id, "assistant", None, status="pending")

    try:
        # Inside: a run that cannot set its files apart is a failed turn, and the
        # turn is settled below rather than left pending.
        with made_run(store.artifacts_dir) as staging:
            result = await in_thread(
                functools.partial(
                    generate_cad,
                    intent,
                    str(staging),
                    on_progress=on_progress,
                    prior_code=prior_code,
                    export_scale=export_scale,
                )
            )
            # A build measures in its script's unit, and a version keeps millimetres.
            measured = StepGeometry(volume=result.volume, bbox=result.bbox).in_millimetres(
                export_scale
            )
            version = await store.add_version(
                project_id,
                intent,
                result.code,
                result.ok,
                result.error,
                measured.volume,
                measured.bbox,
                parameters=result.parameters,
                parent_version_id=parent_version_id,
                built_as_assembly=built_as_assembly,
                parts=result.parts,
                export_scale=export_scale,
            )
            if result.ok:
                await artifact_io.copy_and_register(store, version.id, staging)
                await store.set_current_version(project_id, version.id)
                await store.update_message(assistant.id, status="ok", version_id=version.id)
                await keep_solid(
                    solid_tasks, store, version.id, staging, result.code, built_on=result.toolchain
                )
            else:
                await store.update_message(
                    assistant.id, status="error", error=result.error, version_id=version.id
                )
    except Exception as exc:  # noqa: BLE001
        # Unexpected failure before a version was persisted: settle the dangling
        # pending turn to error so a reload shows the failure (SSE `error` path).
        await store.update_message(assistant.id, status="error", error=told(str(exc)))
        raise
    return version, result.attempt_count


async def _resolve_refinement(
    store: ScopedStore, project_id: int, prior_version_id: int
) -> tuple[str, bool, float]:
    """Validate the refinement source and return its code, its assembly-ness and
    the scale it was built at, which the refinement is built at again.

    The second value travels with the code because a refinement produces a new
    version of the same model: dropping it there would leave a model still in
    pieces with no record of why, and the next edit would lose the bed and the
    clearance it was split for.
    """
    prior = await store.get_version(prior_version_id)
    if not prior or prior.project_id != project_id:
        raise HTTPException(status_code=404, detail="prior version not found")
    if not prior.code:
        raise HTTPException(status_code=400, detail="prior version has no code to refine")
    if prior.from_tree:
        # Its script is its parent's and does not hold the change that wrote it.
        raise HTTPException(
            status_code=409,
            detail=(
                "This version was changed part by part, and its script does not hold that "
                "change, so it is not refined: refine the version it was made from, or "
                "generate the model again."
            ),
        )
    project = await store.get_project(project_id)
    try:
        scale = None if project is None else await scale_to_build(store, project, prior)
    except ScaleUnmeasured as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if scale is None:
        raise HTTPException(status_code=409, detail=scale_unread("It was not refined."))
    return prior.code, prior.built_as_assembly, scale


@router.post("/projects/{project_id}/generate", response_model=GenerateResponse)
async def generate(
    project_id: int,
    body: GenerateRequest,
    request: Request,
    store: ScopedStore = Depends(get_store),
):
    if not await store.get_project(project_id):
        raise HTTPException(status_code=404, detail="project not found")
    await reject_if_catalog(store, project_id, "generate new versions")
    intent, prior_code, parent_id = body.prompt, None, None
    inherited_assembly, scale = False, 1.0
    if body.prior_version_id is not None:
        prior_code, inherited_assembly, scale = await _resolve_refinement(
            store, project_id, body.prior_version_id
        )
        intent, parent_id = body.delta_prompt, body.prior_version_id
    version, attempts = await persist_generation(
        store,
        project_id,
        intent,
        solid_tasks=request.app.state.solid_tasks,
        prior_code=prior_code,
        parent_version_id=parent_id,
        built_as_assembly=inherited_assembly,
        export_scale=scale,
    )
    artifacts = await store.list_artifacts(version.id)
    return GenerateResponse(
        ok=version.ok,
        attempt_count=attempts,
        version=VersionOut.of(version, artifacts, unverified=await is_unverified(store, version)),
    )


@router.get("/projects/{project_id}/generate/stream")
async def generate_stream(
    project_id: int,
    request: Request,
    prompt: str | None = None,
    prior_version_id: int | None = None,
    delta_prompt: str | None = None,
    store: ScopedStore = Depends(get_store),
):
    """SSE: stream per-attempt progress, ending with a `done` event (version id).

    Mirrors POST /generate: pass ``prompt`` for a fresh build, or
    ``prior_version_id`` + ``delta_prompt`` to refine an existing version.
    """
    if not await store.get_project(project_id):
        raise HTTPException(status_code=404, detail="project not found")
    await reject_if_catalog(store, project_id, "generate new versions")
    intent, prior_code, parent_id = prompt, None, None
    inherited_assembly, scale = False, 1.0
    if prior_version_id is not None:
        if not delta_prompt:
            raise HTTPException(
                status_code=422, detail="delta_prompt is required when prior_version_id is set"
            )
        prior_code, inherited_assembly, scale = await _resolve_refinement(
            store, project_id, prior_version_id
        )
        intent, parent_id = delta_prompt, prior_version_id
    elif not prompt:
        raise HTTPException(status_code=422, detail="prompt is required")

    queue: asyncio.Queue = asyncio.Queue()
    loop = asyncio.get_running_loop()
    solid_tasks: SolidTasks = request.app.state.solid_tasks

    def on_progress(event: dict) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, event)

    async def run() -> None:
        try:
            version, attempts = await persist_generation(
                store,
                project_id,
                intent,
                on_progress,
                solid_tasks=solid_tasks,
                prior_code=prior_code,
                parent_version_id=parent_id,
                built_as_assembly=inherited_assembly,
                export_scale=scale,
            )
            on_progress(
                {
                    "event": "done",
                    "version_id": version.id,
                    "ok": version.ok,
                    "attempt_count": attempts,
                }
            )
        except Exception as exc:  # noqa: BLE001
            # Logged whole: what a person is told of it, streamed and stored, no
            # longer says where the run failed. Never add exc.request or exc.body
            # to this call: a provider SDK's error keeps the outgoing request on
            # the exception, headers and all.
            logger.exception("generation failed for project %s", project_id)
            on_progress({"event": "error", "detail": told(str(exc))})
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, None)  # sentinel

    task = asyncio.create_task(run())

    async def events():
        while True:
            event = await queue.get()
            if event is None:
                break
            yield {"data": json.dumps(event)}
        await task

    return EventSourceResponse(events(), headers=SSE_HEADERS)
