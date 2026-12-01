"""Isolated execution-worker HTTP service.

Runs in the worker container (no network egress, cgroup-limited). Receives
build123d code from the api, executes it locally, writes the run's files into the
staging directory the api made for the run, and returns a geometry summary. It
never calls Bedrock.

What a build can reach is kept to that directory: the worker mounts staging and
nothing else of storage, refuses a directory outside it, runs one build at a time
and kills everything a build started before it answers, so nothing a build left
running writes after the api has taken its files.

Run: uvicorn worker.service:app --host 0.0.0.0 --port 9000
"""

from __future__ import annotations

import math
import threading
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

import cadless
from cadless.config import Settings
from cadless.worker import run_code
from worker import reaper

app = FastAPI(title="Cadless Worker", version=cadless.__version__)

#: Held for the whole of a build. One at a time, so that every process this
#: worker did not have before a build started is that build's to kill, and so
#: that no other build is running while one's files are written.
_ONE_BUILD = threading.Lock()

#: Why this worker takes no more builds, once one left something it could not
#: stop. Whatever that is may still be writing staging, so nothing is run beside
#: it; restarting the worker is what clears it.
_stopped: str | None = None


class RunRequest(BaseModel):
    code: str
    export_dir: str | None = None
    export_scale: float = 1.0  # authoring units -> mm, applied to exports only
    check_assembly: bool = False  # measure how a multi-part result's parts relate
    timeout: float | None = None
    # What the caller asks of that measurement, and the export kinds it asks for.
    # Typed as anything, so that run_code reads both and answers for what it
    # cannot use. Typed as what each should be, a wrong shape was answered here
    # before run_code saw it, with all of what was sent repeated back.
    check: Any = None
    kinds: Any = None


@app.get("/health")
def health():
    if _stopped is not None:
        return JSONResponse({"status": "stopped", "reason": _stopped}, status_code=503)
    return {"status": "ok"}


def _clock(asked: float | None, cfg: Settings) -> float:
    """The clock a build runs on: the one asked for, never past the worker's longest.

    A clock that is no positive number gets the worker's plain one rather than
    being refused, as a request that asked for none does.
    """
    if asked is None or not math.isfinite(asked) or asked <= 0:
        return cfg.exec_timeout_secs
    longest = max(cfg.exec_timeout_secs, cfg.assembly_exec_timeout_secs, cfg.bake_exec_timeout_secs)
    return min(asked, longest)


def _confined(export_dir: str | None, cfg: Settings) -> str | None:
    """The build's directory as the child is to be given it, or a refusal.

    It has to be a directory of its own directly inside staging once its links
    are resolved, and empty: whatever is in it before the build starts was put
    there by something else, and would be taken as the build's. Checked with the
    build's slot held, so no earlier build is still running to change it. A
    refusal is a 503, as a busy worker's is: the build never started, so no
    change to its script can help it.
    """
    if not export_dir:
        return None
    staging = cfg.worker_staging_root.resolve()
    try:
        where = Path(export_dir).resolve(strict=True)
    except (OSError, RuntimeError, ValueError):  # ValueError: a NUL in the name
        raise HTTPException(status_code=503, detail="the export directory does not exist") from None
    if where.parent != staging or not where.is_dir():
        raise HTTPException(
            status_code=503, detail="the export directory is not a build's own directory in staging"
        )
    if any(where.iterdir()):
        raise HTTPException(status_code=503, detail="the export directory is not empty")
    return str(where)


def _stop(reason: str) -> None:
    global _stopped
    _stopped = reason


@app.post("/run")
def run(req: RunRequest) -> dict:
    if _stopped is not None:
        raise HTTPException(status_code=503, detail=_stopped)
    # Not waited for: a build waiting here would spend its clock queued behind
    # another, and fail as if it were the script's fault. Busy is answered at
    # once, and marked as worth asking again, which is how the api tells it
    # from every other refusal: it waits on the build's side, within the
    # build's own wait, and sends it again.
    if not _ONE_BUILD.acquire(blocking=False):
        raise HTTPException(
            status_code=503,
            detail="this worker is running another build",
            headers={"Retry-After": "1"},
        )
    try:
        if _stopped is not None:
            raise HTTPException(status_code=503, detail=_stopped)
        try:
            reaper.take_charge()
        except OSError as exc:
            _stop(f"this worker cannot stop what a build starts: {exc}")
            raise HTTPException(status_code=503, detail=_stopped) from None
        # Force local execution here (worker_url empty) regardless of ambient env,
        # so the worker never tries to delegate to itself.
        cfg = Settings(worker_url="")
        export_dir = _confined(req.export_dir, cfg)
        cfg = cfg.model_copy(update={"exec_timeout_secs": _clock(req.timeout, cfg)})
        # Each handed on only where it was sent, so a run that asks nothing is
        # started as it always was. Sent and empty is still sent.
        asked = {
            name: getattr(req, name)
            for name in ("check", "kinds")
            if getattr(req, name) is not None
        }
        before = reaper.running()
        try:
            result = run_code(
                req.code,
                export_dir=export_dir,
                export_scale=req.export_scale,
                check_assembly=req.check_assembly,
                config=cfg,
                **asked,
            )
        finally:
            try:
                reaper.stop_all_since(before)
            except (reaper.StoppedShort, OSError) as exc:
                _stop(f"this worker could not stop everything a build started: {exc}")
                raise HTTPException(status_code=503, detail=_stopped) from None
        return asdict(result)
    finally:
        _ONE_BUILD.release()
