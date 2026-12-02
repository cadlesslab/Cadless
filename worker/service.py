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
import os
import signal
import stat
import sys
import threading
from dataclasses import asdict
from pathlib import Path
from typing import Any, NoReturn

from fastapi import FastAPI, HTTPException, Request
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


def _file_at(path: str) -> tuple[int, int, int] | None:
    """The socket at ``path``, as its device, inode and mode, or ``None`` where none is.

    Looked at without following a link, so a link a build put there in the
    socket's place, pointing at it under another name, is not taken for it. The
    mode with the rest: a build can leave the socket where it is and take away
    the api's way in by changing it alone.
    """
    try:
        found = os.lstat(path)
    except OSError:
        return None
    if not stat.S_ISSOCK(found.st_mode):
        return None
    return found.st_dev, found.st_ino, found.st_mode


def _socket_held(scope: dict) -> tuple[str, tuple[int, int, int] | None] | None:
    """The Unix socket a request came in on, as its path and what stands there now.

    ``None`` for a request over a network, where there is no file to take away.
    """
    server = scope.get("server")
    if not server or server[1] is not None:
        return None
    return server[0], _file_at(server[0])


#: How long an ending worker gives the answers in hand to go out before it
#: exits with whatever is still open.
_END_GRACE_SECS = 1.0


def _end_at_once(reason: str) -> NoReturn:
    """Exit now, answering nothing, so the container ends with everything left in it.

    For a worker that could not stop everything a build started: what is still
    running could take the socket in the moment an answer and a graceful stop
    take, and answer the api's next build in this worker's place. The api reads
    the closed connection as no worker answering, as it would the refusal.
    """
    try:
        print(f"cadless worker: {reason}; exiting", file=sys.stderr, flush=True)
    finally:
        # Exited whether or not the reason could be written.
        os._exit(1)


def _end_this_process() -> None:
    """Stop serving once the answers in hand are sent, so the container starts afresh.

    Asked to stop, the server waits on every connection still open, and
    anything that can reach the socket -- the api included, with a build it is
    sending -- can hold one open for as long as it likes, keeping the worker on
    a socket that is no longer its own. So the worker exits outright a moment
    later, whatever is still open.
    """
    os.kill(os.getpid(), signal.SIGTERM)
    outright = threading.Timer(_END_GRACE_SECS, os._exit, (1,))
    outright.daemon = True
    outright.start()


def _end_if_taken(held: tuple[str, tuple[int, int, int] | None] | None) -> None:
    """End this worker where the socket it was reached on is no longer the one at its path.

    A build runs as this worker's own user, so it can take that socket, and
    nothing after it could reach the worker again. The answer in hand still
    goes back on its connection; the worker then ends, and its container
    starts it on a socket of its own.
    """
    # A request that came in on a path with no socket of this worker's at it
    # ends the worker too: nothing it was reached through is its own.
    if held is None or (held[1] is not None and _file_at(held[0]) == held[1]):
        return
    if _stopped is None:
        _stop("a build took the socket this worker listens on")
    _end_this_process()


@app.post("/run")
def run(req: RunRequest, request: Request) -> dict:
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
        held = _socket_held(request.scope)
        before = reaper.running()
        ended = False
        try:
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
                # Any failure, not only the ones the reaper names: a stop that
                # did not finish has not shown that nothing was left running.
                except Exception as exc:  # noqa: BLE001 - fail closed, by exiting
                    _stop(f"this worker could not stop everything a build started: {exc}")
                    ended = True
                    _end_at_once(_stopped)
        finally:
            # Looked at however the build ended: a build that raised can have
            # taken the socket as surely as one that returned.
            if not ended:
                _end_if_taken(held)
        return asdict(result)
    finally:
        _ONE_BUILD.release()
