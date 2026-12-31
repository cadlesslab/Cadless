"""Isolated execution-worker HTTP service.

Runs in the worker container (no network egress, cgroup-limited). Receives
build123d code from the api, executes it locally, writes the run's files into the
staging directory the api made for the run, and returns a geometry summary. It
never calls Bedrock. ``/measure`` does the same for solids the api sends, with no
code to run, behind the same guards.

What a build can reach is kept to that directory: the worker mounts staging and
nothing else of storage, refuses a directory outside it, runs one build at a time
and kills everything a build started before it answers, so nothing a build left
running writes after the api has taken its files. A closure's leaves are one
build's, built side by side, each held apart from the others as
:func:`cadless.worker.build_items_locally` says.

Run: uvicorn worker.service:app --host 0.0.0.0 --port 9000
"""

from __future__ import annotations

import math
import os
import signal
import stat
import sys
import threading
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any, NoReturn

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, model_validator

import cadless
from cadless import reaper
from cadless.assembly_tree import MAX_DEPTH, MAX_PARTS, NAME_MAX
from cadless.catalog.domains import MOST_MM_PER_UNIT
from cadless.config import Settings, refuse_file_caps_past_the_limit
from cadless.item_key import HELPER_SOURCES, ItemKeyError, toolchain_identity
from cadless.worker import (
    SOLIDS_ROUTES,
    WHOLE_ROUTE,
    build_items_locally,
    build_leaves_locally,
    built_on,
    engine_release,
    measure_each_locally,
    measure_locally,
    run_code,
    solids_request_cap,
    write_whole_locally,
)


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    # Every build here is held to the cap on one file, so a cap past this
    # process's own limit stops the start rather than failing every build.
    refuse_file_caps_past_the_limit(Settings(), "worker_file_max_bytes")
    yield


app = FastAPI(title="Cadless Worker", version=cadless.__version__, lifespan=_lifespan)

#: Held for the whole of a build. One at a time, so that every process this
#: worker did not have before a build started is that build's to kill, and so
#: that no other build is running while one's files are written. A closure's
#: leaves, children of one build running side by side, share it: none of them
#: can change what another is built from, leaves or reports, though one can
#: end or stall another; and the stop of everything the build started runs
#: only while none of them is running.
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
    # before run_code saw it.
    check: Any = None
    kinds: Any = None


class _Bounded:
    """Refuse a request that can carry solids past the cap, reading no more of it than the cap.

    A measurement, or a closure's build, which carries its stored solids: one
    cap for both, since each is solids sent with their parts. A kit's whole,
    which carries every distinct solid of the kit, is held to a cap of its own,
    and so is a question of the toolchain, sized from every helper's name.

    The body is parsed whole before the route sees it, so a cap there would come
    after the memory was spent. A length it declares past the cap is refused
    before anything is read. What is read is counted as well, since a server
    may read a chunked body whatever length is declared beside it; the body
    is handed on only once all of it is in and inside the cap.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"] not in (*SOLIDS_ROUTES, "/toolchain"):
            await self.app(scope, receive, send)
            return
        if scope["path"] == "/toolchain":
            cap, carrying = _TOOLCHAIN_REQUEST_MAX, "naming helpers"
        else:
            cap, carrying = solids_request_cap(Settings(), scope["path"]), "carrying solids"
        refused = JSONResponse(
            {"detail": f"a request {carrying} is at most {cap} bytes"}, status_code=413
        )
        length = dict(scope["headers"]).get(b"content-length", b"")
        if length.isdigit() and int(length) > cap:
            await refused(scope, receive, send)
            return
        chunks, size, more = [], 0, True
        while more:
            message = await receive()
            if message["type"] != "http.request":
                return  # the client went away: there is no one to answer
            size += len(message.get("body", b""))
            if size > cap:
                await refused(scope, receive, send)
                return
            chunks.append(message.get("body", b""))
            more = message.get("more_body", False)
        body, handed = b"".join(chunks), False
        del chunks  # held once while the route runs, not twice

        async def replay():
            nonlocal handed
            if handed:
                return await receive()
            handed = True
            return {"type": "http.request", "body": body, "more_body": False}

        await self.app(scope, replay, send)


app.add_middleware(_Bounded)


@app.exception_handler(RequestValidationError)
async def _refused_unread(_request: Request, exc: RequestValidationError) -> JSONResponse:
    """Refuse a request that does not read, saying where and why but not what it held.

    The framework's own refusal repeats each field's value, and a field can be
    a request's worth of bytes: refused, it would be sent back whole.
    """
    told = [
        {key: error[key] for key in ("type", "loc", "msg") if key in error}
        for error in exc.errors()
    ]
    return JSONResponse({"detail": told}, status_code=422)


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


def _guarded(export_dir: str | None, timeout: float | None, request: Request, job) -> dict:
    """Run ``job`` as every job here is run, and answer with its result.

    One job at a time, after this worker has taken charge of whatever the job
    starts; ``export_dir`` held to a run's own directory in staging and the
    clock to this worker's longest; everything the job started stopped before
    it answers. ``job`` is handed the export directory, the settings it runs
    under and a call that stops everything started since the job began, for a
    job of several children to make between them; it returns an
    :class:`~cadless.worker.ExecResult`.
    """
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
        confined = _confined(export_dir, cfg)
        cfg = cfg.model_copy(update={"exec_timeout_secs": _clock(timeout, cfg)})
        held = _socket_held(request.scope)
        before = reaper.running()
        ended = False

        def settle() -> None:
            nonlocal ended
            try:
                reaper.stop_all_since(before)
            # Any failure, not only the ones the reaper names: a stop that
            # did not finish has not shown that nothing was left running.
            except Exception as exc:  # noqa: BLE001 - fail closed, by exiting
                _stop(f"this worker could not stop everything a build started: {exc}")
                ended = True
                _end_at_once(_stopped)

        try:
            try:
                result = job(confined, cfg, settle)
            finally:
                if not ended:
                    settle()
        finally:
            # Looked at however the build ended: a build that raised can have
            # taken the socket as surely as one that returned.
            if not ended:
                _end_if_taken(held)
        return asdict(result)
    finally:
        _ONE_BUILD.release()


def _sent(req: BaseModel) -> dict:
    """The check request and kinds ``req`` carries, each only where it was sent.

    So a job that asks nothing is started as it always was. Sent and empty is
    still sent.
    """
    return {
        name: getattr(req, name) for name in ("check", "kinds") if getattr(req, name) is not None
    }


@app.post("/run")
def run(req: RunRequest, request: Request) -> dict:
    reply = _guarded(
        req.export_dir,
        req.timeout,
        request,
        lambda export_dir, cfg, _settle: run_code(
            req.code,
            export_dir=export_dir,
            export_scale=req.export_scale,
            check_assembly=req.check_assembly,
            config=cfg,
            **_sent(req),
        ),
    )
    # Named for a build that succeeded alone: nothing keys a failure.
    if reply.get("ok") is True:
        reply["toolchain"] = built_on(req.code)
        reply["release"] = engine_release()
    return reply


class ToolchainRequest(BaseModel):
    """The helpers a recipe calls, whose toolchain the API keys it with."""

    # No more names than this worker holds helpers: the API sends each once.
    helpers: Annotated[
        list[Annotated[str, Field(max_length=NAME_MAX)]], Field(max_length=len(HELPER_SOURCES))
    ]


#: The most of a question of the toolchain read: every helper's name, and room.
_TOOLCHAIN_REQUEST_MAX = 1024 + len(HELPER_SOURCES) * (NAME_MAX + 4)


@app.post("/toolchain")
def toolchain(req: ToolchainRequest):
    """The toolchain this worker builds a recipe calling ``req.helpers`` on, as a leaf key
    names it.

    A route of its own, so a solid can be keyed with this worker's toolchain, the
    only one that agrees with what it builds, without building anything. So it is
    answered beside a build. Refused, 422, where the key library refuses: a helper
    this worker does not hold, or an install it cannot name. With it, the engine
    release this worker runs, which the API holds to its own.
    """
    try:
        return {
            "toolchain": toolchain_identity(frozenset(req.helpers)),
            "release": engine_release(),
        }
    except ItemKeyError as refused:
        return JSONResponse({"detail": str(refused)}, status_code=422)


#: A part's name or a group's, as long as a build's may be.
_Name = Annotated[str, Field(min_length=1, max_length=NAME_MAX)]


class MeasuredPart(BaseModel):
    """One part of a kit, as cadless.solid_bytes.encode_kit writes it.

    Every list held to the length a build's has, checked before its entries
    are: a request of one long list is refused in one error, rather than read
    into one error an entry, all held in this process with no limit but the
    container's.
    """

    name: _Name
    path: Annotated[list[_Name], Field(max_length=MAX_DEPTH)] = []
    group_ids: Annotated[list[int], Field(max_length=MAX_DEPTH)] = []
    color: Annotated[list[float], Field(min_length=4, max_length=4)] | None = None
    solid: int  # the solid it places, by its place in the kit's solids
    # Where it places it: a transformation's three rows.
    location: Annotated[list[float], Field(min_length=12, max_length=12)]


class MeasureRequest(BaseModel):
    """A build's parts to measure again, with no code: there is nothing here to run."""

    name: Annotated[str, Field(max_length=NAME_MAX)] = ""
    # Each solid's bytes in base64, as cadless.solid_bytes writes them.
    solids: Annotated[list[str], Field(max_length=MAX_PARTS)]
    parts: Annotated[list[MeasuredPart], Field(min_length=1, max_length=MAX_PARTS)]
    export_dir: str | None = None
    scale: float = 1.0
    timeout: float | None = None
    check: Any = None
    kinds: Any = None
    # A stored solid's coarser meshes, written beside its glb.
    levels: bool = False


class ItemSolid(BaseModel):
    """One solid of a closure's kit: the bytes of one the store holds, or the recipe of one to build."""

    # The api's key for it, which names it in what is said of it.
    key: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    brep: str | None = None  # its bytes in base64, as cadless.solid_bytes writes them
    recipe: str | None = None
    params: dict[str, bool | int | float | str] = {}

    @model_validator(mode="after")
    def _one_source(self) -> ItemSolid:
        if (self.brep is None) == (self.recipe is None):
            raise ValueError("a solid is sent either as its bytes or as its recipe, and not both")
        if self.brep is not None and self.params:
            raise ValueError("a solid sent as its bytes has no params")
        return self


class ItemsRequest(BaseModel):
    """A closure, as the api flattened it: its distinct solids, and the parts that place them."""

    name: Annotated[str, Field(max_length=NAME_MAX)] = ""
    solids: Annotated[list[ItemSolid], Field(min_length=1, max_length=MAX_PARTS)]
    parts: Annotated[list[MeasuredPart], Field(min_length=1, max_length=MAX_PARTS)]
    # Authoring units -> mm, applied where the parts are put together; at most
    # the largest any unit has.
    export_scale: Annotated[float, Field(gt=0, le=MOST_MM_PER_UNIT, allow_inf_nan=False)] = 1.0
    export_dir: str | None = None
    timeout: float | None = None
    check: Any = None
    kinds: Any = None


class LeavesRequest(BaseModel):
    """Leaves to build side by side and hand back, with nothing put together."""

    # Each as a closure's solid to build is sent: its key, its recipe, its params.
    leaves: Annotated[list[ItemSolid], Field(min_length=1, max_length=MAX_PARTS)]
    export_dir: str | None = None
    timeout: float | None = None
    # The seconds past which no further leaf is started.
    lasting: Annotated[float, Field(gt=0, allow_inf_nan=False)] | None = None
    # One at a time, each at a leaf's whole budget.
    alone: bool = False

    @model_validator(mode="after")
    def _all_recipes(self) -> LeavesRequest:
        if any(leaf.recipe is None for leaf in self.leaves):
            raise ValueError("a leaf to build is sent as its recipe")
        return self


class MeasuresRequest(BaseModel):
    """Solids to measure apart, each as a kit of the one part sent, with no code to run."""

    solids: Annotated[list[str], Field(min_length=1, max_length=MAX_PARTS)]
    part: MeasuredPart
    export_dir: str
    scale: Annotated[float, Field(gt=0, le=MOST_MM_PER_UNIT, allow_inf_nan=False)] = 1.0
    levels: bool = False
    timeout: float | None = None


class WholeRequest(BaseModel):
    """A kit's distinct solids and the parts that place them, to write its whole STEP
    from, with no code to run and nothing to measure."""

    name: Annotated[str, Field(max_length=NAME_MAX)] = ""
    # Each solid's bytes in base64, in the kit's own units, as the store keeps them.
    solids: Annotated[list[str], Field(min_length=1, max_length=MAX_PARTS)]
    # A whole is of several parts: one part's own files are already its whole.
    parts: Annotated[list[MeasuredPart], Field(min_length=2, max_length=MAX_PARTS)]
    export_dir: str
    # The kit's units -> mm, which the file is written in.
    scale: Annotated[float, Field(gt=0, le=MOST_MM_PER_UNIT, allow_inf_nan=False)] = 1.0
    timeout: float | None = None


@app.post(WHOLE_ROUTE)
def whole(req: WholeRequest, request: Request) -> dict:
    """Write the whole STEP of the kit sent, each solid in it once, in a child that runs
    no code and measures nothing.

    Behind every guard a build is, as a measurement is: no build is running
    while the solids of a kit are in this worker's hands, and the child is held
    to the memory a whole is given, the request's clock and the caps on a build's
    files.
    """
    return _guarded(
        req.export_dir,
        req.timeout,
        request,
        lambda export_dir, cfg, _settle: write_whole_locally(
            {
                "name": req.name,
                "solids": req.solids,
                "parts": [part.model_dump() for part in req.parts],
                "scale": req.scale,
            },
            export_dir=export_dir,
            config=cfg,
        ),
    )


@app.post("/leaves")
def leaves(req: LeavesRequest, request: Request) -> dict:
    """Build the leaves sent, each in a child of its own, side by side as the worker's
    memory holds them, and put nothing together.

    Behind every guard a build is. The reply names the engine release this
    worker runs, as a closure's does.
    """
    reply = _guarded(
        req.export_dir,
        req.timeout,
        request,
        lambda export_dir, cfg, settle: build_leaves_locally(
            [
                {"key": leaf.key, "recipe": leaf.recipe, "params": leaf.params}
                for leaf in req.leaves
            ],
            export_dir=export_dir,
            config=cfg,
            settle=settle,
            alone=req.alone,
            lasting=req.lasting,
        ),
    )
    reply["release"] = engine_release()
    return reply


@app.post("/measures")
def measures(req: MeasuresRequest, request: Request) -> dict:
    """Measure each solid sent apart and write its files into a directory of its own
    (ADR-0011 rule 3), side by side as the worker's memory holds them.

    Behind every guard a build is, as one measurement is: no code runs here,
    and none is running while these are written.
    """
    return _guarded(
        req.export_dir,
        req.timeout,
        request,
        lambda export_dir, cfg, _settle: measure_each_locally(
            req.solids,
            req.part.model_dump(),
            export_dir=export_dir,
            scale=req.scale,
            levels=req.levels,
            config=cfg,
        ),
    )


@app.post("/measure")
def measure(req: MeasureRequest, request: Request) -> dict:
    """Measure the solids sent again and write their files (ADR-0011 rule 3).

    Behind every guard a build is: so it is measured where no build is running,
    after everything the last one started has been stopped.
    """
    return _guarded(
        req.export_dir,
        req.timeout,
        request,
        lambda export_dir, cfg, _settle: measure_locally(
            {
                "name": req.name,
                "solids": req.solids,
                "parts": [part.model_dump() for part in req.parts],
            },
            export_dir=export_dir,
            scale=req.scale,
            check=req.check,
            kinds=req.kinds,
            config=cfg,
            levels=req.levels,
        ),
    )


@app.post("/items")
def items(req: ItemsRequest, request: Request) -> dict:
    """Build a closure's kit: each leaf it sends as a recipe in a child of its own, then the whole.

    Behind every guard a build is, with whatever each leaf's child left running
    stopped before the next starts. The reply names the engine release this
    worker runs, which the API holds to its own before it believes any leaf's
    toolchain.
    """
    reply = _guarded(
        req.export_dir,
        req.timeout,
        request,
        lambda export_dir, cfg, settle: build_items_locally(
            {
                "name": req.name,
                "solids": [solid.model_dump() for solid in req.solids],
                "parts": [part.model_dump() for part in req.parts],
                "export_scale": req.export_scale,
            },
            export_dir=export_dir,
            check=req.check,
            kinds=req.kinds,
            config=cfg,
            settle=settle,
        ),
    )
    reply["release"] = engine_release()
    return reply
