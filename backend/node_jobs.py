"""A change to a tree, answered in its request where it is quick and as a job where it is not.

A change builds what it touched and has the tree's script written again, which
for a kit of hundreds of recipes takes minutes: longer than a proxy in front of
this holds a request open. Run in the request, the edge gives up, the sender is
told the change failed, and the server goes on and writes it.

So every change runs as a job (:mod:`backend.jobs`) from its start. Its request
waits for it a short while, and a change that ends within the wait is answered
by the request exactly as it always was, and leaves no job behind. One that
does not is answered with the job's id, read from ``GET /versions/jobs/{id}``
until it settles on the body or the refusal the request would have given.

The change is the job's, not the request's: it holds its place among the
changes made at once from before it reads anything until it ends, whether or not
its request is still there to be answered.

A job holds what names its answer, not the answer: the version written, and
what only the change knows of it. The body is made when the job is read, from
the store as its reader may read it, so a body is never held here and a reader
who can no longer read the version is told so.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from backend import node_edits
from backend.jobs import STOPPED, Jobs, JobsFull
from cadless.identity import has_principal_resolver
from cadless.scoped_store import ScopedStore

#: How long, in seconds, a request waits for its change before it answers with
#: the job instead. Well under the minute a proxy commonly holds a request, with
#: the wait for a place inside it; a change of a few leaves ends long before.
ANSWER_WITHIN_SECS = 20.0

#: How many changes may be running as jobs at once, across every caller. Only
#: as many as there are places are doing anything; the rest are waiting the few
#: seconds a place is waited for.
MOST_NODE_JOBS = 16

#: How many changes this app holds at once, everybody's, running and settled. A
#: settled one holds the id of its version and what the change found, not its
#: answer: past this the oldest settled one is dropped, one already read before
#: one that was not.
MOST_NODE_JOBS_HELD = 64

#: How long a settled change stays readable: long enough for a page that lost
#: its connection while reading it to come back to the answer.
NODE_JOB_KEEP_SECS = 30 * 60.0

#: How long, in seconds, a stopping app waits for the changes still running
#: before it cancels them. A change that has begun to write its version is a few
#: writes from done; one still building or writing its script has been told to
#: stop and writes nothing. Short, with the wait for chat turns before it, to
#: fit in the time a container is commonly given to stop.
CLOSE_WAIT_SECS = 4.0

#: What a change that ran past every clock it contains is refused with.
TOOK_TOO_LONG = (
    "This change was stopped: it ran longer than a change can take here. Nothing was written."
)

# What every answer about a job carries: it changes from one read to the next,
# and it is the caller's own.
NOT_STORED = {"Cache-Control": "no-store"}


#: What a change's route answers besides its body: the job a change still being
#: made when the wait for it ended goes on as.
JOB_ANSWER: dict[int | str, dict[str, Any]] = {
    202: {
        "description": (
            "The change is still being made. Read `GET /versions/jobs/{id}` until its "
            "`state` is `done`, with the body this route answers as `result`, or "
            "`refused`, with the `status` and `detail` this route would have answered."
        ),
        "content": {"application/json": {"example": {"id": "<job id>", "state": "pending"}}},
    }
}


#: What makes a change's answer from what it wrote, by the name its route gave:
#: the same function for the request that waited and for the job read later.
Answer = Callable[[ScopedStore, node_edits.Changed], Awaitable[BaseModel]]
_ANSWERS: dict[str, Answer] = {}


def answers(name: str) -> Callable[[Answer], Answer]:
    """Register the function that makes the answer of the changes named ``name``."""

    def registered(answer: Answer) -> Answer:
        _ANSWERS[name] = answer
        return answer

    return registered


def most_jobs_of_one_caller() -> int:
    """How many changes one caller holds at once, running and settled together.

    Where callers are told apart: as many as one may have in a place, and one
    more waiting for a place. At the bound its own oldest settled one is
    dropped for a new one, and it is refused only where every one it holds is
    still running. On a build that tells no callers apart its one principal is
    everybody, and is bounded as everybody is: a burst of changes there waits
    for places as it always did, and is not refused for being one caller's.
    """
    if has_principal_resolver():
        return node_edits.most_places_of_one_caller() + 1
    return MOST_NODE_JOBS


def node_jobs(app: FastAPI) -> Jobs:
    """The changes ``app`` runs as jobs, made on first use and kept on it as
    ``app.state.node_jobs``, where whoever shuts the app down finds them to
    close. Per app because a job is a task, and a task belongs to one loop."""
    jobs = getattr(app.state, "node_jobs", None)
    if jobs is None:
        jobs = Jobs(
            max_pending=MOST_NODE_JOBS,
            max_per_owner=most_jobs_of_one_caller(),
            max_held=MOST_NODE_JOBS_HELD,
            keep_secs=NODE_JOB_KEEP_SECS,
            deadline_secs=node_edits.most_change_secs(),
        )
        app.state.node_jobs = jobs
    return jobs


async def close(jobs: Jobs) -> None:
    """Stop ``jobs`` for a stopping app: wait :data:`CLOSE_WAIT_SECS` for the
    changes still running, then cancel what is left, each of which settles as
    stopped and gives its place back."""
    try:
        await asyncio.wait_for(jobs.close(), CLOSE_WAIT_SECS)
    except TimeoutError:
        pass


def _too_many(own: bool) -> HTTPException:
    """The busy answer for a caller, where ``own``, or a machine, with no room
    for another change."""
    return HTTPException(
        status_code=503,
        detail=(
            "As many changes of yours are being made or waiting as one caller may have at "
            "once here. Nothing was changed."
            if own
            else "This machine is already making as many changes as it will at once."
        ),
        headers={"Retry-After": str(max(1, round(node_edits.EDIT_WAIT_SECS)))},
    )


async def answered_or_job(
    request: Request,
    store: ScopedStore,
    change: Callable[[], Awaitable[node_edits.Changed]],
    name: str,
) -> dict[str, Any] | JSONResponse:
    """Make ``change`` in a place among the changes made at once, and answer for it.

    Returns the answer registered as ``name`` for what ``change`` wrote, as the
    JSON its route answers with, where it ended within
    :data:`ANSWER_WITHIN_SECS`; and raises what it raised. Past the wait it
    returns a 202 naming the job, which goes on to the same body or the same
    refusal.

    ``change`` runs in a task of the job's own, so a request cancelled while it
    waits -- its sender gone -- stops the waiting and nothing else. At the
    job's deadline, the longest its clocks allow, a change that has not begun
    to write its version is stopped and refused with :data:`TOOK_TOO_LONG`,
    having written nothing; one that has begun is left to finish, which is a
    few writes. Once the app is closing it stops waiting for a place, and
    writes nothing it has not begun to write.

    Raises a 503 that says when to ask again where the caller, or the machine,
    is running as many changes as it may, or no place came free: nothing was
    read or built.
    """
    jobs = node_jobs(request.app)
    owner = store.principal.key
    ended = asyncio.Event()
    outcome: dict[str, Any] = {}

    async def work(deadline: float, closing: asyncio.Event) -> dict[str, Any]:
        state = node_edits.Making(closing)
        node_edits.making.set(state)

        async def made() -> node_edits.Changed:
            async with node_edits.edit_place(owner, closing=closing):
                return await change()

        # A task of its own, so that its deadline can be looked at from outside
        # it: stopping it is safe only while it has written nothing.
        making = asyncio.ensure_future(made())
        try:
            with node_edits.answered():
                left = max(0.0, deadline - asyncio.get_running_loop().time())
                await asyncio.wait({making}, timeout=left)
                if not making.done() and not state.writing:
                    making.cancel()
                    await asyncio.wait({making})
                    if making.cancelled():
                        raise HTTPException(status_code=504, detail=TOOK_TOO_LONG)
                changed = await making
            outcome["changed"] = changed
            return {
                "answer": name,
                "version_id": changed.version.id,
                "solids": changed.solids,
                "assembly_findings": changed.assembly_findings,
                "script_kept": changed.script_kept,
            }
        except asyncio.CancelledError:
            # The job itself was cancelled, as a closing app's are once it has
            # waited: the change goes with it, wherever it stands.
            making.cancel()
            raise
        except Exception as raised:
            outcome["raised"] = raised
            raise
        finally:
            ended.set()

    try:
        job_id = jobs.start(owner, work)
    except JobsFull:
        own = has_principal_resolver() and jobs.running(owner) >= most_jobs_of_one_caller()
        raise _too_many(own) from None
    try:
        await asyncio.wait_for(ended.wait(), ANSWER_WITHIN_SECS)
    except TimeoutError:
        return JSONResponse(
            status_code=202, content={"id": job_id, "state": "pending"}, headers=NOT_STORED
        )
    # Answered here, so nothing of it is left to read.
    jobs.forget(owner, job_id)
    if "changed" in outcome:
        return (await _ANSWERS[name](store, outcome["changed"])).model_dump(mode="json")
    if "raised" in outcome:
        raise outcome["raised"]
    # Ended with neither: its task was cancelled, as a closing app's are.
    raise HTTPException(status_code=503, detail=STOPPED)


async def read_job(request: Request, store: ScopedStore, job_id: str) -> dict[str, Any]:
    """What the change ``job_id`` has come to, for the caller that started it.

    The body of one that is done is made here, from the version it wrote as
    ``store`` reads it now: a reader who may no longer read that version gets
    the 404 its own route would give.

    Raises the one 404 for an id never issued, one dropped after it settled and
    one somebody else started, so it cannot be used to learn whose changes exist.
    """
    view = node_jobs(request.app).read(store.principal.key, job_id)
    if view is None:
        raise HTTPException(
            status_code=404,
            detail=(
                "There is no change by that id here. A finished one is kept for a while, "
                "not for good, and none across a restart of this machine: for a change a "
                "restart may have cut off, look at the project's versions."
            ),
            headers=NOT_STORED,
        )
    if view["state"] != "done":
        return view
    held = view["result"]
    with node_edits.answered():
        version, tree = await node_edits.read_tree(store, held["version_id"])
    changed = node_edits.Changed(
        version, tree, held["solids"], held["assembly_findings"], held["script_kept"]
    )
    body = await _ANSWERS[held["answer"]](store, changed)
    return {**view, "result": body.model_dump(mode="json")}
