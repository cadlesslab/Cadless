"""A change to a tree, answered in its request where it is quick and as a job where it is not.

A change builds what it touched and has the tree's script written again, which
for a kit of hundreds of recipes takes minutes: longer than a proxy in front of
this holds a request open. Run in the request, the edge gives up, the sender is
told the change failed, and the server goes on and writes it.

So every change runs as a job (:mod:`backend.jobs`) from its start. Its request
waits for it a short while, and a change that ends within the wait is answered
by the request exactly as it always was. One that does not is answered with the
job's id, read from ``GET /versions/jobs/{id}`` until it settles on the body or
the refusal the request would have given.

The change is the job's, not the request's: it holds its place among the
changes made at once from before it reads anything until it ends, whether or not
its request is still there to be answered.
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
from cadless.scoped_store import ScopedStore

#: How long, in seconds, a request waits for its change before it answers with
#: the job instead. Well under the minute a proxy commonly holds a request, with
#: the wait for a place inside it; a change of a few leaves ends long before.
ANSWER_WITHIN_SECS = 20.0

#: How many changes may be running as jobs at once, across every caller. Only
#: as many as there are places are doing anything; the rest are waiting the few
#: seconds a place is waited for.
MOST_NODE_JOBS = 16

#: How many changes one caller holds at once, running and settled together: at
#: the bound its own oldest settled one is dropped for a new one, and it is
#: refused only where every one it holds is still running.
MOST_NODE_JOBS_PER_CALLER = 4

#: How many changes this app holds at once, everybody's, running and settled. A
#: settled one holds its answer, a version and its tree: past this the oldest
#: settled one is dropped, one already read before one that was not.
MOST_NODE_JOBS_HELD = 64

#: How long a settled change stays readable: long enough for a page that lost
#: its connection while reading it to come back to the answer.
NODE_JOB_KEEP_SECS = 30 * 60.0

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


def node_jobs(app: FastAPI) -> Jobs:
    """The changes ``app`` runs as jobs, made on first use and kept on it as
    ``app.state.node_jobs``, where whoever shuts the app down finds them to
    close. Per app because a job is a task, and a task belongs to one loop."""
    jobs = getattr(app.state, "node_jobs", None)
    if jobs is None:
        jobs = Jobs(
            max_pending=MOST_NODE_JOBS,
            max_per_owner=MOST_NODE_JOBS_PER_CALLER,
            max_held=MOST_NODE_JOBS_HELD,
            keep_secs=NODE_JOB_KEEP_SECS,
            # A change is held to its build's and its script's own clocks, and
            # is told no other deadline.
            deadline_secs=0.0,
        )
        app.state.node_jobs = jobs
    return jobs


def _too_many() -> HTTPException:
    """The busy answer for a caller, or a machine, with no room for another change."""
    return HTTPException(
        status_code=503,
        detail="This machine is already making as many changes as it will at once.",
        headers={"Retry-After": str(max(1, round(node_edits.EDIT_WAIT_SECS)))},
    )


async def answered_or_job(
    request: Request, store: ScopedStore, change: Callable[[], Awaitable[BaseModel]]
) -> dict[str, Any] | JSONResponse:
    """Make ``change`` in a place among the changes made at once, and answer for it.

    Returns what ``change`` returned, as the JSON its route answers with, where
    it ended within :data:`ANSWER_WITHIN_SECS`; and raises what it raised. Past
    the wait it returns a 202 naming the job, which goes on to the same body or
    the same refusal.

    ``change`` runs in a task of the job's own, so a request cancelled while it
    waits -- its sender gone -- stops the waiting and nothing else.

    Raises a 503 that says when to ask again where the caller, or the machine,
    is running as many changes as it may, or no place came free: nothing was
    read or built.
    """
    jobs = node_jobs(request.app)
    owner = store.principal.key
    ended = asyncio.Event()
    outcome: dict[str, Any] = {}

    async def work(_deadline: float, _closing: asyncio.Event) -> dict[str, Any]:
        try:
            with node_edits.answered():
                async with node_edits.edit_place():
                    made = await change()
            outcome["body"] = made.model_dump(mode="json")
            return outcome["body"]
        except Exception as raised:
            outcome["raised"] = raised
            raise
        finally:
            ended.set()

    try:
        job_id = jobs.start(owner, work)
    except JobsFull:
        raise _too_many() from None
    try:
        await asyncio.wait_for(ended.wait(), ANSWER_WITHIN_SECS)
    except TimeoutError:
        return JSONResponse(
            status_code=202, content={"id": job_id, "state": "pending"}, headers=NOT_STORED
        )
    # Answered here, so the job's copy of the answer is the first dropped.
    jobs.read(owner, job_id)
    if "body" in outcome:
        return outcome["body"]
    if "raised" in outcome:
        raise outcome["raised"]
    # Ended with neither: its task was cancelled, as a closing app's are.
    raise HTTPException(status_code=503, detail=STOPPED)


def read_job(request: Request, owner: str, job_id: str) -> dict[str, Any]:
    """What the change ``job_id`` has come to, for the caller that started it.

    Raises the one 404 for an id never issued, one dropped after it settled and
    one somebody else started, so it cannot be used to learn whose changes exist.
    """
    view = node_jobs(request.app).read(owner, job_id)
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
    return view
