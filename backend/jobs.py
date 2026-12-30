"""Work a route answers for at once and finishes later.

Some of what this app does takes longer than any proxy in front of it will hold a
request open: an import rebuilds every step of a package, for minutes. Run in
the request, the edge gives up and the sender is told it failed while the server
goes on and finishes it. So such a route makes the refusals it can make quickly,
starts the rest as a job, and answers with the job's id; the sender reads the
job until it settles.

A job is the caller's, not the installation's. It is filed under the key of the
principal that started it, and read only by that key: anything else, an id that
was never issued or one already dropped, gets the same answer, so the answer
says nothing about whose jobs exist. A build with no principal resolver has one
principal for every caller, so there the id is the whole of the protection —
which is why it is long and random rather than counted.

Per app rather than per process, since a task belongs to a loop and a process
can build more than one app.
"""

from __future__ import annotations

import asyncio
import logging
import math
import secrets
import time
from collections.abc import Callable, Coroutine
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any, Literal

from fastapi import HTTPException

logger = logging.getLogger(__name__)

#: What a job is: still running, finished with an answer, or refused with one.
State = Literal["pending", "done", "refused"]

#: What a job's reader is told when it failed in a way nobody described. The
#: app's handler of unexpected errors answers a request with the same sentence.
UNEXPECTED_FAILURE = "this machine failed on that request"

#: What a job's reader is told when its work was cancelled before it answered.
STOPPED = "this machine stopped that request, which may not have finished"

# Work handed to :meth:`Jobs.start`: called with the job's deadline, as a time on
# the running loop's clock, and the registry's closing signal, set once the app
# is shutting down; answering what the synchronous route would have. Work that
# waits must stop waiting once the signal is set: shutting down waits for it.
Work = Callable[[float, asyncio.Event], Coroutine[Any, Any, dict[str, Any]]]


class JobsFull(RuntimeError):
    """As many jobs are held as the registry will hold; none was started."""


@dataclass
class _Job:
    owner: str
    state: State = "pending"
    result: dict[str, Any] | None = None
    refusal: dict[str, Any] | None = None
    settled_at: float | None = None
    #: Whether its owner has read it since it settled: such a job is the first
    #: dropped to make room, since its answer has already been given.
    read_settled: bool = False
    task: asyncio.Task | None = None
    #: What says how far the work has come while it runs, where it says.
    progress: Callable[[], dict[str, Any]] | None = None


class Jobs:
    """The jobs one kind of route has started in this app, each held until a
    while after it settles.

    Three bounds. ``max_pending`` bounds the jobs still running, across every
    owner: those are what cost something to hold. ``max_per_owner`` bounds what
    one owner holds, running and settled together, so that no caller can fill
    the registry for everyone else: an owner at its bound has its own oldest
    settled job dropped to make room, and is refused only when every job it
    holds is still running. ``max_held`` bounds every job held, and past it the
    oldest settled job of anyone's is dropped. Either drop takes a job whose
    answer was already read before one whose answer was not.

    ``keep_secs`` is how long a settled job stays readable. ``deadline_secs`` is
    the deadline each job is handed, counted from its start; what is safe to cut
    at it is the work's to know, so the work is told the deadline rather than
    cancelled at it.
    """

    def __init__(
        self,
        *,
        max_pending: int,
        max_per_owner: int,
        max_held: int,
        keep_secs: float,
        deadline_secs: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        # Past this, a registry holding only running jobs would have nothing to
        # drop for a new one, and room would be promised that is not there.
        if max_held <= max_pending:
            raise ValueError("max_held must be larger than max_pending")
        self._max_pending = max_pending
        self._max_per_owner = max_per_owner
        self._max_held = max_held
        self._keep_secs = keep_secs
        self._deadline_secs = deadline_secs
        self._clock = clock
        self._jobs: dict[str, _Job] = {}
        self._closing = asyncio.Event()

    def has_room(self, owner: str) -> bool:
        """Whether :meth:`start` would take a job of ``owner``'s now.

        For a route to ask before it spends anything on a request — reading a
        body, checking a package — that would then be refused for want of room.
        """
        self._drop_expired()
        if self._closing.is_set():
            return False
        pending = [job for job in self._jobs.values() if job.state == "pending"]
        if len(pending) >= self._max_pending:
            return False
        if sum(job.owner == owner for job in pending) >= self._max_per_owner:
            return False
        return True

    def start(
        self, owner: str, work: Work, *, progress: Callable[[], dict[str, Any]] | None = None
    ) -> str:
        """Start ``work`` as a job filed under ``owner``, and return its id.

        Raises :class:`JobsFull`, calling nothing, when there is no room for it.
        ``work`` is called here, after that check, so a refused job leaves no
        coroutine behind that was never awaited. ``progress``, given, is called
        each time the job is read while it runs, and what it returns is told
        as the job's ``progress``.
        """
        if not self.has_room(owner):
            raise JobsFull("as many jobs are running here as this machine will run at once")
        self._make_room(owner)
        job_id = secrets.token_urlsafe(32)
        job = _Job(owner=owner, progress=progress)
        deadline = asyncio.get_running_loop().time() + self._deadline_secs
        self._jobs[job_id] = job
        job.task = asyncio.create_task(self._run(job, work(deadline, self._closing)))
        return job_id

    def read(self, owner: str, job_id: str) -> dict[str, Any] | None:
        """What job ``job_id`` has come to, or ``None`` when ``owner`` has no such job.

        ``None`` covers an id never issued, one dropped after it settled and one
        started by somebody else alike: a caller cannot tell them apart.
        """
        self._drop_expired()
        job = self._jobs.get(job_id)
        if job is None or job.owner != owner:
            return None
        if job.state != "pending":
            job.read_settled = True
        view: dict[str, Any] = {"id": job_id, "state": job.state}
        if job.state == "done":
            view["result"] = job.result
        elif job.state == "refused":
            view.update(job.refusal or {})
        elif job.progress is not None:
            view["progress"] = job.progress()
        return view

    def running(self, owner: str) -> int:
        """How many of ``owner``'s jobs are still running."""
        return sum(job.owner == owner and job.state == "pending" for job in self._jobs.values())

    def forget(self, owner: str, job_id: str) -> None:
        """Drop ``owner``'s settled job ``job_id``, whose answer was given some
        other way: nothing is held for it. One still running is left to run."""
        job = self._jobs.get(job_id)
        if job is not None and job.owner == owner and job.state != "pending":
            del self._jobs[job_id]

    @property
    def deadline_secs(self) -> float:
        """How long after its start each job is told to give up waiting."""
        return self._deadline_secs

    @property
    def closing(self) -> asyncio.Event:
        """The closing signal each job is handed, for work of the same kind run
        outside a job to give up its waiting at the same moment."""
        return self._closing

    def begin_closing(self) -> None:
        """Set the closing signal: work still waiting stops waiting, and nothing
        more starts. For a shutdown with other things to wait for first, so that
        no job takes its turn and starts work while those are waited for."""
        self._closing.set()

    async def close(self) -> None:
        """Tell every job still running to stop, wait until each has ended, and
        start nothing more.

        Told through the closing signal the work is handed, not by cancelling
        it: work that can only stop cleanly at points of its own — an import,
        which may give up waiting for its turn but not a write it has begun —
        stops there and settles on an answer, where a cancellation would leave
        the job with none.
        """
        self.begin_closing()
        running = [job.task for job in self._jobs.values() if job.task and not job.task.done()]
        await asyncio.gather(*running, return_exceptions=True)

    async def _run(self, job: _Job, work: Coroutine[Any, Any, dict[str, Any]]) -> None:
        """Run the work and keep what it ended with as the job's answer.

        Settled on every way out, a cancellation included: a job left pending is
        never dropped, and it keeps its owner's place for good.
        """
        try:
            job.result = await work
            job.state = "done"
        except HTTPException as exc:
            # The refusal the synchronous route would have answered with, kept
            # whole: its status says which kind of no it is, and a busy answer
            # still says when asking again may work.
            refusal: dict[str, Any] = {"status": exc.status_code, "detail": exc.detail}
            retry_after = _retry_after_secs((exc.headers or {}).get("Retry-After"))
            if retry_after is not None:
                refusal["retry_after"] = retry_after
            job.refusal = refusal
            job.state = "refused"
        except asyncio.CancelledError:
            # Settled before the cancellation goes on its way, so the reader is
            # told the work ended rather than left waiting on it.
            job.refusal = {"status": 503, "detail": STOPPED}
            job.state = "refused"
            raise
        except Exception:
            # Its text was written for us rather than for whoever reads the job,
            # and may name paths on this machine: it goes to the log, and the
            # reader is told only that it failed here.
            logger.exception("a job failed with an error nobody described")
            job.refusal = {"status": 500, "detail": UNEXPECTED_FAILURE}
            job.state = "refused"
        finally:
            if job.state == "pending":
                # Anything else that ends the work without an answer.
                job.refusal = {"status": 500, "detail": UNEXPECTED_FAILURE}
                job.state = "refused"
            job.settled_at = self._clock()

    def _drop_expired(self) -> None:
        """Forget every job that settled at least ``keep_secs`` ago."""
        now = self._clock()
        expired = [
            job_id
            for job_id, job in self._jobs.items()
            if job.settled_at is not None and now - job.settled_at >= self._keep_secs
        ]
        for job_id in expired:
            del self._jobs[job_id]

    def _make_room(self, owner: str) -> None:
        """Drop settled jobs until ``owner`` and the registry each have room for
        one more. :meth:`has_room` has made sure there is a settled job of the
        owner's to drop, and ``max_held`` above ``max_pending`` that there is one
        of somebody's."""
        mine = [job_id for job_id, job in self._jobs.items() if job.owner == owner]
        if len(mine) >= self._max_per_owner:
            self._drop_one_settled(mine)
        if len(self._jobs) >= self._max_held:
            self._drop_one_settled(list(self._jobs))

    def _drop_one_settled(self, among: list[str]) -> None:
        """Forget the settled job among ``among`` to drop first: one already read
        before one not, and the one settled earliest within each."""
        settled = [job_id for job_id in among if self._jobs[job_id].settled_at is not None]
        if settled:
            first = min(
                settled,
                key=lambda job_id: (
                    not self._jobs[job_id].read_settled,
                    self._jobs[job_id].settled_at,
                ),
            )
            del self._jobs[first]


def _retry_after_secs(value: str | None) -> int | None:
    """The seconds a ``Retry-After`` says to wait, or ``None`` when it says nothing
    this can read.

    HTTP allows a date as well as a number of seconds; a date is counted from
    now, and one already past is no wait at all. Never raises: a header that
    cannot be read costs the reader the hint, not the job its answer.
    """
    if value is None:
        return None
    value = value.strip()
    if value.isascii() and value.isdigit():
        return int(value)
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        return None
    return max(0, math.ceil((when - datetime.now(UTC)).total_seconds()))
