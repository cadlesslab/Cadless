"""The directories the routes build a version in, under the artifacts directory.

Each is made through ``_staging`` held, held open where it is made, handed on
under a name that reaches the directory held whatever its path leads to since,
and removed through ``_staging`` as held. On a host with no such name the
directory is handed on under its path as made.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
import functools
import logging
import os
import threading
import uuid
from collections.abc import Callable, Coroutine, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from cadless.held_files import forget, held_dir, name_of
from cadless.staging import remove_held_run

logger = logging.getLogger(__name__)

#: Under the artifacts directory, where a run's directory is made: beside the
#: versions' own, so what is set apart from a run beside it, and filed, is on
#: the same file system.
STAGING = "_staging"

_DIRECTORY = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


def hold_staging(artifacts_dir: str | Path) -> tuple[int, Path]:
    """``_staging`` made where it is not there and held open, and its path; the caller closes it.

    The artifacts directory is resolved once, as an operator may keep it behind a
    link of their own, and every directory above it is the operator's; nothing
    below it is followed. Raises ``OSError`` where
    ``_staging`` cannot be made or held -- a link stands in its place.
    """
    root = Path(os.path.realpath(artifacts_dir))
    root.mkdir(parents=True, exist_ok=True)
    with held_dir(root) as top:
        try:
            os.mkdir(STAGING, dir_fd=top)
        except FileExistsError:
            pass
        return os.open(STAGING, _DIRECTORY, dir_fd=top), root / STAGING


@contextmanager
def held_name(parent: int, name: str, made_at: Path) -> Iterator[Path]:
    """The directory ``name`` in the one ``parent`` is open on, held, under a name that reaches it.

    ``made_at`` is its path as made, handed on where the host has no such name.
    Closed when the block ends; nothing is removed.
    """
    held = os.open(name, _DIRECTORY, dir_fd=parent)
    try:
        named = name_of(held)
        yield Path(named) if named is not None else made_at
    finally:
        forget(held)
        os.close(held)


# The threads :func:`in_thread` runs. Its own, so a thread's end can be waited
# on; sized well past one, since a build holds one for its whole clock and the
# short steps of other runs queue behind those.
_THREADS = concurrent.futures.ThreadPoolExecutor(max_workers=40, thread_name_prefix="run")
_CURRENT: contextvars.ContextVar[HeldRun | None] = contextvars.ContextVar("run", default=None)
_RUNS: dict[Path, HeldRun] = {}
_RUNS_LOCK = threading.Lock()


def staging_of(directory: Path, artifacts_dir: str | Path) -> tuple[int, Path]:
    """``_staging`` held, and its path as made, for a directory in a run: the
    one that run was made in where ``directory`` is in an open :class:`HeldRun`,
    else as :func:`hold_staging` holds it. The caller closes it.

    The run's own, because ``_staging`` may have been swapped for a link since
    the run was made; held again by path, it would be refused, and what is set
    apart there would be lost with the run.
    """
    with _RUNS_LOCK:
        runs = list(_RUNS.items())
    for path, run in runs:
        if directory == path or path in directory.parents:
            with run._lock:
                if not run._closed:
                    return os.dup(run._parent), run._staging
    return hold_staging(artifacts_dir)


class HeldRun:
    """A new directory under ``_staging`` to build a version in, held until :meth:`close`.

    ``path`` reaches the directory held. :meth:`close` removes it, through
    ``_staging`` as held, so a link put in place of either leads the removal
    nowhere. Called more than once, from whichever thread, it removes it once.
    """

    def __init__(self, artifacts_dir: str | Path) -> None:
        self._parent, staging = hold_staging(artifacts_dir)
        self._name = uuid.uuid4().hex
        try:
            os.mkdir(self._name, dir_fd=self._parent)
            self._held = os.open(self._name, _DIRECTORY, dir_fd=self._parent)
        except BaseException:
            os.close(self._parent)
            raise
        named = name_of(self._held)
        self.path = Path(named) if named is not None else staging / self._name
        self._staging = staging
        self._lock = threading.Lock()
        self._closed = False
        self._users = 0
        self._idle_closes = False
        with _RUNS_LOCK:
            _RUNS[self.path] = self

    def use(self) -> bool:
        """Count a thread in, unless the run is already closed."""
        with self._lock:
            if self._closed:
                return False
            self._users += 1
            return True

    def release(self) -> None:
        """Count a thread out; the last one out after :meth:`close_when_idle` closes."""
        with self._lock:
            self._users -= 1
            last = self._idle_closes and self._users == 0
        if last:
            self.close()

    def close_when_idle(self) -> None:
        """Close now where no thread is in, else once the last one is out."""
        with self._lock:
            self._idle_closes = True
            idle = self._users == 0
        if idle:
            self.close()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        with _RUNS_LOCK:
            _RUNS.pop(self.path, None)
        forget(self._held)
        os.close(self._held)
        try:
            remove_held_run(self._parent, self._name)
        finally:
            os.close(self._parent)


@contextmanager
def made_run(artifacts_dir: str | Path) -> Iterator[Path]:
    """A :class:`HeldRun`'s path for the length of a ``with`` block. Raises ``OSError`` where it cannot be made.

    Closed when the block ends and no thread :func:`in_thread` started in it is
    still running. A handler cancelled mid-build leaves its thread running, still
    naming the run by its descriptor's number; closed under it, that number would
    go to the next run made, and the thread would write and remove in that one.
    """
    run = HeldRun(artifacts_dir)
    try:
        with working_in(run):
            yield run.path
    finally:
        run.close_when_idle()


@contextmanager
def working_in(run: HeldRun) -> Iterator[None]:
    """Count each :func:`in_thread` started in the block as working in ``run``."""
    token = _CURRENT.set(run)
    try:
        yield
    finally:
        _CURRENT.reset(token)


def hand_over[T](
    run: HeldRun | None, work: Coroutine[Any, Any, T], loop: asyncio.AbstractEventLoop
) -> concurrent.futures.Future[T] | None:
    """``work`` handed to ``loop`` from another thread, working in ``run``; ``None``,
    with ``work`` dropped, where ``run`` is closed.

    The run is counted in from the handover until ``work`` is done, not from when
    it first starts a thread: work still queued, or waiting on a lock, would
    otherwise find the run closed under it and name whatever run took its number.
    Set inside the coroutine, since one handed to the loop runs in the loop's
    context, not the one that handed it over.
    """
    if run is None:
        return asyncio.run_coroutine_threadsafe(work, loop)
    if not run.use():
        work.close()
        return None

    async def working() -> T:
        with working_in(run):
            return await work

    try:
        future = asyncio.run_coroutine_threadsafe(working(), loop)
    except BaseException:
        run.release()
        raise
    future.add_done_callback(lambda _: run.release())
    return future


async def in_thread[T](fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
    """``fn(*args, **kwargs)`` in a thread, holding the run a :func:`made_run` block
    is in open until the thread ends, or until it is cancelled before it starts.

    Its own pool rather than the loop's: only a ``concurrent.futures`` future says
    when the thread itself is done, and the loop's hands back one that is done the
    moment its caller is cancelled.
    """
    run = _CURRENT.get()
    call = functools.partial(contextvars.copy_context().run, fn, *args, **kwargs)
    if run is None:
        return await asyncio.wrap_future(_THREADS.submit(call))
    if not run.use():
        # Its name may be another run's by now.
        raise OSError("the run this work was in is closed")
    try:
        future = _THREADS.submit(call)
    except BaseException:
        run.release()
        raise
    future.add_done_callback(lambda _: run.release())
    return await asyncio.wrap_future(future)
