"""The solid store's work this app does after it has answered.

Keeping a version's solid waits at the store's gate and for a worker, then
measures, and none of it is anything the version waits on: the version is saved
whether its solid is kept or not. So it runs as a task, after the route that
saved the version has answered. The app holds every such task until it ends,
since a task nothing refers to may be collected while it is still running, and
at shutdown it cancels and awaits them: what the store does is cancel-safe, and
none of it is worth holding a stopping process open for.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Coroutine
from typing import Any

logger = logging.getLogger(__name__)


class SolidTasks:
    """The solid store's tasks running in this app, each held until it ends.

    Per app rather than per process, since a task belongs to a loop and a
    process can build more than one app.
    """

    def __init__(self) -> None:
        self._tasks: set[asyncio.Task] = set()

    def start(self, work: Coroutine[Any, Any, object]) -> None:
        """Run ``work`` as a task of its own, held here until it ends."""
        task = asyncio.create_task(work)
        self._tasks.add(task)
        task.add_done_callback(self._forget)

    async def drain(self) -> None:
        """Wait until no task runs, those started while waiting included."""
        while self._tasks:
            await asyncio.wait(set(self._tasks))

    async def close(self) -> None:
        """Cancel every task, and wait until each has ended."""
        while self._tasks:
            running = set(self._tasks)
            for task in running:
                task.cancel()
            await asyncio.wait(running)

    def _forget(self, task: asyncio.Task) -> None:
        self._tasks.discard(task)
        # Read how it ended, or a failure nobody awaited would be reported only
        # as an exception never retrieved. Each task logs what it expects, so
        # what arrives here is what it did not.
        if not task.cancelled() and (failure := task.exception()) is not None:
            logger.error("a solid store task ended with an error", exc_info=failure)
