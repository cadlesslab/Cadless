"""The solid store's work this app does after it has answered.

Keeping a version's solid waits at the store's gate and for a worker, then
measures, and none of it is anything the version waits on: the version is saved
whether its solid is kept or not. So it runs as a task, after the route that
saved the version has answered, and so does letting go of the nodes a deleted
project's versions held. The app holds every such task until it ends, since a
task nothing refers to may be collected while it is still running, and at
shutdown it cancels and awaits them. A keep still waiting at the store's gate
ends at once; one whose solid is being stored is waited for until the solid and
its version's root are both recorded, which the worker's own limits bound, since
cut short between the two it would leave a stored node that nothing holds. A
build of several parts is held part by part instead: cut short between two, it
records no root, and the parts stored so far are held for the version, so they
go when it does.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Coroutine, Iterable
from typing import Any

from cadless.solid_store import SolidRefused, SolidStore, retire_solid
from cadless.store import Store

logger = logging.getLogger(__name__)


class SolidTasks:
    """The solid store's tasks running in this app, each held until it ends.

    Per app rather than per process, since a task belongs to a loop and a
    process can build more than one app.

    ``store`` is the installation's, unscoped, and is used for :meth:`let_go`
    alone: a node is the installation's rather than anyone's, and what is asked
    of it there is to retire the nodes nothing holds or is keyed by any longer.
    """

    def __init__(self, store: Store) -> None:
        self._store = store
        self._tasks: set[asyncio.Task] = set()

    def start(self, work: Coroutine[Any, Any, object]) -> None:
        """Run ``work`` as a task of its own, held here until it ends."""
        task = asyncio.create_task(work)
        self._tasks.add(task)
        task.add_done_callback(self._forget)

    def let_go(self, keys: Iterable[str]) -> None:
        """Retire, in a task, each node of ``keys`` that nothing holds or is keyed by any longer."""
        self.start(self._let_go(list(keys)))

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

    async def _let_go(self, keys: list[str]) -> None:
        # Best effort and logged: a node left behind costs space, never a request.
        try:
            solids = SolidStore.for_settings()
        except SolidRefused as refused:
            logger.warning("no node was let go: %s", refused)
            return
        # A member is kept while the node it is a member of is there: so the
        # nodes holding others go first, and each member is free by the time it
        # is reached. What a pass still kept -- held from outside these keys --
        # is tried again for as long as a pass leaves fewer than it was given.
        # A key that raised is not tried again.
        try:
            left = await self._store.parents_first(keys)
        except Exception:
            # Only the order is lost: each is still tried, pass after pass.
            logger.warning("could not order the nodes to let go of", exc_info=True)
            left = list(dict.fromkeys(keys))
        while left:
            kept = []
            for key in left:
                try:
                    if await retire_solid(self._store, solids, key, unless_held=True):
                        logger.info("retired the node %s, which nothing needs any longer", key)
                    else:
                        kept.append(key)
                except SolidRefused as refused:
                    logger.warning("could not let go of the node %s: %s", key, refused)
                except Exception:
                    logger.warning("could not let go of the node %s", key, exc_info=True)
            if len(kept) == len(left):
                return
            left = kept

    def _forget(self, task: asyncio.Task) -> None:
        self._tasks.discard(task)
        # Read how it ended, or a failure nobody awaited would be reported only
        # as an exception never retrieved. Each task logs what it expects, so
        # what arrives here is what it did not.
        if not task.cancelled() and (failure := task.exception()) is not None:
            logger.error("a solid store task ended with an error", exc_info=failure)
