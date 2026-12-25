"""Waiting for the import gate: one turn at a time at writing the catalog.

The gate itself (``app.state.import_gate``) is made where the app is built, and
every import, a catalog removal among the writers, takes it. What is here is
how a writer waits for it: never past a deadline, and never past the app
beginning to shut down, so a gate held for long turns callers away as busy
instead of holding each of them, and what they hold, for as long as it lasts.
Its own module because more than one optional router waits on the gate, and
neither may need the other to be installed.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager

from fastapi import HTTPException

#: How long, in seconds, a caller turned away as busy is told to wait before
#: asking again, where it has no better figure of its own.
RETRY_AFTER_SECS = 5


@asynccontextmanager
async def turn(
    gate: asyncio.Lock,
    deadline: float | None,
    closing: asyncio.Event | None,
    *,
    what: str,
    headers: Mapping[str, str],
) -> AsyncIterator[None]:
    """Hold ``gate``, waiting for it no later than ``deadline`` (a time on the
    running loop's clock) and only until ``closing`` is set, where either is
    given.

    A wait cut short refuses the work, ``what``, as busy (503, with
    ``headers``): nothing was written, and the gate being held this long, or
    the app shutting down, is the machine's state, not the caller's fault.
    ``closing`` is read again once the gate is held, since the gate may have
    come free in the same moment it was set.
    """
    try:
        async with asyncio.timeout_at(deadline):
            taken = await _acquired(gate, closing)
    except TimeoutError:
        raise _not_started(
            f"This {what} waited too long for its turn and was not started.", headers
        ) from None
    if not taken:
        raise _not_started(
            f"This machine is shutting down, so this {what} was not started.", headers
        )
    if closing is not None and closing.is_set():
        gate.release()
        raise _not_started(
            f"This machine is shutting down, so this {what} was not started.", headers
        )
    try:
        yield
    finally:
        gate.release()


async def _acquired(gate: asyncio.Lock, closing: asyncio.Event | None) -> bool:
    """Take ``gate``, or give up waiting for it once ``closing`` is set; say which.

    An acquire still waiting when this gives up is cancelled, and an
    `asyncio.Lock` given a cancelled waiter's turn passes it on, so nothing is
    left holding the gate.
    """
    if closing is None:
        await gate.acquire()
        return True
    acquiring = asyncio.ensure_future(gate.acquire())
    stopping = asyncio.ensure_future(closing.wait())
    try:
        await asyncio.wait({acquiring, stopping}, return_when=asyncio.FIRST_COMPLETED)
    except BaseException:
        # Cut short from outside — the deadline — perhaps just as the gate was
        # handed over: then it is held here, and given back.
        stopping.cancel()
        if acquiring.done() and not acquiring.cancelled():
            gate.release()
        else:
            acquiring.cancel()
        raise
    stopping.cancel()
    if acquiring.done():
        return True
    acquiring.cancel()
    return False


def _not_started(why: str, headers: Mapping[str, str]) -> HTTPException:
    """The busy answer for work that never got its turn."""
    return HTTPException(
        status_code=503,
        detail=f"{why} Nothing was written; send it again.",
        headers=dict(headers),
    )
