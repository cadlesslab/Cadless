"""Stopping every process a build started, wherever it went.

A build's clock stops the process started for it, but that process can start
others, and one that detaches -- a new session, a double fork -- leaves its
process group and is reparented away from its parent. Here the process that
calls :func:`take_charge` is made a child subreaper, so whatever a build leaves
orphaned is reparented to it and stays among its descendants however it
detaches. After the build every descendant that was not there before it started
is killed. So long as that process runs one build at a time, that is everything
the build started.

Rejected: killing the build's process group, which a detached process leaves;
and killing every process in the container, which outside a container is every
process the user owns. A control group or a process namespace per build would
also hold, but each needs a privilege this cannot count on.
"""

from __future__ import annotations

import ctypes
import errno
import os
import select
import signal
import time

#: ``PR_SET_DUMPABLE`` and ``PR_SET_CHILD_SUBREAPER`` from ``<linux/prctl.h>``.
_PR_SET_DUMPABLE = 4
_PR_SET_CHILD_SUBREAPER = 36

#: How long, in seconds, what a build started is given to be gone once it is
#: first killed. A killed process takes a moment to end -- one holding a large
#: kernel model longer -- and one still there after this is one that cannot be
#: stopped.
GRACE = 10.0


class StoppedShort(RuntimeError):
    """Something a build started could not be stopped."""


def take_charge() -> None:
    """Hold whatever a build starts: reparented here when orphaned, and unable to trace this.

    A build runs as this process's own user, and where the host lets a process
    trace another of the same user it could reach into this one's memory and
    make the kill below do nothing; refusing to be traced closes that whatever
    the host allows. Raises ``OSError`` where the kernel refuses either, or where
    there is no such call.
    """
    try:
        prctl = ctypes.CDLL(None, use_errno=True).prctl
    except (AttributeError, OSError):
        # Not Linux: the call is not there at all. Raised as the refusal it
        # amounts to, so a caller can refuse builds rather than fail each one.
        raise OSError(errno.ENOSYS, "this host has no prctl to hold what a build starts") from None
    for option, value, what in (
        (_PR_SET_CHILD_SUBREAPER, 1, "become a child subreaper"),
        (_PR_SET_DUMPABLE, 0, "refuse being traced"),
    ):
        if prctl(option, value, 0, 0, 0) != 0:
            code = ctypes.get_errno()
            raise OSError(code, f"could not {what}: {os.strerror(code)}")


def _stat(pid: int) -> tuple[int, int] | None:
    """A process's parent and its start time, or ``None`` where it is gone."""
    try:
        with open(f"/proc/{pid}/stat", "rb") as fh:
            raw = fh.read()
    except (FileNotFoundError, ProcessLookupError):
        return None
    # The name in parentheses may hold anything, spaces and parentheses included,
    # so the fields are read from after its last closing parenthesis.
    fields = raw[raw.rfind(b")") + 2 :].split()
    return int(fields[1]), int(fields[19])


def _descendants(root: int) -> dict[int, tuple[int, int]]:
    """Every descendant of ``root`` now, as pid to what :func:`_stat` read of it."""
    children: dict[int, list[int]] = {}
    table: dict[int, tuple[int, int]] = {}
    for entry in os.listdir("/proc"):
        if entry.isdigit():
            stat = _stat(int(entry))
            if stat is not None:
                children.setdefault(stat[0], []).append(int(entry))
                table[int(entry)] = stat
    found: dict[int, tuple[int, int]] = {}
    waiting = list(children.get(root, ()))
    while waiting:
        pid = waiting.pop()
        found[pid] = table[pid]
        waiting.extend(children.get(pid, ()))
    return found


def running() -> frozenset[tuple[int, int]]:
    """This process's descendants as they are now, each as its pid and start time.

    The start time goes with the pid so that a pid reused by a later process is
    not taken for the one that held it.
    """
    return frozenset((pid, stat[1]) for pid, stat in _descendants(os.getpid()).items())


def _kill(pid: int, start: int) -> int | None:
    """Kill one process found among those a build started, and return a handle on it.

    ``None`` where it is gone, or where its pid is now another process's.
    """
    try:
        handle = os.pidfd_open(pid)
    except ProcessLookupError:
        return None
    try:
        # Checked once the handle is held: the handle names one process for as
        # long as it is open, so a pid taken by another since it was listed is
        # found out here and left alone.
        now = _stat(pid)
        if now is not None and now[1] == start:
            signal.pidfd_send_signal(handle, signal.SIGKILL)
            return handle
    except ProcessLookupError:
        pass  # it ended while it was being looked at
    except BaseException:
        os.close(handle)
        raise
    os.close(handle)
    return None


def _wait_for(handles: list[int], deadline: float) -> None:
    """Wait until every process behind ``handles`` has ended, or the deadline has passed."""
    poller = select.poll()
    for handle in handles:
        poller.register(handle, select.POLLIN)
    left = len(handles)
    while left:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        for handle, _ in poller.poll(remaining * 1000):
            poller.unregister(handle)
            left -= 1


def _ended(handle: int) -> bool:
    """Whether every thread of the process behind ``handle`` has ended."""
    poller = select.poll()
    poller.register(handle, select.POLLIN)
    return bool(poller.poll(0))


def _reap(pid: int, start: int) -> None:
    """Collect one of this process's own children among those killed, once it has ended.

    Not waited for: one that has not ended yet is found again on the next pass,
    so a process the kernel cannot end holds nothing here past the deadline.
    """
    now = _stat(pid)
    if now != (os.getpid(), start):
        return
    try:
        os.waitpid(pid, os.WNOHANG)
    except ChildProcessError:
        return  # already collected


def stop_all_since(before: frozenset[tuple[int, int]]) -> None:
    """Kill and collect every descendant of this process that is not in ``before``.

    Every one is sent the kill, whatever its state: a process whose first thread
    has ended is listed as ended while its other threads run on, and the kill
    ends them all. Whether one has ended is read from its handle, which answers
    only once every thread has. This process's own children are collected so
    they stop being listed; one whose parent is older than the build is that
    parent's to collect. It returns once a look finds every process the build
    started already ended, and none of them this process's to collect: nothing
    ended can start another.

    Raises :class:`StoppedShort` where some were still running once the grace
    period had passed.
    """
    me = os.getpid()
    deadline = time.monotonic() + GRACE
    while True:
        started = {
            pid: (start, parent)
            for pid, (parent, start) in _descendants(me).items()
            if (pid, start) not in before
        }
        handles: list[int] = []
        try:
            for pid, (start, _) in started.items():
                handle = _kill(pid, start)
                if handle is not None:
                    handles.append(handle)
            ended = all(_ended(handle) for handle in handles)
            if ended and all(parent != me for _, parent in started.values()):
                return
            # Only one still running fails it: one that has ended is collected
            # below and gone from the next look, however late.
            if not ended and time.monotonic() >= deadline:
                raise StoppedShort(
                    f"processes a build started were still running {GRACE:g}s after they were killed"
                )
            _wait_for(handles, deadline)
        finally:
            for handle in handles:
                os.close(handle)
        for pid, (start, _) in started.items():
            _reap(pid, start)
