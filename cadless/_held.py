"""Holding a build to the process that runs it, so nothing it starts outlives it.

Run as ``python -m cadless._held <clock> <program> [<argument>...]``: runs
``program`` as its only child, kills it once ``clock`` seconds have passed, and
then stops every process it started. Made a child subreaper first, through
:mod:`cadless.reaper`, so whatever the build leaves orphaned -- a new session, a
double fork -- is reparented here rather than to the system's init, and is
still among this process's descendants once the child has ended.

Where the caller names them in the environment, it sets the child's limits
before starting it (:func:`apply_limits`), here rather than in the caller, which
may run several builds from as many threads and so cannot safely run code
between its fork and the child's start; it hands the child the descriptors the
caller names; and on the socket the caller names it says, under its own
credentials, which process the child is and when it has ended, so the caller
can tell what the child itself sent there from what anything else did. All
three are taken out of the environment before the child starts.

It ends as its child ended: with the child's code, or on the signal the child
ended on. Three codes are its own: :data:`RAN_OUT` where the clock ran out, the
code ``timeout(1)`` gives; :data:`SHORT` where what the build started could not
all be stopped; and :data:`UNHELD` where the build could not be held or its
child started, and so nothing ran. A child that exits with one of them itself ends this process the
same way.

A process of its own, one per build, rather than its caller made a subreaper:
the API runs builds side by side beside other children of its own, and a
subreaper holds whatever any of them orphans, so it could not tell what one
build started from what another did.

Not held, since holding them needs a process namespace or a container, which
this cannot count on being allowed to make: a build that kills this process, or
lowers its limits, as the same user it runs as, and what it orphans then; a
process a build has a service manager start for it, which is never its
descendant; and processes started faster than they can be stopped, or more of
them than this may hold open at once where its limit on open files cannot be
raised, which end this with :data:`SHORT` while they run on.
"""

from __future__ import annotations

import os
import resource
import signal
import socket
import subprocess
import sys
from typing import NoReturn

from cadless import reaper

#: Where the caller names the child's limits: its CPU seconds, and the largest
#: file it may write, or nothing for none, as ``<cpu>,<file>``.
LIMITS = "CADLESS_HELD_LIMITS"

#: Where the caller names the descriptors handed on to the child, comma-separated.
PASSED = "CADLESS_HELD_FDS"

#: Where the caller names the socket this says the child's process, and its end, on.
REPORT = "CADLESS_HELD_REPORT"

#: The code this ends with where the child's clock ran out.
RAN_OUT = 124

#: The code this ends with where what the build started could not all be stopped.
SHORT = 125

#: The code this ends with where nothing could be held or started, so nothing ran.
UNHELD = 126


def apply_limits(cpu_secs: int, file_bytes: int | None = None) -> None:
    """Cap this process's CPU seconds, and the size of any one file it writes, for
    it and every process it starts.

    ``file_bytes`` is set as the hard limit too, so the child can lower it but
    never raise it. Python ignores the signal a write past it sends, so the
    write fails instead, and the child with it.

    The CPU limit's soft limit is ``cpu_secs`` and its hard one a second more,
    each held to the hard limit this process already has, the soft one to a
    second under it.
    Past the soft limit the kernel sends SIGXCPU, which ends the child, so
    running out of CPU time ends it on a signal of its own rather than on the
    SIGKILL the hard limit sends: that is also how a container's memory limit
    ends a process, and the two are then told apart. The child is given
    SIGXCPU's default action, unblocked, whatever it inherited from the process
    that started it. That default is to dump core, where SIGKILL's is not, and a
    core holds the process's environment, so the core limit is nought: no core
    file is written. A host whose ``core_pattern`` pipes cores to a program is
    not held by that limit, which the kernel does not apply to a pipe; the
    environment then reaches that program, so such a host must not pipe them.

    SIGXFSZ, which a write past ``file_bytes`` sends, is given the same. A
    native program such as the slicer then ends on it, which is how a caller tells its
    cap from a refusal; inheriting it blocked, the program would see the write
    fail and exit as if it had refused its input. Python still ignores it.
    """
    # Never past the hard limit this process holds, which it cannot raise: asked
    # for more, the kernel refuses the whole limit and nothing could be built.
    # Held to it, the run has the time the host allows, and the soft limit stays
    # a second under the hard one, so running out of time still ends on SIGXCPU.
    _soft, most = resource.getrlimit(resource.RLIMIT_CPU)
    hard = cpu_secs + 1 if most == resource.RLIM_INFINITY else min(cpu_secs + 1, most)
    resource.setrlimit(resource.RLIMIT_CPU, (min(cpu_secs, hard - 1) if hard > 1 else hard, hard))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    signal.signal(signal.SIGXCPU, signal.SIG_DFL)
    signal.signal(signal.SIGXFSZ, signal.SIG_DFL)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGXCPU, signal.SIGXFSZ})
    if file_bytes is not None:
        resource.setrlimit(resource.RLIMIT_FSIZE, (file_bytes, file_bytes))


def _taken() -> tuple[tuple[int, int | None] | None, tuple[int, ...], int | None]:
    """The limits, the descriptors to hand on and the socket to report on the caller
    named, each taken out of the environment, so the child is started without them."""
    limits = os.environ.pop(LIMITS, None)
    passed = os.environ.pop(PASSED, "")
    report = os.environ.pop(REPORT, None)
    cpu, _, file_bytes = limits.partition(",") if limits is not None else ("", "", "")
    return (
        (int(cpu), int(file_bytes) if file_bytes else None) if limits is not None else None,
        tuple(int(fd) for fd in passed.split(",") if fd),
        int(report) if report is not None else None,
    )


def _say(report: int | None, said: bytes) -> None:
    """Say ``said`` on the socket ``report``, sent with this process's credentials.

    Never waited on: a socket something else filled fails the child's report,
    which the caller then finds missing, rather than holding the build.
    """
    if report is None:
        return
    with socket.socket(fileno=os.dup(report)) as sock:
        try:
            sock.send(said, socket.MSG_DONTWAIT)
        except OSError as unsaid:
            print(f"the holder could not report on its child: {unsaid}", file=sys.stderr)


def _left_to_the_build(number, frame) -> None:
    """Ignored: this process stays until its child has ended, so it can stop what
    the build leaves rather than leave first."""


def main(argv: list[str]) -> int:
    """Run the child ``argv`` names on its clock, stop all it started, and return
    the code to end with: the child's, negative for the signal it ended on, or
    one of this module's own."""
    clock, program = float(argv[0]), argv[1:]
    for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(number, _left_to_the_build)
    try:
        limits, passed, report = _taken()
        reaper.take_charge()
        if limits is not None:
            apply_limits(*limits)
        child = subprocess.Popen(program, pass_fds=passed)
    except (OSError, ValueError) as refused:
        print(f"a build could not be held or started: {refused}", file=sys.stderr)
        return UNHELD
    _say(report, b"child %d" % child.pid)
    try:
        status = child.wait(timeout=clock)
        ran_out = False
    except subprocess.TimeoutExpired:
        child.kill()
        status = child.wait()
        ran_out = True
    # Said at once, before anything here can be slow: the child's process
    # number is free again from here, so whatever comes from it after this
    # is not the child.
    _say(report, b"ended")
    # The most memory any process the build ran held at once, as the system
    # counted it for the processes this one waited for: said after the end, so
    # a caller that reads none of it loses nothing it read before.
    _say(report, b"peak %d" % resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    # The stop holds a descriptor for each process it kills, and the build
    # decides how many there are: raised only now, so the child ran under the
    # limit it was given. Not raised, the stop is still made, under the lower one.
    _, most = resource.getrlimit(resource.RLIMIT_NOFILE)
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (most, most))
    except (OSError, ValueError) as exc:
        print(f"the limit on open files could not be raised: {exc}", file=sys.stderr)
    try:
        # Nothing was running here before the child: every descendant is the build's.
        reaper.stop_all_since(frozenset())
    # Any failure, not only the ones the reaper names: a stop that did not
    # finish has not shown that nothing was left running.
    except Exception as exc:  # noqa: BLE001 - fail closed, by the code
        print(f"what a build started could not all be stopped: {exc}", file=sys.stderr)
        return SHORT
    return RAN_OUT if ran_out else status


def end_as(status: int) -> NoReturn:
    """End this process with ``status`` as :func:`main` returns it.

    A negative one is a signal: this process ends on it as the child did, its
    action set back to the default the child ended by. SIGKILL's cannot be set,
    nor needs to be.
    """
    if status < 0:
        number = -status
        if number != signal.SIGKILL:
            signal.signal(number, signal.SIG_DFL)
        signal.pthread_sigmask(signal.SIG_UNBLOCK, {number})
        signal.raise_signal(number)
        # Still here: a signal whose default leaves a process running, which
        # cannot be what ended the child. Ended as a shell reports one instead.
        status = 128 + number
    sys.exit(status)


if __name__ == "__main__":
    end_as(main(sys.argv[1:]))
