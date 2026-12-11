"""Holding a build to the process that runs it, so nothing it starts outlives it.

Run as ``python -m cadless._held <clock> <program> [<argument>...]``: runs
``program`` as its only child, kills it once ``clock`` seconds have passed, and
then stops every process it started. Made a child subreaper first, through
:mod:`cadless.reaper`, so whatever the build leaves orphaned -- a new session, a
double fork -- is reparented here rather than to the system's init, and is
still among this process's descendants once the child has ended.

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

import resource
import signal
import subprocess
import sys
from typing import NoReturn

from cadless import reaper

#: The code this ends with where the child's clock ran out.
RAN_OUT = 124

#: The code this ends with where what the build started could not all be stopped.
SHORT = 125

#: The code this ends with where nothing could be held or started, so nothing ran.
UNHELD = 126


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
        reaper.take_charge()
        child = subprocess.Popen(program)
    except OSError as refused:
        print(f"a build could not be held or started: {refused}", file=sys.stderr)
        return UNHELD
    try:
        status = child.wait(timeout=clock)
        ran_out = False
    except subprocess.TimeoutExpired:
        child.kill()
        status = child.wait()
        ran_out = True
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
