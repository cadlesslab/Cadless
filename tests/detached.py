"""A build that leaves a process running in a session of its own, as a daemon does."""

import os

#: Run as ``python -c DETACH <file>``: leaves a sleeper in a session of its own,
#: its standard streams let go, and returns once the sleeper has named itself in
#: ``<file>``. Text may follow, run once it returns.
DETACH = """
import os, sys, time
if os.fork() == 0:
    os.setsid()
    if os.fork() == 0:
        quiet = os.open(os.devnull, os.O_RDWR)
        for fd in (0, 1, 2):
            os.dup2(quiet, fd)
        with open(sys.argv[1] + ".tmp", "w") as fh:
            fh.write(str(os.getpid()))
        os.rename(sys.argv[1] + ".tmp", sys.argv[1])
        time.sleep(300)
    os._exit(0)
while not os.path.exists(sys.argv[1]):
    time.sleep(0.01)
"""


def running(pid: int) -> bool:
    """Whether a process ``pid`` is still there to be signalled."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True
