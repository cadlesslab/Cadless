"""What the holder a local build's child runs under ends as, and what it leaves running."""

import os
import signal
import subprocess
import sys
import time

import pytest

from cadless import _held
from tests.detached import DETACH, running

#: A child subreaper, and the /proc it reads, are Linux's alone.
pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="the holder is Linux's alone")

#: A build that detaches a sleeper, then exits with the code it is given.
_DETACHING = DETACH + "sys.exit(int(sys.argv[2]))\n"

#: A build that detaches a sleeper, then runs on past any clock it is given.
_LINGERING = DETACH + "time.sleep(300)\n"

#: How the holder is run, as a build's child is, by ``python -c``.
_RUN = "import sys\nfrom cadless import _held\n_held.end_as(_held.main(sys.argv[1:]))"


def _run_held(clock: float, *program: str, driver: str = "") -> subprocess.CompletedProcess:
    """The holder run on ``program``; ``driver`` stands in for some of it first, in
    the holder's own process."""
    return subprocess.run(
        [sys.executable, "-c", f"{driver}\n{_RUN}", str(clock), *program],
        capture_output=True,
        text=True,
        timeout=120,
    )


@pytest.fixture
def sleeper(tmp_path):
    """Where a detaching build names its sleeper; killed after, where it is left running."""
    named = tmp_path / "sleeper"
    yield named
    if named.exists() and running(pid := int(named.read_text())):
        os.kill(pid, signal.SIGKILL)


def test_a_process_a_build_detached_is_not_running_once_its_holder_has_ended(sleeper):
    done = _run_held(60, sys.executable, "-c", _DETACHING, str(sleeper), "0")

    assert done.returncode == 0, done.stderr
    assert not running(int(sleeper.read_text()))


def test_the_holder_ends_with_its_child_s_code(sleeper):
    done = _run_held(60, sys.executable, "-c", _DETACHING, str(sleeper), "7")

    assert done.returncode == 7


def test_the_holder_ends_on_the_signal_its_child_ended_on():
    # The CPU limit's own, which the caller reads as running out of CPU time.
    ending = "import os, signal; os.kill(os.getpid(), signal.SIGXCPU)"

    done = _run_held(60, sys.executable, "-c", ending)

    assert done.returncode == -signal.SIGXCPU


def test_a_child_past_its_clock_is_killed_and_its_holder_ends_as_having_run_out(sleeper):
    began = time.monotonic()

    done = _run_held(5, sys.executable, "-c", _LINGERING, str(sleeper), "0")

    assert done.returncode == _held.RAN_OUT
    assert time.monotonic() - began < 60
    assert not running(int(sleeper.read_text()))


def test_a_holder_that_cannot_hold_what_a_build_starts_starts_nothing(tmp_path):
    started = tmp_path / "started"
    refused = (
        "from cadless import reaper\n"
        "def refuse():\n"
        "    raise OSError(1, 'refused')\n"
        "reaper.take_charge = refuse\n"
    )

    done = _run_held(60, "/bin/touch", str(started), driver=refused)

    assert done.returncode == _held.UNHELD
    assert not started.exists()


def test_a_child_that_cannot_be_started_ends_its_holder_as_unheld(tmp_path):
    done = _run_held(60, str(tmp_path / "no-such-program"))

    assert done.returncode == _held.UNHELD


def test_a_holder_that_cannot_stop_what_a_build_started_ends_short():
    short = (
        "from cadless import reaper\n"
        "def stopped_short(before):\n"
        "    raise reaper.StoppedShort('one is still running')\n"
        "reaper.stop_all_since = stopped_short\n"
    )

    done = _run_held(60, sys.executable, "-c", "pass", driver=short)

    assert done.returncode == _held.SHORT


def test_more_processes_than_the_holder_may_open_files_for_are_all_stopped(tmp_path):
    # The stop holds a descriptor for each process it kills, so under a limit
    # below the number a build leaves it would stop part of them and give up.
    named = tmp_path / "sleepers"
    leaving = (
        "import os, sys, time\n"
        "pids = []\n"
        "for _ in range(100):\n"
        "    pid = os.fork()\n"
        "    if pid == 0:\n"
        "        time.sleep(300)\n"
        "        os._exit(0)\n"
        "    pids.append(str(pid))\n"
        "with open(sys.argv[1], 'w') as fh:\n"
        "    fh.write(' '.join(pids))\n"
    )
    lowered = (
        "import resource\n"
        "_, most = resource.getrlimit(resource.RLIMIT_NOFILE)\n"
        "resource.setrlimit(resource.RLIMIT_NOFILE, (64, most))\n"
    )
    try:
        done = _run_held(60, sys.executable, "-c", leaving, str(named), driver=lowered)

        assert done.returncode == 0, done.stderr
        assert not [pid for pid in named.read_text().split() if running(int(pid))]
    finally:
        for pid in named.read_text().split() if named.exists() else ():
            if running(int(pid)):
                os.kill(int(pid), signal.SIGKILL)


def test_an_interrupt_to_the_build_s_group_leaves_the_holder_to_stop_what_it_started(sleeper):
    # The holder stays to stop what the build leaves: ended by the interrupt, it
    # would leave the build's sleeper running.
    holder = subprocess.Popen(
        [sys.executable, "-c", _RUN, "60", sys.executable, "-c", _LINGERING, str(sleeper), "0"],
        start_new_session=True,
    )
    try:
        deadline = time.monotonic() + 60
        while not sleeper.exists():
            assert holder.poll() is None and time.monotonic() < deadline
            time.sleep(0.01)
        os.killpg(holder.pid, signal.SIGINT)
        holder.wait(timeout=60)
    finally:
        if holder.poll() is None:
            holder.kill()

    assert not running(int(sleeper.read_text()))


#: A child that says its CPU and file limits, what of the holder's settings it
#: was left, and whether it holds the descriptor it was handed.
_SAYS_ITS_LIMITS = (
    "import os, resource, sys\n"
    "print(resource.getrlimit(resource.RLIMIT_CPU)[0], resource.getrlimit(resource.RLIMIT_FSIZE)[0])\n"
    "print(sorted(name for name in os.environ if name.startswith('CADLESS_HELD')))\n"
    "os.fstat(int(sys.argv[1]))\n"
    "print('handed')\n"
)


def test_the_holder_sets_the_child_s_limits_and_hands_on_what_it_is_named():
    import socket

    ours, theirs = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    ours.setsockopt(socket.SOL_SOCKET, socket.SO_PASSCRED, 1)
    fd = theirs.fileno()
    env = {
        **os.environ,
        _held.LIMITS: "7,1000",
        _held.PASSED: str(fd),
        _held.REPORT: str(fd),
    }
    with ours, theirs:
        holder = subprocess.Popen(
            [sys.executable, "-c", _RUN, "60", sys.executable, "-c", _SAYS_ITS_LIMITS, str(fd)],
            stdout=subprocess.PIPE,
            text=True,
            env=env,
            pass_fds=(fd,),
        )
        out, _ = holder.communicate(timeout=120)
        reports = []
        while True:
            try:
                said, ancillary, _, _ = ours.recvmsg(64, socket.CMSG_SPACE(12), socket.MSG_DONTWAIT)
            except BlockingIOError:
                break
            [(_, _, creds)] = ancillary
            reports.append((said, int.from_bytes(creds[:4], sys.byteorder)))

    assert holder.returncode == 0
    assert out.splitlines() == ["7 1000", "[]", "handed"]
    # Each under the holder's own credentials, which nothing else can send with.
    child = int(reports[0][0].split()[1])
    assert reports[:2] == [(b"child %d" % child, holder.pid), (b"ended", holder.pid)]
    # Then the most memory the child held, in kilobytes: an interpreter's, at least.
    [(peak, sender)] = reports[2:]
    assert sender == holder.pid
    assert peak.startswith(b"peak ") and int(peak[5:]) > 1024
    assert child != holder.pid


def test_a_cpu_limit_past_the_hosts_hard_limit_is_held_to_it(monkeypatch):
    """Asked for more than the host allows, the limit was refused and every build failed."""
    import resource

    set_to: dict = {}
    monkeypatch.setattr(resource, "getrlimit", lambda which: (5, 20))
    monkeypatch.setattr(resource, "setrlimit", lambda which, limits: set_to.update({which: limits}))
    monkeypatch.setattr(_held.signal, "signal", lambda *a: None)
    monkeypatch.setattr(_held.signal, "pthread_sigmask", lambda *a: None)

    _held.apply_limits(30)

    # A second under it, so running out of time still ends on SIGXCPU, not on
    # the SIGKILL that would read as a memory kill.
    assert set_to[resource.RLIMIT_CPU] == (19, 20)
