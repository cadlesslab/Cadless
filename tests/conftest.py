"""Fixtures more than one test module asks for.

The synthetic catalogue origin, and a directory short enough to bind a Unix
socket in. The origin lives here rather than being imported into each module
that wants it because a fixture imported by name and
then named as a parameter reads to a linter as a redefinition — and because
pytest's own way of sharing a fixture is this file.

The origin's constants and its reader stay in `tests/depot_origin.py`, which
several modules import directly for the values they assert against.

Every test also gets a data directory of its own, so nothing a test starts
works on a directory a local run of the API uses; and a test serving the app on
a live server can start it with no catalog to load. A test that builds, and
does not time the build itself, can give it a clock a busy machine cannot run
out. A change to a tree is answered by its request, not as the job a
slow one becomes, unless the test is of the job.

And a guard for a test of something that must not wait: a pipe with no writer
is waited on for ever where it is opened to read it, so a reader that waits on
one would stall the run rather than fail it.

It also registers the chat API tests' shared harness for assertion rewriting:
the harness asserts on the responses it streams, and pytest rewrites only test
modules unless told, so without this a failing assert there would report no
values.
"""

from __future__ import annotations

import contextlib
import os
import signal
import sys
import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from cadless.config import settings
from tests.depot_origin import depot_origin  # noqa: F401 — re-exported as a fixture

__all__ = ["depot_origin"]

pytest.register_assert_rewrite("tests.chat_api_helpers")

# A system with no ``/proc`` cannot limit the memory of the process that reads
# code, and reads none unless told it may: the tests read their own fixtures,
# so there they say so. Linux, where the suite is the bar for a change, has
# one and runs with the limits.
if not os.path.exists("/proc/self/statm"):
    os.environ.setdefault("CADLESS_READ_CODE_UNLIMITED", "1")


@pytest.fixture(autouse=True)
def _a_data_dir_of_its_own(monkeypatch, tmp_path_factory):
    """Point every test's settings at a data directory no other test or run shares.

    An app started on a test's own database still keeps its solids under
    ``settings.data_dir``, and letting go of or collecting a node removes its
    entry there. Left at the relative default, which a local run of the API
    uses too, a test would remove that run's solids.
    """
    monkeypatch.setattr(settings, "data_dir", tmp_path_factory.mktemp("data"))


@pytest.fixture(autouse=True)
def _readings_open():
    """Read code again where an app a test before this one served has closed.

    An app that stops closes the reading of code for its process, which then
    ends; a test process goes on to the next test.
    """
    confined = sys.modules.get("cadless.catalog.confined")
    if confined is not None:
        confined.reopen()


@pytest.fixture(autouse=True)
def _changes_answered_by_their_request(monkeypatch):
    """Let a change to a tree be answered by its request however long it takes.

    A change that outlasts a short wait is answered as a job, and on a busy
    machine an ordinary one can: a test of what a change does would then read a
    job where it asked for the change. A test of the job sets its own wait.
    Only where the app is loaded, so no test loads it for this.
    """
    if "backend.app" in sys.modules:
        import backend.node_jobs  # noqa: PLC0415

        monkeypatch.setattr(backend.node_jobs, "ANSWER_WITHIN_SECS", 600.0)


@pytest.fixture
def no_bundled_catalog(monkeypatch, tmp_path_factory):
    """Start an app with no catalog to load, for a test of something else that serves it.

    An app loads the bundled catalog into a fresh database at start, row by row,
    which takes long enough on a busy machine that a test waiting for its server
    to start would read it as a hang.
    """
    monkeypatch.setattr(settings, "catalog_root", tmp_path_factory.mktemp("no-catalog"))


@pytest.fixture
def a_generous_build_clock(monkeypatch):
    """Give every build the test does not time itself two minutes rather than the
    production clock: room for a slow machine, and a hung build still fails the
    test within them.

    An ordinary build of a test's model takes a few seconds alone, but can take
    the whole production clock under the suite's parallel shards on a busy
    machine, where it was refused for time though nothing about it was slow. A
    test of the clock sets its own, which this leaves as it is: set here on the
    settings and in the environment a fresh ``Settings()`` reads, never over a
    value a test passes.
    """
    for name in ("exec_timeout_secs", "assembly_exec_timeout_secs"):
        monkeypatch.setattr(settings, name, _GENEROUS_CLOCK_SECS)
        monkeypatch.setenv(f"CADLESS_{name.upper()}", str(_GENEROUS_CLOCK_SECS))


_GENEROUS_CLOCK_SECS = 120.0


@pytest.fixture
def sockets():
    """A directory whose paths are short enough to bind a socket at on any platform."""
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="cw") as where:
        yield Path(where)


@pytest.fixture
def not_waited_on() -> Callable[[], contextlib.AbstractContextManager[None]]:
    """A context, made per call, in which waiting fails the test rather than
    stalling the run.

    It raises ``AssertionError`` rather than an ``OSError``: a reader catching what
    an open raises would take an ``OSError`` for a file it could not open.
    """

    @contextlib.contextmanager
    def held() -> Iterator[None]:
        def waited(*_: object) -> None:
            raise AssertionError("it was waited on")

        earlier = signal.signal(signal.SIGALRM, waited)
        signal.alarm(5)
        try:
            yield
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, earlier)

    return held
