"""How many builds a delegated worker is handed at once, and what a build that
got no result back says.

The cap is held on the api side, before the request is made. These drive
``run_code`` from several threads at once, with the worker's HTTP call replaced
by a stand-in that counts who is inside it.
"""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request

import pytest

from cadless import worker
from cadless.config import Settings
from cadless.worker import ExecResult, run_code


@pytest.fixture(autouse=True)
def _fresh_slots(monkeypatch):
    # The gates live for the process; each test starts with none held.
    monkeypatch.setattr(worker, "_SLOTS", {})


class _Reply:
    def __init__(self, body: str):
        self._body = body.encode()

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


class _Worker:
    """A stand-in worker that records how many builds it holds at once."""

    def __init__(self, hold=lambda: time.sleep(0.2)):
        self._lock = threading.Lock()
        self._hold = hold
        self.inside = 0
        self.most = 0
        self.calls = 0

    def urlopen(self, _request, timeout=None):
        with self._lock:
            self.inside += 1
            self.calls += 1
            self.most = max(self.most, self.inside)
        try:
            self._hold()
        finally:
            with self._lock:
                self.inside -= 1
        return _Reply(json.dumps({"ok": True, "volume": 1.0, "bbox": [1, 1, 1]}))


def _all_at_once(cfg: Settings, count: int):
    results = [None] * count

    def build(i):
        # A copy each, as every pipeline holds its own: the cap must hold across
        # settings objects, not within one.
        results[i] = run_code("result = 1", config=cfg.model_copy())

    threads = [threading.Thread(target=build, args=(i,)) for i in range(count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    return results


def _holding(cfg: Settings, worker_: _Worker, entered: threading.Event) -> threading.Thread:
    holder = threading.Thread(target=run_code, args=("result = 1",), kwargs={"config": cfg})
    holder.start()
    assert entered.wait(timeout=5)
    return holder


def test_no_more_builds_reach_the_worker_than_the_cap(monkeypatch):
    stand_in = _Worker()
    monkeypatch.setattr(urllib.request, "urlopen", stand_in.urlopen)
    cfg = Settings(worker_url="http://worker:9000", worker_max_builds=1, exec_timeout_secs=10)

    results = _all_at_once(cfg, 3)

    assert stand_in.most == 1
    assert all(r.ok for r in results)


def test_without_a_cap_builds_reach_the_worker_together(monkeypatch):
    # Every build waits for the others inside the worker, so this only passes if
    # all three are let in at once.
    together = threading.Barrier(3, timeout=5)
    stand_in = _Worker(hold=together.wait)
    monkeypatch.setattr(urllib.request, "urlopen", stand_in.urlopen)
    cfg = Settings(worker_url="http://worker:9000", exec_timeout_secs=10)

    results = _all_at_once(cfg, 3)

    assert stand_in.most == 3
    assert all(r.ok for r in results)


def test_a_build_that_gets_no_slot_in_time_never_starts(monkeypatch):
    release = threading.Event()
    entered = threading.Event()

    def hold():
        entered.set()
        release.wait(timeout=10)

    stand_in = _Worker(hold=hold)
    monkeypatch.setattr(urllib.request, "urlopen", stand_in.urlopen)
    cfg = Settings(worker_url="http://worker:9000", worker_max_builds=1, exec_timeout_secs=0.3)
    holder = _holding(cfg, stand_in, entered)
    try:
        res = run_code("result = 1", config=cfg)
    finally:
        release.set()
        holder.join(timeout=10)

    assert not res.ok and res.unavailable
    assert "busy" in res.error
    assert stand_in.calls == 1


def test_a_build_on_an_assembly_turn_waits_on_the_assembly_clock(monkeypatch):
    entered = threading.Event()

    def hold():
        entered.set()
        time.sleep(1.5)

    stand_in = _Worker(hold=hold)
    monkeypatch.setattr(urllib.request, "urlopen", stand_in.urlopen)
    # The plain clock runs out long before the slot frees; the assembly clock
    # outlasts it with room to spare, and half of it would not.
    cfg = Settings(
        worker_url="http://worker:9000",
        worker_max_builds=1,
        exec_timeout_secs=0.2,
        assembly_exec_timeout_secs=2.5,
    )
    holder = _holding(cfg, stand_in, entered)
    try:
        res = run_code("result = 1", config=cfg, assembly_turn=True)
    finally:
        holder.join(timeout=10)

    assert res.ok and not res.unavailable


def test_a_slot_is_given_back_when_the_request_raises(monkeypatch):
    calls = []

    def flaky(*_args, **_kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("the request blew up")
        return ExecResult(ok=True, volume=1.0, bbox=(1.0, 1.0, 1.0))

    monkeypatch.setattr(worker, "_run_remote", flaky)
    cfg = Settings(worker_url="http://worker:9000", worker_max_builds=1, exec_timeout_secs=0.3)
    with pytest.raises(RuntimeError):
        run_code("result = 1", config=cfg)

    res = run_code("result = 1", config=cfg)

    assert res.ok


@pytest.mark.parametrize(
    "reply",
    [
        pytest.param(OSError("connection refused"), id="unreachable"),
        pytest.param(_Reply("[1, 2]"), id="not-a-result"),
        pytest.param(
            urllib.error.HTTPError("http://worker:9000/run", 503, "Unavailable", {}, None),
            id="refused-before-it-started",
        ),
        pytest.param(
            urllib.error.HTTPError("http://worker:9000/run", 502, "Bad Gateway", {}, None),
            id="a-gateway-answered",
        ),
    ],
)
def test_a_build_that_got_no_result_back_is_unavailable(monkeypatch, reply):
    def urlopen(_request, timeout=None):
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)

    res = run_code("result = 1", config=Settings(worker_url="http://worker:9000"))

    assert not res.ok and res.unavailable


@pytest.mark.parametrize(
    "reply",
    [
        pytest.param(
            _Reply(json.dumps({"ok": False, "error": "NameError: name 'Bx' is not defined"})),
            id="a-failed-result",
        ),
        pytest.param(
            urllib.error.HTTPError("http://worker:9000/run", 500, "Server Error", {}, None),
            id="the-worker-failed-after-taking-it",
        ),
    ],
)
def test_a_build_the_worker_took_and_failed_is_not_unavailable(monkeypatch, reply):
    # Either may be the script's own doing, so the repair loop must still see it.
    def urlopen(_request, timeout=None):
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)

    res = run_code("result = Bx(1)", config=Settings(worker_url="http://worker:9000"))

    assert not res.ok and not res.unavailable
