"""How many builds a delegated worker is handed at once, and what a build that
got no result back says.

The cap is held on the api side, before the request is made. These drive
``run_code`` from several threads at once, with the worker's HTTP call replaced
by a stand-in that counts who is inside it.
"""

from __future__ import annotations

import io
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


class _Reply(io.BytesIO):
    """A reply's body, read as one is."""

    def __init__(self, body: str):
        super().__init__(body.encode())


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


@pytest.mark.parametrize("cap", [0, 3])
def test_a_worker_on_a_socket_is_handed_one_build_at_a_time_whatever_the_cap(monkeypatch, cap):
    stand_in = _Worker()
    monkeypatch.setattr(
        worker,
        "_send",
        lambda request, _cfg, timeout, _deadline, _cutoffs: stand_in.urlopen(request, timeout),
    )
    cfg = Settings(
        worker_url="unix:/run/cadless-worker/worker.sock",
        worker_max_builds=cap,
        exec_timeout_secs=10,
    )

    results = _all_at_once(cfg, 3)

    assert stand_in.most == 1
    assert all(r.ok for r in results)


def test_without_a_cap_builds_reach_the_worker_together(monkeypatch):
    # Every build waits for the others inside the worker, so this only passes if
    # all three are let in at once.
    together = threading.Barrier(3, timeout=5)
    stand_in = _Worker(hold=together.wait)
    monkeypatch.setattr(urllib.request, "urlopen", stand_in.urlopen)
    cfg = Settings(worker_url="http://worker:9000", worker_max_builds=0, exec_timeout_secs=10)

    results = _all_at_once(cfg, 3)

    assert stand_in.most == 3
    assert all(r.ok for r in results)


def test_a_worker_address_with_no_cap_set_is_handed_one_build_at_a_time(monkeypatch):
    # The worker runs one build at a time, so with nothing set the second waits
    # here for a slot rather than at the worker.
    monkeypatch.delenv("CADLESS_WORKER_MAX_BUILDS", raising=False)
    stand_in = _Worker()
    monkeypatch.setattr(urllib.request, "urlopen", stand_in.urlopen)
    cfg = Settings(worker_url="http://worker:9000", exec_timeout_secs=10)

    results = _all_at_once(cfg, 3)

    assert stand_in.most == 1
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

    assert not res.ok and res.unavailable and res.busy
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


def _busy(request) -> urllib.error.HTTPError:
    """The worker's answer while it runs another build."""
    return urllib.error.HTTPError(
        request.full_url, 503, "Service Unavailable", {"Retry-After": "1"}, None
    )


class _OneAtATime:
    """A stand-in worker that runs one build at a time and answers another as busy.

    The build it runs is held until another has been turned away, so every test
    using it sees a busy answer.
    """

    def __init__(self):
        self._running = threading.Lock()
        self.turned_away = threading.Event()

    def urlopen(self, request, timeout=None):
        if not self._running.acquire(blocking=False):
            self.turned_away.set()
            raise _busy(request)
        try:
            self.turned_away.wait(timeout=5)
        finally:
            self._running.release()
        return _Reply(json.dumps({"ok": True, "volume": 1.0, "bbox": [1, 1, 1]}))


def test_a_cap_above_the_one_worker_queues_its_builds_there_rather_than_losing_one(
    monkeypatch,
):
    # Two over http against one worker, as a stack that sizes the cap by the
    # worker's CPUs sets it: the second build is answered busy and sent again.
    monkeypatch.setattr(worker, "_BUSY_POLL_SECS", 0.05)
    stand_in = _OneAtATime()
    monkeypatch.setattr(urllib.request, "urlopen", stand_in.urlopen)
    cfg = Settings(worker_url="http://worker:9000", worker_max_builds=2, exec_timeout_secs=10)

    results = _all_at_once(cfg, 2)

    assert stand_in.turned_away.is_set()
    assert all(r.ok for r in results)


def test_a_worker_still_busy_when_the_build_s_wait_is_spent_never_starts_it(monkeypatch):
    monkeypatch.setattr(worker, "_BUSY_POLL_SECS", 0.05)
    asked = []

    def urlopen(request, timeout=None):
        asked.append(request.full_url)
        raise _busy(request)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    started = time.monotonic()

    res = run_code(
        "result = 1", config=Settings(worker_url="http://worker:9000", exec_timeout_secs=0.3)
    )

    assert not res.ok and res.unavailable and res.busy
    assert res.error == (
        "the worker was still running another build after 0.3s, so this build never started"
    )
    assert len(asked) > 1
    assert 0.3 <= time.monotonic() - started < 2


def test_a_build_s_wait_for_a_slot_and_for_a_busy_worker_is_one_clock(monkeypatch):
    # Time spent waiting for the slot is not given again to a busy worker: the
    # build ends at its clock, not at its clock past the slot it waited for.
    monkeypatch.setattr(worker, "_BUSY_POLL_SECS", 0.05)
    entered = threading.Event()

    def urlopen(request, timeout=None):
        if not entered.is_set():
            entered.set()
            time.sleep(1.5)
            return _Reply(json.dumps({"ok": True, "volume": 1.0, "bbox": [1, 1, 1]}))
        raise _busy(request)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    cfg = Settings(worker_url="http://worker:9000", worker_max_builds=1, exec_timeout_secs=2)
    holder = threading.Thread(target=run_code, args=("result = 1",), kwargs={"config": cfg})
    holder.start()
    assert entered.wait(timeout=5)
    started = time.monotonic()

    res = run_code("result = 1", config=cfg)

    waited = time.monotonic() - started
    holder.join(timeout=10)
    assert not res.ok and res.unavailable
    assert "still running another build" in res.error
    # About one clock (2s); waiting the clock again past the slot would take 3.5s.
    assert waited < 3.0


def test_a_refusal_that_does_not_ask_to_be_sent_again_is_not(monkeypatch):
    # A stopped worker, a refused directory and a gateway's 503 are all final.
    monkeypatch.setattr(worker, "_BUSY_POLL_SECS", 0.05)
    asked = []

    def urlopen(request, timeout=None):
        asked.append(request.full_url)
        raise urllib.error.HTTPError(request.full_url, 503, "Service Unavailable", {}, None)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)

    res = run_code(
        "result = 1", config=Settings(worker_url="http://worker:9000", exec_timeout_secs=1)
    )

    assert not res.ok and res.unavailable and not res.busy
    assert len(asked) == 1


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

    assert not res.ok and res.unavailable and not res.busy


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


def test_a_freed_slot_goes_to_whoever_has_waited_longest_not_to_whoever_asks_next():
    # An import sends the worker a job a leaf from one thread, asking again the
    # moment it gives the slot back; a build that asked meanwhile is next.
    slots = worker._TurnSlots(1)
    assert slots.acquire(timeout=1)
    taken = []

    def build():
        assert slots.acquire(timeout=5)
        taken.append("build")

    waiting = threading.Thread(target=build)
    waiting.start()
    while not slots._waiting:
        time.sleep(0.01)

    slots.release()
    # The import asks again at once, before the build's thread has run.
    again = slots.acquire(timeout=0.2)
    waiting.join()

    assert taken == ["build"]
    assert again is False


def test_a_wait_for_a_slot_that_runs_out_leaves_no_place_in_the_queue():
    slots = worker._TurnSlots(1)
    assert slots.acquire(timeout=1)

    assert slots.acquire(timeout=0.05) is False
    slots.release()

    # Handed to nobody: the one who gave up is not waiting for it.
    assert slots.acquire(timeout=0.05) is True


def test_the_report_of_a_leaf_a_signal_ended_says_its_memory(tmp_path):
    (tmp_path / "memory.max").write_text("1073741824\n")
    own = tmp_path / "own"
    own.write_text("0::/\n")

    said = worker._memory_said(900 * 2**20, 1024 * 2**20, root=str(tmp_path), own=str(own))

    assert said == (
        "; it had reached 900 MiB of memory, where a leaf may take 1024 MiB past the "
        "kernel it loads and this worker is given 1024 MiB in all"
    )
    # A holder that said no peak: nothing is made up.
    assert worker._memory_said(None, 1024 * 2**20, root=str(tmp_path), own=str(own)) == ""


def _waiter(slots, taken, name, **given):
    """A thread that takes a slot as ``name`` and gives it back, started and waiting."""
    queued = len(slots._waiting)

    def take():
        if slots.take(5, **given) is not None:
            taken.append(name)
            slots.release()

    thread = threading.Thread(target=take)
    thread.start()
    while len(slots._waiting) == queued:
        time.sleep(0.01)
    return thread


def test_three_waiting_for_a_slot_are_served_in_the_order_they_asked():
    slots = worker._TurnSlots(1)
    assert slots.acquire(timeout=1)
    taken = []
    threads = [_waiter(slots, taken, name) for name in ("first", "second", "third")]

    slots.release()
    for thread in threads:
        thread.join(timeout=5)

    assert taken == ["first", "second", "third"]


def _items(cfg, wall, *, kit):
    build = {"name": "", "solids": [{"key": "a" * 64, "brep": ""}], "parts": []}
    return worker.run_items(build, export_dir="", kinds=("glb",), config=cfg, wall=wall, kit=kit)


def test_builds_sent_while_a_kit_s_leaf_runs_wait_it_out_and_go_before_its_next_leaf(
    monkeypatch,
):
    # A leaf holds the slot for longer than a build's whole clock. Each build
    # sent meanwhile waits for the leaf to end, however short its own clock,
    # and is served before the kit's next leaf; none is refused as busy.
    order, release = [], threading.Event()
    in_leaf = threading.Event()

    def remote(route, body, export_dir, cfg, wall, *, waits_until):
        if route == "/items":
            in_leaf.set()
            release.wait(timeout=10)
        order.append((route, waits_until - time.monotonic() > 0))
        return ExecResult(ok=True, volume=1.0, bbox=(1.0, 1.0, 1.0))

    monkeypatch.setattr(worker, "_run_remote", remote)
    cfg = Settings(worker_url="http://worker:9000", worker_max_builds=1, exec_timeout_secs=0.3)
    results = []
    leaf = threading.Thread(target=lambda: results.append(_items(cfg, 20.0, kit=True)))
    leaf.start()
    assert in_leaf.wait(timeout=5)
    gate = worker._slots(1)
    builds = []
    for _ in range(3):
        queued = len(gate._waiting)
        builds.append(
            threading.Thread(target=lambda: results.append(run_code("r = 1", config=cfg)))
        )
        builds[-1].start()
        while len(gate._waiting) == queued:
            time.sleep(0.01)
    # The kit's next leaf asks while they wait, as it does the moment one ends.
    time.sleep(0.6)  # twice the builds' own clock: each would have given up
    release.set()
    leaf.join(timeout=5)
    next_leaf = threading.Thread(target=lambda: results.append(_items(cfg, 20.0, kit=True)))
    next_leaf.start()
    for thread in (*builds, next_leaf):
        thread.join(timeout=10)

    assert len(results) == 5 and all(r.ok for r in results), [r.error for r in results]
    # Each build still had time to ask a busy worker again once it had the slot.
    assert order == [
        ("/items", True),
        ("/run", True),
        ("/run", True),
        ("/run", True),
        ("/items", True),
    ]


def test_a_build_sent_while_a_kit_s_leaves_are_in_flight_goes_before_its_next_request(
    monkeypatch,
):
    # A kit's request builds several leaves side by side, then one request
    # measures what they left, then the next leaves are sent. A build sent
    # while the leaves are in flight waits them out, however short its own
    # clock, and is served before either.
    order, release, in_flight = [], threading.Event(), threading.Event()

    def remote(route, body, export_dir, cfg, wall, *, waits_until, **taking):
        if route == "/leaves" and not order:
            assert [leaf["key"] for leaf in body["leaves"]] == ["a" * 64, "b" * 64]
            in_flight.set()
            release.wait(timeout=10)
        order.append(route)
        return ExecResult(ok=True, volume=1.0, bbox=(1.0, 1.0, 1.0))

    monkeypatch.setattr(worker, "_run_remote", remote)
    cfg = Settings(worker_url="http://worker:9000", worker_max_builds=1, exec_timeout_secs=0.3)
    leaves = [{"key": key * 64, "recipe": "result = 1", "params": {}} for key in "ab"]

    def kit():
        worker.run_leaves(leaves, export_dir="", config=cfg, wall=20.0, lasting=5.0)
        worker.measure_each([b"a", b"b"], {}, into=[0, 0], config=cfg, wall=20.0, kit=True)
        worker.run_leaves(leaves[:1], export_dir="", config=cfg, wall=20.0, alone=True)

    built = []
    rebuilding = threading.Thread(target=kit)
    rebuilding.start()
    assert in_flight.wait(timeout=5)
    gate = worker._slots(1)
    build = threading.Thread(target=lambda: built.append(run_code("r = 1", config=cfg)))
    build.start()
    asked_by = time.monotonic() + 10
    while not gate._waiting and time.monotonic() < asked_by:
        time.sleep(0.01)
    assert gate._waiting, "the build never asked for a slot"
    # Held past the build's own clock, by the clock itself and not by a sleep
    # that a loaded machine could cut close: it has waited since before now.
    waiting_since = time.monotonic()
    while time.monotonic() - waiting_since <= 2 * cfg.exec_timeout_secs:
        time.sleep(0.01)
    release.set()
    rebuilding.join(timeout=10)
    build.join(timeout=10)

    assert order == ["/leaves", "/run", "/measures", "/leaves"]
    assert [(ran.ok, ran.busy) for ran in built] == [(True, False)]


def test_a_build_behind_a_kit_s_leaf_waits_no_longer_than_the_leaf_may_hold_the_slot(
    monkeypatch,
):
    release, in_leaf = threading.Event(), threading.Event()

    def remote(route, body, export_dir, cfg, wall, *, waits_until):
        in_leaf.set()
        release.wait(timeout=10)
        return ExecResult(ok=True, volume=1.0, bbox=(1.0, 1.0, 1.0))

    monkeypatch.setattr(worker, "_run_remote", remote)
    monkeypatch.setattr(worker, "_kit_holds", lambda wall: 0.4)
    cfg = Settings(worker_url="http://worker:9000", worker_max_builds=1, exec_timeout_secs=0.2)
    leaf = threading.Thread(target=_items, args=(cfg, 20.0), kwargs={"kit": True})
    leaf.start()
    assert in_leaf.wait(timeout=5)
    started = time.monotonic()
    try:
        res = run_code("r = 1", config=cfg)
    finally:
        waited = time.monotonic() - started
        release.set()
        leaf.join(timeout=5)

    # Its own clock and what the leaf could still hold, then refused as busy:
    # a leaf that outstays what it said keeps no build waiting for ever.
    assert not res.ok and res.busy
    assert 0.5 <= waited < 2.0


def test_a_kit_s_leaf_waits_only_its_own_clock_behind_another_kit_s_leaf():
    slots = worker._TurnSlots(1)
    assert slots.take(1, lasting=30.0) == 0.0

    started = time.monotonic()
    assert slots.take(0.1, lasting=30.0) is None
    assert time.monotonic() - started < 1.0


def test_a_build_s_wait_counts_a_kit_s_leaf_that_waits_ahead_of_it_and_no_leaf_that_ended():
    slots = worker._TurnSlots(1)
    assert slots.acquire(timeout=1)  # a build holds the slot
    taken = []
    leaf = _waiter(slots, taken, "leaf", lasting=7.0)

    # Behind the leaf that waits: as long again as that leaf may hold the slot.
    build = _waiter(slots, taken, "build")
    assert slots._ahead() == 7.0
    slots.release()
    leaf.join(timeout=5)
    build.join(timeout=5)

    assert taken == ["leaf", "build"]
    # The leaf gave its slot back: nothing of it is waited for any longer.
    assert slots._ahead() == 0.0
    assert slots.take(0.05) == 0.0


def test_what_a_kit_s_request_may_hold_its_slot_for():
    # policy lock. Twice its clock, the grace its answer is given and a
    # moment: lower, a build behind a leaf that polled a busy worker is
    # refused while the leaf still runs; higher, a build waits longer behind a
    # leaf that stopped answering before it is told the worker is busy.
    assert worker._kit_holds(300.0) == 2 * 300.0 + worker._REPLY_GRACE_SECS + worker._SETTLE_SECS
