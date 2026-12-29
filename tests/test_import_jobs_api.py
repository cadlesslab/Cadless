"""An import answered at once and finished as a job.

Rebuilding every step of a package takes minutes, and a proxy in front of the
app gives up on a request long before that. These hold the route to answering
before the rebuild, to keeping what it came to for whoever started it and nobody
else, and to the bounds a job has: a deadline on waiting for its turn, a while
it is kept once settled, and a number held at once.
"""

from __future__ import annotations

import asyncio
import contextlib
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from pathlib import Path

import httpx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from backend import jobs as jobs_module
from backend.app import create_app
from backend.jobs import UNEXPECTED_FAILURE, Jobs, JobsFull
from backend.routers import packages as packages_router
from cadless.catalog import importer, rebuild
from cadless.catalog.importer import imported_catalog_root
from cadless.config import settings
from cadless.identity import (
    LOCAL,
    Principal,
    register_principal_resolver,
    unregister_principal_resolver,
)
from cadless.store import Store
from tests.cls_fixtures import packed, rebuild_without_a_worker, write_item
from tests.import_jobs import send, settled

# How long a test waits on the app before calling it stuck: far past what any
# answer here takes, and far short of the rebuild the stand-ins below hold open.
ANSWER_WITHIN_SECS = 10.0

PACKAGE = {"Content-Type": "application/octet-stream"}


@pytest.fixture(autouse=True)
def _rebuilt_by_a_stand_in(monkeypatch):
    return rebuild_without_a_worker(monkeypatch)


@pytest.fixture(autouse=True)
def isolate(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    (tmp_path / "data").mkdir()
    monkeypatch.setattr(settings, "catalog_root", tmp_path / "catalog")


@pytest.fixture
def client(tmp_path):
    store = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "artifacts")
    with TestClient(create_app(store=store)) as c:
        yield c


def packaged(tmp_path: Path, name: str = "l-bracket", **kwargs) -> bytes:
    return packed(write_item(tmp_path / "authored", name, **kwargs))


def imported_items() -> list[Path]:
    root = imported_catalog_root()
    return sorted(root.glob("*/*/manifest.json")) if root.is_dir() else []


@pytest.fixture
def held_rebuild(monkeypatch):
    """A rebuild that does not finish until the test lets it.

    Stands in for one longer than any request is held open: the test decides
    when it ends, after it has seen the route answer, so "longer than the
    request" holds by construction rather than by a sleep.
    """
    release = threading.Event()
    started = threading.Event()
    rebuild = importer.rebuild_steps

    def held(*args, **kwargs):
        started.set()
        assert release.wait(ANSWER_WITHIN_SECS * 6), "the held rebuild was never let go"
        return rebuild(*args, **kwargs)

    monkeypatch.setattr(importer, "rebuild_steps", held)
    yield started, release
    release.set()


def test_an_import_answers_before_its_rebuild_and_is_done_on_a_later_read(
    client, tmp_path, held_rebuild
):
    started, release = held_rebuild
    payload = packaged(tmp_path)

    with ThreadPoolExecutor(max_workers=1) as pool:
        answering = pool.submit(client.post, "/packages/import", content=payload, headers=PACKAGE)
        try:
            answer = answering.result(timeout=ANSWER_WITHIN_SECS)
        except FutureTimeout:
            # Let go first, so the failing run ends rather than hanging on the
            # pool waiting for an answer that waits for the rebuild.
            release.set()
            pytest.fail("the import did not answer while its rebuild was still running")
        try:
            assert answer.status_code == 202, answer.text
            assert started.wait(ANSWER_WITHIN_SECS)
            pending = client.get(f"/packages/import/{answer.json()['id']}")
        finally:
            release.set()

    assert answer.json()["state"] == "pending"
    assert pending.json()["state"] == "pending"
    # Read again until it settles, so no cache may keep an answer of it.
    assert pending.headers["Cache-Control"] == "no-store"
    done = settled(client, answer)
    assert done.status_code == 200, done.text
    assert done.json()["id"] == "l-bracket"
    assert len(imported_items()) == 1


@pytest.fixture
def two_callers():
    """A build whose resolver tells callers apart by a header it trusts."""

    def resolve(request):
        return Principal(request.headers.get("x-test-user", "alice"), "Test user")

    register_principal_resolver(resolve)
    yield
    unregister_principal_resolver()


def test_another_caller_cannot_read_the_job(client, tmp_path, two_callers):
    answer = client.post(
        "/packages/import",
        content=packaged(tmp_path),
        headers={**PACKAGE, "x-test-user": "alice"},
    )
    assert answer.status_code == 202, answer.text
    job_id = answer.json()["id"]

    theirs = client.get(f"/packages/import/{job_id}", headers={"x-test-user": "mallory"})
    never_issued = client.get("/packages/import/not-a-job", headers={"x-test-user": "mallory"})

    assert theirs.status_code == 404
    # The same answer as for an id that was never issued, headers and all, so a
    # refusal does not tell anyone that a job exists.
    assert theirs.json() == never_issued.json()
    assert dict(theirs.headers) == dict(never_issued.headers)
    # Not kept by a cache either: an id refused now may be the caller's later.
    assert theirs.headers["Cache-Control"] == "no-store"
    assert settled(client, answer).status_code == 200


def test_a_taken_id_is_refused_in_the_request_before_any_rebuild(client, tmp_path, monkeypatch):
    payload = packaged(tmp_path)
    assert send(client, payload).status_code == 200
    rebuilt = []
    rebuild = importer.rebuild_steps
    monkeypatch.setattr(
        importer, "rebuild_steps", lambda *a, **k: rebuilt.append(a) or rebuild(*a, **k)
    )

    again = client.post("/packages/import", content=payload, headers=PACKAGE)

    assert again.status_code == 409, again.text
    assert rebuilt == []


def test_refused_code_is_a_refused_job_with_the_answer_the_request_gave(client, tmp_path):
    """The request reads none of a package's code, so it cannot refuse it: the job
    does, with the status and the sentence the request answered with."""
    started = client.post(
        "/packages/import",
        content=packaged(tmp_path, step_source="import os\n\nresult = os.getcwd()\n"),
        headers=PACKAGE,
    )

    assert started.status_code == 202, started.text
    answer = settled(client, started)
    assert answer.status_code == 400, answer.text
    assert "this package's code was refused and was not imported" in answer.json()["detail"]
    assert imported_items() == []


def test_no_code_of_a_package_is_gated_in_this_process(client, tmp_path, monkeypatch):
    """Gating is seconds of parsing for code at the caps, of a sender's making: the
    request answers before any of it, and the job has it done in a confined
    process, whose verdict the import goes on."""

    def gated_here(package):
        raise AssertionError("gated a package's code in the API's own process")

    monkeypatch.setattr(importer, "verify_steps", gated_here)

    started = client.post("/packages/import", content=packaged(tmp_path), headers=PACKAGE)

    assert started.status_code == 202, started.text
    assert settled(client, started).status_code == 200


def test_a_job_that_waits_past_its_deadline_for_a_turn_is_refused_with_nothing_written(
    client, tmp_path, monkeypatch
):
    monkeypatch.setattr(packages_router, "IMPORT_TURN_SECS", 0.2)
    gate = client.app.state.import_gate
    client.portal.call(gate.acquire)
    try:
        answer = client.post("/packages/import", content=packaged(tmp_path), headers=PACKAGE)
        assert answer.status_code == 202, answer.text
        refused = settled(client, answer)
    finally:
        client.portal.call(_release, gate)

    assert refused.status_code == 503, refused.text
    assert "waited too long for its turn" in refused.json()["detail"]
    assert refused.headers["Retry-After"]
    assert imported_items() == []


async def _release(gate: asyncio.Lock) -> None:
    gate.release()


def test_a_gate_handed_over_as_the_deadline_fires_is_given_back():
    # The gate can be handed to the waiting import in the same moment its
    # deadline cuts the wait: refused then, it must not keep the gate it was
    # given, or no import after it ever gets a turn.
    async def scenario():
        loop = asyncio.get_running_loop()
        gate = asyncio.Lock()
        await gate.acquire()
        deadline = loop.time() + 0.05
        loop.call_at(deadline - 1e-6, gate.release)
        with pytest.raises(HTTPException) as refused:
            async with packages_router._turn(gate, deadline, asyncio.Event()):
                pass
        await asyncio.sleep(0.01)
        return refused.value, gate.locked()

    refused, held = asyncio.run(scenario())

    assert refused.status_code == 503
    assert not held


def test_a_turn_is_refused_once_closing_even_with_the_gate_free():
    # The gate can come free in the same moment the app starts shutting down:
    # taken then, the import would start a rebuild the shutdown waits on.
    async def scenario():
        gate = asyncio.Lock()
        closing = asyncio.Event()
        closing.set()
        with pytest.raises(HTTPException) as refused:
            async with packages_router._turn(gate, None, closing):
                pass
        return refused.value, gate.locked()

    refused, held = asyncio.run(scenario())

    assert refused.status_code == 503
    assert "shutting down" in refused.detail
    assert not held


def test_a_full_registry_refuses_an_import_before_reading_it(
    client, tmp_path, monkeypatch, held_rebuild
):
    started, release = held_rebuild
    monkeypatch.setattr(packages_router, "MAX_IMPORT_JOBS", 1)
    first = client.post("/packages/import", content=packaged(tmp_path), headers=PACKAGE)
    assert first.status_code == 202, first.text
    assert started.wait(ANSWER_WITHIN_SECS)
    spools = []
    spool = tempfile.SpooledTemporaryFile
    monkeypatch.setattr(
        tempfile, "SpooledTemporaryFile", lambda *a, **k: spools.append(a) or spool(*a, **k)
    )

    second = client.post(
        "/packages/import", content=packaged(tmp_path, "other-part"), headers=PACKAGE
    )
    release.set()

    assert second.status_code == 503, second.text
    assert second.headers["Retry-After"]
    # Refused before its body was read, not after holding it.
    assert spools == []
    assert settled(client, first).status_code == 200
    assert len(imported_items()) == 1


def test_settled_jobs_do_not_count_against_the_room_another_caller_has(
    client, tmp_path, monkeypatch, two_callers
):
    monkeypatch.setattr(packages_router, "MAX_IMPORT_JOBS", 3)
    monkeypatch.setattr(packages_router, "MAX_IMPORT_JOBS_PER_CALLER", 2)
    monkeypatch.setattr(packages_router, "MAX_IMPORT_JOBS_HELD", 4)
    mallory = {**PACKAGE, "x-test-user": "mallory"}
    for n in range(4):
        sent = client.post(
            "/packages/import", content=packaged(tmp_path, f"part-{n}"), headers=mallory
        )
        assert sent.status_code == 202, sent.text
        _settle_as(client, sent, "mallory")

    bobs = client.post(
        "/packages/import",
        content=packaged(tmp_path, "bobs-part"),
        headers={**PACKAGE, "x-test-user": "bob"},
    )

    assert bobs.status_code == 202, bobs.text
    assert _settle_as(client, bobs, "bob")["state"] == "done"


def _settle_as(client: TestClient, started, who: str) -> dict:
    give_up = time.monotonic() + ANSWER_WITHIN_SECS
    while time.monotonic() < give_up:
        job = client.get(
            f"/packages/import/{started.json()['id']}", headers={"x-test-user": who}
        ).json()
        if job["state"] != "pending":
            return job
        time.sleep(0.01)
    raise AssertionError("the import never settled")


def test_a_running_import_keeps_its_place_until_it_settles(
    client, tmp_path, monkeypatch, held_rebuild
):
    started, release = held_rebuild
    monkeypatch.setattr(packages_router, "MAX_CONCURRENT_IMPORTS", 1)
    monkeypatch.setattr(packages_router, "IMPORT_ADMISSION_TIMEOUT", 0)
    first = client.post("/packages/import", content=packaged(tmp_path), headers=PACKAGE)
    assert first.status_code == 202, first.text
    assert started.wait(ANSWER_WITHIN_SECS)

    while_running = client.post(
        "/packages/import", content=packaged(tmp_path, "other-part"), headers=PACKAGE
    )
    release.set()
    assert settled(client, first).status_code == 200
    after = client.post(
        "/packages/import", content=packaged(tmp_path, "third-part"), headers=PACKAGE
    )

    assert while_running.status_code == 503, while_running.text
    assert after.status_code == 202, after.text
    assert settled(client, after).status_code == 200


def test_a_post_cancelled_during_its_check_keeps_its_place_until_the_check_returns(
    client, tmp_path, monkeypatch
):
    # The check runs in a worker thread, holding the package; giving the place
    # back while it runs would let one more package into memory than the
    # admission limit allows.
    monkeypatch.setattr(packages_router, "MAX_CONCURRENT_IMPORTS", 1)
    checking = threading.Event()
    release = threading.Event()
    check = packages_router.check_unread

    def held_check(*args, **kwargs):
        checking.set()
        assert release.wait(ANSWER_WITHIN_SECS), "the held check was never let go"
        return check(*args, **kwargs)

    monkeypatch.setattr(packages_router, "check_unread", held_check)
    payload = packaged(tmp_path)
    app = client.app

    async def scenario():
        async def post():
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
                return await c.post("/packages/import", content=payload, headers=PACKAGE)

        posting = asyncio.create_task(post())
        try:
            assert await asyncio.to_thread(checking.wait, ANSWER_WITHIN_SECS)
            posting.cancel()
            await asyncio.sleep(0.2)
            held_while_checking = app.state.import_admissions.locked()
        finally:
            release.set()
        with contextlib.suppress(asyncio.CancelledError):
            await posting
        return held_while_checking, app.state.import_admissions.locked()

    held_while_checking, held_after = client.portal.call(scenario)

    assert held_while_checking
    assert not held_after
    assert imported_items() == []


def test_no_build_worker_is_refused_in_the_request(client, tmp_path, monkeypatch):
    # The real check, not the stand-in's, on an engine with no worker named.
    monkeypatch.setattr(importer, "require_builder", rebuild.require_builder)
    monkeypatch.setattr(settings, "worker_url", "")

    answer = client.post("/packages/import", content=packaged(tmp_path), headers=PACKAGE)

    assert answer.status_code == 503, answer.text
    assert "has none configured" in answer.json()["detail"]
    # Not a busy answer: asking again cannot work until the engine is set up.
    assert "Retry-After" not in answer.headers


def test_shutting_down_tells_the_jobs_before_the_turns_drain(tmp_path):
    # A job waiting for the import gate during the drain would otherwise take
    # its turn there and start a rebuild the shutdown then waits for.
    store = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "artifacts")
    app = create_app(store=store)
    seen = []

    class Turns:
        async def drain(self, grace: float) -> None:
            seen.append(packages_router.import_jobs(app).has_room(LOCAL.key))

    with TestClient(app):
        packages_router.import_jobs(app)
        app.state.turns = Turns()

    assert seen == [False]


def test_shutting_down_refuses_an_import_still_waiting_for_its_turn(tmp_path):
    store = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "artifacts")
    client = TestClient(create_app(store=store))
    client.__enter__()
    gate = client.app.state.import_gate
    client.portal.call(gate.acquire)
    answer = client.post("/packages/import", content=packaged(tmp_path), headers=PACKAGE)
    assert answer.status_code == 202, answer.text
    jobs = client.app.state.import_jobs

    closing = threading.Thread(target=client.__exit__, args=(None, None, None))
    closing.start()
    closing.join(ANSWER_WITHIN_SECS)
    stuck = closing.is_alive()
    if stuck:
        # Let the shutdown finish, so a failing run does not hang.
        client.portal.call(_release, gate)
        closing.join(ANSWER_WITHIN_SECS)

    assert not stuck, "shutting down waited on an import that had not started"
    job = jobs.read(LOCAL.key, answer.json()["id"])
    assert job is not None and job["state"] == "refused", job
    assert job["status"] == 503 and "shutting down" in job["detail"]
    assert imported_items() == []


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


async def _answer(deadline: float, closing: asyncio.Event) -> dict:
    return {"deadline": deadline}


async def _refuse(deadline: float, closing: asyncio.Event) -> dict:
    raise HTTPException(status_code=409, detail="taken", headers={"Retry-After": "5"})


async def _fail(deadline: float, closing: asyncio.Event) -> dict:
    raise OSError("/srv/secret/path is gone")


async def _until_closing(deadline: float, closing: asyncio.Event) -> dict:
    await closing.wait()
    return {}


def _jobs(clock=None, **bounds) -> Jobs:
    return Jobs(
        **{"max_pending": 4, "max_per_owner": 4, "max_held": 8, **bounds},
        keep_secs=60,
        deadline_secs=1,
        clock=clock or _Clock(),
    )


async def _settle(jobs: Jobs, owner: str, job_id: str) -> dict:
    for _ in range(100):
        view = jobs.read(owner, job_id)
        if view and view["state"] != "pending":
            return view
        await asyncio.sleep(0)
    raise AssertionError("never settled")


def test_a_settled_job_is_dropped_a_while_after_it_settles():
    async def scenario():
        clock = _Clock()
        jobs = _jobs(clock)
        job_id = jobs.start("alice", _answer)
        assert (await _settle(jobs, "alice", job_id))["state"] == "done"
        clock.now = 59
        kept = jobs.read("alice", job_id)
        clock.now = 60
        return kept, jobs.read("alice", job_id), jobs.has_room("alice")

    kept, dropped, room = asyncio.run(scenario())

    assert kept is not None and "deadline" in kept["result"]
    assert dropped is None
    assert room


def test_a_full_registry_starts_nothing_and_keeps_what_it_holds():
    async def scenario():
        jobs = _jobs(max_pending=1)
        running = jobs.start("alice", _until_closing)
        called = []

        def never(deadline: float, closing: asyncio.Event):
            called.append(deadline)
            return _answer(deadline, closing)

        with pytest.raises(JobsFull):
            jobs.start("bob", never)
        kept = jobs.read("alice", running)
        await asyncio.wait_for(jobs.close(), ANSWER_WITHIN_SECS)
        return called, kept

    called, kept = asyncio.run(scenario())

    assert called == []
    assert kept is not None and kept["state"] == "pending"


def test_a_caller_at_its_bound_gives_up_its_own_oldest_answer():
    async def scenario():
        jobs = _jobs(max_per_owner=2)
        clock = jobs._clock
        older = jobs.start("alice", _answer)
        await _settle(jobs, "alice", older)
        clock.now = 1
        read = jobs.start("alice", _answer)
        await _settle(jobs, "alice", read)
        bobs = jobs.start("bob", _answer)
        await _settle(jobs, "bob", bobs)
        # Alice has read both, so the older goes.
        third = jobs.start("alice", _answer)
        return [jobs.read("alice", j) for j in (older, read, third)], jobs.read("bob", bobs)

    (older, read, third), bobs = asyncio.run(scenario())

    assert older is None
    assert read is not None and third is not None
    assert bobs is not None


def test_an_unread_answer_outlasts_a_read_one():
    async def scenario():
        jobs = _jobs(max_per_owner=2)
        unread = jobs.start("alice", _answer)
        read = jobs.start("alice", _answer)
        await asyncio.sleep(0)
        await _settle(jobs, "alice", read)
        jobs.start("alice", _answer)
        # Read without counting as one: the registry's own view of it.
        return jobs._jobs.get(unread), jobs._jobs.get(read)

    unread, read = asyncio.run(scenario())

    assert unread is not None
    assert read is None


def test_closing_hands_running_work_the_signal_and_starts_nothing_more():
    async def scenario():
        jobs = _jobs()
        running = jobs.start("alice", _until_closing)
        await asyncio.sleep(0)
        await asyncio.wait_for(jobs.close(), ANSWER_WITHIN_SECS)
        return jobs.read("alice", running), jobs.has_room("alice")

    ended, room = asyncio.run(scenario())

    assert ended is not None and ended["state"] == "done"
    assert not room


def test_a_job_keeps_its_refusal_and_hides_an_unexpected_error():
    async def scenario():
        jobs = _jobs()
        refused = await _settle(jobs, "alice", jobs.start("alice", _refuse))
        failed = await _settle(jobs, "alice", jobs.start("alice", _fail))
        return refused, failed

    refused, failed = asyncio.run(scenario())

    assert refused["state"] == "refused"
    assert (refused["status"], refused["detail"], refused["retry_after"]) == (409, "taken", 5)
    assert failed["state"] == "refused" and failed["status"] == 500
    assert "/srv/secret" not in failed["detail"]


async def _refuse_until(deadline: float, closing: asyncio.Event) -> dict:
    raise HTTPException(
        status_code=503, detail="busy", headers={"Retry-After": "Wed, 21 Oct 2015 07:28:00 GMT"}
    )


async def _refuse_unreadably(deadline: float, closing: asyncio.Event) -> dict:
    # A superscript two is a digit to `str.isdigit` and not a number to `int`.
    raise HTTPException(status_code=503, detail="busy", headers={"Retry-After": "\u00b2"})


def _refusing_with(retry_after: str):
    async def refuse(deadline: float, closing: asyncio.Event) -> dict:
        raise HTTPException(status_code=503, detail="busy", headers={"Retry-After": retry_after})

    return refuse


def test_a_retry_after_dated_ahead_is_counted_from_now():
    ahead = format_datetime(datetime.now(UTC) + timedelta(seconds=120), usegmt=True)

    async def scenario():
        jobs = _jobs()
        return await _settle(jobs, "alice", jobs.start("alice", _refusing_with(ahead)))

    dated = asyncio.run(scenario())

    assert dated["status"] == 503 and 118 <= dated["retry_after"] <= 120


def test_a_retry_after_dated_in_no_zone_is_no_hint_and_still_a_503():
    # A -0000 date reads as naive, which cannot be counted from an aware now.
    async def scenario():
        jobs = _jobs()
        return await _settle(
            jobs, "alice", jobs.start("alice", _refusing_with("Wed, 21 Oct 2015 07:28:00 -0000"))
        )

    zoneless = asyncio.run(scenario())

    assert zoneless["status"] == 503 and "retry_after" not in zoneless


def test_a_retry_after_given_as_a_date_still_settles_the_job():
    # HTTP allows a date there. Read as a number, it raised inside the handler
    # and left the job pending for good, holding its owner's place.
    async def scenario():
        jobs = _jobs()
        dated = await _settle(jobs, "alice", jobs.start("alice", _refuse_until))
        unreadable = await _settle(jobs, "alice", jobs.start("alice", _refuse_unreadably))
        return dated, unreadable

    dated, unreadable = asyncio.run(scenario())

    # A date already past is no wait at all.
    assert (dated["status"], dated["retry_after"]) == (503, 0)
    assert unreadable["status"] == 503 and "retry_after" not in unreadable


def test_a_cancelled_job_settles_and_is_dropped_like_any_other():
    async def scenario():
        clock = _Clock()
        jobs = _jobs(clock, max_per_owner=1)
        job_id = jobs.start("alice", _until_closing)
        await asyncio.sleep(0)
        task = jobs._jobs[job_id].task
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        stopped = jobs.read("alice", job_id)
        clock.now = 60
        return task.cancelled(), stopped, jobs.read("alice", job_id), jobs.has_room("alice")

    cancelled, stopped, later, room = asyncio.run(scenario())

    # The cancellation goes on its way once the job has settled.
    assert cancelled
    assert stopped["state"] == "refused"
    assert (stopped["status"], stopped["detail"]) == (503, jobs_module.STOPPED)
    assert later is None
    assert room


def test_a_caller_whose_own_jobs_are_all_running_is_refused_and_others_are_not():
    async def scenario():
        jobs = _jobs(max_per_owner=1)
        jobs.start("alice", _until_closing)
        room = jobs.has_room("alice"), jobs.has_room("bob")
        with pytest.raises(JobsFull):
            jobs.start("alice", _answer)
        bobs = jobs.start("bob", _answer)
        bobs_view = await _settle(jobs, "bob", bobs)
        await asyncio.wait_for(jobs.close(), ANSWER_WITHIN_SECS)
        return room, bobs_view

    (alices_room, bobs_room), bobs = asyncio.run(scenario())

    assert not alices_room
    assert bobs_room
    assert bobs["state"] == "done"


def test_a_caller_at_its_bound_makes_room_from_its_own_jobs_not_anothers():
    # With the registry near its own bound too, dropping the oldest settled job
    # of anyone's would take the other caller's answer.
    async def scenario():
        jobs = _jobs(max_pending=2, max_per_owner=2, max_held=3)
        clock = jobs._clock
        alices = jobs.start("alice", _answer)
        await _settle(jobs, "alice", alices)
        bobs = []
        for n in range(2):
            clock.now = n + 1
            bobs.append(jobs.start("bob", _answer))
            await _settle(jobs, "bob", bobs[-1])
        clock.now = 3
        third = jobs.start("bob", _answer)
        await _settle(jobs, "bob", third)
        return jobs.read("alice", alices), [jobs.read("bob", j) for j in (*bobs, third)]

    alices, (oldest, newer, third) = asyncio.run(scenario())

    assert alices is not None
    assert oldest is None
    assert newer is not None and third is not None


def test_past_the_bound_on_all_held_the_oldest_settled_job_of_anyones_is_dropped():
    async def scenario():
        jobs = _jobs(max_pending=1, max_per_owner=4, max_held=2)
        clock = jobs._clock
        alices = jobs.start("alice", _answer)
        await _settle(jobs, "alice", alices)
        clock.now = 1
        bobs = jobs.start("bob", _answer)
        await _settle(jobs, "bob", bobs)
        clock.now = 2
        carols = jobs.start("carol", _answer)
        await _settle(jobs, "carol", carols)
        return (
            jobs.read("alice", alices),
            jobs.read("bob", bobs),
            jobs.read("carol", carols),
            len(jobs._jobs),
        )

    alices, bobs, carols, held = asyncio.run(scenario())

    assert alices is None
    assert bobs is not None and carols is not None
    assert held == 2


class _Halt(BaseException):
    """Neither an error nor a cancellation: what else can end a coroutine."""


def test_a_job_ended_by_anything_else_still_settles():
    async def interrupted(deadline: float, closing: asyncio.Event) -> dict:
        raise _Halt

    async def scenario():
        jobs = _jobs()
        job_id = jobs.start("alice", interrupted)
        task = jobs._jobs[job_id].task
        with contextlib.suppress(_Halt):
            await task
        return jobs.read("alice", job_id), jobs._jobs[job_id].settled_at

    view, settled_at = asyncio.run(scenario())

    assert view["state"] == "refused" and view["detail"] == UNEXPECTED_FAILURE
    assert settled_at is not None
