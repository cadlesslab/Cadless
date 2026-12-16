"""The directories the routes build a version in, held where they are made."""

from __future__ import annotations

import asyncio
import contextlib
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import backend.routers.generation as gen
from backend import run_dir, version_solid
from backend.app import create_app
from backend.routers import versions
from cadless.pipeline import GenerationResult
from cadless.store import Store
from tests.chat_api_helpers import (
    ScriptedProvider,
    StubPipeline,
    _install,
    _stream_chat,
    _text_turn,
    _tool_turn,
)

pytestmark = pytest.mark.skipif(
    not os.path.isdir("/proc/self/fd"), reason="a descriptor is named only where /proc is"
)

CODE = 'params = {"size": 10}\nresult = None\n'
PLANTED = b"not the API's"


@pytest.fixture
def store(tmp_path):
    made = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "artifacts")
    asyncio.run(made.init())
    return made


@pytest.fixture
def client(store):
    with TestClient(create_app(store=store)) as c:
        yield c


@pytest.fixture
def elsewhere(tmp_path):
    made = tmp_path / "elsewhere"
    made.mkdir()
    return made


def _swap_staging(store: Store, elsewhere: Path) -> None:
    """Put a link to ``elsewhere`` in place of ``_staging``, with a directory there
    under each run's name, holding a file of its own."""
    artifacts = Path(store.artifacts_dir).resolve()
    (artifacts / "_staging").rename(artifacts / "moved")
    for run in (artifacts / "moved").iterdir():
        (elsewhere / run.name).mkdir()
        (elsewhere / run.name / "kept").write_bytes(PLANTED)
    (artifacts / "_staging").symlink_to(elsewhere)


def _left_as_planted(elsewhere: Path) -> bool:
    found = sorted(elsewhere.rglob("*"))
    return bool(found) and all(
        (p.is_dir() and [q.name for q in p.iterdir()] == ["kept"])
        or (p.name == "kept" and p.read_bytes() == PLANTED)
        for p in found
    )


def _project(store: Store) -> tuple[int, int]:
    async def go():
        project = await store.create_project("P")
        version = await store.add_version(
            project.id,
            "a cube",
            CODE,
            ok=True,
            volume=1000.0,
            bbox=(10, 10, 10),
            parameters={"size": 10},
        )
        await store.set_current_version(project.id, version.id)
        return project.id, version.id

    return asyncio.run(go())


def _kinds(client, version_id: int) -> set[str]:
    return {a["kind"] for a in client.get(f"/versions/{version_id}").json()["artifacts"]}


def test_a_run_s_files_reach_the_directory_made_whatever_staging_leads_to_since(store, elsewhere):
    with run_dir.made_run(store.artifacts_dir) as run:
        _swap_staging(store, elsewhere)
        (run / "model.stl").write_bytes(b"solid")
        moved = Path(store.artifacts_dir).resolve() / "moved"
        assert [p.name for p in next(moved.iterdir()).iterdir()] == ["model.stl"]

    assert _left_as_planted(elsewhere)
    assert list(moved.iterdir()) == []


def test_a_generation_with_staging_swapped_for_a_link_writes_and_removes_nothing_there(
    client, store, elsewhere, monkeypatch
):
    def built(intent, export_dir, on_progress=None, prior_code=None, export_scale=1.0):
        _swap_staging(store, elsewhere)
        (Path(export_dir) / "model.glb").write_bytes(b"glTF")
        return GenerationResult(ok=True, intent=intent, code=CODE, volume=10.0, attempts=[])

    monkeypatch.setattr(gen, "generate_cad", built)
    pid = client.post("/projects", json={"name": "P"}).json()["id"]

    made = client.post(f"/projects/{pid}/generate", json={"prompt": "a bar"}).json()["version"]

    assert _kinds(client, made["id"]) == {"glb"}
    assert _left_as_planted(elsewhere)


def test_a_param_edit_with_staging_swapped_for_a_link_writes_and_removes_nothing_there(
    client, store, elsewhere, monkeypatch
):
    def rebuilt(code, *, export_dir, export_scale=1.0, **_asked):
        _swap_staging(store, elsewhere)
        (Path(export_dir) / "model.glb").write_bytes(b"glTF")
        res = SimpleNamespace(volume=8000.0, bbox=(20, 20, 20), parts=None, toolchain=None)
        return SimpleNamespace(ok=True, error=None, result=res, assembly=None)

    monkeypatch.setattr(versions, "rebuild", rebuilt)
    _, vid = _project(store)

    made = client.post(f"/versions/{vid}/reparametrize", json={"params": {"size": 20}})

    assert made.status_code == 200, made.text
    assert _kinds(client, made.json()["version"]["id"]) == {"glb"}
    assert _left_as_planted(elsewhere)


def test_a_rerun_with_staging_swapped_for_a_link_writes_and_removes_nothing_there(
    client, store, elsewhere, monkeypatch
):
    def ran(code, *, export_dir, export_scale=1.0, **_asked):
        _swap_staging(store, elsewhere)
        (Path(export_dir) / "model.glb").write_bytes(b"glTF")
        return SimpleNamespace(
            ok=True, error=None, toolchain=None, volume=1000.0, bbox=(10, 10, 10), parts=None
        )

    monkeypatch.setattr(versions, "run_code", ran)
    _, vid = _project(store)

    rerun = client.post(f"/versions/{vid}/rerun")

    assert rerun.status_code == 200, rerun.text
    assert "glb" in _kinds(client, vid)
    assert _left_as_planted(elsewhere)


def test_a_turn_with_staging_swapped_for_a_link_writes_and_removes_nothing_there(
    client, store, elsewhere, monkeypatch
):
    class Swapped(StubPipeline):
        def run(self, intent, export_dir=None, **asked):
            _swap_staging(store, elsewhere)
            return super().run(intent, export_dir=export_dir, **asked)

    provider = ScriptedProvider(
        [
            _tool_turn(tool_use_id="tu-1", name="generate_model", tool_input={"spec": "a cube"}),
            _text_turn("Built."),
        ]
    )
    _install(monkeypatch, provider, pipeline=Swapped())
    pid = client.post("/projects", json={"name": "P"}).json()["id"]

    events = _stream_chat(client, pid)

    made = next(e for e in events if e["event"] == "tool_result")["version_id"]
    assert _kinds(client, made) == {"glb", "step"}
    assert _left_as_planted(elsewhere)


def test_a_solid_is_set_apart_in_the_directory_its_run_was_made_in(store, elsewhere):
    with run_dir.made_run(store.artifacts_dir) as run:
        (run / "solid.brep").write_bytes(b"brep")
        _swap_staging(store, elsewhere)
        parent, name, _ = version_solid._set_apart(run, store.artifacts_dir)
    try:
        moved = Path(store.artifacts_dir).resolve() / "moved"
        assert [p.name for p in (moved / name).iterdir()] == ["solid.brep"]
        assert _left_as_planted(elsewhere)
    finally:
        os.close(parent)


def test_a_worker_s_files_are_taken_into_the_directory_made_after_staging_is_swapped(
    store, elsewhere, monkeypatch
):
    import json
    import urllib.request

    from cadless.config import Settings
    from cadless.worker import run_code
    from tests.test_worker_remote import _Reply

    def worker(req, timeout=None):
        where = Path(json.loads(req.data.decode())["export_dir"])
        (where / "model.glb").write_bytes(b"glTF")
        _swap_staging(store, elsewhere)
        return _Reply(
            {"ok": True, "volume": 8.0, "bbox": [2, 2, 2], "glb_path": str(where / "model.glb")}
        )

    monkeypatch.setattr(urllib.request, "urlopen", worker)

    with run_dir.made_run(store.artifacts_dir) as run:
        res = run_code(
            "result = 1", export_dir=str(run), config=Settings(worker_url="http://w:9000")
        )
        moved = Path(store.artifacts_dir).resolve() / "moved"
        assert [p.name for p in next(moved.iterdir()).iterdir()] == ["model.glb"]

    assert res.ok, res.error
    assert _left_as_planted(elsewhere)


@pytest.mark.build123d
def test_a_local_build_into_the_directory_made_is_named_as_given(store):
    """The child cannot reach this process's descriptor by its name, so it is handed
    where the directory resolves to; what it reports is named as given."""
    from cadless.worker import run_code

    with run_dir.made_run(store.artifacts_dir) as run:
        res = run_code("from build123d import *\nresult = Box(1, 2, 3)", export_dir=str(run))

        assert res.ok, res.error
        assert Path(res.stl_path) == run / "model.stl"
        assert (run / "model.stl").is_file()


def test_a_run_cancelled_mid_build_keeps_its_name_from_the_next_run(store):
    """A cancelled handler's thread goes on naming its run: the next run made is
    not reached by that name while it runs, and the run goes once it ends."""
    import asyncio
    import threading

    started, finish = threading.Event(), threading.Event()

    def build(into: str) -> None:
        started.set()
        finish.wait(10)
        Path(into, "late.txt").write_text("a")

    async def handler(named: list[str]) -> None:
        with run_dir.made_run(store.artifacts_dir) as run:
            named.append(str(run))
            await run_dir.in_thread(build, str(run))

    async def scenario() -> tuple[str, str, list[str]]:
        named: list[str] = []
        task = asyncio.create_task(handler(named))
        await asyncio.to_thread(started.wait, 10)
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        with run_dir.made_run(store.artifacts_dir) as later:
            finish.set()
            await asyncio.sleep(0.5)
            return named[0], str(later), sorted(os.listdir(later))

    stale, later, seen = asyncio.run(scenario())

    assert stale != later
    assert seen == []
    assert os.listdir(Path(store.artifacts_dir).resolve() / "_staging") == []


def test_work_handed_to_the_loop_holds_its_run_until_it_is_done(store):
    """Counted from the handover: work still waiting when the run is let go keeps
    it open, and once it is closed, work handed over is dropped."""
    import asyncio
    import threading

    go = threading.Event()
    run = run_dir.HeldRun(store.artifacts_dir)

    async def work() -> list[str]:
        await asyncio.to_thread(go.wait, 10)
        return await run_dir.in_thread(os.listdir, str(run.path))

    async def scenario() -> tuple[bool, list[str], bool, object]:
        loop = asyncio.get_running_loop()
        handed = await asyncio.to_thread(run_dir.hand_over, run, work(), loop)
        run.close_when_idle()
        open_while_waiting = os.path.isdir(run.path)
        go.set()
        seen = await asyncio.wrap_future(handed)
        closed_after = not os.path.exists(run.path)
        late = await asyncio.to_thread(run_dir.hand_over, run, work(), loop)
        return open_while_waiting, seen, closed_after, late

    open_while_waiting, seen, closed_after, late = asyncio.run(scenario())

    assert open_while_waiting
    assert seen == []
    assert closed_after
    assert late is None


def test_a_run_closed_twice_closes_its_descriptors_once(store):
    """A second close must not close numbers that belong to other files by then."""
    run = run_dir.HeldRun(store.artifacts_dir)
    run.close()
    other = os.open(store.artifacts_dir, os.O_RDONLY | os.O_DIRECTORY)
    try:
        run.close()
        os.fstat(other)
    finally:
        os.close(other)


def test_a_worker_s_files_are_taken_into_a_directory_under_the_run_after_staging_is_swapped(
    store, elsewhere, monkeypatch
):
    import json
    import urllib.request

    from cadless.config import Settings
    from cadless.worker import run_code
    from tests.test_worker_remote import _Reply

    def worker(req, timeout=None):
        where = Path(json.loads(req.data.decode())["export_dir"])
        (where / "model.glb").write_bytes(b"glTF")
        _swap_staging(store, elsewhere)
        return _Reply(
            {"ok": True, "volume": 8.0, "bbox": [2, 2, 2], "glb_path": str(where / "model.glb")}
        )

    monkeypatch.setattr(urllib.request, "urlopen", worker)

    with run_dir.made_run(store.artifacts_dir) as run:
        res = run_code(
            "result = 1", export_dir=str(run / "1"), config=Settings(worker_url="http://w:9000")
        )
        moved = Path(store.artifacts_dir).resolve() / "moved"
        assert [p.name for p in (next(moved.iterdir()) / "1").iterdir()] == ["model.glb"]

    assert res.ok, res.error
    assert not list(elsewhere.rglob("model.glb"))


def test_a_failed_build_s_files_are_removed_from_the_directory_made_not_where_a_link_leads(
    store, tmp_path
):
    from cadless.staging import build_files_in, remove_written_since

    victim = tmp_path / "victim"
    victim.mkdir()
    (victim / "model.step").write_bytes(b"theirs")
    with run_dir.made_run(store.artifacts_dir) as run:
        (run / "1").mkdir()
        before = build_files_in(str(run / "1"))
        (run / "1" / "model.step").write_bytes(b"cut short")
        os.rename(run / "1", run / "moved")
        (run / "1").symlink_to(victim)
        # Through the run held, its entry "1" is the link now: nothing is followed.
        remove_written_since(str(run / "1"), before)

        assert (victim / "model.step").read_bytes() == b"theirs"


def test_a_turn_s_candidate_directory_under_its_run_that_is_a_link_is_refused(store, tmp_path):
    from backend.routers.chat import _built_in

    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "model.glb").write_bytes(b"glTF")
    with run_dir.made_run(store.artifacts_dir) as run:
        (run / "candidate-0").symlink_to(elsewhere)

        assert _built_in(run, str(run / "candidate-0" / "model.glb")) is None
