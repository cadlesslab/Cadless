"""A built version's solid kept in the solid store, and the version's root key."""

from __future__ import annotations

import asyncio
import itertools
import json
import logging
import os
import sqlite3
import threading
import time
from pathlib import Path

import aiosqlite
import pytest
from fastapi.testclient import TestClient

import backend.routers.generation as gen
from backend import solid_tasks, version_solid
from backend.app import create_app
from backend.routers import chat, versions
from backend.solid_tasks import SolidTasks
from backend.turns import TurnRegistry
from backend.version_solid import keep_solid
from cadless import solid_store
from cadless.config import settings
from cadless.identity import LOCAL, SYSTEM_KEY, Principal
from cadless.item_key import helpers_called, toolchain_identity
from cadless.members import node_count
from cadless.pipeline import GenerationResult
from cadless.scoped_store import ScopedStore
from cadless.solid_store import LEVELS, Measured, Measurement, Mesh, SolidRefused, SolidStore
from cadless.store import Store
from tests.chat_api_helpers import (
    ScriptedProvider,
    StubPipeline,
    _install,
    _messages,
    _stream_chat,
    _text_turn,
    _tool_turn,
)
from tests.kit_helpers import placing

A, B = "user-a", "user-b"
CODE = 'params = {"w": 10.0, "n": 2}\nresult = Box(params["w"], 1, 1)\n'
PARAMS = {"w": 10.0, "n": 2}
TYPES = {"w": "float", "n": "int"}


def _elsewhere(helpers: frozenset[str] = frozenset()) -> str:
    """The toolchain the worker stood in for here builds on: another build123d's
    than this process's, so only a route passing on what its build named stores."""
    return ";".join(["build123d=build123d==0.0.1", *toolchain_identity(helpers).split(";")[1:]])


#: The toolchain a build of ``CODE`` names, which the store here keys it with.
BUILT_ON = _elsewhere(helpers_called(CODE))
_FACTS = Measured(6.0, (1.0, 2.0, 3.0), True)
#: How long a held measurement waits to be let go before it answers anyway: so
#: a route that waits on it answers late, with its root kept, rather than never.
_HELD_S = 5.0


@pytest.fixture(autouse=True)
def _no_catalog(monkeypatch, tmp_path):
    # An app started here loads no catalog: no test here reads one, and loading
    # the bundled one is most of what starting an app costs.
    monkeypatch.setattr(settings, "catalog_root", tmp_path / "catalog")


@pytest.fixture
def store(tmp_path):
    made = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "artifacts")
    asyncio.run(made.init())
    return made


@pytest.fixture
def solids(tmp_path, monkeypatch):
    """The store every writer is handed, measuring by a stand-in, and what it measured."""
    measured = []

    def measure(solid, into):
        measured.append(solid)
        meshes = []
        for level, file in enumerate(LEVELS):
            written = os.open(file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644, dir_fd=into)
            with open(written, "wb") as out:
                out.write(b"#" * (len(LEVELS) - level))
            meshes.append(Mesh(level, file, 0.1 * (level + 1), 0.1, 1, "stand-in"))
        return Measurement(_FACTS, tuple(meshes))

    made = SolidStore(
        tmp_path / "data" / "solids",
        staging_root=tmp_path / "data" / "worker-staging",
        cap=1 << 20,
        measure=measure,
        toolchain=_elsewhere,
    )
    monkeypatch.setattr(SolidStore, "for_settings", classmethod(lambda cls, config=None: made))
    # A worker for the writer alone: a build asked of one would go to it.
    monkeypatch.setattr(
        version_solid, "settings", settings.model_copy(update={"worker_url": "http://w.invalid"})
    )
    return made, measured


@pytest.fixture
def held(solids, monkeypatch):
    """A measurement that waits to be let go: set when it starts, and the event that lets it go."""
    made, _ = solids
    measuring, release = threading.Event(), threading.Event()
    original = made.measure

    def measure(solid, into):
        measuring.set()
        release.wait(_HELD_S)
        return original(solid, into)

    monkeypatch.setattr(made, "measure", measure)
    yield measuring, release
    release.set()


def _run(path: Path, files: dict[str, bytes]) -> Path:
    path.mkdir(parents=True)
    for name, data in files.items():
        (path / name).write_bytes(data)
    return path


def _version(store: Store, owner: str, code: str = CODE, parts: list[dict] | None = None):
    async def go():
        project = await store.create_project("p", owner=owner)
        return await store.add_version(project.id, "a bar", code, True, parts=parts, owner=owner)

    return asyncio.run(go())


def _read(store: Store, version_id: int):
    return asyncio.run(store.get_version(version_id))


# ---- the store's capability --------------------------------------------------


def test_a_kept_solid_is_held_by_its_version_and_is_its_root(store, solids, tmp_path):
    made, _ = solids
    version = _version(store, A)
    source = _run(tmp_path / "s", {"solid.brep": b"brep"})

    key = asyncio.run(
        store.keep_version_solid(
            version.id,
            made,
            source,
            recipe=CODE,
            params=PARAMS,
            types=TYPES,
            built_on=BUILT_ON,
            owner=A,
        )
    )

    assert _read(store, version.id).root_key == key
    assert asyncio.run(store.node_holders(key)) == [f"version:{version.id}"]
    assert made.entry(key) is not None


def test_another_owner_s_version_is_refused_before_anything_is_stored(store, solids, tmp_path):
    made, measured = solids
    version = _version(store, A)
    source = _run(tmp_path / "s", {"solid.brep": b"brep"})

    with pytest.raises(LookupError):
        asyncio.run(
            store.keep_version_solid(
                version.id,
                made,
                source,
                recipe=CODE,
                params=PARAMS,
                types=TYPES,
                built_on=BUILT_ON,
                owner=B,
            )
        )

    assert measured == []
    assert not made.root.exists()
    assert _read(store, version.id).root_key is None


def test_a_version_its_owner_may_read_but_not_write_is_refused(store, solids, tmp_path):
    made, measured = solids
    shipped = _version(store, SYSTEM_KEY)
    source = _run(tmp_path / "s", {"solid.brep": b"brep"})

    assert asyncio.run(store.get_version(shipped.id, owner=A)) is not None
    with pytest.raises(LookupError):
        asyncio.run(
            store.keep_version_solid(
                shipped.id,
                made,
                source,
                recipe=CODE,
                params=PARAMS,
                types=TYPES,
                built_on=BUILT_ON,
                owner=A,
            )
        )

    assert measured == []
    assert _read(store, shipped.id).root_key is None


def _before_it_is_recorded(monkeypatch, step):
    """Await ``step`` with what a put stored once its rows are written, before its root is."""
    stored = solid_store.store_solid

    async def step_first(*args, then, **kwargs):
        async def stepped(done):
            await step(done)
            await then(done)

        return await stored(*args, then=stepped, **kwargs)

    monkeypatch.setattr(solid_store, "store_solid", step_first)


def _kept_late(store, solids, version, source):
    made, _ = solids
    return store.keep_version_solid(
        version.id,
        made,
        source,
        recipe=CODE,
        params=PARAMS,
        types=TYPES,
        built_on=BUILT_ON,
        owner=A,
    )


def test_a_node_retired_before_it_is_recorded_is_no_root(store, solids, tmp_path, monkeypatch):
    version = _version(store, A)
    _before_it_is_recorded(monkeypatch, lambda done: store.forget_node(done.key))

    with pytest.raises(LookupError):
        asyncio.run(_kept_late(store, solids, version, _run(tmp_path / "s", {"solid.brep": b"b"})))

    assert _read(store, version.id).root_key is None


def test_a_keep_its_project_outlived_leaves_a_node_another_version_holds(
    store, solids, tmp_path, monkeypatch
):
    other, late = _version(store, A), _version(store, A)
    _keep(store, other, _run(tmp_path / "r", {"solid.brep": b"brep"}))
    _before_it_is_recorded(monkeypatch, lambda done: store.delete_project(late.project_id))

    with pytest.raises(LookupError):
        asyncio.run(_kept_late(store, solids, late, _run(tmp_path / "s", {"solid.brep": b"b"})))

    assert _kept(store, solids)
    assert asyncio.run(store.node_holders(_key(solids))) == [f"version:{other.id}"]


def test_a_keep_its_project_outlived_keeps_a_node_an_item_is_keyed_by(
    store, solids, tmp_path, monkeypatch
):
    late = _version(store, A)

    async def keyed_then_deleted(done):
        await _member_of(store, "c" * 64, done.key)
        await store.delete_project(late.project_id)

    _before_it_is_recorded(monkeypatch, keyed_then_deleted)

    # A lookup error, as for any version gone by then: the item keeps the node.
    with pytest.raises(LookupError):
        asyncio.run(_kept_late(store, solids, late, _run(tmp_path / "s", {"solid.brep": b"b"})))

    assert _kept(store, solids)


# ---- the writer --------------------------------------------------------------


def _keep(store, version, run_dir, code=CODE, owner=A):
    """Keep the solid in ``run_dir`` for ``version``, built on the toolchain it is keyed
    with, wait until it is stored, and return its root."""

    async def go():
        tasks = SolidTasks(store)
        scoped = ScopedStore(store, Principal(owner))
        named = _elsewhere(helpers_called(code))
        await keep_solid(tasks, scoped, version.id, run_dir, code, built_on=named)
        await tasks.drain()

    asyncio.run(go())
    return _read(store, version.id).root_key


def test_two_versions_of_one_script_store_its_solid_once_held_by_both(store, solids, tmp_path):
    made, measured = solids
    first, second = _version(store, A), _version(store, A)

    keys = [
        _keep(store, version, _run(tmp_path / f"r{n}", {"solid.brep": b"brep"}))
        for n, version in enumerate((first, second))
    ]

    assert keys[0] is not None and keys[0] == keys[1]
    assert len(measured) == 1
    assert asyncio.run(store.node_holders(keys[0])) == sorted(
        [f"version:{first.id}", f"version:{second.id}"]
    )
    assert [_read(store, v.id).root_key for v in (first, second)] == keys


def test_the_solid_is_stored_with_its_meshes_and_the_build_s_exports_are_left(
    store, solids, tmp_path
):
    made, _ = solids
    version = _version(store, A)
    run_dir = _run(
        tmp_path / "r", {"solid.brep": b"brep", "model.glb": b"glb", "model.step": b"step"}
    )

    key = _keep(store, version, run_dir)

    blobs = asyncio.run(store.get_node(key)).blobs
    assert sorted(b.kind for b in blobs) == ["brep", "glb", "glb", "glb"]
    assert (made.entry(key) / "model.glb").read_bytes() == b"###"
    assert sorted(p.name for p in run_dir.iterdir()) == ["model.glb", "model.step"]


def test_nothing_set_apart_is_left_once_a_solid_is_stored(store, solids, tmp_path):
    _keep(store, _version(store, A), _run(tmp_path / "r", {"solid.brep": b"brep"}))

    assert list((tmp_path / "artifacts" / "_staging").iterdir()) == []


def test_a_build_that_left_no_solid_records_no_root(store, solids, tmp_path):
    made, measured = solids
    version = _version(store, A)

    assert _keep(store, version, _run(tmp_path / "r", {"model_p0.glb": b"glb"})) is None

    assert measured == []
    assert not made.root.exists()
    assert _read(store, version.id).root_key is None


def test_a_solid_that_is_refused_leaves_the_version_as_it_was(
    store, solids, tmp_path, monkeypatch, caplog
):
    made, _ = solids

    def refused(solid, into):
        raise SolidRefused("no worker measured the solid")

    monkeypatch.setattr(made, "measure", refused)
    version = _version(store, A)
    run_dir = _run(tmp_path / "r", {"solid.brep": b"brep", "model.glb": b"glb"})

    with caplog.at_level(logging.INFO, logger=version_solid.__name__):
        assert _keep(store, version, run_dir) is None

    # At info: a refusal is the store answering as it should.
    [said] = [r for r in caplog.records if "no worker measured the solid" in r.getMessage()]
    assert said.levelno == logging.INFO
    assert _read(store, version.id) == version
    assert sorted(p.name for p in run_dir.iterdir()) == ["model.glb"]


def test_with_no_worker_nothing_is_set_apart_or_stored(store, solids, tmp_path, monkeypatch):
    made, _ = solids
    monkeypatch.setattr(version_solid, "settings", settings.model_copy(update={"worker_url": ""}))
    version = _version(store, A)
    run_dir = _run(tmp_path / "r", {"solid.brep": b"brep"})

    assert _keep(store, version, run_dir) is None

    assert sorted(p.name for p in run_dir.iterdir()) == ["solid.brep"]
    assert not made.root.exists()


def test_a_script_no_key_names_records_no_root(store, solids, tmp_path):
    _, measured = solids
    drawn = 'result = Text("a", 5)\n'
    version = _version(store, A, code=drawn)

    assert _keep(store, version, _run(tmp_path / "r", {"solid.brep": b"b"}), code=drawn) is None

    assert measured == []
    assert _read(store, version.id).root_key is None


def test_a_fault_while_storing_never_fails_the_version(
    store, solids, tmp_path, monkeypatch, caplog
):
    async def broken(self, *args, **kwargs):
        raise RuntimeError("the disk went away")

    monkeypatch.setattr(ScopedStore, "keep_version_solid", broken)
    version = _version(store, A)

    with caplog.at_level(logging.INFO, logger=version_solid.__name__):
        assert _keep(store, version, _run(tmp_path / "r", {"solid.brep": b"b"})) is None

    # At warning: a fault is something gone wrong.
    [said] = [r for r in caplog.records if "could not be stored" in r.getMessage()]
    assert said.levelno == logging.WARNING


# ---- the routes that save a version ------------------------------------------


@pytest.fixture
def client(store):
    with TestClient(create_app(store=store)) as c:
        yield c


def _drained(client):
    """Wait until every solid the app is still storing is stored, or given up."""
    client.portal.call(client.app.state.solid_tasks.drain)


def _current_when_kept(store, monkeypatch, module):
    """Whether each version was current already when its solid was kept: a list, one per call."""
    seen = []
    real = module.keep_solid

    async def spy(tasks, scoped, version_id, run_dir, code, *, built_on):
        version = await store.get_version(version_id)
        project = await store.get_project(version.project_id)
        seen.append(project.current_version_id == version_id)
        return await real(tasks, scoped, version_id, run_dir, code, built_on=built_on)

    monkeypatch.setattr(module, "keep_solid", spy)
    return seen


def _holds(store, version_id):
    root = _read(store, version_id).root_key
    return root is not None and asyncio.run(store.node_holders(root)) == [f"version:{version_id}"]


def _built(intent, export_dir, on_progress=None, prior_code=None, export_scale=1.0):
    (Path(export_dir) / "model.glb").write_bytes(b"glTF")
    (Path(export_dir) / "solid.brep").write_bytes(b"brep")
    return GenerationResult(
        ok=True, intent=intent, code=CODE, volume=10.0, attempts=[], toolchain=BUILT_ON
    )


def test_a_generated_version_records_its_solid(client, store, solids, monkeypatch):
    monkeypatch.setattr(gen, "generate_cad", _built)
    current = _current_when_kept(store, monkeypatch, gen)
    pid = client.post("/projects", json={"name": "P"}).json()["id"]

    version = client.post(f"/projects/{pid}/generate", json={"prompt": "a bar"}).json()["version"]
    _drained(client)

    assert _holds(store, version["id"])
    assert current == [True]


def test_a_generation_is_done_while_its_solid_is_still_being_stored(
    client, store, solids, held, monkeypatch
):
    _, release = held
    monkeypatch.setattr(gen, "generate_cad", _built)
    pid = client.post("/projects", json={"name": "P"}).json()["id"]

    with client.stream("GET", f"/projects/{pid}/generate/stream", params={"prompt": "a"}) as r:
        events = [json.loads(line[5:]) for line in r.iter_lines() if line.startswith("data:")]
    [done] = [event for event in events if event["event"] == "done"]

    assert done["ok"] is True
    assert _read(store, done["version_id"]).root_key is None
    release.set()
    _drained(client)
    assert _holds(store, done["version_id"])


def test_a_generated_version_s_turn_is_settled_before_its_solid_is_kept(
    client, store, solids, monkeypatch
):
    def built(intent, export_dir, on_progress=None, prior_code=None, export_scale=1.0):
        (Path(export_dir) / "solid.brep").write_bytes(b"brep")
        return GenerationResult(ok=True, intent=intent, code=CODE, volume=10.0, attempts=[])

    monkeypatch.setattr(gen, "generate_cad", built)
    settled = []

    async def spy(tasks, scoped, version_id, run_dir, code, *, built_on):
        version = await store.get_version(version_id)
        session = await store.get_or_create_session(version.project_id)
        replies = [m for m in await store.list_messages(session.id) if m.version_id == version_id]
        settled.append([m.status for m in replies])

    monkeypatch.setattr(gen, "keep_solid", spy)
    pid = client.post("/projects", json={"name": "P"}).json()["id"]

    client.post(f"/projects/{pid}/generate", json={"prompt": "a bar"})

    assert settled == [["ok"]]


_BOX = 'from build123d import *\nparams = {"size": 10}\nresult = Box(params["size"], 2, 3)\n'


@pytest.fixture
def on_the_worker(monkeypatch):
    """A rebuild whose result names its toolchain as the worker's reply would: run in
    this process, it names none."""
    real = versions.rebuild

    def rebuilt(code, **kwargs):
        made = real(code, **kwargs)
        made.result.toolchain = _elsewhere(helpers_called(code))
        return made

    monkeypatch.setattr(versions, "rebuild", rebuilt)


def _a_box(store):
    async def seed():
        project = await store.create_project("P")
        return await store.add_version(project.id, "a box", _BOX, True, parameters={"size": 10})

    return asyncio.run(seed())


def test_a_reparametrized_version_records_its_solid(
    client, store, solids, on_the_worker, monkeypatch
):
    version = _a_box(store)
    current = _current_when_kept(store, monkeypatch, versions)

    reply = client.post(f"/versions/{version.id}/reparametrize", json={"params": {"size": 12}})
    _drained(client)

    assert reply.status_code == 200, reply.text
    assert _holds(store, reply.json()["version"]["id"])
    assert current == [True]


def test_a_change_of_params_answers_while_its_solid_is_still_being_stored(
    client, store, solids, held, on_the_worker
):
    _, release = held
    version = _a_box(store)

    reply = client.post(f"/versions/{version.id}/reparametrize", json={"params": {"size": 12}})

    assert reply.status_code == 200, reply.text
    made = reply.json()["version"]["id"]
    assert _read(store, made).root_key is None
    release.set()
    _drained(client)
    assert _holds(store, made)


def test_a_chat_built_version_records_its_solid(store, solids, tmp_path, monkeypatch):
    current = _current_when_kept(store, monkeypatch, chat)
    staging = tmp_path / "staging"
    built = _run(staging, {"model.glb": b"glTF", "solid.brep": b"brep"})
    payload = {
        "ok": True,
        "code": CODE,
        "thumbnail": str(built / "model.glb"),
        "toolchain": BUILT_ON,
    }

    async def go():
        tasks = SolidTasks(store)
        project = await store.create_project("P")
        made = await chat._persist_tool_version(
            store, project.id, "a bar", payload, staging=staging, solid_tasks=tasks
        )
        await tasks.drain()
        return made

    assert _holds(store, asyncio.run(go()))
    assert current == [True]


class _SolidPipeline(StubPipeline):
    """The stand-in build, leaving a solid beside its exports as a build of one part does."""

    def run(self, intent, export_dir=None, *args, **kwargs):
        result = super().run(intent, export_dir, *args, **kwargs)
        (Path(export_dir) / "solid.brep").write_bytes(b"brep")
        result.toolchain = _elsewhere(helpers_called(result.code))
        return result


def test_a_chat_turn_settles_ok_while_its_solid_is_still_being_stored(
    client, store, solids, held, monkeypatch
):
    """The turn's thread waits only so long for a write, and its settle takes the
    write lock the write holds: a turn that settles, and settles ok, while the solid
    is still being stored waited on neither."""
    _, release = held
    provider = ScriptedProvider(
        [
            _tool_turn(tool_use_id="tu-1", name="generate_model", tool_input={"spec": "a cube"}),
            _text_turn("Done."),
        ]
    )
    _install(monkeypatch, provider, _SolidPipeline())
    monkeypatch.setattr(chat, "_BRIDGE_TIMEOUT_S", 2.0)
    pid = client.post("/projects", json={"name": "P"}).json()["id"]

    events = _stream_chat(client, pid)

    assert not [event for event in events if event.get("event") == "error"]
    [reply] = [m for m in _messages(store, pid) if m.role == "assistant"]
    assert (reply.status, reply.version_id is not None) == ("ok", True)
    assert _read(store, reply.version_id).root_key is None
    release.set()
    _drained(client)
    assert _holds(store, reply.version_id)


# ---- a deleted project lets go ----------------------------------------------


def _key(solids) -> str:
    made, _ = solids
    return made.key_of(CODE, PARAMS, TYPES)[0]


def _delete(store, project_id: int, owner: str = A) -> bool:
    """Delete the project as ``owner``, and wait until what it let go of is retired."""

    async def go():
        tasks = SolidTasks(store)
        deleted = await ScopedStore(store, Principal(owner)).delete_project(
            project_id, released=tasks.let_go
        )
        await tasks.drain()
        return deleted

    return asyncio.run(go())


def _gone(store, solids) -> bool:
    made, _ = solids
    key = _key(solids)
    return asyncio.run(store.get_node(key)) is None and made.entry(key) is None


def _kept(store, solids) -> bool:
    made, _ = solids
    key = _key(solids)
    return asyncio.run(store.get_node(key)) is not None and made.entry(key) is not None


def test_deleting_a_project_retires_the_node_its_version_held(client, store, solids, tmp_path):
    pid = client.post("/projects", json={"name": "P"}).json()["id"]
    version = asyncio.run(store.add_version(pid, "a bar", CODE, True))
    _keep(store, version, _run(tmp_path / "r", {"solid.brep": b"brep"}), owner=LOCAL.key)
    assert _kept(store, solids)

    assert client.delete(f"/projects/{pid}").status_code == 204
    _drained(client)

    # Its rows, the script's text among them, and its files.
    assert _gone(store, solids)


def test_a_deleted_project_s_versions_let_go_of_what_they_held(store, solids, tmp_path):
    version = _version(store, A)
    key = _keep(store, version, _run(tmp_path / "r", {"solid.brep": b"brep"}))

    assert asyncio.run(store.delete_project(version.project_id))

    assert asyncio.run(store.node_holders(key)) == []


def test_a_project_its_owner_may_not_delete_keeps_what_its_versions_hold(store, solids, tmp_path):
    version = _version(store, A)
    key = _keep(store, version, _run(tmp_path / "r", {"solid.brep": b"brep"}))

    assert _delete(store, version.project_id, owner=B) is False

    assert asyncio.run(store.node_holders(key)) == [f"version:{version.id}"]


def test_a_node_another_project_s_version_holds_is_kept(store, solids, tmp_path):
    gone, kept = _version(store, A), _version(store, A)
    for n, version in enumerate((gone, kept)):
        _keep(store, version, _run(tmp_path / f"r{n}", {"solid.brep": b"brep"}))

    assert _delete(store, gone.project_id)

    assert asyncio.run(store.node_holders(_key(solids))) == [f"version:{kept.id}"]
    assert _kept(store, solids)


async def _member_of(store, parent, child):
    async with aiosqlite.connect(store.db_path) as db:
        await db.execute(
            "INSERT INTO nodes (key, kind, doc_json, created_at) VALUES (?, 'members', '{}', 't')",
            (parent,),
        )
        await db.execute(
            "INSERT INTO node_members (parent_key, name, child_key, placement_json)"
            " VALUES (?, 'leg', ?, '[]')",
            (parent, child),
        )
        await db.commit()


def test_a_node_an_item_is_keyed_by_is_kept(store, solids, tmp_path):
    version = _version(store, A)
    key = _keep(store, version, _run(tmp_path / "r", {"solid.brep": b"brep"}))
    asyncio.run(_member_of(store, "c" * 64, key))

    assert _delete(store, version.project_id)

    assert _kept(store, solids)


def test_a_solid_stored_once_its_project_was_deleted_is_let_go(store, solids, held, tmp_path):
    measuring, release = held
    version = _version(store, A)

    async def go():
        tasks = SolidTasks(store)
        scoped = ScopedStore(store, Principal(A))
        await keep_solid(
            tasks,
            scoped,
            version.id,
            _run(tmp_path / "r", {"solid.brep": b"b"}),
            CODE,
            built_on=BUILT_ON,
        )
        assert await asyncio.to_thread(measuring.wait, _HELD_S)
        assert await scoped.delete_project(version.project_id, released=tasks.let_go)
        release.set()
        await tasks.drain()

    asyncio.run(go())

    assert _gone(store, solids)


# ---- shutdown ----------------------------------------------------------------


def test_closing_while_a_solid_is_measured_leaves_it_held_by_its_version(
    store, solids, held, tmp_path
):
    measuring, release = held
    version = _version(store, A)

    async def go():
        tasks = SolidTasks(store)
        scoped = ScopedStore(store, Principal(A))
        await keep_solid(
            tasks,
            scoped,
            version.id,
            _run(tmp_path / "r", {"solid.brep": b"b"}),
            CODE,
            built_on=BUILT_ON,
        )
        assert await asyncio.to_thread(measuring.wait, _HELD_S)
        closing = asyncio.ensure_future(tasks.close())
        # Long enough for the keep to be cancelled while it is still measured.
        await asyncio.sleep(0.1)
        release.set()
        await closing

    asyncio.run(go())

    assert asyncio.run(store.node_holders(_key(solids))) == [f"version:{version.id}"]
    assert _read(store, version.id).root_key == _key(solids)


def test_a_let_go_the_store_refuses_is_logged_as_a_warning(store, solids, monkeypatch, caplog):
    async def refused(*args, **kwargs):
        raise SolidRefused("the store could not take it apart")

    monkeypatch.setattr(solid_tasks, "retire_solid", refused)

    async def go():
        tasks = SolidTasks(store)
        tasks.let_go(["d" * 64])
        await tasks.drain()

    with caplog.at_level(logging.INFO, logger=solid_tasks.__name__):
        asyncio.run(go())

    [said] = [r for r in caplog.records if r.name == solid_tasks.__name__]
    assert said.levelno == logging.WARNING
    assert "the store could not take it apart" in said.getMessage()


def test_a_task_that_fails_is_logged_as_an_error(store, caplog):
    async def fails():
        raise RuntimeError("the disk went away")

    async def go():
        tasks = SolidTasks(store)
        tasks.start(fails())
        await tasks.drain()

    with caplog.at_level(logging.ERROR, logger=solid_tasks.__name__):
        asyncio.run(go())

    [said] = [r for r in caplog.records if r.name == solid_tasks.__name__]
    assert said.levelno == logging.ERROR
    assert str(said.exc_info[1]) == "the disk went away"


def test_a_stopping_app_closes_its_solid_tasks_once_its_turns_have_drained(store, monkeypatch):
    # What closing does is told apart from what a stopping loop does anyway --
    # cancel and await every task left -- only by when it happens, so it is
    # the calls and their order that are held here.
    calls = []
    drain, close = TurnRegistry.drain, SolidTasks.close

    async def drained(self, grace_s):
        await drain(self, grace_s)
        calls.append("turns drained")

    async def closed(self):
        await close(self)
        calls.append("solid tasks closed")

    monkeypatch.setattr(TurnRegistry, "drain", drained)
    monkeypatch.setattr(SolidTasks, "close", closed)

    with TestClient(create_app(store=store)):
        pass

    assert calls == ["turns drained", "solid tasks closed"]


def test_closing_cancels_every_task_and_waits_for_it_to_end(store):
    ended = []

    async def stores():
        try:
            await asyncio.sleep(60)
        finally:
            ended.append("ended")

    async def go():
        tasks = SolidTasks(store)
        tasks.start(stores())
        await asyncio.sleep(0)
        await asyncio.wait_for(tasks.close(), 5)
        return list(ended)

    assert asyncio.run(go()) == ["ended"]


# ---- startup -----------------------------------------------------------------


def test_a_start_sweeps_what_a_put_left_once_it_is_old_enough(store, solids):
    made, _ = solids
    old, fresh = made.root / ".incoming" / "old", made.root / ".incoming" / "fresh"
    for left in (old, fresh):
        left.mkdir(parents=True)
        (left / "solid.brep").write_bytes(b"part of a put")
    hours_ago = time.time() - 2 * 3600
    os.utime(old, (hours_ago, hours_ago))

    with TestClient(create_app(store=store)):
        pass

    assert not old.exists()
    assert fresh.exists()


def test_a_start_sweeps_by_the_grace_period_it_is_given(store, solids, monkeypatch):
    made, _ = solids
    left = made.root / ".incoming" / "left"
    left.mkdir(parents=True)
    hours_ago = time.time() - 2 * 3600
    os.utime(left, (hours_ago, hours_ago))
    monkeypatch.setattr(settings, "solid_store_grace_secs", 3 * 3600.0)

    with TestClient(create_app(store=store)):
        pass

    assert left.exists()


# ---- a build of several parts -------------------------------------------------

#: A body, and an axle holding one wheel twice.
_CAR = [
    placing("body", 0),
    placing("wheel", 1, ("axle",), (0,), at=(0.0, 5.0, 0.0)),
    placing("wheel", 1, ("axle",), (0,), at=(0.0, -5.0, 0.0)),
]
_SOLIDS = (b"body", b"wheel")
#: The part list a version built as ``_CAR`` keeps.
_CAR_PARTS = [
    {"index": n, "name": part["name"], "path": part["path"], "color": part["color"]}
    for n, part in enumerate(_CAR)
]


def _sources(tmp_path, solids=_SOLIDS) -> list[Path]:
    return [_run(tmp_path / f"part{n}", {"solid.brep": data}) for n, data in enumerate(solids)]


def _part_keys(solids) -> list[str]:
    from cadless.item_key import part_key

    return [part_key(_key(solids), n) for n in range(len(_SOLIDS))]


def _tree_kept(store, solids, version, sources, owner=A):
    made, _ = solids
    return asyncio.run(
        store.keep_version_tree(
            version.id,
            made,
            sources,
            _CAR,
            recipe=CODE,
            params=PARAMS,
            types=TYPES,
            built_on=BUILT_ON,
            owner=owner,
        )
    )


def test_each_part_of_a_kept_build_records_where_the_build_first_places_it(store, solids, tmp_path):
    """So a node edit can write a script taking each part out of the whole build."""
    version = _version(store, A, parts=_CAR_PARTS)
    _tree_kept(store, solids, version, _sources(tmp_path))

    tree = asyncio.run(store.version_tree(version.id))

    body, axle = tree.members
    first_wheel, second_wheel = axle.node.members
    assert body.node.part_at == (0, tuple(map(float, _CAR[0]["location"])))
    # The wheel is laid out twice, first at place 1.
    assert first_wheel.node.part_at == (1, tuple(map(float, _CAR[1]["location"])))
    assert second_wheel.node.part_at == first_wheel.node.part_at


def test_a_build_of_several_parts_asks_the_worker_its_toolchain_once(store, solids, tmp_path):
    made, _ = solids
    asked = []

    def naming(helpers):
        asked.append(helpers)
        return _elsewhere(helpers)

    made.toolchain = naming

    _tree_kept(store, solids, _version(store, A, parts=_CAR_PARTS), _sources(tmp_path))

    assert len(asked) == 1


def test_a_part_waits_its_turn_at_the_gate_however_long_lone_puts_hold_it(
    store, solids, tmp_path, monkeypatch
):
    """A part given up would let its whole build go."""
    monkeypatch.setattr(solid_store, "_GATE_WAIT_SECS", 0.05)
    made, _ = solids
    version = _version(store, A, parts=_CAR_PARTS)
    sources = _sources(tmp_path)

    async def go():
        gate = solid_store._one_at_a_time()
        await gate.acquire()
        keeping = asyncio.ensure_future(
            store.keep_version_tree(
                version.id,
                made,
                sources,
                _CAR,
                recipe=CODE,
                params=PARAMS,
                types=TYPES,
                built_on=BUILT_ON,
                owner=A,
            )
        )
        await asyncio.sleep(0.3)
        gate.release()
        return await keeping

    root = asyncio.run(go())

    assert _read(store, version.id).root_key == root


def test_one_build_s_parts_are_all_stored_before_the_next_build_s(store, solids, tmp_path):
    """So a lone put waits behind one build's part at most, never behind many."""
    made, measured = solids
    other_code, other_params = CODE.replace("10.0", "11.0"), {"w": 11.0, "n": 2}
    first = _version(store, A, parts=_CAR_PARTS)
    second = _version(store, A, code=other_code, parts=_CAR_PARTS)

    async def go():
        await asyncio.gather(
            store.keep_version_tree(
                first.id,
                made,
                _sources(tmp_path / "first"),
                _CAR,
                recipe=CODE,
                params=PARAMS,
                types=TYPES,
                built_on=BUILT_ON,
                owner=A,
            ),
            store.keep_version_tree(
                second.id,
                made,
                _sources(tmp_path / "second", (b"hull", b"rotor")),
                _CAR,
                recipe=other_code,
                params=other_params,
                types=TYPES,
                built_on=BUILT_ON,
                owner=A,
            ),
        )

    asyncio.run(go())

    assert measured in (
        [b"body", b"wheel", b"hull", b"rotor"],
        [b"hull", b"rotor", b"body", b"wheel"],
    )


def _held_turn_then_kept(store, solids, version, sources, held_for):
    """Keep ``version``'s build while another build holds the builds' turn for ``held_for`` s."""
    made, _ = solids

    async def go():
        turn = solid_store._one_build_at_a_time()
        await turn.gate.acquire()
        keeping = asyncio.ensure_future(
            store.keep_version_tree(
                version.id,
                made,
                sources,
                _CAR,
                recipe=CODE,
                params=PARAMS,
                types=TYPES,
                built_on=BUILT_ON,
                owner=A,
            )
        )
        await asyncio.sleep(held_for)
        turn.gate.release()
        return await keeping

    return asyncio.run(go())


def test_a_build_waits_its_turn_however_long_the_build_before_it_takes(
    store, solids, tmp_path, monkeypatch
):
    """A build saved just after a long one is stored after it, not given up."""
    monkeypatch.setattr(solid_store, "_GATE_WAIT_SECS", 0.05)
    version = _version(store, A, parts=_CAR_PARTS)

    root = _held_turn_then_kept(store, solids, version, _sources(tmp_path), held_for=0.5)

    assert _read(store, version.id).root_key == root


def _keeping(store, made, version, where):
    return asyncio.ensure_future(
        store.keep_version_tree(
            version.id,
            made,
            _sources(where),
            _CAR,
            recipe=CODE,
            params=PARAMS,
            types=TYPES,
            built_on=BUILT_ON,
            owner=A,
        )
    )


async def _until_waiting(count):
    """Until ``count`` builds wait for their turn; past :data:`_HELD_S`, a failure rather than a hang."""
    async with asyncio.timeout(_HELD_S):
        while solid_store._one_build_at_a_time().waiting < count:
            await asyncio.sleep(0.01)


def test_a_build_past_those_already_waiting_is_refused_before_anything_is_stored(
    store, solids, tmp_path, monkeypatch
):
    """So the solids the waiting builds hold stay bounded; the refused one takes no place."""
    monkeypatch.setattr(solid_store, "_BUILDS_WAITING", 1)
    made, _ = solids
    waiting, refused, later = (_version(store, A, parts=_CAR_PARTS) for _ in range(3))

    async def go():
        turn = solid_store._one_build_at_a_time()
        await turn.gate.acquire()
        first = _keeping(store, made, waiting, tmp_path / "waiting")
        await _until_waiting(1)
        # Bounded: a build let wait would wait on the turn this test holds, for ever.
        with pytest.raises(SolidRefused, match="already waiting"):
            async with asyncio.timeout(_HELD_S):
                await store.keep_version_tree(
                    refused.id,
                    made,
                    _sources(tmp_path / "refused"),
                    _CAR,
                    recipe=CODE,
                    params=PARAMS,
                    types=TYPES,
                    built_on=BUILT_ON,
                    owner=A,
                )
        turn.gate.release()
        await first
        await _keeping(store, made, later, tmp_path / "later")

    asyncio.run(go())

    assert _read(store, refused.id).root_key is None
    assert _read(store, waiting.id).root_key is not None
    assert _read(store, later.id).root_key is not None


def test_a_build_that_stops_waiting_gives_up_its_place(store, solids, tmp_path, monkeypatch):
    """Whether it is cancelled or given its turn, so the queue is never full of none."""
    monkeypatch.setattr(solid_store, "_BUILDS_WAITING", 1)
    made, _ = solids
    cancelled, waited, later = (_version(store, A, parts=_CAR_PARTS) for _ in range(3))

    async def go():
        turn = solid_store._one_build_at_a_time()
        await turn.gate.acquire()
        gone = _keeping(store, made, cancelled, tmp_path / "cancelled")
        await _until_waiting(1)
        gone.cancel()
        await asyncio.wait({gone})
        second = _keeping(store, made, waited, tmp_path / "waited")
        await _until_waiting(1)
        turn.gate.release()
        await second
        await _keeping(store, made, later, tmp_path / "later")

    asyncio.run(go())

    assert _read(store, waited.id).root_key is not None
    assert _read(store, later.id).root_key is not None


def test_a_build_s_bound_runs_from_its_turn_not_from_its_wait(store, solids, tmp_path, monkeypatch):
    made, _ = solids
    measure = made.measure

    def slow(solid, into):
        time.sleep(0.3)
        return measure(solid, into)

    monkeypatch.setattr(made, "measure", slow)
    monkeypatch.setattr(solid_store, "_PARTS_SECS", 1.8)
    version = _version(store, A, parts=_CAR_PARTS)

    root = _held_turn_then_kept(store, solids, version, _sources(tmp_path), held_for=2.0)

    assert _read(store, version.id).root_key == root


def test_a_part_s_own_timeout_is_raised_as_itself_not_as_the_build_s_bound(
    store, solids, tmp_path, monkeypatch
):
    made, _ = solids

    def times_out(solid, into):
        raise TimeoutError("the measurement's own")

    monkeypatch.setattr(made, "measure", times_out)
    version = _version(store, A, parts=_CAR_PARTS)

    with pytest.raises(TimeoutError, match="the measurement's own"):
        _tree_kept(store, solids, version, _sources(tmp_path))


def test_a_build_not_stored_within_its_bound_lets_go_of_every_part(
    store, solids, tmp_path, monkeypatch
):
    made, _ = solids
    measure = made.measure

    def slow(solid, into):
        if solid == b"wheel":
            time.sleep(1.0)
        return measure(solid, into)

    monkeypatch.setattr(made, "measure", slow)
    monkeypatch.setattr(solid_store, "_PARTS_SECS", 0.5)
    version = _version(store, A, parts=_CAR_PARTS)

    with pytest.raises(SolidRefused, match="not stored within"):
        _tree_kept(store, solids, version, _sources(tmp_path))

    assert asyncio.run(_rows(store, "SELECT key FROM nodes")) == []
    assert _read(store, version.id).root_key is None


async def _rows(store, sql, *args):
    async with aiosqlite.connect(store.db_path) as db:
        return [tuple(row) for row in await (await db.execute(sql, args)).fetchall()]


def test_a_kept_build_of_several_parts_is_its_version_s_root(store, solids, tmp_path):
    from cadless.members import build_nodes

    version = _version(store, A, parts=_CAR_PARTS)

    root = _tree_kept(store, solids, version, _sources(tmp_path))

    assert root == build_nodes(_CAR, _part_keys(solids)).root
    assert _read(store, version.id).root_key == root


def test_every_node_of_a_kept_build_records_its_use(store, solids, tmp_path):
    # So a node a version lets go of is kept the grace period from its use,
    # as any node no one holds is.
    version = _version(store, A, parts=_CAR_PARTS)

    _tree_kept(store, solids, version, _sources(tmp_path))

    [(nodes,)] = asyncio.run(_rows(store, "SELECT count(*) FROM nodes"))
    assert nodes > len(_SOLIDS)  # its members nodes, beside its solids
    assert asyncio.run(_rows(store, "SELECT key FROM nodes WHERE used_at IS NULL")) == []


def test_each_distinct_solid_of_a_build_is_a_solid_node_of_its_own(store, solids, tmp_path):
    made, measured = solids
    version = _version(store, A, parts=_CAR_PARTS)

    _tree_kept(store, solids, version, _sources(tmp_path))

    for number, key in enumerate(_part_keys(solids)):
        node = asyncio.run(store.get_node(key))
        assert (node.kind, node.doc["part"]) == ("solid", number)
        assert made.entry(key) is not None
    assert sorted(measured) == sorted(_SOLIDS)


def test_every_node_of_a_kept_build_is_held_by_its_version(store, solids, tmp_path):
    from cadless.members import build_nodes

    version = _version(store, A, parts=_CAR_PARTS)

    _tree_kept(store, solids, version, _sources(tmp_path))

    built = build_nodes(_CAR, _part_keys(solids))
    every = [*_part_keys(solids), *(node.key for node in built.nodes)]
    held = asyncio.run(
        _rows(store, "SELECT key FROM node_owners WHERE owner = ?", f"version:{version.id}")
    )
    assert sorted(key for (key,) in held) == sorted(every)


def test_a_kept_build_s_members_are_its_rows(store, solids, tmp_path):
    from cadless.members import build_nodes

    version = _version(store, A, parts=_CAR_PARTS)

    _tree_kept(store, solids, version, _sources(tmp_path))

    built = build_nodes(_CAR, _part_keys(solids))
    rows = asyncio.run(
        _rows(store, "SELECT parent_key, name, child_key, placement_json FROM node_members")
    )
    assert sorted(rows) == sorted(
        (row.parent, row.name, row.child, json.dumps(list(row.pose))) for row in built.rows
    )
    kinds = asyncio.run(_rows(store, "SELECT kind, COUNT(*) FROM nodes GROUP BY kind"))
    assert sorted(kinds) == [("members", 2), ("solid", 2)]


def test_another_owner_s_build_is_refused_before_anything_is_stored(store, solids, tmp_path):
    made, measured = solids
    version = _version(store, A, parts=_CAR_PARTS)

    with pytest.raises(LookupError):
        _tree_kept(store, solids, version, _sources(tmp_path), owner=B)

    assert measured == []
    assert _read(store, version.id).root_key is None


def _refusing(solids, monkeypatch, refused: bytes):
    """Have the store refuse to measure ``refused``, as a solid that cannot be measured is."""
    made, _ = solids
    original = made.measure

    def measure(solid, into):
        if solid == refused:
            raise SolidRefused("cannot measure it")
        return original(solid, into)

    monkeypatch.setattr(made, "measure", measure)


def _nothing_left(store, solids) -> bool:
    made, _ = solids
    nodes = asyncio.run(_rows(store, "SELECT key FROM nodes"))
    return nodes == [] and all(made.entry(key) is None for key in _part_keys(solids))


def test_a_part_refused_lets_go_of_the_parts_stored_before_it(store, solids, tmp_path, monkeypatch):
    _refusing(solids, monkeypatch, b"wheel")
    version = _version(store, A, parts=_CAR_PARTS)

    with pytest.raises(SolidRefused):
        _tree_kept(store, solids, version, _sources(tmp_path))

    assert _read(store, version.id).root_key is None
    assert _nothing_left(store, solids)


def test_a_part_another_version_holds_is_kept_when_a_build_fails(
    store, solids, tmp_path, monkeypatch
):
    made, _ = solids
    kept, failed = _version(store, A, parts=_CAR_PARTS), _version(store, A, parts=_CAR_PARTS)
    _tree_kept(store, solids, kept, _sources(tmp_path / "kept"))
    stored = solid_store.store_solid

    async def deleting_after_the_last(*args, part=None, **kwargs):
        done = await stored(*args, part=part, **kwargs)
        if part == len(_SOLIDS) - 1:
            await store.delete_project(failed.project_id)
        return done

    monkeypatch.setattr(solid_store, "store_solid", deleting_after_the_last)

    with pytest.raises(LookupError):
        _tree_kept(store, solids, failed, _sources(tmp_path / "failed"))

    for key in _part_keys(solids):
        assert asyncio.run(store.node_holders(key)) == [f"version:{kept.id}"]
        assert made.entry(key) is not None


def test_a_part_another_keep_holds_is_kept_when_a_build_fails(store, solids, tmp_path, monkeypatch):
    # Held, and a member of nothing yet: as a part is while the build holding
    # it is still being stored.
    made, _ = solids
    other, failed = _version(store, A, parts=_CAR_PARTS), _version(store, A, parts=_CAR_PARTS)
    first = _part_keys(solids)[0]
    asyncio.run(
        solid_store.store_solid(
            store,
            made,
            _sources(tmp_path / "other")[0],
            recipe=CODE,
            params=PARAMS,
            types=TYPES,
            built_on=BUILT_ON,
            part=0,
        )
    )
    asyncio.run(store.hold_node(first, f"version:{other.id}"))
    _refusing(solids, monkeypatch, b"wheel")

    with pytest.raises(SolidRefused):
        _tree_kept(store, solids, failed, _sources(tmp_path / "failed"))

    assert asyncio.run(store.node_holders(first)) == [f"version:{other.id}"]
    assert made.entry(first) is not None


def test_a_build_whose_version_goes_before_its_first_part_is_held_measures_no_more(
    store, solids, tmp_path, monkeypatch
):
    _, measured = solids
    version = _version(store, A, parts=_CAR_PARTS)
    stored = solid_store.store_solid

    async def deleting_before_the_first(*args, part=None, **kwargs):
        if part == 0:
            await store.delete_project(version.project_id)
        return await stored(*args, part=part, **kwargs)

    monkeypatch.setattr(solid_store, "store_solid", deleting_before_the_first)

    with pytest.raises(LookupError):
        _tree_kept(store, solids, version, _sources(tmp_path))

    assert measured == [_SOLIDS[0]]
    assert _nothing_left(store, solids)


def test_a_build_whose_version_goes_while_it_is_stored_records_nothing(
    store, solids, tmp_path, monkeypatch
):
    version = _version(store, A, parts=_CAR_PARTS)
    stored = solid_store.store_solid

    async def deleting_before_the_last(*args, part=None, **kwargs):
        if part == len(_SOLIDS) - 1:
            await store.delete_project(version.project_id)
        return await stored(*args, part=part, **kwargs)

    monkeypatch.setattr(solid_store, "store_solid", deleting_before_the_last)

    with pytest.raises(LookupError):
        _tree_kept(store, solids, version, _sources(tmp_path))

    assert _nothing_left(store, solids)


def _built_run(path: Path, kit=None, solids=_SOLIDS) -> Path:
    files = {f"solid_{n}.brep": data for n, data in enumerate(solids)}
    files["kit.json"] = json.dumps({"parts": _CAR if kit is None else kit}).encode()
    return _run(path, files)


def test_a_build_of_several_parts_is_kept_from_its_run(store, solids, tmp_path):
    from cadless.members import build_nodes

    version = _version(store, A, parts=_CAR_PARTS)

    root = _keep(store, version, _built_run(tmp_path / "r"))

    assert root == build_nodes(_CAR, _part_keys(solids)).root


def test_a_run_s_part_solids_are_moved_out_of_it(store, solids, tmp_path):
    run = _built_run(tmp_path / "r")

    _keep(store, _version(store, A, parts=_CAR_PARTS), run)

    assert sorted(p.name for p in run.iterdir()) == []


@pytest.mark.parametrize(
    ("kit", "solids_left"),
    [
        ([{"name": "body"}], _SOLIDS),
        (_CAR, _SOLIDS[:1]),
        (_CAR, (*_SOLIDS, b"one more")),
    ],
    ids=[
        "a layout that is not one",
        "a solid it places that was not left",
        "a solid it places none of",
    ],
)
def test_a_run_whose_layout_and_solids_disagree_keeps_nothing(
    store, solids, tmp_path, kit, solids_left
):
    made, measured = solids
    version = _version(store, A, parts=_CAR_PARTS)

    assert _keep(store, version, _built_run(tmp_path / "r", kit, solids_left)) is None

    assert measured == []
    assert asyncio.run(_rows(store, "SELECT key FROM nodes")) == []


def test_a_layout_past_its_size_is_refused_though_it_would_read(store, solids, tmp_path, caplog):
    """Padded with spaces, it is still a layout: only its size refuses it."""
    from cadless.assembly_tree import MAX_LAYOUT_BYTES

    _, measured = solids
    run = _built_run(tmp_path / "r")
    layout = (run / "kit.json").read_bytes()
    (run / "kit.json").write_bytes(layout + b" " * (MAX_LAYOUT_BYTES + 1 - len(layout)))
    caplog.set_level(logging.INFO, logger=version_solid.__name__)

    assert _keep(store, _version(store, A, parts=_CAR_PARTS), run) is None

    assert measured == []
    assert f"past the cap of {MAX_LAYOUT_BYTES}" in caplog.text


def test_a_layout_set_apart_as_a_link_is_refused_not_followed(tmp_path):
    # Set apart by name, so what is under it is whatever the build left there.
    alone = _built_run(tmp_path / "alone")
    (tmp_path / "kit.json").write_bytes((alone / "kit.json").read_bytes())
    (alone / "kit.json").unlink()
    (alone / "kit.json").symlink_to(tmp_path / "kit.json")

    with pytest.raises(solid_store.SolidRefused, match="the build's layout was refused"):
        version_solid._laid_out(alone)


def test_a_layout_set_apart_as_a_pipe_is_refused_not_waited_on(tmp_path, not_waited_on):
    alone = _built_run(tmp_path / "alone")
    (alone / "kit.json").unlink()
    os.mkfifo(alone / "kit.json")

    with not_waited_on(), pytest.raises(solid_store.SolidRefused, match="not a plain file"):
        version_solid._laid_out(alone)


@pytest.mark.parametrize(
    "kept",
    [
        None,
        [
            {"index": 0, "name": "bolt", "path": [], "color": None},
            {"index": 1, "name": "nut", "path": [], "color": None},
        ],
        [{**part, "path": ["hub"]} for part in _CAR_PARTS],
        [{**part, "index": n} for n, part in enumerate(reversed(_CAR_PARTS))],
        _CAR_PARTS[:2],
        [{**part, "color": [1.0, 0.0, 0.0, 1.0]} for part in _CAR_PARTS],
        [{**part, "name": "tyre"} if n == 2 else part for n, part in enumerate(_CAR_PARTS)],
    ],
    ids=[
        "no part list",
        "another build's part list",
        "its names in other groups",
        "its parts in another order",
        "only some of its parts",
        "its parts in other colours",
        "another name for one part",
    ],
)
def test_a_layout_that_does_not_lay_out_its_version_s_parts_stores_nothing(
    store, solids, tmp_path, kept
):
    """The layout comes from the build, as the part list does; a version keeps a
    root only for the parts it names."""
    _, measured = solids
    version = _version(store, A, parts=kept)

    with pytest.raises(SolidRefused, match="part list"):
        _tree_kept(store, solids, version, _sources(tmp_path))

    assert measured == []
    assert _read(store, version.id).root_key is None


@pytest.mark.parametrize(("most", "stored"), [(1, False), (2, True)])
def test_a_build_is_stored_up_to_as_many_nodes_as_a_build_may_make(
    store, solids, tmp_path, monkeypatch, most, stored
):
    """The car is two nodes, itself and its axle: each group is a node and its
    rows, held and later let go of, so their number is held before any part is
    stored."""
    from cadless import members

    _, measured = solids
    monkeypatch.setattr(members, "MAX_NODES", most)
    version = _version(store, A, parts=_CAR_PARTS)

    if stored:
        assert _tree_kept(store, solids, version, _sources(tmp_path)) is not None
    else:
        with pytest.raises(SolidRefused, match="nodes"):
            _tree_kept(store, solids, version, _sources(tmp_path))
        assert measured == []


def _keep_layout(store, solids, tmp_path, layout):
    """Keep ``layout``, every part of it placing the one solid, for a version listing it."""
    made, _ = solids
    listed = [
        {"index": n, "name": part["name"], "path": part["path"], "color": None}
        for n, part in enumerate(layout)
    ]
    version = _version(store, A, parts=listed)
    return asyncio.run(
        store.keep_version_tree(
            version.id,
            made,
            _sources(tmp_path, _SOLIDS[:1]),
            layout,
            recipe=CODE,
            params=PARAMS,
            types=TYPES,
            built_on=BUILT_ON,
            owner=A,
        )
    )


def test_a_build_of_a_thousand_parts_each_nested_alone_fifteen_deep_stores_nothing(
    store, solids, tmp_path
):
    """Fifteen thousand and one nodes: groups that each hold one group nest a
    build's parts deep, though its part list is within its own."""
    _, measured = solids
    layout = [placing("p", 0, ["g"] * 15, [n * 15 + d for d in range(15)]) for n in range(1000)]

    with pytest.raises(SolidRefused, match="nodes"):
        _keep_layout(store, solids, tmp_path, layout)
    assert measured == []


def _paired(count: int) -> list[dict]:
    """``count`` parts, each in a group of its own, the groups paired level by
    level under one group the build holds alone."""
    ids = itertools.count()

    def chains(parts: int) -> list[list[int]]:
        if parts == 1:
            return [[next(ids)]]
        node = next(ids)
        halves = chains(parts // 2) + chains(parts - parts // 2)
        return [[node, *chain] for chain in halves]

    return [placing("p", 0, ["g"] * len(chain), chain) for chain in chains(count)]


def test_a_build_of_2000_parts_making_4000_nodes_with_no_lone_group_nested_is_stored(
    store, solids, tmp_path
):
    """The most nodes a layout makes in which only the build holds a lone group:
    itself, the group it holds, the 1,998 joining the rest and one per part."""
    layout = _paired(2000)

    assert node_count(layout) == 4000
    assert _keep_layout(store, solids, tmp_path, layout) is not None


def test_a_run_whose_layout_is_nested_past_reading_is_refused(store, solids, tmp_path, caplog):
    _, measured = solids
    files = {f"solid_{n}.brep": data for n, data in enumerate(_SOLIDS)}
    files["kit.json"] = b"[" * 100_000 + b"]" * 100_000
    caplog.set_level(logging.INFO, logger=version_solid.__name__)

    assert _keep(store, _version(store, A, parts=_CAR_PARTS), _run(tmp_path / "r", files)) is None

    assert measured == []
    assert "nested past what can be read" in caplog.text


def test_a_part_solid_that_is_a_link_is_not_set_apart(tmp_path):
    run = _built_run(tmp_path / "r")
    (tmp_path / "elsewhere").write_bytes(b"not the run's")
    (run / "solid_0.brep").unlink()
    (run / "solid_0.brep").symlink_to(tmp_path / "elsewhere")

    parent, _, alone = version_solid._set_apart(run, tmp_path / "artifacts")
    os.close(parent)

    assert sorted(p.name for p in alone.iterdir()) == ["kit.json", "solid_1.brep"]
    assert (run / "solid_0.brep").is_symlink()


def test_letting_go_of_a_build_s_parts_before_its_groups_retires_them_all(store, solids, tmp_path):
    from cadless.members import build_nodes

    version = _version(store, A, parts=_CAR_PARTS)
    _tree_kept(store, solids, version, _sources(tmp_path))
    built = build_nodes(_CAR, _part_keys(solids))
    assert asyncio.run(store.delete_project(version.project_id))

    async def go():
        tasks = SolidTasks(store)
        # Members first, then each node holding them: a single pass keeps all but the root.
        tasks.let_go([*_part_keys(solids), *(node.key for node in built.nodes)])
        await tasks.drain()

    asyncio.run(go())

    assert _nothing_left(store, solids)


def test_letting_go_of_a_build_tries_each_of_its_nodes_once(store, solids, tmp_path, monkeypatch):
    """Its groups first, so each member is free when it is reached: tried again
    on every pass instead, each member of a deep build was tried once for every
    group above it."""
    from cadless.members import build_nodes

    version = _version(store, A, parts=_CAR_PARTS)
    _tree_kept(store, solids, version, _sources(tmp_path))
    built = build_nodes(_CAR, _part_keys(solids))
    assert asyncio.run(store.delete_project(version.project_id))
    tried: list[str] = []
    retire = solid_tasks.retire_solid

    async def counted(store, solids, key, **kwargs):
        tried.append(key)
        return await retire(store, solids, key, **kwargs)

    monkeypatch.setattr(solid_tasks, "retire_solid", counted)
    # Members first, as the build lists them: each group before the node holding it.
    keys = [*_part_keys(solids), *(node.key for node in built.nodes)]

    async def go():
        tasks = SolidTasks(store)
        tasks.let_go(keys)
        await tasks.drain()

    asyncio.run(go())

    assert sorted(tried) == sorted(keys)
    assert _nothing_left(store, solids)


def test_a_let_go_that_cannot_order_its_nodes_still_lets_go_of_them(
    store, solids, tmp_path, monkeypatch
):
    """Only the order is the database's to answer; the nodes are still let go of."""
    from cadless.members import build_nodes

    version = _version(store, A, parts=_CAR_PARTS)
    _tree_kept(store, solids, version, _sources(tmp_path))
    built = build_nodes(_CAR, _part_keys(solids))
    assert asyncio.run(store.delete_project(version.project_id))

    async def unreadable(keys):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(store, "parents_first", unreadable)

    async def go():
        tasks = SolidTasks(store)
        tasks.let_go([*_part_keys(solids), *(node.key for node in built.nodes)])
        await tasks.drain()

    asyncio.run(go())

    assert _nothing_left(store, solids)


async def _held_as(store, members: dict[str, list[str]]) -> None:
    """Write ``members`` -- each node and the nodes it holds -- as bare rows."""
    keys = {*members, *(child for children in members.values() for child in children)}
    async with aiosqlite.connect(store.db_path) as db:
        await db.executemany(
            "INSERT INTO nodes (key, kind, doc_json, created_at) VALUES (?, 'members', '{}', '')",
            [(key,) for key in sorted(keys)],
        )
        await db.executemany(
            "INSERT INTO node_members (parent_key, name, child_key, placement_json)"
            " VALUES (?, ?, ?, '[]')",
            [
                (parent, str(n), child)
                for parent, children in members.items()
                for n, child in enumerate(children)
            ],
        )
        await db.commit()


def test_parents_first_puts_a_node_after_every_node_holding_it_however_many(store):
    """Six hundred groups, each holding a part of its own and one shared by all,
    under a root: more holders than one query reads, handed in members first."""
    groups = [f"g{n:03}" for n in range(600)]
    members = {"root": groups} | {g: [f"p{g}", "shared"] for g in groups}
    asyncio.run(_held_as(store, members))
    keys = ["shared", *(f"p{g}" for g in groups), *groups, "root"]

    ordered = asyncio.run(store.parents_first(keys))

    assert sorted(ordered) == sorted(keys)
    place = {key: n for n, key in enumerate(ordered)}
    late = [
        (parent, child)
        for parent, children in members.items()
        for child in children
        if place[child] < place[parent]
    ]
    assert late == []


def test_deleting_a_project_retires_every_node_of_its_build(store, solids, tmp_path):
    version = _version(store, A, parts=_CAR_PARTS)
    _keep(store, version, _built_run(tmp_path / "r"))

    assert _delete(store, version.project_id)

    assert _nothing_left(store, solids)


# ---- collecting what no one holds ---------------------------------------------


def _collections_asked(monkeypatch, collected):
    """Every collection ``SolidTasks`` asks for, each answered by ``collected``."""
    asked = []

    async def recorded(store, solids, *, grace, keep_bytes, unrecorded):
        asked.append((grace, keep_bytes, unrecorded))
        return await collected(len(asked))

    monkeypatch.setattr(solid_tasks, "collect", recorded)
    monkeypatch.setattr(SolidStore, "for_settings", classmethod(lambda cls, config=None: None))
    return asked


async def _collected_twice_then_closed(tasks, asked, times=2):
    async def twice():
        while len(asked) < times:
            await asyncio.sleep(0.005)

    tasks.collect_every(0.01, 5)
    await asyncio.wait_for(twice(), 5)
    # What waits for the store's work does not wait for a collection that never ends.
    await asyncio.wait_for(tasks.drain(), 1)
    await tasks.close()
    closed_at = len(asked)
    await asyncio.sleep(0.05)
    return closed_at


def test_the_nodes_no_one_holds_are_collected_at_once_and_each_grace_period_after(
    store, monkeypatch
):
    async def nothing(_):
        return []

    asked = _collections_asked(monkeypatch, nothing)

    closed_at = asyncio.run(_collected_twice_then_closed(SolidTasks(store), asked))

    assert [ask[:2] for ask in asked[:2]] == [(0.01, 5), (0.01, 5)]
    assert len(asked) == closed_at


def test_the_first_collection_does_not_wait_a_grace_period(store, monkeypatch):
    async def nothing(_):
        return []

    asked = _collections_asked(monkeypatch, nothing)

    async def first_then_closed():
        tasks = SolidTasks(store)
        tasks.collect_every(3600.0, 0)
        while not asked:
            await asyncio.sleep(0.005)
        await tasks.close()

    asyncio.run(asyncio.wait_for(first_then_closed(), 5))

    assert asked == [(3600.0, 0, True)]


async def _nothing_collected(_count):
    return []


def test_entries_with_no_rows_are_looked_for_in_the_first_two_collections_alone(store, monkeypatch):
    """Only a process that ended leaves one: what was too young at the start is
    old enough a grace period later."""
    asked = _collections_asked(monkeypatch, _nothing_collected)

    asyncio.run(_collected_twice_then_closed(SolidTasks(store), asked, times=4))

    assert [ask[2] for ask in asked[:4]] == [True, True, False, False]


def test_collecting_is_started_once_however_often_it_is_asked_for(store, monkeypatch):
    asked = _collections_asked(monkeypatch, _nothing_collected)

    async def asked_twice():
        tasks = SolidTasks(store)
        tasks.collect_every(0.01, 5)
        await _collected_twice_then_closed(tasks, asked, times=4)

    asyncio.run(asked_twice())

    assert [ask[2] for ask in asked[:4]] == [True, True, False, False]


def test_a_collection_that_fails_is_logged_and_tried_again(store, monkeypatch, caplog):
    async def failing_first(count):
        if count == 1:
            raise OSError("the disk said no")
        return []

    asked = _collections_asked(monkeypatch, failing_first)

    with caplog.at_level(logging.WARNING, logger="backend.solid_tasks"):
        asyncio.run(_collected_twice_then_closed(SolidTasks(store), asked))

    assert "could not collect the nodes no one holds" in caplog.text
    assert len(asked) >= 2


def test_an_app_collects_from_its_start_on_the_settings_it_is_given(store, monkeypatch):
    asked = []
    monkeypatch.setattr(
        SolidTasks, "collect_every", lambda self, grace, keep: asked.append((grace, keep))
    )
    monkeypatch.setattr(settings, "solid_store_grace_secs", 120.0)
    monkeypatch.setattr(settings, "solid_store_unheld_max_bytes", 5)

    with TestClient(create_app(store=store)):
        pass

    assert asked == [(120.0, 5)]


# ---- a clone of a nested project ----------------------------------------------


def _stored_files(made) -> list[str]:
    return sorted(str(p.relative_to(made.root)) for p in made.root.rglob("*") if p.is_file())


def _nested_clone(store, solids, tmp_path):
    """A project whose version keeps ``_CAR`` with its own export, and its clone."""
    source = _version(store, A, parts=_CAR_PARTS)
    root = _tree_kept(store, solids, source, _sources(tmp_path))
    export = Path(store.version_artifact_dir(source.id)) / "model.glb"
    export.write_bytes(b"the version's own export")
    asyncio.run(store.add_artifact(source.id, "glb", str(export)))
    made, measured = solids
    before = (_stored_files(made), len(measured))
    clone = asyncio.run(store.clone_project(source.project_id, owner=A))
    (copied,) = asyncio.run(store.list_versions(clone.id))
    return source, copied, root, before


def test_a_clone_of_a_nested_project_has_its_root_and_holds_its_nodes(store, solids, tmp_path):
    source, copied, root, _ = _nested_clone(store, solids, tmp_path)

    assert copied.root_key == root
    for key in [root, *_part_keys(solids)]:
        assert asyncio.run(store.node_holders(key)) == [
            f"version:{source.id}",
            f"version:{copied.id}",
        ]
    # The version's own export is copied as before.
    (artifact,) = asyncio.run(store.list_artifacts(copied.id))
    assert Path(artifact.path).read_bytes() == b"the version's own export"


def test_a_clone_of_a_nested_project_stores_nothing(store, solids, tmp_path):
    """Policy lock: cloning never writes to the solid store. Losing it would
    have a clone store and measure every part of its source again."""
    made, measured = solids
    _, _, _, before = _nested_clone(store, solids, tmp_path)

    assert (_stored_files(made), len(measured)) == before


def test_deleting_the_source_of_a_nested_clone_leaves_the_clone_complete(store, solids, tmp_path):
    made, _ = solids
    source, copied, root, _ = _nested_clone(store, solids, tmp_path)

    assert _delete(store, source.project_id)
    asyncio.run(solid_store.collect(store, made, grace=0, keep_bytes=0))

    assert _read(store, copied.id).root_key == root
    for key in [root, *_part_keys(solids)]:
        assert asyncio.run(store.node_holders(key)) == [f"version:{copied.id}"]
    for key in _part_keys(solids):
        assert asyncio.run(store.get_node(key)) is not None and made.entry(key) is not None
    assert asyncio.run(store.get_node(root)) is not None


def test_a_clone_of_a_version_that_let_go_of_its_root_has_no_root(store, solids, tmp_path):
    source = _version(store, A, parts=_CAR_PARTS)
    root = _tree_kept(store, solids, source, _sources(tmp_path))
    # The source's project is being deleted: its version has let go, its row remains.
    for key in [root, *_part_keys(solids)]:
        asyncio.run(store.release_node(key, f"version:{source.id}"))

    clone = asyncio.run(store.clone_project(source.project_id, owner=A))

    (copied,) = asyncio.run(store.list_versions(clone.id))
    assert copied.root_key is None
    for key in [root, *_part_keys(solids)]:
        assert asyncio.run(store.node_holders(key)) == []


def test_a_clone_takes_no_root_its_source_let_go_of_while_another_project_holds_it(
    store, solids, tmp_path
):
    # The store keeps one copy of a node however many hold it, so another
    # project holding the same root is the ordinary case: the source letting go
    # must still leave the clone without it, or it records a root it never holds.
    other = _version(store, A, parts=_CAR_PARTS)
    root = _tree_kept(store, solids, other, _sources(tmp_path / "o"))
    source = _version(store, A, parts=_CAR_PARTS)
    assert _tree_kept(store, solids, source, _sources(tmp_path / "s")) == root
    for key in [root, *_part_keys(solids)]:
        asyncio.run(store.release_node(key, f"version:{source.id}"))

    clone = asyncio.run(store.clone_project(source.project_id, owner=A))

    (copied,) = asyncio.run(store.list_versions(clone.id))
    assert copied.root_key is None
    for key in [root, *_part_keys(solids)]:
        assert asyncio.run(store.node_holders(key)) == [f"version:{other.id}"]


def test_a_clone_deleted_while_it_is_copied_is_left_no_holds(store, solids, tmp_path, monkeypatch):
    source = _version(store, A, parts=_CAR_PARTS)
    root = _tree_kept(store, solids, source, _sources(tmp_path))
    copies = []
    holding = store._hold_as_clone

    async def deleted_first(source_id, version_id):
        copies.append(version_id)
        assert await store.delete_project((await store.get_version(version_id)).project_id)
        await holding(source_id, version_id)

    monkeypatch.setattr(store, "_hold_as_clone", deleted_first)
    # The clone's own later writes find its project gone.
    with pytest.raises(LookupError, match="no project"):
        asyncio.run(store.clone_project(source.project_id, owner=A))

    (copy,) = copies
    for key in [root, *_part_keys(solids)]:
        assert asyncio.run(store.node_holders(key)) == [f"version:{source.id}"]


def test_a_clone_of_a_version_whose_root_was_retired_has_no_root(store, solids, tmp_path):
    version = _version(store, A)
    key = _keep(store, version, _run(tmp_path / "r", {"solid.brep": b"brep"}))
    asyncio.run(store.forget_node(key))

    clone = asyncio.run(store.clone_project(version.project_id, owner=A))

    (copied,) = asyncio.run(store.list_versions(clone.id))
    assert copied.root_key is None
    assert asyncio.run(store.node_holders(key)) == []


def test_a_recalled_root_is_no_longer_its_versions_root(store, solids, tmp_path):
    """A version naming a node that is gone has a tree no read can follow."""
    made, _ = solids
    version = _version(store, A)
    root = _keep(store, version, _run(tmp_path / "r", {"solid.brep": b"brep"}))
    assert root is not None

    assert asyncio.run(solid_store.retire_solid(store, made, root))

    assert _read(store, version.id).root_key is None


def test_a_part_document_placed_by_a_number_past_a_float_records_no_place():
    from cadless.store import _part_at

    doc = {"part": 1, "place": 0, "location": [10**400] + [0.0] * 11}

    assert _part_at(doc) is None
