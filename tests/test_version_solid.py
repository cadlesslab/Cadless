"""A built version's solid kept in the solid store, and the version's root key."""

from __future__ import annotations

import asyncio
import logging
import os
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import backend.routers.generation as gen
from backend import version_solid
from backend.app import create_app
from backend.routers import chat, versions
from backend.version_solid import keep_solid
from cadless import solid_store
from cadless.config import settings
from cadless.identity import SYSTEM_KEY, Principal
from cadless.pipeline import GenerationResult
from cadless.scoped_store import ScopedStore
from cadless.solid_store import Measured, SolidRefused, SolidStore
from cadless.store import Store

A, B = "user-a", "user-b"
CODE = 'params = {"w": 10.0, "n": 2}\nresult = Box(params["w"], 1, 1)\n'
PARAMS = {"w": 10.0, "n": 2}
TYPES = {"w": "float", "n": "int"}
_FACTS = Measured(6.0, (1.0, 2.0, 3.0), True)


@pytest.fixture
def store(tmp_path):
    made = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "artifacts")
    asyncio.run(made.init())
    return made


@pytest.fixture
def solids(tmp_path, monkeypatch):
    """The store every writer is handed, measuring by a stand-in, and what it measured."""
    measured = []

    def measure(solid):
        measured.append(solid.read_bytes())
        return _FACTS

    made = SolidStore(
        tmp_path / "data" / "solids",
        staging_root=tmp_path / "data" / "worker-staging",
        cap=1 << 20,
        measure=measure,
    )
    monkeypatch.setattr(SolidStore, "for_settings", classmethod(lambda cls, config=None: made))
    # A worker for the writer alone: a build asked of one would go to it.
    monkeypatch.setattr(
        version_solid, "settings", settings.model_copy(update={"worker_url": "http://w.invalid"})
    )
    return made, measured


def _run(path: Path, files: dict[str, bytes]) -> Path:
    path.mkdir(parents=True)
    for name, data in files.items():
        (path / name).write_bytes(data)
    return path


def _version(store: Store, owner: str, code: str = CODE):
    async def go():
        project = await store.create_project("p", owner=owner)
        return await store.add_version(project.id, "a bar", code, True, owner=owner)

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
            version.id, made, source, recipe=CODE, params=PARAMS, types=TYPES, owner=A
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
                version.id, made, source, recipe=CODE, params=PARAMS, types=TYPES, owner=B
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
                shipped.id, made, source, recipe=CODE, params=PARAMS, types=TYPES, owner=A
            )
        )

    assert measured == []
    assert _read(store, shipped.id).root_key is None


def test_a_node_retired_before_it_is_recorded_is_no_root(store, solids, tmp_path, monkeypatch):
    made, _ = solids
    version = _version(store, A)
    stored = solid_store.store_solid

    async def then_retired(*args, **kwargs):
        done = await stored(*args, **kwargs)
        await store.forget_node(done.key)
        return done

    monkeypatch.setattr(solid_store, "store_solid", then_retired)

    with pytest.raises(LookupError):
        asyncio.run(
            store.keep_version_solid(
                version.id,
                made,
                _run(tmp_path / "s", {"solid.brep": b"brep"}),
                recipe=CODE,
                params=PARAMS,
                types=TYPES,
                owner=A,
            )
        )

    assert _read(store, version.id).root_key is None


# ---- the writer --------------------------------------------------------------


def _keep(store, version, run_dir, code=CODE, owner=A):
    scoped = ScopedStore(store, Principal(owner))
    return asyncio.run(keep_solid(scoped, version.id, run_dir, code))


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


def test_the_solid_is_stored_alone_and_the_build_s_exports_are_left(store, solids, tmp_path):
    made, _ = solids
    version = _version(store, A)
    run_dir = _run(
        tmp_path / "r", {"solid.brep": b"brep", "model.glb": b"glb", "model.step": b"step"}
    )

    key = _keep(store, version, run_dir)

    assert {b.kind for b in asyncio.run(store.get_node(key)).blobs} == {"brep"}
    assert sorted(p.name for p in run_dir.iterdir()) == ["model.glb", "model.step"]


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

    def refused(solid):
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


def _current_when_kept(store, monkeypatch, module):
    """Whether each version was current already when its solid was kept: a list, one per call."""
    seen = []
    real = module.keep_solid

    async def spy(scoped, version_id, run_dir, code):
        version = await store.get_version(version_id)
        project = await store.get_project(version.project_id)
        seen.append(project.current_version_id == version_id)
        return await real(scoped, version_id, run_dir, code)

    monkeypatch.setattr(module, "keep_solid", spy)
    return seen


def _holds(store, version_id):
    root = _read(store, version_id).root_key
    return root is not None and asyncio.run(store.node_holders(root)) == [f"version:{version_id}"]


def test_a_generated_version_records_its_solid(client, store, solids, monkeypatch):
    def built(intent, export_dir, on_progress=None, prior_code=None):
        (Path(export_dir) / "model.glb").write_bytes(b"glTF")
        (Path(export_dir) / "solid.brep").write_bytes(b"brep")
        return GenerationResult(ok=True, intent=intent, code=CODE, volume=10.0, attempts=[])

    monkeypatch.setattr(gen, "generate_cad", built)
    current = _current_when_kept(store, monkeypatch, gen)
    pid = client.post("/projects", json={"name": "P"}).json()["id"]

    version = client.post(f"/projects/{pid}/generate", json={"prompt": "a bar"}).json()["version"]

    assert _holds(store, version["id"])
    assert current == [True]


def test_a_generated_version_s_turn_is_settled_before_its_solid_is_kept(
    client, store, solids, monkeypatch
):
    def built(intent, export_dir, on_progress=None, prior_code=None):
        (Path(export_dir) / "solid.brep").write_bytes(b"brep")
        return GenerationResult(ok=True, intent=intent, code=CODE, volume=10.0, attempts=[])

    monkeypatch.setattr(gen, "generate_cad", built)
    settled = []

    async def spy(scoped, version_id, run_dir, code):
        version = await store.get_version(version_id)
        session = await store.get_or_create_session(version.project_id)
        replies = [m for m in await store.list_messages(session.id) if m.version_id == version_id]
        settled.append([m.status for m in replies])

    monkeypatch.setattr(gen, "keep_solid", spy)
    pid = client.post("/projects", json={"name": "P"}).json()["id"]

    client.post(f"/projects/{pid}/generate", json={"prompt": "a bar"})

    assert settled == [["ok"]]


def test_a_reparametrized_version_records_its_solid(client, store, solids, monkeypatch):
    code = 'from build123d import *\nparams = {"size": 10}\nresult = Box(params["size"], 2, 3)\n'

    async def seed():
        project = await store.create_project("P")
        return await store.add_version(project.id, "a box", code, True, parameters={"size": 10})

    version = asyncio.run(seed())
    current = _current_when_kept(store, monkeypatch, versions)

    reply = client.post(f"/versions/{version.id}/reparametrize", json={"params": {"size": 12}})

    assert reply.status_code == 200, reply.text
    assert _holds(store, reply.json()["version"]["id"])
    assert current == [True]


def test_a_chat_built_version_records_its_solid(store, solids, tmp_path, monkeypatch):
    current = _current_when_kept(store, monkeypatch, chat)
    staging = tmp_path / "staging"
    built = _run(staging / "turn", {"model.glb": b"glTF", "solid.brep": b"brep"})
    payload = {"ok": True, "code": CODE, "thumbnail": str(built / "model.glb")}

    async def go():
        project = await store.create_project("P")
        return await chat._persist_tool_version(
            store, project.id, "a bar", payload, staging=staging
        )

    assert _holds(store, asyncio.run(go()))
    assert current == [True]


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
