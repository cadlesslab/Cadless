"""A copy an earlier release made of an unrebuilt import is a preview until run again.

ADR-0011 rule 2: a package's own files are served only as a preview until the
engine has rebuilt them. A copy or branch an earlier release made of such an
item holds those same files as an ordinary project, with nothing that recorded
which of its versions were copied; each is settled once, at start-up.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sqlite3
import struct
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from backend.app import create_app
from backend.catalog_state import COPY_REFUSAL, is_unverified_copy, ledger_for
from backend.routers import chat as chat_routes
from backend.routers import printing as printing_routes
from cadless import user_settings
from cadless.catalog.importer import imported_domain_dir, preview_items
from cadless.config import settings
from cadless.store import ScriptVersion, Store
from tests.preview_fixtures import glb, png

REBUILT = {"rebuilt": {"steps": [{"index": 1, "key": "k"}]}}
ACT = {printing_routes.ACTION_HEADER: "1"}


@pytest.fixture(autouse=True)
def _own_roots(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "catalog_root", tmp_path / "catalog")
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    (tmp_path / "data").mkdir()
    monkeypatch.setattr(user_settings, "_ENV_AT_START", frozenset())
    monkeypatch.setattr(settings, "printing", "auto")


def run(coro):
    return asyncio.run(coro)


@pytest.fixture
def store(tmp_path):
    store = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "artifacts")
    run(store.init())
    return store


def _item_dir(directory: Path, item_id: str, source: dict | None = None) -> None:
    item = directory / item_id
    item.mkdir(parents=True)
    (item / "manifest.json").write_text(json.dumps({"id": item_id, "steps": [{"index": 1}]}))
    if source is not None:
        (item / "source.json").write_text(json.dumps(source))


def _received(item_id: str, source: dict | None = None) -> None:
    _item_dir(imported_domain_dir("house"), item_id, source)


def _bundled(item_id: str) -> None:
    _item_dir(settings.domain_catalog_dir("house"), item_id)


FILES = {"stl": b"\x00" * 84, "glb": glb(), "thumbnail": png()}


async def _version(store: Store, project_id: int, **given):
    version = await store.add_version(
        project_id, "s1", "result = 1\n", ok=True, volume=5.0, bbox=(1.0, 2.0, 3.0), **given
    )
    directory = Path(store.version_artifact_dir(version.id))
    for kind, data in FILES.items():
        path = directory / f"model.{kind}"
        path.write_bytes(data)
        await store.add_artifact(version.id, kind, str(path))
    return version


async def _item(store: Store, item_id: str) -> int:
    project = await store.create_project(item_id, catalog_item_id=item_id)
    await _version(store, project.id)
    return project.id


def _as_an_earlier_release_left(store: Store, *project_ids: int) -> None:
    """Every version of these projects as written before copies were marked."""
    con = sqlite3.connect(store.db_path)
    try:
        con.executemany(
            "UPDATE script_versions SET unverified_copy=NULL WHERE project_id=?",
            [(p,) for p in project_ids],
        )
        con.commit()
    finally:
        con.close()


def _marks(store: Store, project_id: int) -> list[bool | None]:
    async def go():
        return [v.unverified_copy for v in await store.list_versions(project_id)]

    return run(go())


def _copy(store: Store, item_id: str) -> int:
    """A copy of ``item_id``, made and left as an earlier release would have."""

    async def go():
        item = await _item(store, item_id)
        copy = await store.clone_project(item)
        return copy.id

    copy_id = run(go())
    _as_an_earlier_release_left(store, copy_id)
    return copy_id


def _settle(store: Store) -> int:
    return run(store.settle_copies(preview_items))


# --- which versions are settled as unverified --------------------------------


def test_the_versions_a_copy_made_of_a_preview_are_marked(store):
    _received("old-kit")
    copy = _copy(store, "old-kit")

    assert _settle(store) == 1
    assert _marks(store, copy) == [True]


def test_a_version_built_in_the_copy_since_is_the_engines_own(store):
    _received("old-kit")
    copy = _copy(store, "old-kit")
    run(_version(store, copy))
    _as_an_earlier_release_left(store, copy)

    _settle(store)

    assert _marks(store, copy) == [True, False]


def test_every_version_of_a_copy_that_kept_no_times_is_marked(store):
    """A copy made before copies kept their versions' times wrote each as new."""
    _received("old-kit")

    async def go():
        item = await _item(store, "old-kit")
        copy = await store.create_project("old-kit (copy)")
        copied = await _version(store, copy.id)
        since = await _version(store, copy.id)
        return item, copy.id, copied, since

    item, copy, *_ = run(go())
    con = sqlite3.connect(store.db_path)
    con.execute("UPDATE projects SET derived_from_project_id=? WHERE id=?", (item, copy))
    con.commit()
    con.close()
    _as_an_earlier_release_left(store, copy)

    _settle(store)

    assert _marks(store, copy) == [True, True]


@pytest.mark.parametrize("source", [REBUILT, None], ids=["rebuilt-import", "bundled"])
def test_a_copy_of_an_item_no_preview_is_not_marked(store, source):
    if source is None:
        _bundled("kit")
    else:
        _received("kit", source)
    copy = _copy(store, "kit")

    assert _settle(store) == 0
    assert _marks(store, copy) == [False]


def test_a_branch_marks_its_seed_only(store):
    _received("old-kit")

    async def go():
        item = await _item(store, "old-kit")
        source = (await store.list_versions(item))[0]
        branch = await store.branch_project(source.id)
        await _version(store, branch.id)
        return branch.id

    branch = run(go())
    _as_an_earlier_release_left(store, branch)

    _settle(store)

    assert _marks(store, branch) == [True, False]


def test_a_copy_of_a_copy_answers_for_the_item_at_the_bottom(store):
    _received("old-kit")
    first = _copy(store, "old-kit")

    async def go():
        return (await store.clone_project(first)).id

    second = run(go())
    _as_an_earlier_release_left(store, first, second)

    _settle(store)

    assert _marks(store, second) == [True]


@pytest.mark.parametrize("gone", ["removed", "comes-back-on-itself"])
def test_a_copy_whose_lineage_cannot_be_followed_is_marked(store, gone):
    """Nothing is left to say the original was not a preview, and a rerun ends it."""
    _bundled("kit")
    copy = _copy(store, "kit")
    con = sqlite3.connect(store.db_path)
    source = copy + 1000 if gone == "removed" else copy
    con.execute("UPDATE projects SET derived_from_project_id=? WHERE id=?", (source, copy))
    con.commit()
    con.close()

    _settle(store)

    assert _marks(store, copy) == [True]


def test_a_branch_whose_origin_version_is_gone_marks_its_seed(store):
    """Of a bundled item, so a lineage followed to its end would mark nothing."""
    _bundled("kit")

    async def go():
        item = await _item(store, "kit")
        source = (await store.list_versions(item))[0]
        return (await store.branch_project(source.id)).id, source.id

    branch, source = run(go())
    _as_an_earlier_release_left(store, branch)
    con = sqlite3.connect(store.db_path)
    con.execute("DELETE FROM artifacts WHERE version_id=?", (source,))
    con.execute("DELETE FROM script_versions WHERE id=?", (source,))
    con.commit()
    con.close()

    _settle(store)

    assert _marks(store, branch) == [True]


def test_a_settled_copy_stays_settled_once_its_original_is_gone(store):
    _bundled("kit")
    copy = _copy(store, "kit")
    _settle(store)
    con = sqlite3.connect(store.db_path)
    con.execute("DELETE FROM projects WHERE catalog_item_id='kit'")
    con.commit()
    con.close()

    assert _settle(store) == 0
    assert _marks(store, copy) == [False]


def test_the_item_itself_is_left_to_the_item_rule(store):
    _received("old-kit")
    item = run(_item(store, "old-kit"))
    _as_an_earlier_release_left(store, item)

    assert _settle(store) == 0
    assert _marks(store, item) == [False]


# --- the mark travels and ends ------------------------------------------------


@pytest.mark.parametrize("how", ["copied", "branched"])
def test_copying_a_marked_version_passes_the_mark_on(store, how):
    _received("old-kit")
    copy = _copy(store, "old-kit")
    _settle(store)

    async def go():
        if how == "copied":
            return (await store.clone_project(copy)).id
        source = (await store.list_versions(copy))[0]
        return (await store.branch_project(source.id)).id

    assert _marks(store, run(go())) == [True]


@pytest.mark.parametrize("how", ["copied", "branched"])
def test_copying_a_version_nothing_has_settled_passes_it_on_as_unverified(store, how):
    _received("old-kit")
    copy = _copy(store, "old-kit")

    async def go():
        if how == "copied":
            return (await store.clone_project(copy)).id
        source = (await store.list_versions(copy))[0]
        return (await store.branch_project(source.id)).id

    versions = run(store.list_versions(run(go())))

    assert [is_unverified_copy(v) for v in versions] == [True]


def test_marking_a_version_rebuilt_keeps_what_was_rebuilt_and_its_measures(store):
    _received("old-kit")
    copy = _copy(store, "old-kit")
    _settle(store)
    vid = run(store.list_versions(copy))[0].id
    thumbnail = run(store.get_artifact(vid, "thumbnail")).path
    rebuilt = {kind: run(store.get_artifact(vid, kind)).path for kind in ("stl", "glb")}

    run(store.mark_rebuilt(vid, volume=9.0, bbox=(3.0, 3.0, 1.0), files=rebuilt))

    version = run(store.get_version(vid))
    assert (version.unverified_copy, version.volume, version.bbox) == (False, 9.0, (3.0, 3.0, 1.0))
    assert {a.kind for a in run(store.list_artifacts(vid))} == {"stl", "glb"}
    assert not Path(thumbnail).exists()


def test_a_version_built_without_saying_whether_it_was_copied_reads_as_unverified():
    version = ScriptVersion(1, 1, "s1", "result = 1\n", True, None, None, None, "t")

    assert is_unverified_copy(version)


def test_an_earlier_database_settles_every_version_of_a_project_with_no_lineage(tmp_path):
    con = sqlite3.connect(tmp_path / "db.sqlite")
    con.executescript(
        "CREATE TABLE projects (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL,"
        " created_at TEXT NOT NULL, updated_at TEXT NOT NULL, current_version_id INTEGER,"
        " branched_from_version_id INTEGER, derived_from_project_id INTEGER,"
        " catalog_item_id TEXT, owner TEXT);"
        "CREATE TABLE script_versions (id INTEGER PRIMARY KEY AUTOINCREMENT,"
        " project_id INTEGER NOT NULL, prompt TEXT NOT NULL, code TEXT, ok INTEGER NOT NULL,"
        " error TEXT, volume REAL, bbox_json TEXT, created_at TEXT NOT NULL);"
        "INSERT INTO projects(name, created_at, updated_at) VALUES ('mine', 't', 't');"
        "INSERT INTO projects(name, created_at, updated_at, derived_from_project_id)"
        " VALUES ('copy', 't', 't', 1);"
        "INSERT INTO projects(name, created_at, updated_at, branched_from_version_id)"
        " VALUES ('branch', 't', 't', 1);"
        "INSERT INTO script_versions(project_id, prompt, ok, created_at) VALUES (1, 'a', 1, 't');"
        "INSERT INTO script_versions(project_id, prompt, ok, created_at) VALUES (2, 'a', 1, 't');"
        "INSERT INTO script_versions(project_id, prompt, ok, created_at) VALUES (3, 'a', 1, 't');"
    )
    con.commit()
    con.close()
    store = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "artifacts")

    run(store.init())

    assert (_marks(store, 1), _marks(store, 2), _marks(store, 3)) == ([False], [None], [None])


# --- what a marked version is served as --------------------------------------


@pytest.fixture
def marked(store):
    _written_in(store, "old-kit", "mechanical")
    _received("old-kit")
    copy = _copy(store, "old-kit")
    return run(store.list_versions(copy))[0].id


def _client(store):
    return TestClient(create_app(store=store), headers=ACT)


def _written_in(store: Store, item_id: str, domain: str) -> None:
    """Record ``item_id`` in the catalog's ledger as an item of ``domain``."""
    ledger_for(store).record(item_id, 1, domain=domain)


def test_start_up_settles_the_copies_an_earlier_release_made(store, marked):
    with _client(store):
        pass

    assert run(store.get_version(marked)).unverified_copy is True


def test_a_version_left_unsettled_is_served_only_as_a_preview(store, marked, monkeypatch, caplog):
    """Nothing has looked, so nothing says its files are the engine's."""

    def unreadable(_ids):
        raise OSError("the received catalog cannot be read")

    monkeypatch.setattr("cadless.catalog.importer.preview_items", unreadable)
    with _client(store) as client:
        refused = client.get(f"/versions/{marked}/artifacts/stl")

    assert run(store.get_version(marked)).unverified_copy is None
    assert refused.status_code == 409
    assert "could not settle" in caplog.text


def test_a_marked_version_is_served_only_from_the_preview_route(store, marked):
    with _client(store) as client:
        refused = client.get(f"/versions/{marked}/artifacts/stl")
        viewed = client.get(f"/versions/{marked}/preview/glb")
        payload = client.get(f"/versions/{marked}").json()

    assert refused.status_code == 409
    assert refused.json()["detail"].startswith(COPY_REFUSAL.format(action="downloaded"))
    assert "makes its files this engine's own" in refused.json()["detail"]
    assert viewed.status_code == 200
    assert (payload["unverified"], payload["volume"]) == (True, None)


def test_a_marked_version_is_not_printed(store, marked):
    user_settings.save({"printer_address": "10.0.0.9"})
    with _client(store) as client:
        refused = client.post(f"/printing/versions/{marked}/slice")

    assert refused.status_code == 409
    assert refused.json()["detail"] == COPY_REFUSAL.format(action="printed")


def test_a_copy_lists_each_version_as_what_it_is(store, marked):
    copy = run(store.get_version(marked)).project_id
    with _client(store) as client:
        since = run(_version(store, copy)).id
        listed = {v["id"]: v["unverified"] for v in client.get(f"/projects/{copy}/versions").json()}

    assert listed == {marked: True, since: False}


def _rerun_writes(monkeypatch, *kinds: str) -> list[float]:
    """Have a rerun write ``kinds``; the scales it was asked to export at."""
    scales: list[float] = []

    def build(code, *, export_dir, export_scale=1.0):
        scales.append(export_scale)
        for kind in kinds:
            (Path(export_dir) / f"model.{kind}").write_bytes(FILES.get(kind, b"rebuilt"))
        return SimpleNamespace(ok=True, error=None, volume=9.0, bbox=(3.0, 3.0, 1.0))

    monkeypatch.setattr("backend.routers.versions.run_code", build)
    return scales


def test_a_rerun_version_of_a_marked_copy_is_served_normally(store, marked, monkeypatch):
    _rerun_writes(monkeypatch, "stl", "glb")
    with _client(store) as client:
        rerun = client.post(f"/versions/{marked}/rerun")
        served = client.get(f"/versions/{marked}/artifacts/stl")
        payload = client.get(f"/versions/{marked}").json()

    assert rerun.status_code == 200
    assert served.status_code == 200
    assert (payload["unverified"], payload["volume"]) == (False, 9.0)
    assert {a["kind"] for a in payload["artifacts"]} == {"stl", "glb"}


def test_a_rerun_of_a_version_of_ones_own_keeps_its_files_and_sizes(store, monkeypatch):
    async def go():
        project = await store.create_project("mine")
        return (await _version(store, project.id)).id

    vid = run(go())
    scales = _rerun_writes(monkeypatch, "stl")
    with _client(store) as client:
        rerun = client.post(f"/versions/{vid}/rerun")
        payload = client.get(f"/versions/{vid}").json()

    assert rerun.status_code == 200
    assert scales == [1.0]
    assert payload["volume"] == 5.0
    assert {a["kind"] for a in payload["artifacts"]} == set(FILES)


def test_a_rerun_lets_go_of_a_package_file_filed_under_another_name(store, marked, monkeypatch):
    """A row of a rebuilt kind still naming the package's file would serve it as rebuilt."""
    row = run(store.get_artifact(marked, "stl"))
    package = Path(row.path).with_name("model_p0.stl")
    Path(row.path).rename(package)
    con = sqlite3.connect(store.db_path)
    con.execute("UPDATE artifacts SET path=? WHERE id=?", (str(package), row.id))
    con.commit()
    con.close()

    def build(code, *, export_dir, export_scale=1.0):
        (Path(export_dir) / "model.stl").write_bytes(b"\x01" * 84)
        return SimpleNamespace(ok=True, error=None, volume=9.0, bbox=(3.0, 3.0, 1.0))

    monkeypatch.setattr("backend.routers.versions.run_code", build)
    with _client(store) as client:
        client.post(f"/versions/{marked}/rerun")
        served = client.get(f"/versions/{marked}/artifacts/stl")

    assert served.content == b"\x01" * 84
    assert [a.path for a in run(store.list_artifacts(marked))] == [
        str(package.with_name("model.stl"))
    ]
    assert not package.exists()


def test_a_chat_turn_on_a_marked_version_starts_from_no_size(store, marked, monkeypatch):
    """The box a marked version holds is the package's claim, not a measurement."""

    async def millimetres(*_args):
        return "mm"

    monkeypatch.setattr(chat_routes, "authoring_units", millimetres)
    run(store.settle_copies(preview_items))
    project = run(store.get_version(marked)).project_id
    run(store.set_current_version(project, marked))

    _code, _params, _assembly, size, version = run(chat_routes._current_model(store, project))

    assert (version.id, size) == (marked, None)


def test_a_rerun_lets_go_of_a_package_kind_it_did_not_write(store, marked, monkeypatch):
    step = Path(store.version_artifact_dir(marked)) / "model.step"
    step.write_bytes(b"ISO-10303-21;")
    run(store.add_artifact(marked, "step", str(step)))
    _rerun_writes(monkeypatch, "stl", "glb")
    with _client(store) as client:
        client.post(f"/versions/{marked}/rerun")
        payload = client.get(f"/versions/{marked}").json()

    assert {a["kind"] for a in payload["artifacts"]} == {"stl", "glb"}
    assert not step.exists()


def test_a_rerun_reports_the_size_of_the_files_it_wrote(store, marked, monkeypatch):
    def build(code, *, export_dir, export_scale=1.0):
        (Path(export_dir) / "model.stl").write_bytes(b"\x01" * 184)
        return SimpleNamespace(ok=True, error=None, volume=9.0, bbox=(3.0, 3.0, 1.0))

    monkeypatch.setattr("backend.routers.versions.run_code", build)
    with _client(store) as client:
        client.post(f"/versions/{marked}/rerun")
        payload = client.get(f"/versions/{marked}").json()

    assert [a["bytes"] for a in payload["artifacts"] if a["kind"] == "stl"] == [184]


def test_a_rerun_of_a_copy_written_in_metres_files_its_sizes_in_millimetres(
    store, marked, monkeypatch
):
    """Built at scale 1.0, a script in metres came back a thousand times smaller than
    the catalog filed it, and was then served as the engine's own."""
    _written_in(store, "old-kit", "house")
    scales: list[float] = []

    def build(code, *, export_dir, export_scale=1.0):
        scales.append(export_scale)
        (Path(export_dir) / "model.stl").write_bytes(b"\x01" * 84)
        return SimpleNamespace(ok=True, error=None, volume=240.0, bbox=(10.0, 8.0, 3.0))

    monkeypatch.setattr("backend.routers.versions.run_code", build)
    with _client(store) as client:
        client.post(f"/versions/{marked}/rerun")
        payload = client.get(f"/versions/{marked}").json()

    assert scales == [1000.0]
    assert payload["unverified"] is False
    assert payload["volume"] == pytest.approx(240e9)
    assert payload["bbox"] == pytest.approx([10000.0, 8000.0, 3000.0])


@pytest.mark.parametrize("why", ["gone", "unreadable"])
def test_a_copy_whose_unit_cannot_be_read_is_not_run_again(store, marked, monkeypatch, why):
    """Rebuilt at a guessed scale, it would be filed at sizes nobody measured."""
    ledger = ledger_for(store).path
    built: list[str] = []
    monkeypatch.setattr("backend.routers.versions.run_code", lambda code, **_kw: built.append(code))
    with _client(store) as client:
        # After start-up, which moves a damaged ledger aside before any request.
        if why == "gone":
            ledger.unlink()
        else:
            ledger.write_text("{not json")
        refused = client.post(f"/versions/{marked}/rerun")

    assert refused.status_code == 409
    assert "building it again makes a new version" in refused.json()["detail"]
    assert built == []
    kept = run(store.get_version(marked))
    assert (kept.unverified_copy, kept.volume) == (True, 5.0)


def _unmarked_copy(store: Store, item_id: str, served: bytes) -> tuple[int, int]:
    """A copy of ``item_id`` this engine has settled as its own, serving ``served`` as
    its STL: its item and its version."""

    async def go():
        item = await _item(store, item_id)
        copy = await store.clone_project(item)
        return item, (await store.list_versions(copy.id))[0].id

    item, version = run(go())
    (Path(store.version_artifact_dir(version)) / "model.stl").write_bytes(served)
    con = sqlite3.connect(store.db_path)
    con.execute("UPDATE script_versions SET unverified_copy=0 WHERE id=?", (version,))
    con.commit()
    con.close()
    return item, version


def _stl(width: float, depth: float, height: float) -> bytes:
    """A binary STL of one triangle spanning ``width`` by ``depth`` by ``height``."""
    corners = ((0.0, 0.0, 0.0), (width, 0.0, 0.0), (0.0, depth, height))
    facet = struct.pack("<3f", 0.0, 0.0, 0.0) + b"".join(struct.pack("<3f", *c) for c in corners)
    return b"\0" * 80 + struct.pack("<I", 1) + facet + b"\0\0"


def _obj(width: float, depth: float, height: float) -> str:
    """An OBJ of one triangle spanning ``width`` by ``depth`` by ``height``."""
    return f"v 0 0 0\nv {width} 0 0\nv 0 {depth} {height}\nf 1 2 3\n"


def _rerun_measures(monkeypatch, bbox: tuple[float, float, float]) -> list[float]:
    """Have a rerun measure ``bbox`` and write an STL and an OBJ spanning it at the
    scale it is asked to export at, as the exporters do; the scales it was asked for."""
    scales: list[float] = []

    def build(code, *, export_dir, export_scale=1.0):
        scales.append(export_scale)
        sides = [d * export_scale for d in bbox]
        (Path(export_dir) / "model.stl").write_bytes(_stl(*sides))
        (Path(export_dir) / "model.obj").write_text(_obj(*sides))
        return SimpleNamespace(ok=True, error=None, volume=2.0, bbox=bbox)

    monkeypatch.setattr("backend.routers.versions.run_code", build)
    return scales


def test_a_rerun_of_an_unmarked_copy_written_in_metres_is_built_at_the_catalog_s_size(
    store, monkeypatch
):
    """Rebuilt at scale 1.0, its files came back a thousandth of what the catalog filed."""
    _written_in(store, "kit", "house")
    _, vid = _unmarked_copy(store, "kit", _stl(3000.0, 3000.0, 1000.0))
    scales = _rerun_measures(monkeypatch, (3.0, 3.0, 1.0))
    with _client(store) as client:
        rerun = client.post(f"/versions/{vid}/rerun")

    assert rerun.status_code == 200
    assert scales == [1000.0]


def test_a_rerun_of_an_unmarked_copy_files_the_sizes_it_measured_in_millimetres(store, monkeypatch):
    """Its sizes become what the rerun measured, in millimetres: a copy made before sizes
    were kept in millimetres holds them in its item's unit."""
    _written_in(store, "kit", "house")
    _, vid = _unmarked_copy(store, "kit", _stl(3000.0, 3000.0, 1000.0))
    _rerun_measures(monkeypatch, (3.0, 3.0, 1.0))
    with _client(store) as client:
        client.post(f"/versions/{vid}/rerun")
        payload = client.get(f"/versions/{vid}").json()

    assert payload["volume"] == pytest.approx(2e9)
    assert payload["bbox"] == pytest.approx([3000.0, 3000.0, 1000.0])
    assert {a["kind"] for a in payload["artifacts"]} == set(FILES) | {"obj"}


def test_a_version_built_since_in_a_copy_written_in_metres_is_rerun_at_its_own_scale(
    store, monkeypatch
):
    """A model generated in the copy is the engine's, built at 1.0: rebuilt at its
    item's scale it came back a thousand times larger than its files."""
    _written_in(store, "kit", "house")
    item, _ = _unmarked_copy(store, "kit", _stl(3000.0, 3000.0, 1000.0))

    async def go():
        copy = next(p for p in await store.list_projects() if p.derived_from_project_id == item)
        return (await _version(store, copy.id)).id

    vid = run(go())
    (Path(store.version_artifact_dir(vid)) / "model.stl").write_bytes(_stl(50.0, 50.0, 50.0))
    scales = _rerun_measures(monkeypatch, (50.0, 50.0, 50.0))
    with _client(store) as client:
        rerun = client.post(f"/versions/{vid}/rerun")
        payload = client.get(f"/versions/{vid}").json()

    assert rerun.status_code == 200
    assert scales == [1000.0, 1.0]
    assert payload["volume"] == 5.0
    stl = Path(store.version_artifact_dir(vid)) / "model.stl"
    assert stl.read_bytes() == _stl(50.0, 50.0, 50.0)


def test_a_copy_filed_in_metres_whose_item_is_gone_is_rebuilt_at_the_scale_of_its_files(
    store, monkeypatch
):
    """Filed at (1, 2, 3), the size a build at 1.0 measures, as a copy made before sizes
    were kept in millimetres was: only its files say they were made at 1000."""
    _written_in(store, "kit", "house")
    item, vid = _unmarked_copy(store, "kit", _stl(1000.0, 2000.0, 3000.0))
    run(store.delete_project(item))
    scales = _rerun_measures(monkeypatch, (1.0, 2.0, 3.0))
    with _client(store) as client:
        rerun = client.post(f"/versions/{vid}/rerun")
        payload = client.get(f"/versions/{vid}").json()

    assert rerun.status_code == 200
    assert scales == [1.0, 1000.0]
    assert payload["bbox"] == pytest.approx([1000.0, 2000.0, 3000.0])
    stl = Path(store.version_artifact_dir(vid)) / "model.stl"
    assert stl.read_bytes() == _stl(1000.0, 2000.0, 3000.0)


def test_a_failed_version_in_a_copy_written_in_metres_is_rerun_at_1(store, monkeypatch):
    """It serves no files to say what it was made at, and the engine builds at 1.0."""
    _written_in(store, "kit", "house")
    item, _ = _unmarked_copy(store, "kit", _stl(3000.0, 3000.0, 1000.0))

    async def go():
        copy = next(p for p in await store.list_projects() if p.derived_from_project_id == item)
        return (await store.add_version(copy.id, "s2", "result = 1\n", ok=False)).id

    vid = run(go())
    scales = _rerun_measures(monkeypatch, (1.0, 2.0, 3.0))
    with _client(store) as client:
        rerun = client.post(f"/versions/{vid}/rerun")

    assert rerun.status_code == 200
    assert scales == [1.0]


def _filed(store: Store, version_id: int, bbox: tuple[float, ...] | None) -> None:
    """File ``bbox`` as the version's size, or none."""
    con = sqlite3.connect(store.db_path)
    con.execute(
        "UPDATE script_versions SET bbox_json=? WHERE id=?",
        (None if bbox is None else json.dumps(bbox), version_id),
    )
    con.commit()
    con.close()


_FITS_NO_UNIT = [
    pytest.param(_stl(5.0, 5.0, 5.0), (1.0, 2.0, 3.0), "no unit's scale", id="no unit's scale"),
    pytest.param(
        FILES["stl"], (5.0, 5.0, 5.0), "no unit's scale", id="unreadable, filed at no unit's"
    ),
    pytest.param(FILES["stl"], None, "could not measure the STL", id="unreadable, nothing filed"),
]


@pytest.mark.parametrize(("served", "filed", "why"), _FITS_NO_UNIT)
def test_a_copy_whose_files_fit_no_unit_is_not_written(store, monkeypatch, served, filed, why):
    """Files, or failing them a filed size, matching no unit's scale are not rewritten."""
    _written_in(store, "kit", "house")
    item, vid = _unmarked_copy(store, "kit", served)
    _filed(store, vid, filed)
    run(store.delete_project(item))
    before = run(store.get_version(vid))
    scales = _rerun_measures(monkeypatch, (1.0, 2.0, 3.0))
    with _client(store) as client:
        refused = client.post(f"/versions/{vid}/rerun")

    assert refused.status_code == 409
    assert refused.json()["detail"].endswith("so nothing was written.")
    assert scales == [1.0]
    assert (Path(store.version_artifact_dir(vid)) / "model.stl").read_bytes() == served
    kept = run(store.get_version(vid))
    assert (kept.volume, kept.bbox) == (before.volume, before.bbox)


@pytest.mark.parametrize(("served", "filed", "why"), _FITS_NO_UNIT)
def test_a_copy_whose_files_fit_no_unit_says_why_in_the_log(
    store, monkeypatch, caplog, served, filed, why
):
    """The refusal names no reason, so the log does."""
    _written_in(store, "kit", "house")
    item, vid = _unmarked_copy(store, "kit", served)
    _filed(store, vid, filed)
    run(store.delete_project(item))
    _rerun_measures(monkeypatch, (1.0, 2.0, 3.0))
    with caplog.at_level(logging.WARNING, logger="backend.routers.versions"):
        with _client(store) as client:
            assert client.post(f"/versions/{vid}/rerun").status_code == 409

    assert why in caplog.text


def _branch_of_a_deleted_project(store: Store, *, files: bool) -> int:
    """The version of a branch whose source project was deleted after it was made."""

    async def go():
        source = await store.create_project("mine")
        if files:
            await _version(store, source.id)
        else:
            await store.add_version(source.id, "s1", "result = 1\n", ok=False)
        branch = await store.clone_project(source.id)
        await store.delete_project(source.id)
        return (await store.list_versions(branch.id))[0].id

    return run(go())


def test_a_branch_whose_source_is_gone_is_rerun_as_before(store, monkeypatch):
    """Its line cannot be followed either, and its files were made at 1.0."""
    vid = _branch_of_a_deleted_project(store, files=True)
    (Path(store.version_artifact_dir(vid)) / "model.stl").write_bytes(_stl(1.0, 2.0, 3.0))
    scales = _rerun_measures(monkeypatch, (1.0, 2.0, 3.0))
    with _client(store) as client:
        rerun = client.post(f"/versions/{vid}/rerun")
        payload = client.get(f"/versions/{vid}").json()

    assert rerun.status_code == 200
    assert scales == [1.0]
    assert payload["volume"] == 5.0


def test_a_copy_whose_stl_is_lost_is_rerun_at_the_scale_its_obj_shows(store, monkeypatch):
    """A copy filed in its item's unit reads as 1.0 by its size: the OBJ it serves
    says otherwise, and every file it serves is kept at the catalog's size."""
    _written_in(store, "kit", "house")
    _, vid = _unmarked_copy(store, "kit", FILES["stl"])
    obj = Path(store.version_artifact_dir(vid)) / "model.obj"
    obj.write_text(_obj(1000.0, 2000.0, 3000.0))
    run(store.add_artifact(vid, "obj", str(obj)))
    scales = _rerun_measures(monkeypatch, (1.0, 2.0, 3.0))
    with _client(store) as client:
        rerun = client.post(f"/versions/{vid}/rerun")

    assert rerun.status_code == 200
    assert scales == [1000.0]
    assert obj.read_text() == _obj(1000.0, 2000.0, 3000.0)


def test_an_stl_is_measured_across_every_block_it_is_read_in(tmp_path, monkeypatch):
    """Its box runs from the first block read to the last."""
    from backend.routers import versions

    monkeypatch.setattr("cadless.binary_stl.BLOCK", 1)

    def facet(*xs: float) -> bytes:
        corners = b"".join(struct.pack("<3f", x, 0.0, 0.0) for x in xs)
        return struct.pack("<3f", 0.0, 0.0, 0.0) + corners + b"\0\0"

    facets = facet(0.0, 1.0, 0.5) + facet(3.0, 4.0, 3.5) + facet(6.0, 7.0, 6.5)
    path = tmp_path / "model.stl"
    path.write_bytes(b"\0" * 80 + struct.pack("<I", 3) + facets)

    assert versions._stl_extent(path) == 7.0


def _fifo(path: Path) -> None:
    os.mkfifo(path)


def _linked(path: Path) -> None:
    (path.parent / "real.stl").write_bytes(_stl(1.0, 2.0, 3.0))
    path.symlink_to(path.parent / "real.stl")


def _long_line(path: Path) -> None:
    path.write_text("v 0 0 0\n# " + "x" * 600 + "\nv 1 2 3\n")


def _past_the_cap(path: Path) -> None:
    path.write_text("v 0 0 0\nv 1 2 3\n" * 8)


def _not_a_number(path: Path) -> None:
    whole = _stl(1.0, 2.0, 3.0)
    path.write_bytes(whole[:96] + struct.pack("<f", float("nan")) + whole[100:])


@pytest.mark.parametrize(
    ("kind", "make"),
    [
        pytest.param("stl", _linked, id="a link"),
        pytest.param("stl", _fifo, id="a fifo"),
        pytest.param("obj", _long_line, id="a line longer than an exporter writes"),
        pytest.param("obj", _past_the_cap, id="larger than a rerun reads"),
        pytest.param("stl", _not_a_number, id="a point that is not a number"),
    ],
)
def test_a_mesh_a_rerun_should_not_read_is_not_measured(tmp_path, monkeypatch, kind, make):
    """Refused at once, so another mesh or the filed size decides."""
    from backend.routers import versions

    if make is _past_the_cap:
        monkeypatch.setattr(versions, "_MOST_OBJ_BYTES", 64)
    path = tmp_path / f"model.{kind}"
    make(path)
    measured: list[float | None] = []
    reader = threading.Thread(target=lambda: measured.append(versions._measured(kind, path)))
    reader.start()
    reader.join(5)
    waited = reader.is_alive()
    if waited:
        with open(path, "wb"):  # let a reader waiting on a FIFO go
            pass
        reader.join(5)

    assert not waited
    assert measured == [None]


@pytest.mark.parametrize("lost", ["unreadable", "gone"])
def test_a_branch_whose_stl_cannot_be_read_is_rerun_at_the_scale_filed_for_it(
    store, monkeypatch, lost
):
    """A rerun is how a lost file is written again, so its filed size stands in."""
    vid = _branch_of_a_deleted_project(store, files=True)
    stl = Path(store.version_artifact_dir(vid)) / "model.stl"
    if lost == "gone":
        stl.unlink()
    scales = _rerun_measures(monkeypatch, (1.0, 2.0, 3.0))
    with _client(store) as client:
        rerun = client.post(f"/versions/{vid}/rerun")

    assert rerun.status_code == 200
    assert scales == [1.0]
    assert stl.read_bytes() == _stl(1.0, 2.0, 3.0)


def test_a_failed_version_whose_source_is_gone_is_rerun(store, monkeypatch):
    """It serves no files, so none can change size."""
    vid = _branch_of_a_deleted_project(store, files=False)
    _rerun_measures(monkeypatch, (1.0, 2.0, 3.0))
    with _client(store) as client:
        rerun = client.post(f"/versions/{vid}/rerun")

    assert rerun.status_code == 200
    assert (Path(store.version_artifact_dir(vid)) / "model.stl").read_bytes() == _stl(1.0, 2.0, 3.0)


def test_a_failed_rerun_of_a_marked_version_still_reports_it_unverified(store, marked, monkeypatch):
    def fails(code, *, export_dir, export_scale=1.0):
        return SimpleNamespace(ok=False, error="boom", volume=None, bbox=None)

    monkeypatch.setattr("backend.routers.versions.run_code", fails)
    with _client(store) as client:
        out = client.post(f"/versions/{marked}/rerun").json()

    assert (out["ok"], out["version"]["unverified"], out["version"]["volume"]) == (
        False,
        True,
        None,
    )


def test_reverting_to_a_marked_version_reports_it_unverified(store, marked):
    copy = run(store.get_version(marked)).project_id
    with _client(store) as client:
        reverted = client.post(f"/projects/{copy}/revert", json={"version_id": marked}).json()

    assert (reverted["unverified"], reverted["volume"]) == (True, None)


def test_a_marked_candidate_is_listed_as_unverified(store, marked):
    copy = run(store.get_version(marked)).project_id
    loser = run(
        store.add_version(
            copy,
            "s1",
            "result = 2\n",
            ok=True,
            volume=5.0,
            candidate_of_version_id=marked,
            unverified_copy=True,
        )
    )
    with _client(store) as client:
        listed = client.get(f"/versions/{marked}/candidates").json()

    assert [(v["id"], v["unverified"], v["volume"]) for v in listed] == [(loser.id, True, None)]


# --- when start-up settles ------------------------------------------------------


def test_the_catalog_loads_after_the_copies_are_settled(store, marked, monkeypatch):
    """A load may replace an item's row, after which a copy's lineage no longer reaches it."""
    seen = []

    async def load_all(store_, ledger, catalog_dir, **_kwargs):
        seen.append((await store.get_version(marked)).unverified_copy)
        return {}

    monkeypatch.setattr("cadless.catalog.loader.load_all", load_all)
    with _client(store):
        pass

    assert seen and set(seen) == {True}


def _ledger_path(store: Store) -> Path:
    return Path(store.db_path).parent / "catalog-ledger.json"


def test_a_copy_of_an_item_only_the_ledger_records_is_settled_as_its(store):
    """A database from before the column names its items in the ledger alone."""
    _received("old-kit")
    copy = _copy(store, "old-kit")
    item = run(store.get_project(copy)).derived_from_project_id
    run(store.set_catalog_item_id(item, None))
    _ledger_path(store).write_text(json.dumps({"old-kit": {"project_id": item, "step_count": 1}}))

    with _client(store):
        pass

    assert _marks(store, copy) == [True]


def test_nothing_is_settled_while_no_record_says_which_projects_are_items(store, marked):
    con = sqlite3.connect(store.db_path)
    con.execute("UPDATE projects SET catalog_item_id=NULL")
    con.commit()
    con.close()
    _ledger_path(store).write_text("{not json")

    with _client(store):
        pass

    assert run(store.get_version(marked)).unverified_copy is None
