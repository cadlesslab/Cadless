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
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from backend.app import create_app
from backend.catalog_state import (
    COPY_REFUSAL,
    authoring_units,
    built_scale,
    is_unverified_copy,
    ledger_for,
)
from backend.routers import chat as chat_routes
from backend.routers import printing as printing_routes
from cadless import user_settings
from cadless.catalog.holders import SHARED
from cadless.catalog.importer import imported_domain_dir, preview_items
from cadless.config import settings
from cadless.pipeline import GenerationResult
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
    _item_dir(imported_domain_dir("house", holder=SHARED), item_id, source)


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
    return run(store.settle_copies(partial(preview_items, holder=SHARED)))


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


def test_a_file_a_row_names_by_a_relative_path_is_the_one_its_rebuild_names(
    store, tmp_path, monkeypatch
):
    """A row stored while the data directory was named relative to where the
    server ran names the same file as the rebuild's absolute path to it."""
    _received("old-kit")
    copy = _copy(store, "old-kit")
    _settle(store)
    vid = run(store.list_versions(copy))[0].id
    rebuilt = {kind: run(store.get_artifact(vid, kind)).path for kind in ("stl", "glb")}
    monkeypatch.chdir(tmp_path)
    con = sqlite3.connect(store.db_path)
    with con:
        for path in rebuilt.values():
            con.execute(
                "UPDATE artifacts SET path=? WHERE path=?",
                (str(Path(path).relative_to(tmp_path)), path),
            )
    con.close()

    run(store.mark_rebuilt(vid, volume=9.0, bbox=(3.0, 3.0, 1.0), files=rebuilt))

    assert all(Path(path).exists() for path in rebuilt.values())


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

    def build(code, *, export_dir, export_scale=1.0, **_asked):
        scales.append(export_scale)
        for kind in kinds:
            (Path(export_dir) / f"model.{kind}").write_bytes(FILES.get(kind, b"rebuilt"))
        return SimpleNamespace(
            ok=True, error=None, toolchain=None, volume=9.0, bbox=(3.0, 3.0, 1.0)
        )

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

    def build(code, *, export_dir, export_scale=1.0, **_asked):
        (Path(export_dir) / "model.stl").write_bytes(b"\x01" * 84)
        return SimpleNamespace(
            ok=True, error=None, toolchain=None, volume=9.0, bbox=(3.0, 3.0, 1.0)
        )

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
    run(store.settle_copies(partial(preview_items, holder=SHARED)))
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
    def build(code, *, export_dir, export_scale=1.0, **_asked):
        (Path(export_dir) / "model.stl").write_bytes(b"\x01" * 184)
        return SimpleNamespace(
            ok=True, error=None, toolchain=None, volume=9.0, bbox=(3.0, 3.0, 1.0)
        )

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

    def build(code, *, export_dir, export_scale=1.0, **_asked):
        scales.append(export_scale)
        (Path(export_dir) / "model.stl").write_bytes(b"\x01" * 84)
        return SimpleNamespace(
            ok=True, error=None, toolchain=None, volume=240.0, bbox=(10.0, 8.0, 3.0)
        )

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

    def build(code, *, export_dir, export_scale=1.0, **_asked):
        scales.append(export_scale)
        sides = [d * export_scale for d in bbox]
        (Path(export_dir) / "model.stl").write_bytes(_stl(*sides))
        (Path(export_dir) / "model.obj").write_text(_obj(*sides))
        return SimpleNamespace(ok=True, error=None, toolchain=None, volume=2.0, bbox=bbox)

    monkeypatch.setattr("backend.routers.versions.run_code", build)
    return scales


def _a_copy_that_kept_no_times_of_a_metres_item(
    store: Store, *, serving: bool = True, copied_serving: bool = True, second: str | None = None
) -> tuple[int, int]:
    """A copy of an item written in metres, made before copies kept their versions'
    times: the version it copied, holding the item's code, and a 30 by 30 by 10 mm
    cube built in it since, serving its STL where ``serving``. Both are marked.

    The copied version serves the item's files where ``copied_serving``. Where
    ``second`` is given, the item has a second version holding that code, and the
    copied version holds it, serving nothing."""
    _written_in(store, "old-kit", "house")
    _received("old-kit")

    async def go():
        item = await _item(store, "old-kit")
        if second is not None:
            await store.add_version(item, "s2", second, ok=True)
        copy = await store.create_project("old-kit (copy)")
        if copied_serving and second is None:
            copied = await _version(store, copy.id)
        else:
            code = second if second is not None else "result = 1\n"
            copied = await store.add_version(
                copy.id, "s1", code, ok=True, volume=5.0, bbox=(1.0, 2.0, 3.0)
            )
        cube = await store.add_version(
            copy.id, "a cube", "result = cube(30, 30, 10)\n", ok=True, bbox=(30.0, 30.0, 10.0)
        )
        return item, copy.id, copied.id, cube.id

    item, copy, copied, cube = run(go())
    con = sqlite3.connect(store.db_path)
    con.execute("UPDATE projects SET derived_from_project_id=? WHERE id=?", (item, copy))
    con.commit()
    con.close()
    _as_an_earlier_release_left(store, copy)
    _settle(store)
    if serving:
        _serving(store, cube, ("model.stl", _stl(30.0, 30.0, 10.0)))
    assert _marks(store, copy) == [True, True]
    return copied, cube


def test_a_model_built_in_a_marked_copy_is_not_rerun_at_its_item_s_unit(store, monkeypatch):
    """The mark says the files may be a package's, not that the code is the item's."""
    _, cube = _a_copy_that_kept_no_times_of_a_metres_item(store)
    scales = _rerun_measures(monkeypatch, (30.0, 30.0, 10.0))

    with _client(store) as client:
        client.post(f"/versions/{cube}/rerun")
        payload = client.get(f"/versions/{cube}").json()

    assert scales[-1] == 1.0
    assert payload["bbox"] == pytest.approx([30.0, 30.0, 10.0])


def test_a_model_built_in_a_marked_copy_serving_no_files_is_rerun_at_1(store, monkeypatch):
    """Its code is not its item's, so it is read as any version is: one serving no
    files goes by the size filed for it, which a build at 1.0 matches."""
    _, cube = _a_copy_that_kept_no_times_of_a_metres_item(store, serving=False)
    scales = _rerun_measures(monkeypatch, (30.0, 30.0, 10.0))

    with _client(store) as client:
        rerun = client.post(f"/versions/{cube}/rerun")

    assert rerun.status_code == 200
    assert scales[-1] == 1.0
    stl = Path(store.version_artifact_dir(cube)) / "model.stl"
    assert stl.read_bytes() == _stl(30.0, 30.0, 10.0)


def test_a_model_built_in_a_marked_copy_with_neither_files_nor_a_size_is_rerun_at_1(
    store, monkeypatch
):
    """Nothing filed corrects a first build: its code not being its item's is all
    that keeps it from being built at its item's unit."""
    _, cube = _a_copy_that_kept_no_times_of_a_metres_item(store, serving=False)
    _filed(store, cube, None)
    scales = _rerun_measures(monkeypatch, (30.0, 30.0, 10.0))

    with _client(store) as client:
        rerun = client.post(f"/versions/{cube}/rerun")
        payload = client.get(f"/versions/{cube}").json()

    assert rerun.status_code == 200
    assert scales == [1.0]
    assert payload["bbox"] == pytest.approx([30.0, 30.0, 10.0])


@pytest.mark.parametrize(("which", "why"), [("copied", "item gone"), ("cube", "ledger unreadable")])
def test_a_marked_version_whose_item_s_unit_cannot_be_read_is_not_run_again(
    store, monkeypatch, which, why
):
    """Whatever code it holds: where the unit cannot be read the line may no longer
    reach the item, and then nothing tells whose code the version holds."""
    copied, cube = _a_copy_that_kept_no_times_of_a_metres_item(store)
    vid = copied if which == "copied" else cube
    scales = _rerun_measures(monkeypatch, (3.0, 3.0, 1.0))

    with _client(store) as client:
        if why == "item gone":
            copy = run(store.get_project(run(store.get_version(vid)).project_id))
            run(store.delete_project(copy.derived_from_project_id))
        else:
            ledger_for(store).path.write_text("{not json")
        refused = client.post(f"/versions/{vid}/rerun")

    assert refused.status_code == 409
    assert scales == []
    assert run(store.get_version(vid)).unverified_copy is True


@pytest.mark.parametrize(
    "copy", ["of its first version", "of its second version"], ids=["first", "second"]
)
def test_a_marked_copy_of_its_item_s_code_serving_no_files_is_rerun_at_its_item_s_unit(
    store, monkeypatch, copy
):
    """With no file to show a scale, the code says it: any of the item's versions'
    is written in the item's unit."""
    second = "result = 2\n" if copy == "of its second version" else None
    copied, _ = _a_copy_that_kept_no_times_of_a_metres_item(
        store, copied_serving=False, second=second
    )
    scales = _rerun_measures(monkeypatch, (3.0, 3.0, 1.0))

    with _client(store) as client:
        assert client.post(f"/versions/{copied}/rerun").status_code == 200

    assert scales == [1000.0]


def test_a_project_nothing_was_copied_or_branched_from_is_written_in_millimetres(store):
    own = run(store.create_project("own"))

    assert run(authoring_units(store, own)) == "mm"


def test_a_line_that_comes_back_on_itself_has_no_unit_to_read(store):
    """Followed round and round it reaches no item, and nothing says it began as
    the engine's own."""
    first, second = run(store.create_project("first")), run(store.create_project("second"))
    con = sqlite3.connect(store.db_path)
    con.execute("UPDATE projects SET derived_from_project_id=? WHERE id=?", (second.id, first.id))
    con.execute("UPDATE projects SET derived_from_project_id=? WHERE id=?", (first.id, second.id))
    con.commit()
    con.close()

    assert run(authoring_units(store, run(store.get_project(first.id)))) is None


def test_a_marked_copy_of_its_item_s_code_is_rerun_at_its_item_s_unit(store, monkeypatch):
    """With no times kept there is no line to read its scale by, and its files are a
    package's: the code it holds is what says the item's unit is its own."""
    copied, _ = _a_copy_that_kept_no_times_of_a_metres_item(store)
    scales = _rerun_measures(monkeypatch, (3.0, 3.0, 1.0))

    with _client(store) as client:
        answered = client.post(f"/versions/{copied}/rerun")

    assert answered.status_code == 200
    assert scales == [1000.0]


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
    assert scales == [1.0]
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
    """A copy filed in its item's unit whose item is gone reads as 1.0 by its size:
    the OBJ it serves says otherwise, and every file it serves is kept at the
    catalog's size."""
    _written_in(store, "kit", "house")
    item, vid = _unmarked_copy(store, "kit", FILES["stl"])
    run(store.delete_project(item))
    obj = Path(store.version_artifact_dir(vid)) / "model.obj"
    obj.write_text(_obj(1000.0, 2000.0, 3000.0))
    run(store.add_artifact(vid, "obj", str(obj)))
    scales = _rerun_measures(monkeypatch, (1.0, 2.0, 3.0))
    with _client(store) as client:
        rerun = client.post(f"/versions/{vid}/rerun")

    assert rerun.status_code == 200
    assert scales == [1.0, 1000.0]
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

    assert versions._measured("stl", [path]) == 7.0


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
    reader = threading.Thread(target=lambda: measured.append(versions._measured(kind, [path])))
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
    def fails(code, *, export_dir, export_scale=1.0, **_asked):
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


# --- builds a copy written in metres makes after its first --------------------

_METRES = "params = {'w': 3.0}\nresult = Box(params['w'], 3, 1)\n"


def _metres_seed(store: Store) -> int:
    """The first version of a settled copy of a house item: its script in metres,
    its sizes filed in millimetres."""
    _written_in(store, "kit", "house")

    async def go():
        item = await store.create_project("kit", catalog_item_id="kit")
        await store.add_version(
            item.id,
            "s1",
            _METRES,
            ok=True,
            volume=9e9,
            bbox=(3000.0, 3000.0, 1000.0),
            parameters={"w": 3.0},
        )
        copy = await store.clone_project(item.id)
        return (await store.list_versions(copy.id))[0].id

    vid = run(go())
    con = sqlite3.connect(store.db_path)
    con.execute("UPDATE script_versions SET unverified_copy=0 WHERE id=?", (vid,))
    con.commit()
    con.close()
    return vid


def _edit_measures(monkeypatch, bbox: tuple[float, float, float]) -> list[float]:
    """Have a parameter edit measure ``bbox`` in its script's unit and write an STL
    spanning it at the scale it is asked to export at; the scales it was asked for."""
    scales: list[float] = []

    def build(code, *, export_dir, export_scale=1.0, **_asked):
        scales.append(export_scale)
        (Path(export_dir) / "model.stl").write_bytes(_stl(*(d * export_scale for d in bbox)))
        res = SimpleNamespace(volume=2.0, bbox=bbox, parts=None, toolchain=None)
        return SimpleNamespace(ok=True, error=None, toolchain=None, result=res, assembly=None)

    monkeypatch.setattr("backend.routers.versions.rebuild", build)
    return scales


def test_a_parameter_edit_in_a_copy_written_in_metres_is_built_at_its_item_s_scale(
    store, monkeypatch
):
    vid = _metres_seed(store)
    scales = _edit_measures(monkeypatch, (4.0, 3.0, 1.0))
    with _client(store) as client:
        edit = client.post(f"/versions/{vid}/reparametrize", json={"params": {"w": 4.0}})

    assert edit.status_code == 200
    assert scales == [1000.0]


def test_a_parameter_edit_in_a_copy_written_in_metres_files_its_sizes_in_millimetres(
    store, monkeypatch
):
    vid = _metres_seed(store)
    _edit_measures(monkeypatch, (4.0, 3.0, 1.0))
    with _client(store) as client:
        edited = client.post(f"/versions/{vid}/reparametrize", json={"params": {"w": 4.0}})

    assert edited.json()["version"]["bbox"] == pytest.approx([4000.0, 3000.0, 1000.0])
    assert edited.json()["version"]["volume"] == pytest.approx(2e9)


def _built_since(store: Store, seed: int, **recorded) -> int:
    """A version built in the seed's copy since it was made, with the seed as its parent."""

    async def go():
        project = (await store.get_version(seed)).project_id
        version = await store.add_version(
            project,
            "s2",
            _METRES,
            ok=True,
            volume=8.0,
            bbox=(3.0, 3.0, 1.0),
            parameters={"w": 3.0},
            parent_version_id=seed,
            **recorded,
        )
        return version.id

    return run(go())


def _edited_at(store: Store, monkeypatch, vid: int) -> list[float]:
    scales = _edit_measures(monkeypatch, (4.0, 3.0, 1.0))
    with _client(store) as client:
        assert (
            client.post(f"/versions/{vid}/reparametrize", json={"params": {"w": 4.0}}).status_code
            == 200
        )
    return scales


@pytest.mark.parametrize(
    ("recorded", "scale"),
    [({"export_scale": 1.0}, 1.0), ({"export_scale": 1000.0}, 1000.0), ({}, 1.0)],
    ids=["recorded at 1", "recorded at its item's", "before the record"],
)
def test_a_version_built_in_a_copy_written_in_metres_is_edited_at_the_scale_it_was_built_at(
    store, monkeypatch, recorded, scale
):
    """Built before the record, it was built at 1.0, as every engine build was."""
    vid = _built_since(store, _metres_seed(store), **recorded)

    assert _edited_at(store, monkeypatch, vid) == [scale]


def test_an_edit_records_its_scale_and_an_edit_of_it_is_built_at_it_again(store, monkeypatch):
    vid = _metres_seed(store)
    scales = _edit_measures(monkeypatch, (4.0, 3.0, 1.0))
    with _client(store) as client:
        first = client.post(f"/versions/{vid}/reparametrize", json={"params": {"w": 4.0}})
        again = first.json()["version"]["id"]
        client.post(f"/versions/{again}/reparametrize", json={"params": {"w": 5.0}})

    assert scales == [1000.0, 1000.0]
    assert run(store.get_version(again)).export_scale == 1000.0


def test_a_parameter_edit_in_a_project_written_here_is_built_at_1(store, monkeypatch):
    async def go():
        project = await store.create_project("mine")
        version = await store.add_version(
            project.id,
            "s1",
            _METRES,
            ok=True,
            volume=8.0,
            bbox=(3.0, 3.0, 1.0),
            parameters={"w": 3.0},
        )
        return version.id

    assert _edited_at(store, monkeypatch, run(go())) == [1.0]


def _untold(store: Store, why: str) -> int:
    """A copy in metres whose scale neither its line nor its files can tell: one
    marked unverified whose item's unit cannot be read, or one that kept no times
    whose filed size fits no unit beside a build of its code."""
    vid = _metres_seed(store)
    con = sqlite3.connect(store.db_path)
    if why == "marked, unit unread":
        con.execute("UPDATE script_versions SET unverified_copy=1 WHERE id=?", (vid,))
        ledger_for(store).record("kit", 1, domain="no-such-domain")
    else:
        con.execute(
            "UPDATE script_versions SET created_at='9999', bbox_json=? WHERE id=?",
            (json.dumps([21.0, 21.0, 7.0]), vid),
        )
    con.commit()
    con.close()
    return vid


UNTOLD = ["marked, unit unread", "files fit no unit"]


@pytest.mark.parametrize("why", UNTOLD)
def test_an_edit_whose_scale_cannot_be_told_is_refused_with_no_edit_built(store, monkeypatch, why):
    vid = _untold(store, why)
    _rerun_measures(monkeypatch, (3.0, 3.0, 1.0))
    scales = _edit_measures(monkeypatch, (4.0, 3.0, 1.0))
    with _client(store) as client:
        edit = client.post(f"/versions/{vid}/reparametrize", json={"params": {"w": 4.0}})

    assert (edit.status_code, scales) == (409, [])
    assert "cannot be worked out" in edit.json()["detail"]


@pytest.mark.parametrize(("source", "scale"), [("seed", 1000.0), ("built since", 1.0)])
def test_a_branch_s_seed_is_edited_at_the_scale_of_the_version_it_was_branched_from(
    store, monkeypatch, source, scale
):
    seed = _metres_seed(store)
    origin = seed if source == "seed" else _built_since(store, seed)

    async def go():
        branch = await store.branch_project(origin)
        return (await store.list_versions(branch.id))[0].id

    assert _edited_at(store, monkeypatch, run(go())) == [scale]


def test_a_chat_edit_in_a_copy_written_in_metres_is_built_and_filed_at_its_item_s_scale(
    store, monkeypatch
):
    from tests.chat_api_helpers import (
        ScriptedProvider,
        StubPipeline,
        _install,
        _stream_chat,
        _text_turn,
        _tool_turn,
    )

    vid = _metres_seed(store)
    project = run(store.get_version(vid)).project_id
    run(store.set_current_version(project, vid))
    pipeline = StubPipeline()
    provider = ScriptedProvider(
        [
            _tool_turn(tool_use_id="tu-1", name="edit_model", tool_input={"change": "wider"}),
            _text_turn("done"),
        ]
    )
    _install(monkeypatch, provider, pipeline)
    with _client(store) as client:
        _stream_chat(client, project, "make it wider")

    built = run(store.list_versions(project))[-1]
    assert pipeline.scales == [1000.0]
    assert (built.bbox, built.volume, built.export_scale) == ((1e4, 1e4, 1e4), 1e12, 1000.0)


def test_a_copy_keeps_the_scale_its_versions_were_built_at(store):
    async def go():
        project = await store.create_project("mine")
        await store.add_version(project.id, "s1", "result = 1\n", ok=True, export_scale=1000.0)
        copy = await store.clone_project(project.id)
        branch = await store.branch_project((await store.list_versions(copy.id))[0].id)
        return [(await store.list_versions(p))[0].export_scale for p in (copy.id, branch.id)]

    assert run(go()) == [1000.0, 1000.0]


def test_an_earlier_database_gains_the_scale_unrecorded(tmp_path):
    first = Store(db_path=tmp_path / "earlier.db", artifacts_dir=tmp_path / "artifacts")
    run(first.init())

    async def go(store):
        project = await store.create_project("mine")
        return (await store.add_version(project.id, "s1", "result = 1\n", ok=True)).id

    vid = run(go(first))
    con = sqlite3.connect(first.db_path)
    con.execute("ALTER TABLE script_versions DROP COLUMN export_scale")
    con.commit()
    con.close()
    again = Store(db_path=tmp_path / "earlier.db", artifacts_dir=tmp_path / "artifacts")
    run(again.init())

    assert run(again.get_version(vid)).export_scale is None


def _refined(store: Store, monkeypatch, vid: int, *, streamed: bool = False):
    """Refine ``vid`` through the generate route, or the one that streams it, built
    as measuring ``(4, 3, 1)``."""
    import backend.routers.generation as gen

    scales: list[float] = []

    def built(intent, export_dir, on_progress=None, prior_code=None, export_scale=1.0):
        scales.append(export_scale)
        return GenerationResult(
            ok=True, intent=intent, code=prior_code, volume=12.0, bbox=(4.0, 3.0, 1.0), attempts=[]
        )

    monkeypatch.setattr(gen, "generate_cad", built)
    project = run(store.get_version(vid)).project_id
    asked = {"prior_version_id": vid, "delta_prompt": "wider"}
    with _client(store) as client:
        if streamed:
            reply = client.get(f"/projects/{project}/generate/stream", params=asked)
        else:
            reply = client.post(f"/projects/{project}/generate", json=asked)
    return reply, scales


def test_a_refinement_of_a_copy_written_in_metres_is_built_and_filed_at_its_item_s_scale(
    store, monkeypatch
):
    reply, scales = _refined(store, monkeypatch, _metres_seed(store))

    assert scales == [1000.0]
    made = run(store.get_version(reply.json()["version"]["id"]))
    assert (made.bbox, made.volume, made.export_scale) == ((4000.0, 3000.0, 1000.0), 12e9, 1000.0)


@pytest.mark.parametrize("why", UNTOLD)
def test_a_refinement_whose_scale_cannot_be_told_is_refused_with_no_edit_built(
    store, monkeypatch, why
):
    vid = _untold(store, why)
    _rerun_measures(monkeypatch, (3.0, 3.0, 1.0))

    reply, scales = _refined(store, monkeypatch, vid)

    assert (reply.status_code, scales) == (409, [])
    assert "cannot be worked out" in reply.json()["detail"]


def test_a_loaded_item_records_its_domain_s_scale_and_a_copy_keeps_it(store, tmp_path):
    from tests.catalog_helpers import load_catalog_item

    pid = load_catalog_item(store, tmp_path / "cat")

    async def go():
        copy = await store.clone_project(pid)
        return [v.export_scale for p in (pid, copy.id) for v in await store.list_versions(p)]

    assert set(run(go())) == {1000.0}


def test_a_copy_of_a_copy_edits_each_version_at_the_scale_it_was_built_at_where_it_was(
    store, monkeypatch
):
    """Copied again, a version built in the first copy is older than the second, as
    the item's own are: it is found where it was built, by the time a copy keeps."""
    seed = _metres_seed(store)
    _built_since(store, seed)

    async def again() -> list[int]:
        first = (await store.get_version(seed)).project_id
        second = await store.clone_project(first)
        return [v.id for v in await store.list_versions(second.id)]

    items, built_since = run(again())

    assert _edited_at(store, monkeypatch, built_since) == [1.0]
    assert _edited_at(store, monkeypatch, items) == [1000.0]


def test_a_copied_version_whose_source_row_cannot_be_found_is_built_at_the_scale_its_files_show(
    store, monkeypatch
):
    seed = _metres_seed(store)
    _built_since(store, seed)

    async def again() -> int:
        first = (await store.get_version(seed)).project_id
        second = await store.clone_project(first)
        return (await store.list_versions(second.id))[1].id

    vid = run(again())
    con = sqlite3.connect(store.db_path)
    con.execute("UPDATE script_versions SET created_at='0001' WHERE id=?", (vid,))
    con.commit()
    con.close()
    _rerun_measures(monkeypatch, (3.0, 3.0, 1.0))

    assert _edited_at(store, monkeypatch, vid) == [1.0]


def test_a_recorded_scale_no_unit_has_is_refused(store, monkeypatch):
    """Refused rather than measured: its files could say 1.0, but the record says
    otherwise, and a record is not overruled."""
    vid = _built_since(store, _metres_seed(store), export_scale=0.5)
    measured = _rerun_measures(monkeypatch, (3.0, 3.0, 1.0))
    scales = _edit_measures(monkeypatch, (4.0, 3.0, 1.0))
    with _client(store) as client:
        edit = client.post(f"/versions/{vid}/reparametrize", json={"params": {"w": 4.0}})

    assert (edit.status_code, scales, measured) == (409, [], [])


def test_a_streamed_refinement_of_a_copy_written_in_metres_is_built_and_filed_at_its_scale(
    store, monkeypatch
):
    vid = _metres_seed(store)
    project = run(store.get_version(vid)).project_id

    reply, scales = _refined(store, monkeypatch, vid, streamed=True)

    assert (reply.status_code, scales) == (200, [1000.0])
    made = run(store.list_versions(project))[-1]
    assert (made.bbox, made.export_scale) == ((4000.0, 3000.0, 1000.0), 1000.0)


def test_a_branch_of_a_catalog_item_loaded_before_the_record_is_edited_at_its_scale(
    store, monkeypatch
):
    """The loader filed an item's own versions at its domain's scale before it
    recorded one, so a branch of the item itself reads the item's unit."""
    _written_in(store, "kit", "house")

    async def go():
        item = await store.create_project("kit", catalog_item_id="kit")
        step = await store.add_version(
            item.id, "s1", _METRES, ok=True, bbox=(3000.0, 3000.0, 1000.0), parameters={"w": 3.0}
        )
        branch = await store.branch_project(step.id)
        return (await store.list_versions(branch.id))[0].id

    assert _edited_at(store, monkeypatch, run(go())) == [1000.0]


def test_a_model_built_in_a_branch_whose_seed_was_never_written_is_edited_at_1(store, monkeypatch):
    """A branch stopped between recording its origin and writing its seed has no
    seed: the first model built in it is its own, at 1.0, not its origin's."""
    _written_in(store, "kit", "house")

    async def go():
        item = await store.create_project("kit", catalog_item_id="kit")
        step = await store.add_version(item.id, "s1", _METRES, ok=True, parameters={"w": 3.0})
        branch = await store.create_project("kit (branch)")
        con = sqlite3.connect(store.db_path)
        con.execute(
            "UPDATE projects SET branched_from_version_id=? WHERE id=?", (step.id, branch.id)
        )
        con.commit()
        con.close()
        made = await store.add_version(
            branch.id,
            "a box",
            "params = {'w': 30.0}\nresult = Box(params['w'], 30, 10)\n",
            ok=True,
            parameters={"w": 30.0},
        )
        return made.id

    assert _edited_at(store, monkeypatch, run(go())) == [1.0]


def _chat_turn(store: Store, monkeypatch, vid: int, name: str, tool_input: dict):
    """One chat turn on ``vid``'s project, as current, calling tool ``name``."""
    from tests.chat_api_helpers import (
        ScriptedProvider,
        StubPipeline,
        _install,
        _stream_chat,
        _text_turn,
        _tool_turn,
    )

    project = run(store.get_version(vid)).project_id
    run(store.set_current_version(project, vid))
    pipeline = StubPipeline()
    provider = ScriptedProvider(
        [_tool_turn(tool_use_id="tu-1", name=name, tool_input=tool_input), _text_turn("done")]
    )
    _install(monkeypatch, provider, pipeline)
    with _client(store) as client:
        _stream_chat(client, project, "change it")
    return pipeline, run(store.list_versions(project))


def test_a_chat_parameter_edit_in_a_copy_written_in_metres_is_filed_at_its_item_s_scale(
    store, monkeypatch
):
    scales: list[float] = []

    def rebuilt(code, overrides, *, export_dir=None, assembly=None, export_scale=1.0):
        scales.append(export_scale)
        return {
            "ok": True,
            "code": code,
            "parameters": overrides,
            "volume": 12.0,
            "bbox": (4.0, 3.0, 1.0),
        }

    monkeypatch.setattr("cadless.agent._default_reparametrize", rebuilt)

    _, versions = _chat_turn(
        store, monkeypatch, _metres_seed(store), "set_parameters", {"params": {"w": 4.0}}
    )

    assert scales == [1000.0]
    assert (versions[-1].bbox, versions[-1].export_scale) == ((4000.0, 3000.0, 1000.0), 1000.0)


@pytest.mark.parametrize("why", UNTOLD)
def test_a_chat_edit_whose_scale_cannot_be_told_builds_no_edit(store, monkeypatch, why):
    vid = _untold(store, why)
    _rerun_measures(monkeypatch, (3.0, 3.0, 1.0))

    pipeline, versions = _chat_turn(store, monkeypatch, vid, "edit_model", {"change": "wider"})

    assert pipeline.scales == []
    assert [v.id for v in versions] == [vid]


# --- a line that can no longer be followed -----------------------------------


def _line_gone(store: Store, how: str, *, item: bool) -> int:
    """A version written before scales were recorded, copied or branched into a
    project of its own, whose source project is then deleted: the version holding
    its code, settled as this engine's own. Written in an item in metres, or here."""
    if item:
        _written_in(store, "kit", "house")

    async def go():
        source = await store.create_project("kit", catalog_item_id="kit" if item else None)
        step = await store.add_version(
            source.id,
            "s1",
            _METRES,
            ok=True,
            volume=9.0,
            bbox=(3000.0, 3000.0, 1000.0) if item else (3.0, 3.0, 1.0),
            parameters={"w": 3.0},
        )
        made = await (
            store.clone_project(source.id) if how == "copy" else store.branch_project(step.id)
        )
        await store.delete_project(source.id)
        return (await store.list_versions(made.id))[0].id

    vid = run(go())
    con = sqlite3.connect(store.db_path)
    con.execute("UPDATE script_versions SET unverified_copy=0 WHERE id=?", (vid,))
    con.commit()
    con.close()
    return vid


@pytest.mark.parametrize("how", ["copy", "branch"])
@pytest.mark.parametrize(("item", "scale"), [(False, 1.0), (True, 1000.0)], ids=["here", "metres"])
def test_an_edit_of_a_line_whose_source_is_gone_is_built_at_the_scale_its_files_show(
    store, monkeypatch, how, item, scale
):
    vid = _line_gone(store, how, item=item)
    _rerun_measures(monkeypatch, (3.0, 3.0, 1.0))

    assert _edited_at(store, monkeypatch, vid) == [scale]


def test_a_scale_its_files_show_is_recorded_and_not_measured_again(store, monkeypatch):
    vid = _line_gone(store, "copy", item=True)
    measured = _rerun_measures(monkeypatch, (3.0, 3.0, 1.0))
    _edited_at(store, monkeypatch, vid)
    _edited_at(store, monkeypatch, vid)

    assert (measured, run(store.get_version(vid)).export_scale) == ([1.0], 1000.0)


def test_a_line_followed_at_start_up_keeps_its_scale_once_its_source_is_gone(store, monkeypatch):
    vid = _metres_seed(store)
    with _client(store):
        pass
    copy = run(store.get_project(run(store.get_version(vid)).project_id))
    run(store.delete_project(copy.derived_from_project_id))
    measured = _rerun_measures(monkeypatch, (3.0, 3.0, 1.0))

    assert (_edited_at(store, monkeypatch, vid), measured) == ([1000.0], [])


@pytest.mark.parametrize("how", ["clone", "branch"])
def test_a_copy_or_branch_records_the_scale_its_source_was_not_recorded_with(store, how):
    with _client(store) as client:
        # Made once the service is up, so start-up has not settled it.
        vid = _metres_seed(store)
        project = run(store.get_version(vid)).project_id
        body = {"version_id": vid} if how == "branch" else {}
        made = client.post(f"/projects/{project}/{how}", json=body)

    assert made.status_code == 201
    assert run(store.list_versions(made.json()["id"]))[0].export_scale == 1000.0


def test_a_copy_of_a_millimetre_line_that_kept_no_times_is_built_at_1(store):
    _written_in(store, "mm-kit", "mechanical")

    async def go():
        item = await store.create_project("mm-kit", catalog_item_id="mm-kit")
        await store.add_version(item.id, "s1", _METRES, ok=True, parameters={"w": 3.0})
        copy = await store.clone_project(item.id)
        return copy.id, (await store.list_versions(copy.id))[0].id

    copy, vid = run(go())
    con = sqlite3.connect(store.db_path)
    con.execute("UPDATE script_versions SET created_at='9999' WHERE id=?", (vid,))
    con.commit()
    con.close()

    assert run(built_scale(store, run(store.get_project(copy)), run(store.get_version(vid)))) == 1.0


def test_a_copied_version_whose_time_two_of_its_source_s_share_is_not_told_by_its_line(store):
    _written_in(store, "kit", "house")

    async def go():
        item = await store.create_project("kit", catalog_item_id="kit")
        for prompt in ("s1", "s2"):
            await store.add_version(item.id, prompt, _METRES, ok=True)
        copy = await store.clone_project(item.id)
        return item.id, copy.id

    item, copy = run(go())
    con = sqlite3.connect(store.db_path)
    con.execute(
        "UPDATE script_versions SET created_at='0001' WHERE project_id IN (?, ?)", (item, copy)
    )
    con.commit()
    con.close()
    vid = run(store.list_versions(copy))[0]

    assert run(built_scale(store, run(store.get_project(copy)), vid)) is None


def test_a_refinement_of_a_line_whose_source_is_gone_is_built_at_the_scale_its_files_show(
    store, monkeypatch
):
    vid = _line_gone(store, "copy", item=True)
    _rerun_measures(monkeypatch, (3.0, 3.0, 1.0))

    reply, scales = _refined(store, monkeypatch, vid)

    assert (reply.status_code, scales) == (200, [1000.0])


def test_a_chat_edit_of_a_line_whose_source_is_gone_is_built_at_the_scale_its_files_show(
    store, monkeypatch
):
    vid = _line_gone(store, "copy", item=True)
    _rerun_measures(monkeypatch, (3.0, 3.0, 1.0))

    pipeline, _ = _chat_turn(store, monkeypatch, vid, "edit_model", {"change": "wider"})

    assert pipeline.scales == [1000.0]


def _in_pieces(monkeypatch, *pieces: tuple[float, float, float]) -> list[float]:
    """Have a rerun's build write an STL per piece, each spanning its sides at the
    scale it is asked to export at; the scales it was asked for."""
    scales: list[float] = []

    def build(code, *, export_dir, export_scale=1.0, **_asked):
        scales.append(export_scale)
        for n, sides in enumerate(pieces, 1):
            piece = _stl(*(d * export_scale for d in sides))
            (Path(export_dir) / f"model_p{n}.stl").write_bytes(piece)
        return SimpleNamespace(ok=True, error=None, toolchain=None, volume=2.0, bbox=pieces[-1])

    monkeypatch.setattr("backend.routers.versions.run_code", build)
    return scales


def test_a_model_of_one_s_own_in_pieces_whose_source_is_gone_is_edited_at_1(store, monkeypatch):
    """As it always was: it is the engine's, built at 1.0."""
    vid = _line_gone(store, "copy", item=False)
    _serving(
        store, vid, ("model_p1.stl", _stl(1.0, 1.0, 1.0)), ("model_p2.stl", _stl(3.0, 3.0, 1.0))
    )
    _in_pieces(monkeypatch, (1.0, 1.0, 1.0), (3.0, 3.0, 1.0))

    assert _edited_at(store, monkeypatch, vid) == [1.0]


def test_the_pieces_a_line_serves_are_measured_together(store, monkeypatch):
    """Its first piece alone is a third of the model a rebuild in one piece makes."""
    vid = _line_gone(store, "copy", item=True)
    _serving(
        store,
        vid,
        ("model_p1.stl", _stl(1000.0, 1000.0, 1000.0)),
        ("model_p2.stl", _stl(3000.0, 3000.0, 1000.0)),
    )
    _rerun_measures(monkeypatch, (3.0, 3.0, 1.0))

    assert _edited_at(store, monkeypatch, vid) == [1000.0]


def test_a_recorded_scale_is_not_replaced(store):
    async def go():
        project = await store.create_project("mine")
        version = await store.add_version(project.id, "s1", _METRES, ok=True, export_scale=1.0)
        replaced = await store.set_version_scale(version.id, 1000.0)
        return replaced, (await store.get_version(version.id)).export_scale

    assert run(go()) == (False, 1.0)


def _serving(store: Store, vid: int, *meshes: tuple[str, bytes]) -> None:
    """Have ``vid`` serve each ``(name, data)`` as an STL."""

    async def go():
        directory = Path(store.version_artifact_dir(vid))
        directory.mkdir(parents=True, exist_ok=True)
        for name, data in meshes:
            (directory / name).write_bytes(data)
            await store.add_artifact(vid, "stl", str(directory / name))

    run(go())


def test_the_mesh_a_line_whose_source_is_gone_serves_tells_its_scale(store, monkeypatch):
    vid = _line_gone(store, "copy", item=True)
    _serving(store, vid, ("model.stl", _stl(3000.0, 3000.0, 1000.0)))
    con = sqlite3.connect(store.db_path)
    con.execute("UPDATE script_versions SET bbox_json=NULL WHERE id=?", (vid,))
    con.commit()
    con.close()
    _rerun_measures(monkeypatch, (3.0, 3.0, 1.0))

    assert _edited_at(store, monkeypatch, vid) == [1000.0]


def test_a_marked_version_its_line_cannot_tell_is_refused(store, monkeypatch):
    """Its mark does not say its code is its item's: a model built since in a copy
    that kept no times is marked as well, and at its item's unit this cube would be
    built a thousand times too large."""
    vid = _metres_seed(store)
    project = run(store.get_version(vid)).project_id

    async def go():
        cube = "params = {'w': 30.0}\nresult = Box(params['w'], 30, 10)\n"
        made = await store.add_version(
            project, "a cube", cube, ok=True, bbox=(30.0, 30.0, 10.0), parameters={"w": 30.0}
        )
        return made.id

    cube = run(go())
    con = sqlite3.connect(store.db_path)
    con.execute(
        "UPDATE script_versions SET unverified_copy=1, created_at='9999' WHERE project_id=?",
        (project,),
    )
    con.commit()
    con.close()
    _serving(store, cube, ("model.stl", _stl(30.0, 30.0, 10.0)))
    measured = _rerun_measures(monkeypatch, (30.0, 30.0, 10.0))
    scales = _edit_measures(monkeypatch, (40.0, 30.0, 10.0))
    with _client(store) as client:
        edit = client.post(f"/versions/{cube}/reparametrize", json={"params": {"w": 40.0}})

    assert (edit.status_code, scales, measured) == (409, [], [])


def test_a_line_whose_source_is_gone_and_that_holds_nothing_to_measure_builds_nothing(
    store, monkeypatch
):
    vid = _line_gone(store, "copy", item=True)
    con = sqlite3.connect(store.db_path)
    con.execute("UPDATE script_versions SET bbox_json=NULL WHERE id=?", (vid,))
    con.commit()
    con.close()
    measured = _rerun_measures(monkeypatch, (3.0, 3.0, 1.0))
    scales = _edit_measures(monkeypatch, (4.0, 3.0, 1.0))
    with _client(store) as client:
        edit = client.post(f"/versions/{vid}/reparametrize", json={"params": {"w": 4.0}})

    assert (edit.status_code, scales, measured) == (409, [], [])


def test_a_scale_measured_while_the_ledger_cannot_be_read_is_not_recorded(store, monkeypatch):
    """A copy an earlier rerun shrank shows 1.0 by its files while its line says its
    item's: recorded, that would keep every edit of it at 1.0 for good."""
    vid = _metres_seed(store)
    _serving(store, vid, ("model.stl", _stl(3.0, 3.0, 1.0)))
    _ledger_path(store).write_text("{not json")

    async def not_loaded(store):  # a load writes the ledger afresh
        pass

    monkeypatch.setattr("backend.app._autoload_catalog", not_loaded)
    _rerun_measures(monkeypatch, (3.0, 3.0, 1.0))

    scales = _edited_at(store, monkeypatch, vid)

    assert (scales, run(store.get_version(vid)).export_scale) == ([1.0], None)


def _named_in_the_ledger_alone(store: Store, vid: int, ledger: str | None = None) -> None:
    """Make ``vid``'s item one a database from before the column names in the
    ledger alone, the ledger holding ``ledger`` where given."""
    copy = run(store.get_project(run(store.get_version(vid)).project_id))
    item = copy.derived_from_project_id
    run(store.set_catalog_item_id(item, None))
    entry = {"kit": {"project_id": item, "step_count": 1, "domain": "house"}}
    _ledger_path(store).write_text(json.dumps(entry) if ledger is None else ledger)


def test_start_up_records_the_scale_of_a_copy_of_an_item_the_ledger_alone_names(store):
    vid = _metres_seed(store)
    _named_in_the_ledger_alone(store, vid)

    with _client(store):
        pass

    assert run(store.get_version(vid)).export_scale == 1000.0


def test_start_up_records_no_scale_while_the_ledger_cannot_be_read(store):
    """Its item would read as a project of one's own, in millimetres, for good."""
    vid = _metres_seed(store)
    _named_in_the_ledger_alone(store, vid, "{not json")

    with _client(store):
        pass

    assert run(store.get_version(vid)).export_scale is None


def test_start_up_records_no_scale_while_nothing_names_any_item(store):
    """A start sets a damaged ledger aside, and on a database that names its items
    in the ledger alone the next start finds none named anywhere: its items would
    read as projects of one's own, in millimetres, for good."""
    vid = _metres_seed(store)
    _named_in_the_ledger_alone(store, vid)
    _ledger_path(store).unlink()

    with _client(store):
        pass

    assert run(store.get_version(vid)).export_scale is None


def test_start_up_records_no_scale_while_the_ledger_cannot_be_read_though_items_are_named(
    store,
):
    """An item the database names does not vouch for one only the ledger names."""
    vid = _metres_seed(store)
    _named_in_the_ledger_alone(store, vid, "{not json")
    run(store.create_project("other", catalog_item_id="other"))

    with _client(store):
        pass

    assert run(store.get_version(vid)).export_scale is None


def test_start_up_records_a_line_s_scale_before_the_catalog_is_loaded_again(store, monkeypatch):
    vid = _metres_seed(store)
    item = run(store.get_project(run(store.get_version(vid)).project_id)).derived_from_project_id

    async def reloaded(store):
        await store.delete_project(item)

    monkeypatch.setattr("backend.app._autoload_catalog", reloaded)
    with _client(store):
        pass

    assert run(store.get_version(vid)).export_scale == 1000.0


def test_a_start_up_whose_scales_cannot_be_recorded_still_serves(store, monkeypatch):
    async def fails(*_args):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr("backend.catalog_state.settle_scales", fails)
    with _client(store) as client:
        assert client.get("/projects").status_code == 200


def test_a_measurement_leaves_nothing_in_staging(store, monkeypatch):
    vid = _line_gone(store, "copy", item=True)
    _rerun_measures(monkeypatch, (3.0, 3.0, 1.0))

    _edited_at(store, monkeypatch, vid)

    assert list((Path(store.artifacts_dir) / "_staging").iterdir()) == []


def test_an_edit_whose_measuring_build_fails_says_so(store, monkeypatch):
    """Not that its unit cannot be worked out: the build says nothing of that."""
    vid = _line_gone(store, "copy", item=True)

    def fails(code, *, export_dir, export_scale=1.0, **_asked):
        return SimpleNamespace(ok=False, error="the worker is not there", volume=None, bbox=None)

    monkeypatch.setattr("backend.routers.versions.run_code", fails)
    scales = _edit_measures(monkeypatch, (4.0, 3.0, 1.0))
    with _client(store) as client:
        edit = client.post(f"/versions/{vid}/reparametrize", json={"params": {"w": 4.0}})

    assert (edit.status_code, "build failed" in edit.json()["detail"], scales) == (409, True, [])


def test_a_chat_turn_that_builds_nothing_from_its_model_measures_nothing(store, monkeypatch):
    from tests.chat_api_helpers import (
        ScriptedProvider,
        StubPipeline,
        _install,
        _stream_chat,
        _text_turn,
    )

    vid = _line_gone(store, "copy", item=True)
    measured = _rerun_measures(monkeypatch, (3.0, 3.0, 1.0))
    project = run(store.get_version(vid)).project_id
    run(store.set_current_version(project, vid))
    _install(monkeypatch, ScriptedProvider([_text_turn("it is a box")]), StubPipeline())
    with _client(store) as client:
        _stream_chat(client, project, "what is this?")

    assert measured == []


def test_a_line_the_ledger_tells_once_it_reads_again_is_not_measured(store, monkeypatch):
    """Met unreadable a moment before, the ledger is read once more before a scale
    is measured from files an earlier rerun shrank."""
    from backend.routers import versions

    vid = _metres_seed(store)
    _serving(store, vid, ("model.stl", _stl(3.0, 3.0, 1.0)))
    walks = versions.built_scale
    unread: list[bool] = []

    async def first_unread(store, project, version, **given):
        if version.id == vid and not given and not unread:
            unread.append(True)
            return None
        return await walks(store, project, version, **given)

    monkeypatch.setattr(versions, "built_scale", first_unread)
    good = _ledger_path(store).read_text()
    _ledger_path(store).write_text("{not json")  # so start-up records nothing

    async def not_loaded(store):  # a load writes the ledger afresh
        pass

    monkeypatch.setattr("backend.app._autoload_catalog", not_loaded)
    measured = _rerun_measures(monkeypatch, (3.0, 3.0, 1.0))
    scales = _edit_measures(monkeypatch, (4.0, 3.0, 1.0))
    with _client(store) as client:
        _ledger_path(store).write_text(good)
        client.post(f"/versions/{vid}/reparametrize", json={"params": {"w": 4.0}})

    assert (scales, measured) == ([1000.0], [])


def test_a_copy_whose_scales_cannot_be_recorded_is_still_made(store, monkeypatch):
    """It exists either way, and a retry would make a second one."""

    async def fails(*_args):
        raise sqlite3.OperationalError("database is locked")

    vid = _metres_seed(store)
    project = run(store.get_version(vid)).project_id
    monkeypatch.setattr("backend.routers.projects.settle_scales", fails)
    with _client(store) as client:
        made = client.post(f"/projects/{project}/clone", json={})

    assert made.status_code == 201


def test_an_assembly_s_measuring_build_is_given_an_assembly_s_time(store, monkeypatch):
    vid = _line_gone(store, "copy", item=True)
    con = sqlite3.connect(store.db_path)
    con.execute("UPDATE script_versions SET built_as_assembly=1 WHERE id=?", (vid,))
    con.commit()
    con.close()
    asked: list[bool] = []

    def build(code, *, export_dir, export_scale=1.0, assembly_turn=False, **_asked):
        asked.append(assembly_turn)
        (Path(export_dir) / "model.stl").write_bytes(_stl(3.0 * export_scale, 3.0, 1.0))
        return SimpleNamespace(
            ok=True, error=None, toolchain=None, volume=2.0, bbox=(3.0, 3.0, 1.0)
        )

    monkeypatch.setattr("backend.routers.versions.run_code", build)
    _edited_at(store, monkeypatch, vid)

    assert asked == [True]


def test_a_rerun_of_an_assembly_is_given_an_assembly_s_time(store, monkeypatch):
    async def go():
        project = await store.create_project("mine")
        made = await store.add_version(project.id, "s1", _METRES, ok=True, parameters={"w": 3.0})
        return made.id

    vid = run(go())
    con = sqlite3.connect(store.db_path)
    con.execute("UPDATE script_versions SET built_as_assembly=1 WHERE id=?", (vid,))
    con.commit()
    con.close()
    asked: list[bool] = []

    def build(code, *, export_dir, export_scale=1.0, assembly_turn=False, **_asked):
        asked.append(assembly_turn)
        (Path(export_dir) / "model.stl").write_bytes(_stl(3.0, 3.0, 1.0))
        return SimpleNamespace(
            ok=True, error=None, toolchain=None, volume=2.0, bbox=(3.0, 3.0, 1.0)
        )

    monkeypatch.setattr("backend.routers.versions.run_code", build)
    with _client(store) as client:
        client.post(f"/versions/{vid}/rerun")

    assert asked == [True]


def test_a_rerun_s_second_build_of_an_assembly_is_given_an_assembly_s_time(store, monkeypatch):
    """The one at the scale its files show, after the first in its line's unit."""
    vid = _line_gone(store, "copy", item=True)
    _serving(store, vid, ("model.stl", _stl(3000.0, 3000.0, 1000.0)))
    con = sqlite3.connect(store.db_path)
    con.execute("UPDATE script_versions SET built_as_assembly=1 WHERE id=?", (vid,))
    con.commit()
    con.close()
    asked: list[tuple[float, bool]] = []

    def build(code, *, export_dir, export_scale=1.0, assembly_turn=False, **_asked):
        asked.append((export_scale, assembly_turn))
        sides = [d * export_scale for d in (3.0, 3.0, 1.0)]
        (Path(export_dir) / "model.stl").write_bytes(_stl(*sides))
        return SimpleNamespace(
            ok=True, error=None, toolchain=None, volume=2.0, bbox=(3.0, 3.0, 1.0)
        )

    monkeypatch.setattr("backend.routers.versions.run_code", build)
    with _client(store) as client:
        client.post(f"/versions/{vid}/rerun")

    assert asked == [(1.0, True), (1000.0, True)]


def test_a_chat_turn_measures_again_at_its_next_build_after_a_measure_fails(store, monkeypatch):
    """The first edit is told the build failed, not that the unit cannot be worked
    out; the second measures again and is built at what its files show."""
    from tests.chat_api_helpers import (
        ScriptedProvider,
        StubPipeline,
        _install,
        _stream_chat,
        _text_turn,
        _tool_turn,
    )

    vid = _line_gone(store, "copy", item=True)
    builds: list[float] = []

    def once_failing(code, *, export_dir, export_scale=1.0, **_asked):
        builds.append(export_scale)
        if len(builds) == 1:
            return SimpleNamespace(
                ok=False, error="the worker is not there", volume=None, bbox=None
            )
        (Path(export_dir) / "model.stl").write_bytes(_stl(3.0, 3.0, 1.0))
        return SimpleNamespace(
            ok=True, error=None, toolchain=None, volume=2.0, bbox=(3.0, 3.0, 1.0)
        )

    monkeypatch.setattr("backend.routers.versions.run_code", once_failing)
    project = run(store.get_version(vid)).project_id
    run(store.set_current_version(project, vid))
    pipeline = StubPipeline()
    provider = ScriptedProvider(
        [
            _tool_turn(tool_use_id="tu-1", name="edit_model", tool_input={"change": "wider"}),
            _tool_turn(tool_use_id="tu-2", name="edit_model", tool_input={"change": "taller"}),
            _text_turn("done"),
        ]
    )
    _install(monkeypatch, provider, pipeline)
    with _client(store) as client:
        _stream_chat(client, project, "change it")

    told = str(provider.calls[1])
    assert (pipeline.scales, "made to measure" in told, "cannot be worked out" in told) == (
        [1000.0],
        True,
        False,
    )


def test_a_copy_an_earlier_rerun_shrank_is_rerun_at_its_item_s_scale(store, monkeypatch):
    """Rewritten at 1.0 by a rerun before reruns read their scale, its files show
    1.0; it was copied from its item, so it is rebuilt at the catalog's size."""
    _written_in(store, "kit", "house")
    _, vid = _unmarked_copy(store, "kit", _stl(1.0, 2.0, 3.0))
    _sql_bbox(store, vid, (1000.0, 2000.0, 3000.0))
    scales = _rerun_measures(monkeypatch, (1.0, 2.0, 3.0))
    with _client(store) as client:
        rerun = client.post(f"/versions/{vid}/rerun")

    assert rerun.status_code == 200
    assert scales == [1000.0]
    stl = Path(store.version_artifact_dir(vid)) / "model.stl"
    assert stl.read_bytes() == _stl(1000.0, 2000.0, 3000.0)


def test_a_copy_filed_in_its_item_s_unit_serving_no_mesh_is_rerun_at_its_item_s_scale(
    store, monkeypatch
):
    """Filed before sizes were kept in millimetres, its size reads as 1.0, and it
    serves no mesh to say otherwise; it was copied from its item."""
    _written_in(store, "kit", "house")
    _, vid = _unmarked_copy(store, "kit", FILES["stl"])
    scales = _rerun_measures(monkeypatch, (1.0, 2.0, 3.0))
    with _client(store) as client:
        rerun = client.post(f"/versions/{vid}/rerun")
        payload = client.get(f"/versions/{vid}").json()

    assert rerun.status_code == 200
    assert scales == [1000.0]
    assert payload["bbox"] == pytest.approx([1000.0, 2000.0, 3000.0])


def _sql_bbox(store: Store, vid: int, bbox: tuple[float, float, float]) -> None:
    con = sqlite3.connect(store.db_path)
    con.execute("UPDATE script_versions SET bbox_json=? WHERE id=?", (json.dumps(list(bbox)), vid))
    con.commit()
    con.close()


def test_a_copy_that_kept_no_times_is_rerun_at_the_scale_its_files_show(store, monkeypatch):
    """Its line cannot say which of its versions it copied, so its files decide:
    built first at its item's scale, then again at theirs."""
    _written_in(store, "kit", "house")
    _, vid = _unmarked_copy(store, "kit", _stl(1.0, 2.0, 3.0))
    con = sqlite3.connect(store.db_path)
    con.execute("UPDATE script_versions SET created_at='9999' WHERE id=?", (vid,))
    con.commit()
    con.close()
    scales = _rerun_measures(monkeypatch, (1.0, 2.0, 3.0))
    with _client(store) as client:
        rerun = client.post(f"/versions/{vid}/rerun")

    assert (rerun.status_code, scales) == (200, [1000.0, 1.0])


def test_a_fresh_branch_of_a_metres_item_is_rerun_at_its_item_s_scale(store, monkeypatch):
    _written_in(store, "kit", "house")

    async def go():
        item = await store.create_project("kit", catalog_item_id="kit")
        step = await store.add_version(
            item.id, "s1", _METRES, ok=True, bbox=(3000.0, 3000.0, 1000.0), parameters={"w": 3.0}
        )
        branch = await store.branch_project(step.id)
        return (await store.list_versions(branch.id))[0].id

    seed = run(go())
    scales = _rerun_measures(monkeypatch, (3.0, 3.0, 1.0))
    with _client(store) as client:
        rerun = client.post(f"/versions/{seed}/rerun")

    assert (rerun.status_code, scales) == (200, [1000.0])


def test_a_version_serving_files_made_at_another_scale_has_its_sizes_filed_again(
    store, monkeypatch
):
    """Built at 1.0 but serving files and sizes made at its item's scale, as a
    rerun before this release could leave one: rebuilt at 1.0, its sizes are filed
    again with the files written now."""
    vid = _built_since(store, _metres_seed(store))
    stl = Path(store.version_artifact_dir(vid)) / "model.stl"
    stl.write_bytes(_stl(3000.0, 3000.0, 1000.0))
    run(store.add_artifact(vid, "stl", str(stl)))
    _sql_bbox(store, vid, (3000.0, 3000.0, 1000.0))
    scales = _rerun_measures(monkeypatch, (3.0, 3.0, 1.0))
    with _client(store) as client:
        rerun = client.post(f"/versions/{vid}/rerun")

    assert (rerun.status_code, scales) == (200, [1.0])
    assert run(store.get_version(vid)).bbox == (3.0, 3.0, 1.0)


def test_a_branch_s_seed_serving_no_files_whose_line_is_gone_is_rerun_at_its_filed_size(
    store, monkeypatch
):
    """Filed at (3000, 3000, 1000) from a script in metres, with no files to show it
    and no line to read: its filed size tells the scale, as an edit's does."""
    seed = _metres_seed(store)

    async def go():
        branch = await store.branch_project(seed)
        return (await store.list_versions(branch.id))[0].id

    vid = run(go())
    con = sqlite3.connect(store.db_path)
    con.execute("UPDATE script_versions SET unverified_copy=0 WHERE id=?", (vid,))
    con.commit()
    con.close()
    copy = run(store.get_project(run(store.get_version(seed)).project_id))
    run(store.delete_project(copy.derived_from_project_id))
    assert run(store.list_artifacts(vid)) == []
    scales = _rerun_measures(monkeypatch, (3.0, 3.0, 1.0))
    with _client(store) as client:
        rerun = client.post(f"/versions/{vid}/rerun")
        payload = client.get(f"/versions/{vid}").json()

    assert rerun.status_code == 200
    assert scales == [1.0, 1000.0]
    assert payload["bbox"] == pytest.approx([3000.0, 3000.0, 1000.0])
    stl = Path(store.version_artifact_dir(vid)) / "model.stl"
    assert stl.read_bytes() == _stl(3000.0, 3000.0, 1000.0)


def test_a_branch_s_seed_serving_no_files_whose_copied_row_is_gone_is_rerun_at_its_unit(
    store, monkeypatch
):
    """Its item still says metres, but no row says what its code was built at: built
    at its item's unit, checked against its filed size, and an edit after agrees."""
    seed = _metres_seed(store)

    async def go():
        branch = await store.branch_project(seed)
        return (await store.list_versions(branch.id))[0].id

    vid = run(go())
    copy = run(store.get_project(run(store.get_version(seed)).project_id))
    con = sqlite3.connect(store.db_path)
    con.execute("UPDATE script_versions SET unverified_copy=0 WHERE id=?", (vid,))
    con.execute(
        "UPDATE script_versions SET created_at='2000-01-01T00:00:00' WHERE project_id=?",
        (copy.derived_from_project_id,),
    )
    con.commit()
    con.close()
    scales = _rerun_measures(monkeypatch, (3.0, 3.0, 1.0))
    with _client(store) as client:
        rerun = client.post(f"/versions/{vid}/rerun")

    assert rerun.status_code == 200
    assert scales == [1000.0]
    stl = Path(store.version_artifact_dir(vid)) / "model.stl"
    assert stl.read_bytes() == _stl(3000.0, 3000.0, 1000.0)
    assert _edited_at(store, monkeypatch, vid) == [1000.0]


def test_a_second_build_that_does_not_match_the_files_either_is_refused(store, monkeypatch):
    """Its files say 1000, and the build at 1000 measures another size again: nothing
    is written rather than a model at neither scale."""
    _written_in(store, "kit", "house")
    item, vid = _unmarked_copy(store, "kit", _stl(1000.0, 2000.0, 3000.0))
    run(store.delete_project(item))
    scales: list[float] = []

    def build(code, *, export_dir, export_scale=1.0, **_asked):
        scales.append(export_scale)
        grown = 1.0 if len(scales) == 1 else 2.0
        sides = [d * export_scale * grown for d in (1.0, 2.0, 3.0)]
        (Path(export_dir) / "model.stl").write_bytes(_stl(*sides))
        return SimpleNamespace(ok=True, error=None, toolchain=None, volume=6.0, bbox=(1, 2, 3))

    monkeypatch.setattr("backend.routers.versions.run_code", build)
    with _client(store) as client:
        rerun = client.post(f"/versions/{vid}/rerun")

    assert rerun.status_code == 409
    assert scales == [1.0, 1000.0]
    stl = Path(store.version_artifact_dir(vid)) / "model.stl"
    assert stl.read_bytes() == _stl(1000.0, 2000.0, 3000.0)


def test_a_version_serving_no_files_whose_rebuild_cannot_be_measured_is_refused_as_unread(
    store, monkeypatch
):
    """It has no files for a rebuild to fail to match: its scale is what is unread."""
    seed = _metres_seed(store)

    async def go():
        branch = await store.branch_project(seed)
        return (await store.list_versions(branch.id))[0].id

    vid = run(go())
    con = sqlite3.connect(store.db_path)
    con.execute("UPDATE script_versions SET unverified_copy=0 WHERE id=?", (vid,))
    con.commit()
    con.close()
    copy = run(store.get_project(run(store.get_version(seed)).project_id))
    run(store.delete_project(copy.derived_from_project_id))

    def no_mesh(code, *, export_dir, export_scale=1.0, **_asked):
        return SimpleNamespace(ok=True, error=None, toolchain=None, volume=1.0, bbox=(1, 1, 1))

    monkeypatch.setattr("backend.routers.versions.run_code", no_mesh)
    with _client(store) as client:
        rerun = client.post(f"/versions/{vid}/rerun")

    assert rerun.status_code == 409
    assert "cannot be built again" in rerun.json()["detail"]


def test_settling_a_long_line_of_copies_walks_each_copy_once():
    """A line of copies was walked again from each copy: quadratic in its length,
    and paid at every start. Each project's end is now found once."""
    from collections import UserDict

    from cadless import store as store_module

    class Counted(UserDict):
        reads = 0

        def __getitem__(self, key):
            Counted.reads += 1
            return super().__getitem__(key)

    length = 400
    projects = Counted(
        {
            n: {
                "catalog_item_id": "kit" if n == 0 else None,
                "derived_from_project_id": n - 1 if n else None,
                "branched_from_version_id": None,
            }
            for n in range(length)
        }
    )
    known: dict = {}

    roots = [store_module._lineage_root(n, projects, {}, known) for n in reversed(range(length))]

    assert roots == ["kit"] * length
    assert Counted.reads <= 2 * length


def test_walking_one_long_line_of_copies_takes_linear_time():
    """A walk that asked of every step whether a list of the projects passed held
    it was quadratic in the line's length. Measured as this thread's processor
    time, the least of three runs, so a busy machine does not count against it."""
    import time

    from cadless import store as store_module

    length = 20_000
    projects = {
        n: {
            "catalog_item_id": "kit" if n == 0 else None,
            "derived_from_project_id": n - 1 if n else None,
            "branched_from_version_id": None,
        }
        for n in range(length)
    }

    def walk() -> float:
        started = time.thread_time()
        assert store_module._lineage_root(length - 1, projects, {}, {}) == "kit"
        return time.thread_time() - started

    assert min(walk() for _ in range(3)) < _MOST_WALK_SECS


#: Far above what a linear walk of 20,000 copies takes, and far below what one
#: that searched a list at every step does.
_MOST_WALK_SECS = 0.5
