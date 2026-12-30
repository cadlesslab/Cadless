"""The nodes router: a version's tree read and changed by route, against the worker service."""

import asyncio
import json
import sqlite3
import threading
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from backend import artifact_io, node_edits
from backend.app import create_app
from backend.jobs import STOPPED
from backend.run_dir import made_run
from cadless import closure, reaper, worker
from cadless.catalog.flatten import FlattenRefused
from cadless.catalog.rebuild import MOST_CODE_BYTES
from cadless.config import settings
from cadless.identity import SYSTEM_KEY, Principal, register_principal_resolver
from cadless.identity import unregister_principal_resolver as _unregister
from cadless.node_tree import (
    LeafNode,
    Member,
    MembersNode,
    Step,
    leaf_places,
    rekeyed,
    to_closure,
    with_steps,
)
from cadless.params import extract_params
from cadless.scoped_store import ScopedStore
from cadless.script_runtime import run_script
from cadless.solid_store import SolidRefused, SolidStore
from cadless.store import Store
from tests.glb_bounds import glb_parts
from tests.live_server import LiveServer
from tests.measuring import measures
from worker import service

HEADER = "X-Test-Principal"
A, B = {HEADER: "user-a"}, {HEADER: "user-b"}

BOX = "from build123d import Box\nparams = {'w': 3.0}\nresult = Box(params['w'], 1, 1)\n"
ROD = "from build123d import Box\nparams = {'l': 4.0}\nresult = Box(1, 1, params['l'])\n"
AWAY = [10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]


def _tree():
    """root: body, axle (wheel, hub): three leaves, one of them nested."""
    axle = MembersNode(
        None,
        (
            Member("wheel", LeafNode(None, ROD, {"l": 4.0})),
            Member("hub", LeafNode(None, BOX, {"w": 1.0}), (0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 1.0)),
        ),
    )
    return MembersNode(
        None,
        (Member("body", LeafNode(None, BOX, {"w": 2.0})), Member("axle", axle, tuple(AWAY))),
    )


@pytest.fixture
def worker_up(tmp_path, monkeypatch):
    """The worker service on loopback in this process, and the API's settings reaching it."""
    monkeypatch.setattr(reaper, "take_charge", lambda: None)
    monkeypatch.setattr(reaper, "running", frozenset)
    monkeypatch.setattr(reaper, "stop_all_since", lambda before: None)
    monkeypatch.setattr(service, "_stopped", None)
    data = tmp_path / "data"
    monkeypatch.setenv("CADLESS_WORKER_STAGING_DIR", str(data / "worker-staging"))
    monkeypatch.setenv("CADLESS_EXEC_TIMEOUT_SECS", "120")
    live = LiveServer(service.app).start()
    try:
        for name, value in {
            "worker_url": f"http://127.0.0.1:{live.port}",
            "data_dir": data,
            "worker_staging_dir": data / "worker-staging",
            "exec_timeout_secs": 120,
            "catalog_root": tmp_path / "catalog",
        }.items():
            monkeypatch.setattr(settings, name, value)
        yield
    finally:
        live.stop()


async def _planted(
    store,
    tree,
    *,
    owner="user-a",
    code="result = 1",
    parameters=None,
    export_scale=None,
    assembly=False,
    catalog=None,
):
    """A project of ``owner``'s whose current version is ``tree``, built and recorded; its ids."""
    project = await store.create_project("cart", owner=owner, catalog_item_id=catalog)
    base = await store.add_version(project.id, "a cart", code, True)
    sent = to_closure(tree)
    items, root = sent.items, sent.root
    with made_run(store.artifacts_dir) as out:
        built = await store.build_version_tree(
            base.id, items, root, solids=SolidStore.for_settings(), export_dir=str(out)
        )
        assert built.ok, built.error
        places = list(leaf_places(tree))
        keyed = rekeyed(
            tree, {at: i["solid"] for at, i in zip(places, built.instances, strict=True)}
        )
        version = await store.add_version(
            project.id,
            "a cart",
            code,
            True,
            None,
            built.volume,
            built.bbox,
            parameters=parameters,
            built_as_assembly=assembly,
            parts=None if isinstance(tree, LeafNode) else built.parts,
            export_scale=export_scale,
            tree=keyed,
        )
        await artifact_io.copy_and_register(store, version.id, out)
    await store.set_current_version(project.id, version.id)
    return project.id, version.id


@pytest.fixture
def store(tmp_path, worker_up):
    made = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "artifacts")
    asyncio.run(made.init())
    return made


@pytest.fixture
def client(store):
    register_principal_resolver(lambda request: Principal(request.headers.get(HEADER, "anon")))
    try:
        with TestClient(create_app(store=store)) as made:
            yield made
    finally:
        _unregister()


@pytest.fixture
def hosted(store, client):
    """User A's project with a version that is a nested tree of three leaves, and a client."""
    return client, store, asyncio.run(_planted(store, _tree()))


def _leaf_keys(tree):
    """Each leaf's key by its path."""
    out = {}

    def walk(node, path):
        if node["kind"] == "solid":
            out[path] = node["key"]
        for member in node.get("members", ()):
            walk(member, f"{path}/{member['name']}".lstrip("/"))

    walk(tree, "")
    return out


def _counting_builds(monkeypatch):
    built = []
    original = worker._build_leaf

    def counted(recipe, params, **kwargs):
        built.append((recipe, dict(params)))
        return original(recipe, params, **kwargs)

    monkeypatch.setattr(worker, "_build_leaf", counted)
    return built


def _rows(store, table):
    with sqlite3.connect(store.db_path) as db:
        return db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]  # noqa: S608


@measures
def test_a_tree_and_a_node_are_read_by_path_on_the_version_s_read_rules(hosted):
    client, _store, (_pid, vid) = hosted

    tree = client.get(f"/versions/{vid}/nodes", headers=A).json()
    hub = client.get(f"/versions/{vid}/nodes/axle/hub", headers=A).json()

    assert [m["name"] for m in tree["tree"]["members"]] == ["body", "axle"]
    assert (hub["name"], hub["kind"], hub["params"]) == ("hub", "solid", {"w": 1.0})
    assert hub["pose"] == [0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    assert client.get(f"/versions/{vid}/nodes/axle/tyre", headers=A).status_code == 404
    assert client.get(f"/versions/{vid}/nodes", headers=B).status_code == 404


@measures
def test_moving_a_member_writes_a_version_whose_untouched_leaves_keep_their_keys(
    hosted, monkeypatch
):
    client, store, (pid, vid) = hosted
    before = client.get(f"/versions/{vid}/nodes", headers=A).json()
    built = _counting_builds(monkeypatch)

    moved = client.patch(
        f"/versions/{vid}/nodes/axle", json={"at": [20, 0, 0, 0, 0, 0, 1]}, headers=A
    )

    assert moved.status_code == 200, moved.text
    out = moved.json()
    assert out["version"]["id"] != vid
    assert out["version"]["parent_version_id"] == vid
    assert out["root_key"] not in (None, before["root_key"])
    assert _leaf_keys(out["tree"]) == _leaf_keys(before["tree"])
    assert out["tree"]["members"][1]["pose"][0] == 20.0
    assert built == []
    assert all(s["hit"] for s in out["solids"])
    # The version moved is left as it was, and the new one is current.
    assert client.get(f"/versions/{vid}/nodes", headers=A).json() == before
    assert (
        client.get(f"/projects/{pid}", headers=A).json()["current_version_id"]
        == out["version"]["id"]
    )
    assert asyncio.run(store.node_holders(out["root_key"])) == [f"version:{out['version']['id']}"]


@measures
def test_reparametrizing_one_nested_leaf_builds_that_leaf_alone(hosted, monkeypatch):
    client, _store, (_pid, vid) = hosted
    before = _leaf_keys(client.get(f"/versions/{vid}/nodes", headers=A).json()["tree"])
    built = _counting_builds(monkeypatch)

    changed = client.post(
        f"/versions/{vid}/nodes/axle/wheel/reparametrize", json={"params": {"l": 6.0}}, headers=A
    )

    assert changed.status_code == 200, changed.text
    out = changed.json()
    # The wheel alone, from its recipe as the store recorded it.
    assert [(recipe.strip(), params) for recipe, params in built] == [(ROD.strip(), {"l": 6.0})]
    after = _leaf_keys(out["tree"])
    assert after["axle/wheel"] != before["axle/wheel"]
    assert {k: after[k] for k in ("body", "axle/hub")} == {
        k: before[k] for k in ("body", "axle/hub")
    }
    assert sorted(s["hit"] for s in out["solids"]) == [False, True, True]
    wheel = client.get(f"/versions/{out['version']['id']}/nodes/axle/wheel", headers=A).json()
    assert wheel["params"] == {"l": 6.0}


@measures
def test_a_non_owner_s_change_is_refused_before_anything_is_written(hosted, monkeypatch):
    client, store, (pid, vid) = hosted
    counts = {t: _rows(store, t) for t in ("script_versions", "nodes", "node_owners", "artifacts")}

    async def never(*args, **kwargs):
        raise AssertionError("a closure was built for a change refused")

    monkeypatch.setattr(closure, "build_closure", never)

    refused = [
        client.patch(f"/versions/{vid}/nodes/axle", json={"at": AWAY}, headers=B),
        client.post(
            f"/versions/{vid}/nodes/axle/hub/reparametrize", json={"params": {"w": 2}}, headers=B
        ),
        client.post(
            f"/versions/{vid}/nodes/members", json={"name": "x", "copy_of": "body"}, headers=B
        ),
        client.delete(f"/versions/{vid}/nodes/body", headers=B),
    ]

    assert [r.status_code for r in refused] == [404, 404, 404, 404]
    assert {t: _rows(store, t) for t in counts} == counts


@measures
def test_members_are_added_as_a_copy_and_removed(hosted):
    client, _store, (_pid, vid) = hosted

    added = client.post(
        f"/versions/{vid}/nodes/members",
        json={"name": "spare", "copy_of": "axle/hub", "at": [0, 0, 5, 0, 0, 0, 1]},
        headers=A,
    )
    assert added.status_code == 200, added.text
    grown = added.json()
    assert _leaf_keys(grown["tree"])["spare"] == _leaf_keys(grown["tree"])["axle/hub"]

    removed = client.delete(f"/versions/{grown['version']['id']}/nodes/body", headers=A)
    assert removed.status_code == 200, removed.text
    assert [m["name"] for m in removed.json()["tree"]["members"]] == ["axle", "spare"]


@measures
def test_a_version_in_several_pieces_with_a_root_key_is_rerun_from_its_tree(hosted, monkeypatch):
    client, store, (_pid, vid) = hosted
    built = _counting_builds(monkeypatch)
    pieces = asyncio.run(store.list_artifacts(vid))
    assert len(pieces) > len({a.kind for a in pieces})

    rerun = client.post(f"/versions/{vid}/rerun", headers=A)

    assert rerun.status_code == 200, rerun.text
    out = rerun.json()
    assert out["ok"] and out["version"]["id"] != vid
    assert built == []
    # Its script holds the tree as it did: still editable from it, and current
    # as the version re-run was.
    assert out["version"]["from_tree"] is False
    project = asyncio.run(store.get_project(_pid))
    assert project.current_version_id == out["version"]["id"]
    # Unchanged, it is the same tree: the same root, now the new version's too.
    old = client.get(f"/versions/{vid}/nodes", headers=A).json()["root_key"]
    new = client.get(f"/versions/{out['version']['id']}/nodes", headers=A).json()["root_key"]
    assert new == old


@measures
def test_a_version_in_pieces_at_another_scale_is_rerun_from_its_tree_at_that_scale(store, client):
    _pid, vid = asyncio.run(_planted(store, _tree(), export_scale=1000.0))

    rerun = client.post(f"/versions/{vid}/rerun", headers=A)

    assert rerun.status_code == 200, rerun.text
    again = asyncio.run(store.get_version(rerun.json()["version"]["id"]))
    assert again.export_scale == 1000.0
    assert again.bbox[0] == pytest.approx(11.5 * 1000.0, rel=1e-3)
    # The body (x from -1 to 1) and the axle at x = 10 (its hub to 10.5): 11.5
    # of the script's units, written in millimetres.
    assert _glb_extent_x(store, again.id) == pytest.approx(11.5 * 1000.0, rel=1e-3)


def test_the_store_builds_and_records_a_tree_only_for_a_version_its_owner_may_write(
    tmp_path, monkeypatch
):
    plain = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "artifacts")

    async def seed():
        await plain.init()
        project = await plain.create_project("cart", owner="user-a")
        # A leaf there, so only who asks can stop the tree being recorded.
        await plain.record_solid_node(
            "a" * 64, doc={"kind": "solid"}, recipe=BOX, params={}, blobs=()
        )
        made = await plain.add_version(project.id, "a", "result = 1", True, owner="user-a")
        return project.id, made.id

    pid, vid = asyncio.run(seed())

    async def never(*args, **kwargs):
        raise AssertionError("a closure was built for a version its asker may not write")

    monkeypatch.setattr(closure, "build_closure", never)
    tree = rekeyed(MembersNode(None, (Member("a", LeafNode("a" * 64, BOX)),)), {})

    with pytest.raises(LookupError):
        asyncio.run(
            plain.build_version_tree(
                vid, {}, "root", solids=None, export_dir=str(tmp_path), owner="user-b"
            )
        )
    with pytest.raises(LookupError):
        asyncio.run(plain.add_version(pid, "a", "result = 1", True, tree=tree, owner="user-b"))
    assert _rows(plain, "script_versions") == 1
    written = asyncio.run(
        plain.add_version(pid, "a", "result = 1", True, tree=tree, owner="user-a")
    )
    assert asyncio.run(plain.get_version(written.id)).root_key == tree.key == written.root_key


def test_a_version_is_never_written_without_the_tree_it_was_built_as(tmp_path):
    plain = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "artifacts")

    async def seed():
        await plain.init()
        return (await plain.create_project("cart", owner="user-a")).id

    pid = asyncio.run(seed())
    # Its leaf is not stored, as one collected between its build and its version is.
    tree = rekeyed(MembersNode(None, (Member("a", LeafNode("b" * 64, BOX)),)), {})

    with pytest.raises(LookupError, match="is gone"):
        asyncio.run(plain.add_version(pid, "a", "result = 1", True, tree=tree, owner="user-a"))
    assert (_rows(plain, "script_versions"), _rows(plain, "nodes")) == (0, 0)


# ---- members of one name, a lone leaf, and scale ------------------------------


def _wheels():
    """root: body, axle (wheel, wheel, hub): two members share a name, as a kit's parts may."""
    axle = MembersNode(
        None,
        (
            Member("wheel", LeafNode(None, ROD, {"l": 4.0})),
            Member("wheel", LeafNode(None, ROD, {"l": 4.0}), (0.0, 5.0, 0.0, 0.0, 0.0, 0.0, 1.0)),
            Member("hub", LeafNode(None, BOX, {"w": 1.0})),
        ),
    )
    return MembersNode(
        None, (Member("body", LeafNode(None, BOX, {"w": 2.0})), Member("axle", axle, tuple(AWAY)))
    )


@measures
def test_a_member_of_a_shared_name_is_moved_by_route_and_listed_under_its_name(store, client):
    _pid, vid = asyncio.run(_planted(store, _wheels()))
    before = client.get(f"/versions/{vid}/nodes", headers=A).json()

    moved = client.patch(
        f"/versions/{vid}/nodes/axle/wheel[1]", json={"at": [0, 9, 0, 0, 0, 0, 1]}, headers=A
    )

    assert moved.status_code == 200, moved.text
    out = moved.json()
    assert [m["pose"][1] for m in out["tree"]["members"][1]["members"]] == [0.0, 9.0, 0.0]
    assert [m["key"] for m in out["tree"]["members"][1]["members"]] == [
        m["key"] for m in before["tree"]["members"][1]["members"]
    ]
    parts = asyncio.run(store.get_version(out["version"]["id"])).parts
    # Listed under the names they were built under, as the files name them.
    assert [(p["name"], p["path"]) for p in parts] == [
        ("body", []),
        ("wheel[0]", ["axle"]),
        ("wheel[1]", ["axle"]),
        ("hub", ["axle"]),
    ]
    files = asyncio.run(store.list_artifacts(out["version"]["id"]))
    [glb] = [a for a in files if a.kind == "assembly_glb"]
    assert [part["name"] for part in glb_parts(glb.path)] == [p["name"] for p in parts]


@measures
def test_a_lone_leaf_reparametrized_writes_its_script_so_a_re_run_keeps_the_change(store, client):
    _pid, vid = asyncio.run(_planted(store, LeafNode(None, BOX, {"w": 3.0}), code=BOX))

    changed = client.post(
        f"/versions/{vid}/nodes/reparametrize", json={"params": {"w": 9.0}}, headers=A
    )

    assert changed.status_code == 200, changed.text
    out = changed.json()["version"]
    written = asyncio.run(store.get_version(out["id"]))
    assert extract_params(written.code) == {"w": 9.0}
    assert (written.parameters, written.from_tree, written.parts) == ({"w": 9.0}, False, None)
    rerun = client.post(f"/versions/{out['id']}/rerun", headers=A)
    assert rerun.status_code == 200, rerun.text
    assert rerun.json()["version"]["bbox"][0] == pytest.approx(9.0)


def _glb_extent_x(store, version_id) -> float:
    """How far the version's GLB pieces reach along X, in the millimetres their files are in."""
    pieces = [a for a in asyncio.run(store.list_artifacts(version_id)) if a.kind == "glb"]
    xs = [point[0] for glb in pieces for part in glb_parts(glb.path) for point in part["points"]]
    return max(xs) - min(xs)


@measures
@pytest.mark.parametrize("scale", [1000.0])
def test_a_version_built_at_another_scale_is_node_edited_and_stays_at_its_scale(
    store, client, scale
):
    _pid, vid = asyncio.run(_planted(store, _tree(), export_scale=scale))

    moved = client.patch(
        f"/versions/{vid}/nodes/axle", json={"at": [20, 0, 0, 0, 0, 0, 1]}, headers=A
    )

    assert moved.status_code == 200, moved.text
    written = asyncio.run(store.get_version(moved.json()["version"]["id"]))
    assert written.export_scale == scale
    # The body (x from -1 to 1) and the axle moved to x = 20 (its hub, x from
    # 19.5 to 20.5): 21.5 of the script's units, written in millimetres.
    assert _glb_extent_x(store, written.id) == pytest.approx(21.5 * scale, rel=1e-3)
    # Filed in millimetres, as every other version's size is.
    assert written.bbox[0] == pytest.approx(21.5 * scale, rel=1e-3)


# ---- a version a node edit wrote ----------------------------------------------


@measures
def test_a_node_edit_of_a_members_tree_writes_a_script_that_builds_the_edited_tree(
    hosted, monkeypatch
):
    from cadless.catalog import confined  # noqa: PLC0415

    client, store, (_pid, vid) = hosted
    asked = []
    real = confined._run

    def watched(request, wall, wait):
        asked.append(request["task"])
        return real(request, wall, wait)

    monkeypatch.setattr(confined, "_run", watched)
    moved = client.patch(
        f"/versions/{vid}/nodes/axle", json={"at": [20, 0, 0, 0, 0, 0, 1]}, headers=A
    )
    assert moved.status_code == 200, moved.text
    written = asyncio.run(store.get_version(moved.json()["version"]["id"]))

    # Written in a confined process: this one parses none of the tree's recipes.
    assert [task for task in asked if task != "names"] == ["flatten"]
    assert moved.json()["script_kept"] is None
    assert written.from_tree is False
    assert written.parameters == extract_params(written.code)
    built = run_script(written.code, "<flattened>")["result"]
    box = built.bounding_box()
    # The body (x from -1 to 1) and the axle moved to x = 20: its hub reaches 20.5.
    assert (box.min.X, box.max.X) == (pytest.approx(-1.0), pytest.approx(20.5))
    assert len(built.solids()) == 3
    # So the panel edits it as a script: the body widened to 6 reaches x = -3.
    panel = client.post(
        f"/versions/{written.id}/reparametrize", json={"params": {"body:w": 6.0}}, headers=A
    )
    assert panel.status_code == 200, panel.text
    assert panel.json()["ok"], panel.json()["error"]
    assert panel.json()["version"]["bbox"][0] == pytest.approx(23.5, rel=1e-3)


def test_a_chat_edit_of_a_version_a_node_edit_wrote_builds_nothing(tmp_path, monkeypatch):
    from tests.chat_api_helpers import (  # noqa: PLC0415
        ScriptedProvider,
        StubPipeline,
        _install,
        _stream_chat,
        _text_turn,
        _tool_turn,
    )

    monkeypatch.setattr(settings, "catalog_root", tmp_path / "catalog")
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    plain = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "artifacts")

    async def seed():
        await plain.init()
        project = await plain.create_project("cart")
        version = await plain.add_version(
            project.id, "a cart", BOX, True, parameters={"w": 3.0}, export_scale=1.0, from_tree=True
        )
        await plain.set_current_version(project.id, version.id)
        return project.id

    pid = asyncio.run(seed())
    pipeline = StubPipeline()
    provider = ScriptedProvider(
        [
            _tool_turn(tool_use_id="tu-1", name="edit_model", tool_input={"change": "wider"}),
            _tool_turn(tool_use_id="tu-2", name="set_parameters", tool_input={"params": {"w": 4}}),
            _text_turn("done"),
        ]
    )
    _install(monkeypatch, provider, pipeline)
    with TestClient(create_app(store=plain)) as local:
        _stream_chat(local, pid, "make it wider")

    assert pipeline.scales == []
    assert len(asyncio.run(plain.list_versions(pid))) == 1


# ---- refused before anything is written ---------------------------------------


def _counts(store):
    return {t: _rows(store, t) for t in ("script_versions", "nodes", "node_owners", "artifacts")}


def _never_built(monkeypatch):
    async def never(*args, **kwargs):
        raise AssertionError("a closure was built for a change refused")

    monkeypatch.setattr(closure, "build_closure", never)


@measures
def test_a_recipe_the_code_gate_refuses_is_never_built(hosted, monkeypatch):
    client, store, (_pid, vid) = hosted
    counts = _counts(store)
    _never_built(monkeypatch)

    added = client.post(
        f"/versions/{vid}/nodes/members",
        json={"name": "x", "recipe": "import os\nparams = {}\nresult = os.getcwd()\n"},
        headers=A,
    )

    assert added.status_code == 400 and "refused" in added.json()["detail"]
    assert _counts(store) == counts


@measures
def test_a_catalog_item_s_tree_is_read_but_never_changed(store, client, monkeypatch):
    _pid, vid = asyncio.run(_planted(store, _tree(), catalog="kit"))
    counts = _counts(store)
    _never_built(monkeypatch)

    moved = client.patch(f"/versions/{vid}/nodes/axle", json={"at": AWAY}, headers=A)

    assert moved.status_code == 403
    assert _counts(store) == counts


@measures
def test_a_tree_anyone_may_read_but_no_one_write_is_refused_at_the_write_gate(
    store, client, monkeypatch
):
    _pid, vid = asyncio.run(_planted(store, _tree(), owner=SYSTEM_KEY))
    counts = _counts(store)
    _never_built(monkeypatch)

    read = client.get(f"/versions/{vid}/nodes", headers=A)
    moved = client.patch(
        f"/versions/{vid}/nodes/axle", json={"at": [2, 0, 0, 0, 0, 0, 1]}, headers=A
    )

    assert (read.status_code, moved.status_code) == (200, 404)
    assert _counts(store) == counts


@measures
def test_a_leaf_built_but_not_kept_writes_no_version(hosted, monkeypatch):
    client, store, (_pid, vid) = hosted
    before = _rows(store, "script_versions")

    async def refused(*args, **kwargs):
        raise SolidRefused("the store is full")

    monkeypatch.setattr(closure, "store_solid", refused)

    changed = client.post(
        f"/versions/{vid}/nodes/axle/wheel/reparametrize", json={"params": {"l": 7.0}}, headers=A
    )

    assert changed.status_code == 422 and "not kept" in changed.json()["detail"]
    assert _rows(store, "script_versions") == before


@measures
def test_a_build_that_does_not_place_each_leaf_once_writes_no_version(hosted, monkeypatch):
    client, store, (_pid, vid) = hosted
    before = _rows(store, "script_versions")
    real = closure.build_closure

    async def short(*args, **kwargs):
        made = await real(*args, **kwargs)
        return replace(made, instances=made.instances[:-1])

    monkeypatch.setattr(closure, "build_closure", short)

    moved = client.patch(
        f"/versions/{vid}/nodes/axle", json={"at": [4, 0, 0, 0, 0, 0, 1]}, headers=A
    )

    assert moved.status_code == 422 and "each leaf" in moved.json()["detail"]
    assert _rows(store, "script_versions") == before


@measures
def test_a_change_that_changes_nothing_writes_nothing(hosted, monkeypatch):
    client, store, (_pid, vid) = hosted
    counts = _counts(store)
    _never_built(monkeypatch)

    same = client.patch(f"/versions/{vid}/nodes/axle", json={"at": AWAY}, headers=A)
    empty = client.patch(f"/versions/{vid}/nodes/axle", json={}, headers=A)

    assert (same.status_code, empty.status_code) == (400, 400)
    assert _counts(store) == counts


@measures
def test_an_assembly_s_change_its_check_refuses_writes_no_version(store, client, monkeypatch):
    monkeypatch.setattr(settings, "assembly_enabled", True)
    pair = MembersNode(
        None,
        (
            Member("left", LeafNode(None, BOX, {"w": 2.0})),
            Member("right", LeafNode(None, BOX, {"w": 2.0}), (5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)),
        ),
    )
    _pid, vid = asyncio.run(_planted(store, pair, assembly=True))
    before = _rows(store, "script_versions")

    # Moved onto the other part: the two overlap.
    moved = client.patch(
        f"/versions/{vid}/nodes/right", json={"at": [0.5, 0, 0, 0, 0, 0, 1]}, headers=A
    )

    assert moved.status_code == 422, moved.text
    assert moved.json()["detail"].startswith("assembly:")
    assert _rows(store, "script_versions") == before


def _one_member():
    return MembersNode(None, (Member("body", LeafNode(None, BOX, {"w": 2.0})),))


#: A model build of two parts, a box and a cylinder, as a kept build's tree holds it:
#: each part one solid of the whole, recorded with where the build first places it.
_KIT = (
    "from build123d import *\nparams = {'w': 3.0}\n"
    "result = Compound(children=[Box(params['w'], 1, 1), Pos(0, 0, 4) * Cylinder(1, 2)])\n"
)


def _kit_tree(*, recorded: bool = True) -> MembersNode:
    from cadless import exporters
    from cadless.assembly_tree import build_tree
    from cadless.item_key import location_pose

    prepared = exporters.prepare(build_tree(run_script(_KIT, "<kit>")["result"]), mesh=False)
    members = []
    for place in range(2):
        location = tuple(exporters.location_numbers(prepared, place))
        node = LeafNode(
            f"{place:064x}",
            _KIT,
            {"w": 3.0},
            None,
            part=place,
            part_at=(place, location) if recorded else None,
        )
        members.append(Member(f"p{place}", node, tuple(location_pose(location))))
    return MembersNode(None, tuple(members))


def test_a_node_edit_of_a_model_build_writes_an_unmarked_script_building_the_edited_tree():
    tree = _kit_tree()
    moved = MembersNode(
        None, (replace(tree.members[0], pose=(9.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)), tree.members[1])
    )

    code, parameters, from_tree = node_edits._script_of(None, moved, tree)

    assert from_tree is False
    assert parameters == {"p0:w": 3.0}
    box, _cylinder = run_script(code, "<flat>")["result"].solids()
    assert box.bounding_box().center().X == pytest.approx(9.0 + 1.5)


@pytest.mark.parametrize(
    ("tree", "scale"),
    [(_kit_tree(recorded=False), 1.0), (_kit_tree(), 1000.0)],
    ids=["place-never-recorded", "another-scale"],
)
def test_a_node_edit_of_a_model_build_no_script_holds_keeps_the_script_marked(tree, scale):
    version = SimpleNamespace(code=_KIT, parameters={"w": 3.0}, from_tree=False)

    code, _parameters, from_tree = node_edits._script_of(version, tree, None, scale=scale)

    assert (code, from_tree) == (_KIT, True)


@pytest.fixture
def unflattened(monkeypatch):
    """Every tree a node edit writes is one no one script holds, as a tree placing one
    solid of a recipe that builds several is: its version keeps its parent's script,
    marked ``from_tree``."""

    def refused(items, root, parts=None, **told):
        raise FlattenRefused("a member is one solid of a recipe that builds several")

    monkeypatch.setattr(node_edits, "flatten_closure", refused)


@measures
def test_a_version_a_node_edit_wrote_in_one_piece_is_rerun_from_its_tree_not_its_script(
    store, client, unflattened
):
    _pid, vid = asyncio.run(_planted(store, _one_member(), code=BOX))
    moved = client.patch(
        f"/versions/{vid}/nodes/body", json={"at": [7, 0, 0, 0, 0, 0, 1]}, headers=A
    )
    assert moved.status_code == 200, moved.text
    written = moved.json()["version"]["id"]

    rerun = client.post(f"/versions/{written}/rerun", headers=A)

    assert rerun.status_code == 200, rerun.text
    again = rerun.json()["version"]["id"]
    assert again != written
    tree = client.get(f"/versions/{again}/nodes", headers=A).json()["tree"]
    assert tree["members"][0]["pose"][0] == 7.0


@measures
def test_a_version_at_another_scale_a_node_edit_wrote_is_rerun_from_its_tree_at_that_scale(
    store, client, unflattened
):
    _pid, vid = asyncio.run(_planted(store, _one_member(), code=BOX, export_scale=1000.0))
    moved = client.patch(
        f"/versions/{vid}/nodes/body", json={"at": [7, 0, 0, 0, 0, 0, 1]}, headers=A
    )
    assert moved.status_code == 200, moved.text

    rerun = client.post(f"/versions/{moved.json()['version']['id']}/rerun", headers=A)

    assert rerun.status_code == 200, rerun.text
    again = asyncio.run(store.get_version(rerun.json()["version"]["id"]))
    assert again.export_scale == 1000.0
    assert again.bbox == pytest.approx([2000.0, 1000.0, 1000.0], rel=1e-3)
    # The body, 2 wide about x = 7: from 6 to 8 in the script's units, in millimetres.
    (obj,) = [a for a in asyncio.run(store.list_artifacts(again.id)) if a.kind == "obj"]
    xs = [
        float(line.split()[1])
        for line in Path(obj.path).read_text().splitlines()
        if line.startswith("v ")
    ]
    assert (min(xs), max(xs)) == (pytest.approx(6000.0), pytest.approx(8000.0))


@measures
def test_a_version_a_node_edit_wrote_that_keeps_no_tree_is_not_rerun_from_its_script(
    tmp_path,
):
    # As a copy of one is until copies keep their source's tree.
    plain = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "artifacts")

    async def seed():
        await plain.init()
        project = await plain.create_project("cart")
        made = await plain.add_version(project.id, "a cart", BOX, True, from_tree=True)
        return made.id

    vid = asyncio.run(seed())
    with TestClient(create_app(store=plain)) as local:
        rerun = local.post(f"/versions/{vid}/rerun")
        panel = local.post(f"/versions/{vid}/reparametrize", json={"params": {"w": 1.0}})

    assert (rerun.status_code, panel.status_code) == (409, 409)
    assert "edit the version it was made from" in rerun.json()["detail"]
    assert "/nodes" not in rerun.json()["detail"]


@measures
def test_a_branch_of_a_version_a_node_edit_wrote_is_changed_and_rerun_through_its_tree(
    store, client, unflattened
):
    _pid, vid = asyncio.run(_planted(store, _one_member(), code=BOX))
    moved = client.patch(
        f"/versions/{vid}/nodes/body", json={"at": [7, 0, 0, 0, 0, 0, 1]}, headers=A
    )
    assert moved.status_code == 200, moved.text
    written = moved.json()["version"]["id"]

    async def branched():
        branch = await store.branch_project(written, owner="user-a")
        return (await store.list_versions(branch.id))[0]

    seed = asyncio.run(branched())
    assert (seed.root_key, seed.from_tree) == (moved.json()["root_key"], True)
    assert asyncio.run(store.node_holders(seed.root_key)) == sorted(
        [f"version:{written}", f"version:{seed.id}"]
    )

    rerun = client.post(f"/versions/{seed.id}/rerun", headers=A)
    again = client.patch(
        f"/versions/{seed.id}/nodes/body", json={"at": [8, 0, 0, 0, 0, 0, 1]}, headers=A
    )

    assert (rerun.status_code, again.status_code) == (200, 200), (rerun.text, again.text)


@measures
def test_a_recipe_past_the_byte_cap_is_refused_however_few_its_characters(hosted, monkeypatch):
    client, store, (_pid, vid) = hosted
    counts = _counts(store)
    _never_built(monkeypatch)
    # Four bytes a character: under the cap in characters, past it in bytes.
    recipe = "params = {}\nresult = 1\n# " + "\U0001f600" * (MOST_CODE_BYTES // 4 + 1) + "\n"
    assert len(recipe) < MOST_CODE_BYTES < len(recipe.encode())

    added = client.post(
        f"/versions/{vid}/nodes/members", json={"name": "x", "recipe": recipe}, headers=A
    )

    assert added.status_code == 400 and "bytes" in added.json()["detail"]
    assert _counts(store) == counts


@measures
def test_params_past_their_caps_are_refused_unread(hosted, monkeypatch):
    client, store, (_pid, vid) = hosted
    counts = _counts(store)
    _never_built(monkeypatch)
    url = f"/versions/{vid}/nodes/axle/hub/reparametrize"

    many = client.post(url, json={"params": {f"p{n}": 1 for n in range(65)}}, headers=A)
    long = client.post(url, json={"params": {"w": "\U0001f600" * 1025}}, headers=A)
    named = client.post(url, json={"params": {"w" * 65: 1.0}}, headers=A)

    assert (many.status_code, long.status_code, named.status_code) == (422, 422, 422)
    assert _counts(store) == counts


def test_a_failed_build_is_answered_without_the_build_s_own_words():
    said = node_edits._failed(
        worker.ExecResult(
            ok=False,
            error="cannot open /srv/data/solids/ab/secret.brep",
            solids=[{"key": "c" * 64, "hit": False, "error": "built, but not stored: /srv/x"}],
        )
    )

    assert "/srv" not in str(said)
    assert str(said) == f"the build failed at the leaves {'c' * 12}"


def test_a_version_a_node_edit_wrote_is_not_refined(tmp_path):
    plain = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "artifacts")

    async def seed():
        await plain.init()
        project = await plain.create_project("cart")
        made = await plain.add_version(project.id, "a cart", BOX, True, from_tree=True)
        return project.id, made.id

    pid, vid = asyncio.run(seed())
    with TestClient(create_app(store=plain)) as local:
        refined = local.post(
            f"/projects/{pid}/generate", json={"delta_prompt": "wider", "prior_version_id": vid}
        )

    assert refined.status_code == 409 and "part by part" in refined.json()["detail"]
    assert len(asyncio.run(plain.list_versions(pid))) == 1


@measures
def test_re_running_a_version_that_is_not_current_leaves_the_current_one(hosted):
    client, store, (pid, vid) = hosted

    async def newer():
        made = await store.add_version(pid, "later", "result = 1", True)
        await store.set_current_version(pid, made.id)
        return made.id

    current = asyncio.run(newer())
    rerun = client.post(f"/versions/{vid}/rerun", headers=A)

    assert rerun.status_code == 200, rerun.text
    assert asyncio.run(store.get_project(pid)).current_version_id == current


@measures
def test_a_changed_tree_s_members_nodes_get_their_merged_coarse_meshes(hosted):
    from cadless.store import MERGED_LOD

    client, store, (_pid, vid) = hosted

    moved = client.patch(f"/versions/{vid}/nodes/body", json={"at": AWAY}, headers=A)

    assert moved.status_code == 200, moved.text
    root = asyncio.run(store.get_node(moved.json()["root_key"]))
    assert MERGED_LOD in [blob.lod for blob in root.blobs]


def test_a_change_saved_is_answered_as_made_though_its_merged_meshes_fail(hosted, monkeypatch):
    from cadless import solid_store

    client, store, (pid, vid) = hosted

    async def locked(*args, **kwargs):
        raise RuntimeError("database is locked")

    monkeypatch.setattr(solid_store, "store_merged", locked)
    moved = client.patch(f"/versions/{vid}/nodes/body", json={"at": AWAY}, headers=A)

    assert moved.status_code == 200, moved.text
    project = asyncio.run(store.get_project(pid))
    assert project.current_version_id == moved.json()["version"]["id"]


def test_a_copy_of_past_any_path_is_refused_before_anything_is_read(store, client, monkeypatch):
    from backend.routers import nodes as node_routes

    async def never(*args, **kwargs):
        raise AssertionError("the tree was read for a request past its bounds")

    monkeypatch.setattr(node_edits, "add_member", never)
    asked = client.post(
        "/versions/1/nodes/members",
        json={"name": "x", "copy_of": "a" * (node_routes.MOST_PATH + 1)},
        headers=A,
    )

    assert asked.status_code == 422


@measures
def test_a_long_path_is_quoted_short_in_what_is_answered(hosted):
    client, _store, (_pid, vid) = hosted

    answered = client.get(f"/versions/{vid}/nodes/{'x' * 6000}", headers=A)

    assert answered.status_code == 404
    assert len(answered.json()["detail"]) < 300


@measures
def test_a_member_reached_by_its_place_is_named_as_its_member_is(hosted):
    client, _store, (_pid, vid) = hosted

    hub = client.get(f"/versions/{vid}/nodes/axle/[1]", headers=A)

    assert hub.status_code == 200, hub.text
    assert hub.json()["name"] == "hub"


def test_a_version_recording_no_tree_is_answered_as_such_on_every_route(store, client):
    async def plain():
        project = await store.create_project("cart", owner="user-a")
        made = await store.add_version(project.id, "a cart", "result = 1", True)
        await store.set_current_version(project.id, made.id)
        return made.id

    vid = asyncio.run(plain())

    answers = [
        client.get(f"/versions/{vid}/nodes", headers=A),
        client.get(f"/versions/{vid}/nodes/body", headers=A),
        client.patch(f"/versions/{vid}/nodes/body", json={"at": AWAY}, headers=A),
        client.delete(f"/versions/{vid}/nodes/body", headers=A),
    ]

    assert [answer.status_code for answer in answers] == [409] * 4
    assert all("records no tree" in answer.json()["detail"] for answer in answers)


def _chain(store, depth: int, first: int) -> int:
    """A version whose tree nests ``depth`` members nodes, keyed from ``first`` on,
    over the leaf ``a…a``; its id."""
    from cadless.node_tree import Rekeyed

    leaf = "a" * 64
    keys = [f"{n:064x}" for n in range(first, first + depth)]
    here = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    documents, rows = [], []
    for at, key in enumerate(keys):
        child = keys[at + 1] if at + 1 < len(keys) else leaf
        member = {"name": "m", "key": child, "pose": here}
        documents.append((key, {"kind": "members", "members": [member]}))
        rows.append((key, "m", child, tuple(here)))

    async def seed():
        project = await store.create_project(f"chain {first}", owner="user-a")
        # Its root as a node carrying no steps: only the rows are recorded here.
        root = MembersNode(keys[0], ())
        tree = Rekeyed(keys[0], root, tuple(reversed(documents)), tuple(rows), (leaf,))
        made = await store.add_version(project.id, "chain", "result = 1", True, tree=tree)
        return made.id

    return asyncio.run(seed())


def test_a_stored_tree_deeper_than_a_build_nests_is_not_read(store, client):
    from cadless import store as store_module

    asyncio.run(
        store.record_solid_node("a" * 64, doc={"kind": "solid"}, recipe=BOX, params={}, blobs=())
    )
    shallow = _chain(store, 3, first=1)
    deep = _chain(store, store_module._TREE_DEPTH + 2, first=1000)

    assert client.get(f"/versions/{shallow}/nodes", headers=A).status_code == 200
    assert client.get(f"/versions/{deep}/nodes", headers=A).status_code == 404


@measures
def test_a_stored_tree_of_more_nodes_than_a_build_makes_is_not_read(hosted, monkeypatch):
    from cadless import store as store_module

    client, _store, (_pid, vid) = hosted
    assert client.get(f"/versions/{vid}/nodes", headers=A).status_code == 200
    monkeypatch.setattr(store_module, "_TREE_NODES", 2)

    assert client.get(f"/versions/{vid}/nodes", headers=A).status_code == 404


@measures
def test_a_tree_whose_node_is_gone_is_not_read(hosted):
    client, store, (_pid, vid) = hosted
    leaf = client.get(f"/versions/{vid}/nodes/body", headers=A).json()["key"]
    with sqlite3.connect(store.db_path) as db:
        db.execute("DELETE FROM nodes WHERE key = ?", (leaf,))

    answered = client.get(f"/versions/{vid}/nodes", headers=A)

    assert answered.status_code == 404
    assert "is gone" in answered.json()["detail"]


def _plate(width: float) -> str:
    return f"from build123d import Box\nparams = {{'w': {width!r}}}\nresult = Box(params['w'], 100, 10)\n"


_SEAM = {"origin": [0, 0, 0], "normal": [1, 0, 0], "insert_along": [0, 0, 1], "clearance": 0.2}


@measures
def test_a_seam_cut_by_route_is_two_members_built_apart_and_checked_as_a_pair(
    store, client, monkeypatch
):
    monkeypatch.setattr(settings, "assembly_enabled", True)
    plate = MembersNode(None, (Member("plate", LeafNode(None, _plate(300.0), {"w": 300.0})),))
    _pid, vid = asyncio.run(_planted(store, plate, assembly=True))
    built = _counting_builds(monkeypatch)

    cut = client.post(f"/versions/{vid}/nodes/plate/split", json=_SEAM, headers=A)

    assert cut.status_code == 200, cut.text
    out = cut.json()
    halves = out["tree"]["members"][0]["members"]
    assert [h["name"] for h in halves] == ["behind", "ahead"]
    assert len({h["key"] for h in halves}) == 2
    assert len(built) == 2
    assert out["assembly_findings"] is None
    # Each half is a leaf of its own: reparametrizing one builds it alone.
    built.clear()
    again = client.post(
        f"/versions/{out['version']['id']}/nodes/plate/behind/reparametrize",
        json={"params": {"w": 280.0}},
        headers=A,
    )
    assert again.status_code == 200, again.text
    assert len(built) == 1


@measures
def test_a_seam_whose_halves_the_assembly_check_refuses_writes_no_version(
    store, client, monkeypatch
):
    monkeypatch.setattr(settings, "assembly_enabled", True)
    plate = MembersNode(None, (Member("plate", LeafNode(None, _plate(900.0), {"w": 900.0})),))
    _pid, vid = asyncio.run(_planted(store, plate, assembly=True))
    before = _rows(store, "script_versions")

    # Cut in two, each half is still past any printer's bed.
    cut = client.post(f"/versions/{vid}/nodes/plate/split", json=_SEAM, headers=A)

    assert cut.status_code == 422, cut.text
    assert cut.json()["detail"].startswith("assembly:")
    assert _rows(store, "script_versions") == before


_LABEL = (
    "from build123d import *\nparams = {'h': 8.0}\n"
    "result = Box(30, 14, 2) + Pos(0, 0, 1) * extrude(Text('A1', params['h'], font=FONT), 1)\n"
)


@measures
def test_a_leaf_that_draws_text_in_a_shipped_font_is_built_and_stored_under_its_key(hosted):
    from cadless.item_key import leaf_key, toolchain_identity

    client, _store, (_pid, vid) = hosted
    recipe = _LABEL.replace("FONT", repr("DejaVu Sans"))

    added = client.post(
        f"/versions/{vid}/nodes/members",
        json={"name": "label", "recipe": recipe, "params": {"h": 8.0}},
        headers=A,
    )

    assert added.status_code == 200, added.text
    key = _leaf_keys(added.json()["tree"])["label"]
    # The key any host of this toolchain computes for the leaf.
    assert key == leaf_key(recipe, {"h": 8.0}, {"h": "float"}, toolchain_identity())
    [stored] = [s for s in added.json()["solids"] if s["key"] == key]
    assert not stored.get("error")
    assert SolidStore.for_settings().entry(key) is not None


@measures
def test_a_leaf_that_names_a_font_not_shipped_is_refused_naming_it(hosted):
    client, store, (_pid, vid) = hosted
    before = _rows(store, "script_versions")

    added = client.post(
        f"/versions/{vid}/nodes/members",
        json={
            "name": "label",
            "recipe": _LABEL.replace("FONT", repr("Arial")),
            "params": {"h": 8.0},
        },
        headers=A,
    )

    assert added.status_code in (400, 422), added.text
    assert "'Arial'" in added.json()["detail"]
    assert _rows(store, "script_versions") == before


# ---- the node tools in chat ---------------------------------------------------

#: fixture-plate's three recipes: a plate, and a clamp of a jaw and a screw.
_PLATE = "from build123d import *\n\nparams = {'w': 30.0}\n\nresult = Box(params['w'], 20, 4)\n"
_JAW = (
    "from build123d import Box, Pos\n\nparams = {'w': 4.0}\n\n"
    "result = Pos(params['w'], 0, 0) * Box(params['w'], 2, 6)\n"
)
_WIDE_JAW = _JAW.replace("'w': 4.0", "'w': 40.0")
_SCREW = (
    "from build123d import Cylinder\n\nparams = {'r': 1.0}\n\nresult = Cylinder(params['r'], 8)\n"
)

_FIXTURE_PLATE = {
    "members": [
        {"name": "plate", "envelope": [30, 20, 4]},
        {
            "name": "clamp",
            "at": [5, 2, 4],
            "members": [
                {"name": "jaw", "envelope": [4, 2, 6]},
                {"name": "screw", "at": [3, 0, 0], "envelope": [2, 2, 8]},
            ],
        },
    ]
}


class _LeafPipeline:
    """Stands in for code generation: each brief's leaf gets its recipe and the sides it builds.

    The recipes themselves are built for real when the tree is written.
    """

    def __init__(self, jaw: str = _JAW) -> None:
        self.config = settings
        self.asked: list[tuple[str, str | None]] = []
        self._by_member = {
            "the member plate": (_PLATE, {"w": 30.0}, (30.0, 20.0, 4.0)),
            "the member clamp/jaw": (jaw, extract_params(jaw), (4.0, 2.0, 6.0)),
            "the member clamp/screw": (_SCREW, {"r": 1.0}, (2.0, 2.0, 8.0)),
        }
        if jaw != _JAW:
            self._by_member["the member clamp/jaw"] = (jaw, extract_params(jaw), (40.0, 2.0, 6.0))

    def run(self, intent, export_dir=None, prior_code=None, **_kwargs):
        from cadless.pipeline import GenerationResult

        self.asked.append((intent, prior_code))
        if prior_code is not None:
            # An edit of one leaf: the jaw brought back within its envelope.
            return GenerationResult(
                ok=True, intent=intent, code=_JAW, parameters={"w": 4.0}, bbox=(4.0, 2.0, 6.0)
            )
        [(code, params, sides)] = [v for k, v in self._by_member.items() if k in intent]
        return GenerationResult(ok=True, intent=intent, code=code, parameters=params, bbox=sides)


def _node_turn(monkeypatch, pipeline, *turns):
    from tests.chat_api_helpers import ScriptedProvider, _install, _text_turn, _tool_turn

    monkeypatch.setattr(settings, "agent_node_tools", True)
    scripted = [
        _tool_turn(tool_use_id=f"tu-{i}", name=name, tool_input=tool_input)
        for i, (name, tool_input) in enumerate(turns)
    ]
    provider = ScriptedProvider([*scripted, _text_turn("Done.")])
    _install(monkeypatch, provider, pipeline)
    return provider


def _chat(client, pid, text):
    from tests.chat_api_helpers import _events

    with client.stream(
        "POST", f"/projects/{pid}/chat", json={"message": text}, headers=A
    ) as streamed:
        assert streamed.status_code == 200
        return _events("".join(streamed.iter_text()))


_WRITE_ALL = {
    "leaves": [
        {"path": "plate", "brief": "a plate"},
        {"path": "clamp/jaw", "brief": "a jaw"},
        {"path": "clamp/screw", "brief": "a screw"},
    ]
}


@measures
def test_with_the_node_tools_a_turn_builds_fixture_plate_from_an_outline_and_three_leaves(
    store, client, monkeypatch
):
    pid = client.post("/projects", json={"name": "fixture"}, headers=A).json()["id"]
    pipeline = _LeafPipeline()
    _node_turn(
        monkeypatch, pipeline, ("outline", {"tree": _FIXTURE_PLATE}), ("write_leaf", _WRITE_ALL)
    )

    events = _chat(client, pid, "make a fixture plate with a clamp")

    results = [e for e in events if e["event"] == "tool_result"]
    assert [(r["tool"], r["ok"]) for r in results] == [("outline", True), ("write_leaf", True)]
    written = results[1]["version_id"]
    assert written is not None and results[0]["version_id"] is None
    # One generation per leaf, each its own reply, under the cap any generation has.
    assert sorted(intent.split("the member ")[1].split(":")[0] for intent, _ in pipeline.asked) == [
        "clamp/jaw",
        "clamp/screw",
        "plate",
    ]
    tree = client.get(f"/versions/{written}/nodes", headers=A).json()
    assert client.get(f"/projects/{pid}", headers=A).json()["current_version_id"] == written
    assert [m["name"] for m in tree["tree"]["members"]] == ["plate", "clamp"]
    assert [m["name"] for m in tree["tree"]["members"][1]["members"]] == ["jaw", "screw"]
    assert tree["root_key"] and all(_leaf_keys(tree["tree"]).values())


@measures
def test_a_leaf_that_misses_its_interface_is_reported_at_that_leaf_and_repaired_alone(
    store, client, monkeypatch
):
    pid = client.post("/projects", json={"name": "fixture"}, headers=A).json()["id"]
    pipeline = _LeafPipeline(jaw=_WIDE_JAW)
    provider = _node_turn(
        monkeypatch,
        pipeline,
        ("outline", {"tree": _FIXTURE_PLATE}),
        ("write_leaf", _WRITE_ALL),
        ("edit_leaf", {"path": "clamp/jaw", "change": "keep it within its envelope"}),
    )

    events = _chat(client, pid, "make a fixture plate with a clamp")

    results = [e for e in events if e["event"] == "tool_result"]
    assert [(r["tool"], r["ok"]) for r in results] == [
        ("outline", True),
        ("write_leaf", False),
        ("edit_leaf", True),
    ]
    assert results[1]["error"].startswith("clamp/jaw: misses its interface")
    assert results[1]["version_id"] is None
    # The model was told which leaf, and the repair rewrote that leaf alone.
    told = json.loads(provider.calls[2]["messages"][-1].content[0].content)
    assert told["leaves"]["plate"] == "written"
    assert told["leaves"]["clamp/jaw"].startswith(
        "misses its interface: built past its envelope: X 40"
    )
    assert pipeline.asked[-1][1] == _WIDE_JAW
    assert results[2]["version_id"] is not None


def test_a_tree_is_built_for_a_new_version_only_of_a_project_its_asker_may_write(
    tmp_path, monkeypatch
):
    plain = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "artifacts")

    async def seed():
        await plain.init()
        return (await plain.create_project("cart", owner="user-a")).id

    pid = asyncio.run(seed())
    built = []

    async def recorded(*args, **kwargs):
        built.append(args)
        return "built"

    monkeypatch.setattr(closure, "build_closure", recorded)

    with pytest.raises(LookupError):
        asyncio.run(
            plain.build_project_tree(
                pid, {}, "root", solids=None, export_dir=str(tmp_path), owner="user-b"
            )
        )
    assert built == []
    assert (
        asyncio.run(
            plain.build_project_tree(
                pid, {}, "root", solids=None, export_dir=str(tmp_path), owner="user-a"
            )
        )
        == "built"
    )


@measures
def test_a_tree_with_a_leaf_built_past_its_envelope_is_never_written(store, client):

    pid = client.post("/projects", json={"name": "fixture"}, headers=A).json()["id"]
    scoped = ScopedStore(store, Principal("user-a"))
    tree = MembersNode(None, (Member("jaw", LeafNode(None, _WIDE_JAW, {"w": 40.0})),))
    before = _rows(store, "script_versions")

    with pytest.raises(node_edits.BuildFailed, match="jaw: misses its interface"):
        asyncio.run(
            node_edits.write_tree(
                scoped,
                pid,
                tree,
                parent=None,
                prompt="a jaw",
                built_as_assembly=False,
                envelopes={(0,): (4.0, 2.0, 6.0)},
            )
        )

    assert _rows(store, "script_versions") == before


@measures
def test_a_miss_a_parameter_edit_leaves_too_large_writes_no_version(store, client, monkeypatch):
    pid = client.post("/projects", json={"name": "fixture"}, headers=A).json()["id"]
    pipeline = _LeafPipeline(jaw=_WIDE_JAW)
    provider = _node_turn(
        monkeypatch,
        pipeline,
        ("outline", {"tree": _FIXTURE_PLATE}),
        ("write_leaf", _WRITE_ALL),
        ("set_parameters", {"path": "clamp/jaw", "params": {"w": 30.0}}),
    )

    events = _chat(client, pid, "make a fixture plate with a clamp")

    results = [e for e in events if e["event"] == "tool_result"]
    assert [(r["tool"], r["ok"]) for r in results][-1] == ("set_parameters", False)
    assert all(r["version_id"] is None for r in results)
    told = json.loads(provider.calls[3]["messages"][-1].content[0].content)
    assert told["leaves"]["clamp/jaw"].startswith(
        "misses its interface: built past its envelope: X 30"
    )
    assert client.get(f"/projects/{pid}", headers=A).json()["current_version_id"] is None


@measures
def test_a_lone_leaf_rewritten_by_a_node_tool_is_the_version_s_script(store, client, monkeypatch):
    pid, vid = asyncio.run(
        _planted(store, LeafNode(None, _PLATE, {"w": 30.0}), code=_PLATE, parameters={"w": 30.0})
    )
    pipeline = _LeafPipeline()
    _node_turn(monkeypatch, pipeline, ("edit_leaf", {"path": "", "change": "make it a jaw"}))

    events = _chat(client, pid, "make it a jaw")

    [result] = [e for e in events if e["event"] == "tool_result"]
    assert result["ok"], result
    written = client.get(f"/versions/{result['version_id']}", headers=A).json()
    # A later edit of the script, or of its params, builds what the tree holds.
    assert "Pos(params['w'], 0, 0)" in written["code"]
    assert written["from_tree"] is False


def test_a_tree_still_being_written_when_the_wait_ends_is_never_written_twice():
    from backend.routers.chat import _TurnNodes

    handed: list = []

    def bridge(work, *, keeps_version=False, timeout=None):
        handed.append((work, timeout))
        work.close()
        raise TimeoutError

    nodes = _TurnNodes(bridge, None, 1, "a jaw", built_as_assembly=False)
    tree = LeafNode(None, _PLATE, {"w": 30.0})

    said, keyed = nodes.write(tree, {})
    again, _ = nodes.write(tree, {})

    assert keyed is None and said["pending"] and "if it succeeds" in said["error"]
    assert again["pending"] and "still being written" in again["error"]
    [(_work, waited)] = handed
    assert waited is not None and waited > 120.0


def _first_context(store, client, monkeypatch, on: bool) -> str:
    from tests.chat_api_helpers import ScriptedProvider, _install, _text_turn

    tree = MembersNode(
        None,
        (
            Member("plate", LeafNode(None, _PLATE, {"w": 30.0})),
            Member("jaw", LeafNode(None, _JAW, {"w": 4.0}), (0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 1.0)),
        ),
    )
    pid, _vid = asyncio.run(_planted(store, tree, code="result = 1  # SCRIPT-MARK"))
    monkeypatch.setattr(settings, "agent_node_tools", on)
    provider = ScriptedProvider([_text_turn("Done.")])
    _install(monkeypatch, provider, _LeafPipeline())

    _chat(client, pid, "what is in it?")

    return str(provider.calls[0]["messages"])


@measures
def test_with_the_node_tools_off_a_nested_project_is_shown_by_its_script(
    store, client, monkeypatch
):
    shown = _first_context(store, client, monkeypatch, False)

    assert "SCRIPT-MARK" in shown and "a tree of members" not in shown


@measures
def test_with_the_node_tools_on_a_nested_project_is_shown_by_its_outline(
    store, client, monkeypatch
):
    shown = _first_context(store, client, monkeypatch, True)

    assert "a tree of members" in shown and "SCRIPT-MARK" not in shown
    assert "plate" in shown and "jaw" in shown


@measures
def test_a_measurement_the_store_refuses_is_a_failed_build_not_a_server_error(
    store, client, monkeypatch
):
    pid = client.post("/projects", json={"name": "fixture"}, headers=A).json()["id"]
    scoped = ScopedStore(store, Principal("user-a"))
    tree = MembersNode(None, (Member("jaw", LeafNode(None, _JAW, {"w": 4.0})),))

    def refused(self, key):
        raise SolidRefused(f"the entry stored under {key} is damaged")

    monkeypatch.setattr(SolidStore, "measured", refused)
    before = _rows(store, "script_versions")

    with pytest.raises(node_edits.BuildFailed, match="is damaged"):
        asyncio.run(
            node_edits.write_tree(
                scoped,
                pid,
                tree,
                parent=None,
                prompt="a jaw",
                built_as_assembly=False,
                envelopes={(0,): (4.0, 2.0, 6.0)},
            )
        )

    assert _rows(store, "script_versions") == before


@measures
def test_a_tree_changed_in_its_steps_alone_keeps_its_parents_script(store, client):
    _pid, vid = asyncio.run(_planted(store, _tree(), code=BOX, parameters={"w": 3.0}))
    scoped = ScopedStore(store, Principal("user-a"))

    async def write_steps():
        parent, was = await node_edits.read_tree(scoped, vid)
        made = with_steps(was, "", (Step("Put the axle on the body", (1, 0)),))
        return await node_edits.write_tree(
            scoped,
            parent.project_id,
            made,
            parent=parent,
            was=was,
            prompt=parent.prompt,
            built_as_assembly=False,
        )

    changed = asyncio.run(write_steps())

    written = changed.version
    assert (written.code, written.parameters, written.from_tree) == (BOX, {"w": 3.0}, False)
    assert asyncio.run(store.version_tree(written.id)).steps == (
        Step("Put the axle on the body", (1, 0)),
    )


@measures
def test_a_node_edits_script_is_written_off_the_event_loop(hosted, monkeypatch):
    client, _store, (_pid, vid) = hosted
    on_loop = []
    real = node_edits.flatten_closure

    def watched(items, root, parts=None, **told):
        try:
            asyncio.get_running_loop()
            on_loop.append(True)
        except RuntimeError:
            on_loop.append(False)
        return real(items, root, parts, **told)

    monkeypatch.setattr(node_edits, "flatten_closure", watched)

    moved = client.patch(
        f"/versions/{vid}/nodes/axle", json={"at": [20, 0, 0, 0, 0, 0, 1]}, headers=A
    )

    assert moved.status_code == 200, moved.text
    assert on_loop == [False]


def test_the_readings_of_two_accounts_node_edits_take_their_turns_by_account(
    store, client, monkeypatch
):
    """A member's recipe gated and a changed tree's script written are read in
    the request lane, where one account's readings are one place to
    another's: each is asked for as its caller's, or the lane serves them as
    they came and one account's edits stand ahead of everybody's."""
    from cadless.catalog import confined  # noqa: PLC0415

    _pa, mine = asyncio.run(_planted(store, _tree()))
    _pb, theirs = asyncio.run(_planted(store, _tree(), owner="user-b"))
    owners = []
    real = confined._ONE_AT_A_TIME.take

    def watched(kind, wait, owner=None):
        owners.append((kind, owner))
        return real(kind, wait, owner)

    monkeypatch.setattr(confined._ONE_AT_A_TIME, "take", watched)

    for vid, who in ((mine, A), (theirs, B)):
        added = client.post(
            f"/versions/{vid}/nodes/members", json={"name": "x", "recipe": ROD}, headers=who
        )
        assert added.status_code == 200, added.text

    asked = [owner for kind, owner in owners if kind == confined.REQUEST]
    # For each account: the recipe gated, then the tree's script written, and
    # before the first script of the process the runtime's names, read once.
    mine, theirs = asked.count("user-a"), asked.count("user-b")
    assert asked == ["user-a"] * mine + ["user-b"] * theirs
    assert mine in (2, 3) and theirs == 2


def test_a_tree_placing_one_solid_of_a_recipe_that_builds_several_keeps_its_parents_script():
    # Not stubbed: such a solid builds only with the rest of its recipe, so no
    # one script holds a tree placing it, and the flattener says so itself.
    parent = SimpleNamespace(code=BOX, parameters={"w": 3.0}, from_tree=False)
    made = MembersNode(
        None,
        (
            Member("body", LeafNode(None, BOX, {"w": 2.0})),
            Member("half", LeafNode("b" * 64, BOX, {"w": 2.0}, part=1), tuple(AWAY)),
        ),
    )

    assert node_edits._script_of(parent, made, None) == (BOX, {"w": 3.0}, True)


# --- what a member's recipe and a tree's script cost ------------------------------------


@measures
def test_a_member_for_a_version_that_is_not_there_is_refused_before_its_recipe_is_gated(
    client, monkeypatch
):
    """What costs nothing is refused first: gating a recipe at the cap is seconds
    of work, which a caller naming no version of its own is owed none of."""
    monkeypatch.setattr(
        node_edits, "gated", lambda recipe: pytest.fail("gated a recipe for no version")
    )

    added = client.post(
        "/versions/987654/nodes/members", json={"name": "x", "recipe": BOX}, headers=A
    )

    assert added.status_code == 404


@measures
def test_a_member_s_recipe_is_gated_off_the_event_loop(hosted, monkeypatch):
    client, _store, (_pid, vid) = hosted
    on_loop = []
    real = node_edits.gated

    def watched(recipe, **told):
        try:
            asyncio.get_running_loop()
            on_loop.append(True)
        except RuntimeError:
            on_loop.append(False)
        return real(recipe, **told)

    monkeypatch.setattr(node_edits, "gated", watched)

    added = client.post(
        f"/versions/{vid}/nodes/members", json={"name": "x", "recipe": ROD}, headers=A
    )

    assert added.status_code == 200, added.text
    assert on_loop == [False]


@measures
def test_a_change_whose_script_could_not_be_rewritten_says_so_and_why(hosted, monkeypatch):
    """The change is built and kept either way; what the answer adds is that the
    version's script does not hold it, so a re-run or a parameter edit of that
    version is refused, and the reason, which was only logged."""
    client, _store, (_pid, vid) = hosted

    def refused(items, root, parts=None, **told):
        raise FlattenRefused("it took more than 60 seconds to read its recipes")

    monkeypatch.setattr(node_edits, "flatten_closure", refused)

    moved = client.patch(
        f"/versions/{vid}/nodes/axle", json={"at": [20, 0, 0, 0, 0, 0, 1]}, headers=A
    )

    assert moved.status_code == 200, moved.text
    assert moved.json()["version"]["from_tree"] is True
    assert "took more than 60 seconds" in moved.json()["script_kept"]


@measures
def test_a_change_whose_script_was_rewritten_says_nothing_was_kept(hosted):
    client, _store, (_pid, vid) = hosted

    moved = client.patch(
        f"/versions/{vid}/nodes/axle", json={"at": [20, 0, 0, 0, 0, 0, 1]}, headers=A
    )

    assert moved.status_code == 200, moved.text
    assert moved.json()["version"]["from_tree"] is False
    assert moved.json()["script_kept"] is None


@measures
def test_the_places_for_changes_and_the_wait_for_one_are_the_ones_decided():
    """Policy lock: two changes at once, and five seconds' wait for a place. Each
    change may have a kit's script written again, a minute of one processor: more
    places let that many changes queue on the one reading there is at a time,
    each holding a request; a longer wait holds a refused caller for as long."""
    assert (node_edits.MOST_EDITS_AT_ONCE, node_edits.EDIT_WAIT_SECS) == (2, 5.0)


def test_no_more_changes_run_at_once_than_there_are_places_whoever_asks(hosted, monkeypatch):
    """Each change may have a whole kit's script written again, a minute of reading:
    past the places there are, a change is told to ask again, and nothing of it
    is read or built."""
    client, _store, (_pid, vid) = hosted
    monkeypatch.setattr(node_edits, "MOST_EDITS_AT_ONCE", 1)
    monkeypatch.setattr(node_edits, "EDIT_WAIT_SECS", 0.2)
    writing, go_on = threading.Event(), threading.Event()
    real = node_edits.flatten_closure

    def held(items, root, parts=None, **told):
        writing.set()
        assert go_on.wait(60)
        return real(items, root, parts, **told)

    monkeypatch.setattr(node_edits, "flatten_closure", held)
    answers = []
    first = threading.Thread(
        target=lambda: answers.append(
            client.patch(
                f"/versions/{vid}/nodes/axle", json={"at": [20, 0, 0, 0, 0, 0, 1]}, headers=A
            )
        )
    )
    first.start()
    try:
        assert writing.wait(60)
        second = client.patch(
            f"/versions/{vid}/nodes/axle", json={"at": [30, 0, 0, 0, 0, 0, 1]}, headers=A
        )
    finally:
        go_on.set()
        first.join(120)

    assert second.status_code == 503, second.text
    assert second.headers["Retry-After"] == "1"
    assert answers[0].status_code == 200, answers[0].text
    after = client.patch(
        f"/versions/{vid}/nodes/axle", json={"at": [30, 0, 0, 0, 0, 0, 1]}, headers=A
    )
    assert after.status_code == 200, after.text


def test_a_chat_turn_s_tree_takes_one_of_the_places_a_change_by_route_takes(monkeypatch):
    """A turn's tree is built and has its script written as a change by route is:
    with no place free it is told the machine is busy, and nothing is built."""
    from backend.routers import chat

    monkeypatch.setattr(node_edits, "MOST_EDITS_AT_ONCE", 0)
    monkeypatch.setattr(node_edits, "EDIT_WAIT_SECS", 0.05)

    async def never(*args, **kwargs):
        raise AssertionError("wrote a tree with no place to write it in")

    monkeypatch.setattr(node_edits, "write_tree", never)

    class NoProject:
        principal = Principal("user-a")

        async def get_project(self, project_id):
            return None

    nodes = chat._TurnNodes(
        lambda work, **kwargs: asyncio.run(work), NoProject(), 1, "a kit", built_as_assembly=False
    )

    answer, version = nodes.write(LeafNode(None, BOX, {"w": 3.0}), None)

    assert version is None
    assert answer == {
        "ok": False,
        "error": "This machine is already making as many changes as it will at once.",
    }


def _versions(store) -> int:
    return _rows(store, "script_versions")


_CHANGES = {
    "a move": lambda client, vid: client.patch(
        f"/versions/{vid}/nodes/axle", json={"at": [20, 0, 0, 0, 0, 0, 1]}, headers=A
    ),
    "a member added": lambda client, vid: client.post(
        f"/versions/{vid}/nodes/members",
        json={"name": "spare", "copy_of": "axle/hub", "at": [0, 0, 5, 0, 0, 0, 1]},
        headers=A,
    ),
    "a member removed": lambda client, vid: client.delete(f"/versions/{vid}/nodes/body", headers=A),
}


@measures
@pytest.mark.parametrize("change", sorted(_CHANGES))
def test_a_change_made_while_the_machine_is_busy_reading_is_not_written(
    hosted, monkeypatch, change
):
    """Its script could not be written for want of a turn, which says nothing of
    the tree: a version written all the same would be marked as one no script
    holds, and refuse every re-run and parameter edit after. It is answered as
    busy, to be asked again, and the version stays as it was."""
    from cadless.catalog import confined

    client, store, (pid, vid) = hosted
    versions = _versions(store)
    monkeypatch.setattr(confined, "MOST_WAIT_IN_A_REQUEST", 0.05)

    with confined._ONE_AT_A_TIME:
        answer = _CHANGES[change](client, vid)

    assert answer.status_code == 503, answer.text
    assert answer.headers["Retry-After"] == "5"
    assert "busy reading other code" in answer.json()["detail"]
    assert "nothing was written" in answer.json()["detail"]
    assert _versions(store) == versions
    assert asyncio.run(store.get_project(pid)).current_version_id == vid
    # And with the turn free the same change is written, its script with it.
    done = _CHANGES[change](client, vid)
    assert done.status_code == 200, done.text
    assert done.json()["version"]["from_tree"] is False
    assert done.json()["script_kept"] is None


@measures
def test_a_change_whose_script_s_reading_fails_is_not_written(hosted, monkeypatch):
    """The process that reads the runtime's names failed: this machine's doing, and
    not a tree no script can hold."""
    from cadless.catalog import confined

    client, store, (pid, vid) = hosted
    versions = _versions(store)
    asked = []

    def failing(request, wall, wait):
        asked.append(request["task"])
        raise confined._unreadable("the names child ended with 1")

    monkeypatch.setattr(confined, "_names", None)
    monkeypatch.setattr(confined, "_names_failed", None)
    monkeypatch.setattr(confined, "_run", failing)

    answer = _CHANGES["a move"](client, vid)

    assert asked == ["names"]
    assert answer.status_code == 503, answer.text
    assert "could not be written on this machine" in answer.json()["detail"]
    assert "nothing was written" in answer.json()["detail"]
    assert _versions(store) == versions
    assert asyncio.run(store.get_project(pid)).current_version_id == vid


@measures
def test_a_chat_turn_s_tree_is_not_written_while_the_machine_is_busy_reading(hosted, monkeypatch):
    from backend.routers import chat
    from cadless.catalog import confined
    from cadless.node_tree import without_member

    _client, store, (pid, vid) = hosted
    scoped = ScopedStore(store, Principal("user-a"))
    _version, tree = asyncio.run(node_edits.read_tree(scoped, vid))
    versions = _versions(store)
    monkeypatch.setattr(confined, "MOST_WAIT_IN_A_REQUEST", 0.05)
    nodes = chat._TurnNodes(
        lambda work, **kwargs: asyncio.run(work), scoped, pid, "a cart", built_as_assembly=False
    )

    with confined._ONE_AT_A_TIME:
        answer, written = nodes.write(without_member(tree, "body"), None)

    assert written is None
    assert answer["ok"] is False
    assert "busy reading other code" in answer["error"] and "nothing was written" in answer["error"]
    assert _versions(store) == versions
    assert asyncio.run(store.get_project(pid)).current_version_id == vid


def test_a_chat_turn_is_told_why_its_tree_s_script_was_kept(monkeypatch):
    """The turn is what tells its user: a tree written with a script that does not
    hold it says why to the model that asked for it."""
    from backend.routers import chat

    leaf = LeafNode(None, BOX, {"w": 3.0})
    kept = "the recipe of 'p0' binds 'abs', which the runtime provides"

    async def written(*args, **kwargs):
        return node_edits.Changed(
            SimpleNamespace(id=9, root_key="k"), leaf, [], None, script_kept=kept
        )

    monkeypatch.setattr(node_edits, "write_tree", written)

    class NoProject:
        principal = Principal("user-a")

        async def get_project(self, project_id):
            return None

    nodes = chat._TurnNodes(
        lambda work, **kwargs: asyncio.run(work), NoProject(), 1, "a kit", built_as_assembly=False
    )

    answer, tree = nodes.write(leaf, None)

    assert tree is leaf
    assert answer == {
        "ok": True,
        "version_id": 9,
        "root_key": "k",
        "assembly_findings": None,
        "script_kept": kept,
    }


@measures
def test_a_member_s_recipe_is_not_gated_while_the_machine_is_busy_reading(hosted, monkeypatch):
    """The request holds a connection open, so it waits a short while for the one
    reading at a time and is then told to ask again, with nothing built."""
    from cadless.catalog import confined

    client, store, (_pid, vid) = hosted
    counts = _counts(store)
    _never_built(monkeypatch)
    monkeypatch.setattr(confined, "MOST_WAIT_IN_A_REQUEST", 0.05)

    with confined._ONE_AT_A_TIME:
        added = client.post(
            f"/versions/{vid}/nodes/members", json={"name": "x", "recipe": ROD}, headers=A
        )

    assert added.status_code == 503, added.text
    assert added.headers["Retry-After"] == "5"
    assert "busy reading other code" in added.json()["detail"]
    assert _counts(store) == counts


# --- a change that outlasts its request goes on as a job ---------------------------------


def _held_writes(monkeypatch, *, fails: Exception | None = None):
    """Every tree's writing held until ``go_on`` is set, then made, or failed with ``fails``.

    The wait for a change is a fifth of a second, so a held one is answered as a job.
    """
    from backend import node_jobs

    monkeypatch.setattr(node_jobs, "ANSWER_WITHIN_SECS", 0.2)
    started, go_on = threading.Event(), threading.Event()
    real = node_edits.write_tree

    async def held(*args, **kwargs):
        started.set()
        await _released(go_on)
        if fails is not None:
            raise fails
        return await real(*args, **kwargs)

    monkeypatch.setattr(node_edits, "write_tree", held)
    return started, go_on


async def _released(go_on: threading.Event) -> None:
    """Wait until ``go_on`` is set, off the loop's way; a hold nothing lets go of
    fails its change rather than stalling the run."""
    give_up = time.monotonic() + 60
    while not go_on.is_set():
        assert time.monotonic() < give_up, "nothing let go of a change a test held"
        await asyncio.sleep(0.01)


def _waited_for(monkeypatch) -> None:
    """Every change from here on is waited for, however long it takes."""
    from backend import node_jobs

    monkeypatch.setattr(node_jobs, "ANSWER_WITHIN_SECS", 600.0)


def _job(client, started, headers=A) -> dict:
    assert started.status_code == 202, started.text
    read = client.get(f"/versions/jobs/{started.json()['id']}", headers=headers)
    assert read.status_code == 200, read.text
    return read.json()


def _settled(client, started, headers=A) -> dict:
    give_up = time.monotonic() + 120
    while (job := _job(client, started, headers))["state"] == "pending":
        assert time.monotonic() < give_up, "the change's job never settled"
        time.sleep(0.02)
    return job


_ROUTES = {
    **_CHANGES,
    "a leaf's params": lambda client, vid: client.post(
        f"/versions/{vid}/nodes/axle/wheel/reparametrize", json={"params": {"l": 6.0}}, headers=A
    ),
    "a seam": lambda client, vid: client.post(
        f"/versions/{vid}/nodes/plate/split", json=_SEAM, headers=A
    ),
    "a re-run": lambda client, vid: client.post(f"/versions/{vid}/rerun", headers=A),
}


@pytest.mark.parametrize("route", sorted(_ROUTES))
def test_a_change_that_outlasts_the_wait_is_answered_as_a_job_that_ends_in_the_same_body(
    hosted, monkeypatch, route
):
    """A proxy gives up on a request held for a minute, and its sender is told the
    change failed while the server goes on to write it. Past the wait the answer
    is the job, and the job's the body the route gives."""
    client, store, (_pid, vid) = hosted
    if route == "a seam":
        # A plate long enough to be cut: the cart's leaves are too small to join.
        plate = MembersNode(None, (Member("plate", LeafNode(None, _plate(300.0), {"w": 300.0})),))
        _pid, vid = asyncio.run(_planted(store, plate))
    versions = _versions(store)
    _begun, go_on = _held_writes(monkeypatch)

    started = _ROUTES[route](client, vid)
    try:
        pending = _job(client, started)
        assert started.json() == {"id": pending["id"], "state": "pending"}
        assert started.headers["Cache-Control"] == "no-store"
        assert pending["state"] == "pending" and _versions(store) == versions
    finally:
        go_on.set()
    job = _settled(client, started)

    assert job["state"] == "done", job
    # Asked again of the version it wrote, and waited for: the route's own body.
    written = job["result"]["version"]["id"]
    _waited_for(monkeypatch)
    quick = _ROUTES[route](client, vid if route != "a re-run" else written)
    assert quick.status_code == 200, quick.text
    assert sorted(job["result"]) == sorted(quick.json())
    assert job["result"]["version"] == client.get(f"/versions/{written}", headers=A).json()
    assert job["result"]["version"]["parent_version_id"] == vid


@pytest.mark.parametrize(
    ("failure", "status", "retry_after"),
    [
        (node_edits.BuildFailed("the build ran out of time"), 422, None),
        (node_edits.NodeBusy("This machine is busy reading other code."), 503, 5),
    ],
)
def test_a_job_s_change_that_fails_is_refused_with_the_status_and_sentence_its_route_gives(
    hosted, monkeypatch, failure, status, retry_after
):
    client, store, (_pid, vid) = hosted
    versions = _versions(store)
    _begun, go_on = _held_writes(monkeypatch, fails=failure)

    started = _CHANGES["a move"](client, vid)
    assert started.status_code == 202, started.text
    go_on.set()
    job = _settled(client, started)
    # The same failure met within the wait is the route's own answer.
    _waited_for(monkeypatch)
    quick = _CHANGES["a move"](client, vid)

    assert (quick.status_code, quick.json()["detail"]) == (status, str(failure))
    assert (job["state"], job["status"], job["detail"]) == ("refused", status, str(failure))
    assert job.get("retry_after") == retry_after
    assert quick.headers.get("Retry-After") == (None if retry_after is None else str(retry_after))
    assert _versions(store) == versions


def test_a_change_answered_as_a_job_keeps_its_place_until_it_ends(hosted, monkeypatch):
    """The 202 is not the end of the change: a place given back with it would let
    every caller start another kit's script while the first is still being written."""
    client, _store, (_pid, vid) = hosted
    monkeypatch.setattr(node_edits, "MOST_EDITS_AT_ONCE", 1)
    monkeypatch.setattr(node_edits, "EDIT_WAIT_SECS", 0.1)
    _begun, go_on = _held_writes(monkeypatch)

    started = _CHANGES["a move"](client, vid)
    try:
        assert started.status_code == 202, started.text
        second = _CHANGES["a member removed"](client, vid)
    finally:
        go_on.set()

    assert second.status_code == 503, second.text
    assert second.headers["Retry-After"] == "1"
    assert _settled(client, started)["state"] == "done"
    _waited_for(monkeypatch)
    assert _CHANGES["a member removed"](client, vid).status_code == 200


def test_a_re_run_of_a_tree_takes_one_of_the_places_a_change_takes(hosted, monkeypatch):
    """A re-run builds and writes a tree as a node edit does: past the places there
    are it is told to ask again, where it used to run however many were running."""
    client, store, (_pid, vid) = hosted
    _b_pid, b_vid = asyncio.run(_planted(store, _tree(), owner="user-b"))
    _c_pid, c_vid = asyncio.run(_planted(store, _tree(), owner="user-c"))
    monkeypatch.setattr(node_edits, "EDIT_WAIT_SECS", 0.1)
    versions = _versions(store)
    _begun, go_on = _held_writes(monkeypatch)

    running = [
        client.post(f"/versions/{vid}/rerun", headers=A),
        client.post(f"/versions/{b_vid}/rerun", headers=B),
    ]
    try:
        assert [r.status_code for r in running] == [202, 202]
        third = client.post(f"/versions/{c_vid}/rerun", headers={HEADER: "user-c"})
        edit = client.patch(
            f"/versions/{c_vid}/nodes/axle",
            json={"at": [20, 0, 0, 0, 0, 0, 1]},
            headers={HEADER: "user-c"},
        )
    finally:
        go_on.set()

    for refused in (third, edit):
        assert refused.status_code == 503, refused.text
        assert refused.headers["Retry-After"] == "1"
    assert [_settled(client, r, h)["state"] for r, h in zip(running, (A, B), strict=True)] == [
        "done",
        "done",
    ]
    assert _versions(store) == versions + 2


def test_one_caller_s_slow_changes_leave_a_place_for_another_caller(hosted, monkeypatch):
    """A kit's change holds its place for minutes. One caller's changes held every
    place, and every other caller was refused for as long: now one of a
    caller's runs and its next waits, re-run or edit, while another caller's
    takes the place left."""
    client, store, (_pid, vid) = hosted
    _b_pid, b_vid = asyncio.run(_planted(store, _tree(), owner="user-b"))
    monkeypatch.setattr(node_edits, "EDIT_WAIT_SECS", 0.1)
    _begun, go_on = _held_writes(monkeypatch)
    move = {"at": [20, 0, 0, 0, 0, 0, 1]}

    first = client.post(f"/versions/{vid}/rerun", headers=A)
    try:
        assert first.status_code == 202, first.text
        own = [client.post(f"/versions/{vid}/rerun", headers=A), _CHANGES["a move"](client, vid)]
        assert node_edits._holding == 1
        other = client.patch(f"/versions/{b_vid}/nodes/axle", json=move, headers=B)
    finally:
        go_on.set()

    assert [r.status_code for r in own] == [503, 503]
    # Told that it is its own change it waits on: the machine has a place free.
    assert [r.json()["detail"] for r in own] == [node_edits._OWN_BUSY] * 2
    assert "of yours" in node_edits._OWN_BUSY
    assert other.status_code == 202, other.text
    assert _settled(client, other, B)["state"] == "done"
    assert _settled(client, first)["state"] == "done"


def _places(monkeypatch, *, hosted: bool, most: int = 2, wait: float = 30.0):
    monkeypatch.setattr(node_edits, "has_principal_resolver", lambda: hosted)
    monkeypatch.setattr(node_edits, "MOST_EDITS_AT_ONCE", most)
    monkeypatch.setattr(node_edits, "EDIT_WAIT_SECS", wait)


async def _holder(owner: str, took: list, let_go: asyncio.Event, **kwargs) -> None:
    async with node_edits.edit_place(owner, **kwargs):
        took.append(owner)
        await let_go.wait()


def test_a_build_that_tells_no_callers_apart_gives_its_one_caller_every_place(monkeypatch):
    """Its one principal is everybody: a place kept back from it would be kept
    back from the only caller there is."""
    _places(monkeypatch, hosted=False)

    async def scenario():
        took, let_go = [], asyncio.Event()
        both = [asyncio.create_task(_holder("local", took, let_go)) for _ in range(2)]
        await asyncio.sleep(0.05)
        held = (list(took), node_edits._holding)
        let_go.set()
        await asyncio.gather(*both)
        return held

    assert asyncio.run(scenario()) == (["local", "local"], 2)
    assert node_edits.most_places_of_one_caller() == 2
    _places(monkeypatch, hosted=True)
    assert node_edits.most_places_of_one_caller() == 1
    assert (node_edits._holding, node_edits._held_by, node_edits._waiting) == (0, {}, [])


def test_a_place_goes_to_whoever_has_waited_longest_the_moment_it_is_free(monkeypatch):
    """Looked for every 50 ms, a place went to whichever change looked first, and
    one could wait its whole five seconds while later ones took each place."""
    _places(monkeypatch, hosted=True, most=1)

    async def scenario():
        took, first_go, rest_go = [], asyncio.Event(), asyncio.Event()
        holding = asyncio.create_task(_holder("a", took, first_go))
        await asyncio.sleep(0.01)
        waiting = []
        for owner in ("b", "c", "d"):
            waiting.append(asyncio.create_task(_holder(owner, took, rest_go)))
            await asyncio.sleep(0.01)
        first_go.set()
        await holding
        # No further wait than the loop's next turns: nobody polls for it.
        for _ in range(3):
            await asyncio.sleep(0)
        order = [list(took)]
        rest_go.set()
        await asyncio.gather(*waiting)
        order.append(list(took))
        return order

    assert asyncio.run(scenario()) == [["a", "b"], ["a", "b", "c", "d"]]
    assert (node_edits._holding, node_edits._held_by, node_edits._waiting) == (0, {}, [])


def test_a_caller_at_its_bound_waits_while_a_later_caller_takes_the_free_place(monkeypatch):
    _places(monkeypatch, hosted=True, most=2)

    async def scenario():
        took, let_go = [], asyncio.Event()
        tasks = [asyncio.create_task(_holder("a", took, let_go))]
        await asyncio.sleep(0.01)
        tasks.append(asyncio.create_task(_holder("a", took, let_go)))
        await asyncio.sleep(0.01)
        tasks.append(asyncio.create_task(_holder("b", took, let_go)))
        await asyncio.sleep(0.01)
        while_held = (list(took), node_edits._holding, len(node_edits._waiting))
        let_go.set()
        await asyncio.gather(*tasks)
        return while_held, took

    assert asyncio.run(scenario()) == ((["a", "b"], 2, 1), ["a", "b", "a"])
    assert (node_edits._holding, node_edits._held_by, node_edits._waiting) == (0, {}, [])


def test_a_change_that_stops_waiting_for_a_place_leaves_none_taken(monkeypatch):
    """Refused at the end of its wait, cancelled while it waits, or told the
    machine is stopping: each leaves the queue, and a place handed to it as it
    left goes back."""
    _places(monkeypatch, hosted=True, most=1, wait=0.1)

    async def scenario():
        took, let_go, closing = [], asyncio.Event(), asyncio.Event()
        holding = asyncio.create_task(_holder("a", took, let_go))
        await asyncio.sleep(0.01)
        with pytest.raises(node_edits.NodeBusy, match="as many changes as it will"):
            await _holder("b", took, let_go)
        monkeypatch.setattr(node_edits, "EDIT_WAIT_SECS", 30.0)
        gone = asyncio.create_task(_holder("c", took, let_go))
        stopped = asyncio.create_task(_holder("d", took, let_go, closing=closing))
        await asyncio.sleep(0.01)
        gone.cancel()
        closing.set()
        began = time.monotonic()
        ended = await asyncio.gather(gone, stopped, return_exceptions=True)
        # Woken by the stop, not at the end of its wait for a place.
        assert time.monotonic() - began < 10
        queued = len(node_edits._waiting)
        let_go.set()
        await holding
        return took, ended, queued

    took, (gone, stopped), queued = asyncio.run(scenario())
    assert took == ["a"] and queued == 0
    assert isinstance(gone, asyncio.CancelledError)
    assert isinstance(stopped, node_edits.NodeBusy) and "is stopping" in str(stopped)
    assert (node_edits._holding, node_edits._held_by, node_edits._waiting) == (0, {}, [])


def test_a_change_s_sender_going_away_does_not_stop_the_change():
    """A request is cancelled where its sender has gone. The change is its job's,
    so it goes on to its end, and its answer is there for whoever comes back."""
    from backend import node_jobs

    app = SimpleNamespace(state=SimpleNamespace())
    request = SimpleNamespace(app=app)
    store = SimpleNamespace(principal=Principal("user-a"))

    async def scenario():
        begun, go_on, ended = asyncio.Event(), asyncio.Event(), []

        async def change():
            begun.set()
            await go_on.wait()
            ended.append("made")
            return answer

        asking = asyncio.create_task(node_jobs.answered_or_job(request, store, change, "change"))
        await begun.wait()
        asking.cancel()
        await asyncio.gather(asking, return_exceptions=True)
        assert asking.cancelled() and ended == []
        go_on.set()
        await node_jobs.node_jobs(app).close()
        return ended

    answer = node_edits.Changed(SimpleNamespace(id=1, root_key="k"), LeafNode(None, BOX, {}), [])

    assert asyncio.run(scenario()) == ["made"]
    assert node_edits._holding == 0


def test_one_caller_s_running_changes_are_bounded_and_so_are_everybody_s(hosted, monkeypatch):
    """Each running change is a task and, settled, an answer held: a caller at its
    bound is told to ask again without a place being waited for, and so is
    anyone once the machine holds as many as it will."""
    from backend import node_jobs

    client, store, (_pid, vid) = hosted
    _b_pid, b_vid = asyncio.run(_planted(store, _tree(), owner="user-b"))
    monkeypatch.setattr(node_jobs, "most_jobs_of_one_caller", lambda: 1)
    monkeypatch.setattr(node_jobs, "MOST_NODE_JOBS", 2)
    monkeypatch.setattr(node_edits, "MOST_EDITS_AT_ONCE", 8)
    _begun, go_on = _held_writes(monkeypatch)
    move = {"at": [20, 0, 0, 0, 0, 0, 1]}

    first = _CHANGES["a move"](client, vid)
    try:
        assert first.status_code == 202, first.text
        own_second = _CHANGES["a member removed"](client, vid)
        other = client.patch(f"/versions/{b_vid}/nodes/axle", json=move, headers=B)
        assert other.status_code == 202, other.text
        third_caller = client.patch(f"/versions/{vid}/nodes/axle", json=move, headers={HEADER: "c"})
    finally:
        go_on.set()

    for refused in (own_second, third_caller):
        assert refused.status_code == 503, refused.text
        assert refused.headers["Retry-After"] == "5"
    # Each is told what is in its way: its own changes, or the machine's.
    assert "changes of yours" in own_second.json()["detail"]
    assert third_caller.json()["detail"].startswith("This machine is already making")
    # Read by the caller that started it, and by nobody else.
    assert client.get(f"/versions/jobs/{first.json()['id']}", headers=B).status_code == 404
    assert _settled(client, first)["state"] == "done"
    assert _settled(client, other, B)["state"] == "done"


def test_a_turn_writes_no_second_tree_until_the_one_still_being_written_has_ended(monkeypatch):
    """A write that outlasts the turn's wait goes on, as a change by route does as
    its job. A second written beside it would build on the version the first is
    about to replace; once the first has ended the turn writes over what it left."""
    from backend.routers import chat

    go_on, calls, at_once = threading.Event(), [], []
    running = 0

    async def written(store, project_id, tree, **kwargs):
        nonlocal running
        running += 1
        at_once.append(running)
        calls.append(tree)
        if len(calls) == 1:
            await _released(go_on)
        running -= 1
        return node_edits.Changed(SimpleNamespace(id=len(calls), root_key="k"), tree, [])

    monkeypatch.setattr(node_edits, "write_tree", written)

    class NoProject:
        principal = Principal("user-a")

        async def get_project(self, project_id):
            return None

    loop = asyncio.new_event_loop()
    serving = threading.Thread(target=loop.run_forever, daemon=True)
    serving.start()
    handed = []

    def bridge(work, *, keeps_version=False, timeout=None):
        handed.append(asyncio.run_coroutine_threadsafe(work, loop))
        return handed[-1].result(timeout=0.2 if len(handed) == 1 else 60)

    nodes = chat._TurnNodes(bridge, NoProject(), 1, "a kit", built_as_assembly=False)
    first, second = LeafNode(None, BOX, {"w": 3.0}), LeafNode(None, BOX, {"w": 4.0})
    try:
        said, _ = nodes.write(first, None)
        while_running, _ = nodes.write(second, None)
        assert said["pending"] and while_running["pending"] and calls == [first]
        go_on.set()
        assert handed[0].result(timeout=60) == 1
        after, tree = nodes.write(second, None)
    finally:
        go_on.set()
        loop.call_soon_threadsafe(loop.stop)
        serving.join(60)

    assert after["ok"] is True and after["version_id"] == 2 and tree is second
    assert calls == [first, second] and at_once == [1, 1]


def test_the_wait_for_a_change_and_the_bounds_on_its_jobs_are_the_ones_decided(monkeypatch):
    """Policy lock: a change is waited for twenty seconds before its request
    answers with a job, well under the minute a proxy holds a request even
    were a place waited for besides; a longer wait is cut by the edge,
    and the sender told a change failed that goes on to be written. Sixteen
    changes may run as jobs at once, and one caller as many as it may have in a
    place and one more waiting for one: more would be tasks that can only wait
    to be refused. Sixty-four are held. A stopping app waits four seconds for
    those running, which with the second its requests and the four its chat
    turns are given fits the ten a container is commonly given to stop; and a
    change is given no longer than its clocks add up to."""
    from backend import node_jobs
    from cadless.config import settings

    # The wait every other test is given is taken back: this one reads the real one.
    monkeypatch.undo()

    assert node_jobs.ANSWER_WITHIN_SECS == 20.0
    assert node_jobs.ANSWER_WITHIN_SECS + node_edits.EDIT_WAIT_SECS < 60
    assert (
        node_jobs.MOST_NODE_JOBS,
        node_jobs.MOST_NODE_JOBS_HELD,
        node_jobs.NODE_JOB_KEEP_SECS,
        node_jobs.CLOSE_WAIT_SECS,
    ) == (16, 64, 1800.0, 4.0)
    monkeypatch.setattr(node_edits, "has_principal_resolver", lambda: True)
    assert node_edits.most_places_of_one_caller() == 1
    monkeypatch.setattr(node_jobs, "has_principal_resolver", lambda: True)
    assert node_jobs.most_jobs_of_one_caller() == 2
    monkeypatch.setattr(node_edits, "has_principal_resolver", lambda: False)
    monkeypatch.setattr(node_jobs, "has_principal_resolver", lambda: False)
    assert (node_edits.most_places_of_one_caller(), node_jobs.most_jobs_of_one_caller()) == (2, 16)
    # 5 s for a place, 30 s to build and 30 to store, 10 s for a turn at the
    # script and 450 s by the wall to write it, and two minutes over.
    assert settings.exec_timeout_secs == 30.0
    assert node_edits.most_change_secs() == 5.0 + 60.0 + 10.0 + 450.0 + 120.0


def test_a_change_answered_by_its_request_leaves_no_job_and_a_job_holds_no_body(
    hosted, monkeypatch
):
    """Every change is a job from its start, so each one answered by its request
    left its whole answer -- a version, its script, its parts, its tree -- held
    for half an hour for nobody. And a job's answer is made when it is read."""
    client, store, (_pid, vid) = hosted
    jobs = client.app.state

    assert _CHANGES["a move"](client, vid).status_code == 200
    assert jobs.node_jobs._jobs == {}

    _begun, go_on = _held_writes(monkeypatch)
    started = _CHANGES["a move"](client, vid)
    go_on.set()
    done = _settled(client, started)
    [held] = jobs.node_jobs._jobs.values()

    assert sorted(held.result) == [
        "answer",
        "assembly_findings",
        "script_kept",
        "solids",
        "version_id",
    ]
    assert held.result["version_id"] == done["result"]["version"]["id"]
    assert len(json.dumps(held.result)) < len(json.dumps(done["result"])) / 2


def test_a_job_s_answer_is_made_from_what_its_reader_may_read_when_it_is_read(hosted, monkeypatch):
    """The body is not kept: it is the version as the store gives it to whoever
    reads the job, so a version gone since is the 404 its own route gives."""
    client, store, (pid, vid) = hosted
    _begun, go_on = _held_writes(monkeypatch)
    started = _CHANGES["a move"](client, vid)
    go_on.set()
    done = _settled(client, started)
    assert done["state"] == "done"

    assert client.delete(f"/projects/{pid}", headers=A).status_code in (200, 204)
    gone = client.get(f"/versions/jobs/{started.json()['id']}", headers=A)

    assert gone.status_code == 404, gone.text
    assert gone.json()["detail"] == client.get(f"/versions/{vid}/nodes", headers=A).json()["detail"]


def test_a_change_past_every_clock_it_runs_on_is_stopped_and_gives_its_place_back(
    hosted, monkeypatch
):
    """Nothing bounded a change as a whole: one whose clocks failed held its place
    for good. It is stopped at their sum, and says what is true of it."""
    from backend import node_jobs

    client, store, (_pid, vid) = hosted
    monkeypatch.setattr(node_edits, "most_change_secs", lambda config=None: 0.5)
    versions = _versions(store)
    _begun, go_on = _held_writes(monkeypatch)

    started = _CHANGES["a move"](client, vid)
    try:
        job = _settled(client, started)
    finally:
        go_on.set()

    assert (job["state"], job["status"], job["detail"]) == ("refused", 504, node_jobs.TOOK_TOO_LONG)
    assert "Nothing was written" in node_jobs.TOOK_TOO_LONG
    assert node_edits._holding == 0 and _versions(store) == versions


def test_an_app_that_stops_waits_for_a_change_still_being_made(store, monkeypatch):
    """Its request was answered long ago, so nothing a server waits on at shutdown
    holds it: cut off between its version's row and its files, a change leaves a
    version that names files it does not have."""
    from backend import node_jobs

    _pid, vid = asyncio.run(_planted(store, _tree()))
    monkeypatch.setattr(node_jobs, "ANSWER_WITHIN_SECS", 0.2)
    filing, go_on = threading.Event(), threading.Event()
    real = artifact_io.copy_and_register

    async def held(*args, **kwargs):
        filing.set()
        await _released(go_on)
        return await real(*args, **kwargs)

    monkeypatch.setattr(artifact_io, "copy_and_register", held)
    register_principal_resolver(lambda request: Principal(request.headers.get(HEADER, "anon")))
    try:
        with TestClient(create_app(store=store)) as client:
            started = _CHANGES["a move"](client, vid)
            assert started.status_code == 202, started.text
            assert filing.wait(60)
            threading.Timer(0.5, go_on.set).start()
    finally:
        go_on.set()
        _unregister()

    written = asyncio.run(store.list_versions(_pid))[-1]
    assert written.parent_version_id == vid
    assert asyncio.run(store.list_artifacts(written.id)) != []
    assert asyncio.run(store.get_project(_pid)).current_version_id == written.id


def test_a_change_that_has_written_nothing_when_its_app_stops_writes_nothing(store, monkeypatch):
    """Told the machine is stopping, a change still building or writing its
    script stops there: begun after, its writes would be the ones a stop cuts."""
    from backend import node_jobs

    pid, vid = asyncio.run(_planted(store, _tree()))
    versions = _versions(store)
    began, go_on = _held_writes(monkeypatch)
    register_principal_resolver(lambda request: Principal(request.headers.get(HEADER, "anon")))
    jobs = None
    try:
        with TestClient(create_app(store=store)) as client:
            started = _CHANGES["a move"](client, vid)
            assert started.status_code == 202, started.text
            assert began.wait(60)
            jobs = client.app.state.node_jobs
            threading.Timer(0.5, go_on.set).start()
    finally:
        go_on.set()
        _unregister()

    [job] = jobs._jobs.values()
    assert (job.state, job.refusal["status"]) == ("refused", 503)
    assert "is stopping" in job.refusal["detail"]
    assert _versions(store) == versions
    assert asyncio.run(store.get_project(pid)).current_version_id == vid
    assert node_edits._holding == 0
    assert node_jobs.CLOSE_WAIT_SECS > 0.5


def test_an_app_that_stops_does_not_wait_for_ever_for_a_change(store, monkeypatch):
    """A change's script can be minutes in the writing, and a stopping app that
    waited for it would be killed where it stood. It waits a few seconds, then
    cancels what is left, which settles as stopped and gives its place back."""
    from backend import node_jobs

    _pid, vid = asyncio.run(_planted(store, _tree()))
    monkeypatch.setattr(node_jobs, "ANSWER_WITHIN_SECS", 0.2)
    monkeypatch.setattr(node_jobs, "CLOSE_WAIT_SECS", 0.3)
    filing, go_on = threading.Event(), threading.Event()

    async def held(*args, **kwargs):
        filing.set()
        await _released(go_on)

    monkeypatch.setattr(artifact_io, "copy_and_register", held)
    register_principal_resolver(lambda request: Principal(request.headers.get(HEADER, "anon")))
    jobs = None
    try:
        with TestClient(create_app(store=store)) as client:
            started = _CHANGES["a move"](client, vid)
            assert started.status_code == 202, started.text
            assert filing.wait(60)
            jobs = client.app.state.node_jobs
            began = time.monotonic()
        took = time.monotonic() - began
    finally:
        go_on.set()
        _unregister()

    [job] = jobs._jobs.values()
    assert took < 30, f"stopped in {took:.1f}s"
    assert (job.state, job.refusal) == ("refused", {"status": 503, "detail": STOPPED})
    assert node_edits._holding == 0


@pytest.mark.parametrize("burst", [4, 8, 16])
def test_a_build_with_one_principal_makes_a_burst_of_changes_as_it_always_did(
    store, monkeypatch, burst
):
    """Its one principal is everybody. Bounded as one caller among many, its
    fourth change at once was refused on the spot, where each used to wait its
    turn at a place and be made."""
    from concurrent.futures import ThreadPoolExecutor

    from cadless.identity import LOCAL

    _pid, vid = asyncio.run(_planted(store, _tree(), owner=LOCAL.key))
    monkeypatch.setattr(node_edits, "EDIT_WAIT_SECS", 300.0)
    with TestClient(create_app(store=store)) as client:

        def move(n: int):
            at = [20 + n, 0, 0, 0, 0, 0, 1]
            return client.patch(f"/versions/{vid}/nodes/axle", json={"at": at})

        assert move(0).status_code == 200
        with ThreadPoolExecutor(burst) as pool:
            answers = list(pool.map(move, range(1, burst + 1)))

    assert [(a.status_code, a.json().get("detail")) for a in answers] == [(200, None)] * burst
    assert node_edits._holding == 0


def test_a_change_that_has_begun_to_write_is_left_to_finish_past_its_deadline(hosted, monkeypatch):
    """Stopped between its version's row and its files, a change left a version
    with no files and said it had been stopped. Its deadline is for what comes
    before: once it writes, it is a few writes from done, and a refusal for
    running too long means nothing was written."""
    from backend import node_jobs

    client, store, (pid, vid) = hosted
    # Long enough for the build that comes before the writing, on a busy machine.
    deadline = 20.0
    monkeypatch.setattr(node_edits, "most_change_secs", lambda config=None: deadline)
    monkeypatch.setattr(node_jobs, "ANSWER_WITHIN_SECS", 0.2)
    filing, go_on = threading.Event(), threading.Event()
    real = artifact_io.copy_and_register

    async def held(*args, **kwargs):
        filing.set()
        await _released(go_on)
        return await real(*args, **kwargs)

    monkeypatch.setattr(artifact_io, "copy_and_register", held)

    began = time.monotonic()
    started = _CHANGES["a move"](client, vid)
    try:
        assert started.status_code == 202, started.text
        assert filing.wait(deadline - 1), "the change had not begun to write by its deadline"
        # Past the deadline, with the row written and no file yet.
        time.sleep(max(0.0, began + deadline + 1.5 - time.monotonic()))
        assert _job(client, started)["state"] == "pending"
    finally:
        go_on.set()
    job = _settled(client, started)

    assert job["state"] == "done", job
    written = job["result"]["version"]["id"]
    assert asyncio.run(store.list_artifacts(written)) != []
    assert asyncio.run(store.get_project(pid)).current_version_id == written


def test_a_job_s_answer_says_what_only_its_change_knew(hosted, monkeypatch):
    """Which leaves were built, what the check found and why the script was kept
    are known when the change is made and nowhere after: the job holds them,
    and its answer has them as the request's would."""
    import dataclasses

    client, _store, (_pid, vid) = hosted
    findings = {"failures": ["the hub is loose"], "unchecked": ["the axle"], "notes": ["a note"]}
    kept = "The script was kept: no one script holds this tree."
    began, go_on = _held_writes(monkeypatch)
    real = node_edits.write_tree
    made = []

    async def marked(*args, **kwargs):
        changed = await real(*args, **kwargs)
        made.append(dataclasses.replace(changed, assembly_findings=findings, script_kept=kept))
        return made[-1]

    monkeypatch.setattr(node_edits, "write_tree", marked)

    started = _CHANGES["a move"](client, vid)
    go_on.set()
    result = _settled(client, started)["result"]

    [changed] = made
    assert changed.solids, "the change names no leaf, so this compares nothing"
    assert result["solids"] == json.loads(json.dumps(changed.solids))
    assert result["assembly_findings"] == findings
    assert result["script_kept"] == kept
    # And the whole of it is what the request answers for the same change.
    _waited_for(monkeypatch)
    quick = _CHANGES["a move"](client, vid).json()
    assert {k: quick[k] for k in ("assembly_findings", "script_kept")} == {
        "assembly_findings": findings,
        "script_kept": kept,
    }
    assert quick["tree"] == result["tree"] and len(quick["solids"]) == len(result["solids"])


def test_a_stop_that_comes_while_a_change_is_building_leaves_nothing_written(store, monkeypatch):
    """Looked for once more where the build and the script are done and the
    version's row is next: a stop that came during either is not found at the
    change's start, and its writes would be the ones a stop cuts."""
    from cadless.scoped_store import ScopedStore as Scoped

    pid, vid = asyncio.run(_planted(store, LeafNode(None, BOX, {"w": 3.0})))
    versions = _versions(store)
    _waited_for(monkeypatch)
    from backend import node_jobs

    monkeypatch.setattr(node_jobs, "ANSWER_WITHIN_SECS", 0.2)
    building, go_on = threading.Event(), threading.Event()
    real = Scoped.build_version_tree

    async def held(self, *args, **kwargs):
        built = await real(self, *args, **kwargs)
        building.set()
        await _released(go_on)
        return built

    monkeypatch.setattr(Scoped, "build_version_tree", held)
    register_principal_resolver(lambda request: Principal(request.headers.get(HEADER, "anon")))
    jobs = None
    try:
        with TestClient(create_app(store=store)) as client:
            started = client.post(
                f"/versions/{vid}/nodes/reparametrize", json={"params": {"w": 5.0}}, headers=A
            )
            assert started.status_code == 202, started.text
            assert building.wait(120)
            jobs = client.app.state.node_jobs
            threading.Timer(0.5, go_on.set).start()
    finally:
        go_on.set()
        _unregister()

    [job] = jobs._jobs.values()
    assert (job.state, job.refusal["status"]) == ("refused", 503), job
    assert "is stopping" in job.refusal["detail"]
    assert _versions(store) == versions
    assert asyncio.run(store.get_project(pid)).current_version_id == vid


def test_a_change_waiting_for_a_place_when_its_app_stops_is_told_so_at_once(store, monkeypatch):
    """It has done nothing yet. Left to wait out its turn, it is cancelled with
    the changes that could not finish, and told its request may have been made."""
    from backend import node_jobs

    _pid, vid = asyncio.run(_planted(store, _tree()))
    _b_pid, b_vid = asyncio.run(_planted(store, _tree(), owner="user-b"))
    monkeypatch.setattr(node_edits, "MOST_EDITS_AT_ONCE", 1)
    monkeypatch.setattr(node_edits, "EDIT_WAIT_SECS", 300.0)
    monkeypatch.setattr(node_jobs, "CLOSE_WAIT_SECS", 1.0)
    began, go_on = _held_writes(monkeypatch)
    register_principal_resolver(lambda request: Principal(request.headers.get(HEADER, "anon")))
    jobs = None
    try:
        with TestClient(create_app(store=store)) as client:
            holding = _CHANGES["a move"](client, vid)
            assert holding.status_code == 202 and began.wait(60)
            waiting = client.patch(
                f"/versions/{b_vid}/nodes/axle", json={"at": [20, 0, 0, 0, 0, 0, 1]}, headers=B
            )
            assert waiting.status_code == 202, waiting.text
            jobs = client.app.state.node_jobs
            # The change in the place is held to the end, so the one waiting
            # never gets it: what it is told is what the stop told it.
    finally:
        go_on.set()
        _unregister()

    by_owner = {job.owner: job for job in jobs._jobs.values()}
    waited, held = by_owner["user-b"], by_owner["user-a"]
    assert (waited.state, waited.refusal["status"]) == ("refused", 503), waited
    assert waited.refusal["detail"] == node_edits._STOPPING != STOPPED
    # The one that held the place could not finish, and was cancelled.
    assert held.refusal == {"status": 503, "detail": STOPPED}
    assert node_edits._holding == 0


def test_a_place_handed_to_a_change_as_it_is_cancelled_goes_back(monkeypatch):
    """A place is counted as a waiter's own the moment it is handed over, before
    the waiter runs again: cancelled in between, it must give back what it
    never used, or the place is gone for good."""
    _places(monkeypatch, hosted=True, most=1)

    async def scenario():
        took, let_go = [], asyncio.Event()
        first = node_edits.edit_place("a")
        await first.__aenter__()
        waiting = asyncio.create_task(_holder("b", took, let_go))
        await asyncio.sleep(0.01)
        # Handed over here, with no turn of the loop for the waiter to wake in.
        await first.__aexit__(None, None, None)
        handed = (node_edits._holding, dict(node_edits._held_by))
        waiting.cancel()
        await asyncio.gather(waiting, return_exceptions=True)
        return took, handed, waiting.cancelled()

    assert asyncio.run(scenario()) == ([], (1, {"b": 1}), True)
    assert (node_edits._holding, node_edits._held_by, node_edits._waiting) == (0, {}, [])
