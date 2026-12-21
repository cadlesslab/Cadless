"""A catalog version holds a node the search by interface finds.

Catalog versions are not built, so before they held a node of their own nothing
of the catalog was reachable from ``GET /catalog/items``. These pin that a
loaded catalog answers that search with no seeding, that a database loaded
before is given the nodes at its next start, and that a format-2 import's root
is found by its declared features and by those it offers from its members.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app import create_app
from cadless.catalog.pack import pack_closure
from cadless.config import settings
from cadless.store import Store
from tests.cls_fixtures import rebuild_without_a_worker
from tests.import_jobs import send
from tests.item_fixtures import IDENTITY, assembly, keyed, leaf, member
from tests.test_catalog_flatten import JAW, PLATE, QUARTER, SCREW, _float_params, _pose

BUNDLED_CATALOG = Path(__file__).resolve().parents[1] / "catalog"
META = {"content_version": "1.0.0", "license": "MIT", "title": "Gripped plate"}


def _catalog_ids(answer) -> set[str]:
    return {
        source["catalog_item_id"]
        for item in answer.json()["items"]
        for source in item["sources"]
        if source["catalog_item_id"]
    }


def _bundled_ids() -> set[str]:
    return {path.parent.name for path in BUNDLED_CATALOG.glob("*/*/manifest.json")}


def _every_item(client: TestClient, **params) -> list[dict]:
    found: list[dict] = []
    after = None
    while True:
        answer = client.get(
            "/catalog/items", params={**params, "limit": 50, **({"after": after} if after else {})}
        )
        assert answer.status_code == 200, answer.text
        body = answer.json()
        found += body["items"]
        if not body["more"]:
            return found
        after = body["after"]


@pytest.fixture
def bundled(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "catalog_root", BUNDLED_CATALOG)
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    (tmp_path / "data").mkdir()
    return Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "arts")


def test_a_fresh_store_with_the_bundled_catalog_finds_catalog_items_by_size(bundled):
    with TestClient(create_app(store=bundled)) as client:
        washer = client.get("/catalog/items", params={"fits": "33,33,5"})
        everything = _every_item(client)

    assert washer.status_code == 200, washer.text
    assert "flat-washer" in _catalog_ids(washer)
    # Every bundled item, those that cannot be placed by an item key among them:
    # several bodies (the hinge), list params (the crankshaft), metres (the house).
    ids = {s["catalog_item_id"] for item in everything for s in item["sources"]}
    assert ids == _bundled_ids()
    assert all(item["kind"] == "opaque" for item in everything)


@pytest.mark.parametrize("ledger", ["kept", "unreadable"])
def test_a_store_loaded_before_catalog_versions_held_nodes_is_given_them_at_start(bundled, ledger):
    with TestClient(create_app(store=bundled)):
        pass
    if ledger == "unreadable":
        # So no content hash is read, as a ledger written before hashes were is
        # read: each item is skipped as loaded, and still given its node.
        written = Path(bundled.db_path).parent / "catalog-ledger.json"
        assert written.is_file()
        written.write_text("not json")

    async def forget_every_node():
        async with bundled._connect() as db:
            await db.execute("DELETE FROM node_owners")
            await db.execute("DELETE FROM nodes")
            await db.commit()

    asyncio.run(forget_every_node())
    with TestClient(create_app(store=bundled)) as client:
        found = client.get("/catalog/items", params={"fits": "33,33,5"})

    assert "flat-washer" in _catalog_ids(found)


# -- a format-2 import's root -------------------------------------------------


@pytest.fixture
def imported(monkeypatch, tmp_path):
    rebuild_without_a_worker(monkeypatch)
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    (tmp_path / "data").mkdir()
    monkeypatch.setattr(settings, "catalog_root", tmp_path / "catalog")
    store = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "arts")
    with TestClient(create_app(store=store)) as client:
        yield client


def _grip() -> dict:
    return {"name": "grip", "kind": "slot", "frame": list(IDENTITY), "sizes": {"width": 4.0}}


def gripped_plate(turn: list[float] = IDENTITY) -> tuple[bytes, dict]:
    """A root declaring a 6.5 mm bore of its own, and offering its clamp's jaw's slot:
    the clamp placed at (5, 2, 4) turned by ``turn``."""
    plate = leaf("plate", recipe=PLATE, params=_float_params(w=30.0))
    jaw = leaf("jaw", recipe=JAW, params=_float_params(w=4.0), features=[_grip()])
    screw = leaf("screw", recipe=SCREW, params=_float_params(r=1.0, h=8.0))
    clamp = assembly(
        "clamp",
        [member("jaw", jaw, at=_pose(1, 0, 0)), member("screw", screw, at=_pose(3, 0, 0))],
        offers=[{"path": ["jaw"], "feature": "grip"}],
    )
    root = assembly(
        "gripped-plate",
        [member("plate", plate), member("clamp", clamp, at=_pose(5, 2, 4, turn))],
        offers=[{"path": ["clamp", "jaw"], "feature": "grip"}],
    )
    bore = {"name": "mount", "kind": "bore", "frame": list(IDENTITY), "sizes": {"diameter": 6.5}}
    root["interface"]["features"] = [bore]
    root = keyed(root)
    order = [root, clamp, plate, jaw, screw]
    return pack_closure(order, root["key"], meta=META), root


def test_a_format_2_roots_declared_bore_is_found_by_its_diameter(imported):
    payload, root = gripped_plate()
    assert send(imported, payload).status_code == 200

    found = imported.get("/catalog/items", params={"feature": "bore:diameter=6.5"})

    assert found.status_code == 200, found.text
    assert [item["key"] for item in found.json()["items"]] == [root["key"]]


def test_a_feature_a_root_offers_from_a_member_is_found_as_its_own(imported):
    payload, root = gripped_plate()
    assert send(imported, payload).status_code == 200

    found = imported.get("/catalog/items", params={"feature": "slot:width=4"})

    assert found.status_code == 200, found.text
    (item,) = found.json()["items"]
    assert item["key"] == root["key"]
    (grip,) = [f for f in item["interface"]["features"] if f["name"] == "grip"]
    # Placed through the clamp (5, 2, 4) and the jaw (1, 0, 0) into the root's frame.
    assert grip["frame"][:3] == [6.0, 2.0, 4.0]


def _restarted(tmp_path, monkeypatch, change=None):
    """Import the gripped plate, forget every node, change what ``change`` does, and
    start again: what a load that stopped before the root's node was held finds."""
    rebuild_without_a_worker(monkeypatch)
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    (tmp_path / "data").mkdir()
    monkeypatch.setattr(settings, "catalog_root", tmp_path / "catalog")
    store = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "arts")
    payload, root = gripped_plate()
    with TestClient(create_app(store=store)) as client:
        assert send(client, payload).status_code == 200
        if change is not None:
            change(client)

    async def forget_every_node():
        async with store._connect() as db:
            await db.execute("DELETE FROM node_owners")
            await db.execute("DELETE FROM nodes")
            await db.commit()

    asyncio.run(forget_every_node())
    with TestClient(create_app(store=store)) as client:
        found = client.get("/catalog/items", params={"feature": "bore:diameter=6.5"})
    assert found.status_code == 200, found.text
    return root, found


def test_a_format_2_root_whose_node_was_not_held_is_given_its_declared_one_at_start(
    tmp_path, monkeypatch
):
    root, found = _restarted(tmp_path, monkeypatch)

    assert [item["key"] for item in found.json()["items"]] == [root["key"]]


def test_a_root_imported_before_provenance_named_its_closure_is_given_its_node(
    tmp_path, monkeypatch
):
    def as_an_earlier_release_left_it(client):
        (source,) = (settings.data_dir / "imported-catalog").glob("*/gripped-plate/source.json")
        record = json.loads(source.read_text())
        del record["closure"]
        source.write_text(json.dumps(record))

    root, found = _restarted(tmp_path, monkeypatch, as_an_earlier_release_left_it)

    assert [item["key"] for item in found.json()["items"]] == [root["key"]]


def test_a_closure_an_item_names_and_is_not_the_opening_of_gives_it_no_root_node(
    tmp_path, monkeypatch
):
    other = leaf("other", recipe=PLATE, params=_float_params(w=12.0))
    other_root = assembly("other-plate", [member("other", other)])
    # Declaring the bore too: were the claim taken, the gripped plate would be
    # found as a source of this root's node.
    bore = {"name": "mount", "kind": "bore", "frame": list(IDENTITY), "sizes": {"diameter": 6.5}}
    other_root["interface"]["features"] = [bore]
    other_root = keyed(other_root)

    def name_another_closure(client):
        meta = {**META, "title": "Other plate"}
        payload = pack_closure([other_root, other], other_root["key"], meta=meta)
        assert send(client, payload).status_code == 200
        (source,) = (settings.data_dir / "imported-catalog").glob("*/gripped-plate/source.json")
        record = json.loads(source.read_text())
        record["closure"]["root"] = other_root["key"]
        source.write_text(json.dumps(record))

    _root, found = _restarted(tmp_path, monkeypatch, name_another_closure)

    assert [item["key"] for item in found.json()["items"]] == [other_root["key"]]
    assert _catalog_ids(found) == {"other-plate"}


def test_a_catalog_node_a_second_version_holds_keeps_the_interface_first_recorded(tmp_path):
    store = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "arts")
    key = "a" * 64
    first = {"envelope": [1.0, 1.0, 1.0]}
    second = {"envelope": [9.0, 9.0, 9.0]}

    async def held_twice():
        await store.init()
        versions = []
        for name in ("one", "two"):
            project = await store.create_project(name)
            versions.append(await store.add_version(project.id, "p", "result = 1", True))
        await store.record_catalog_node(versions[0].id, key, {"node": "x"}, first)
        await store.record_catalog_node(versions[1].id, key, {"node": "x"}, second)
        async with store._connect() as db:
            row = await (
                await db.execute("SELECT interface_json FROM nodes WHERE key = ?", (key,))
            ).fetchone()
        return json.loads(row[0]), [await store.catalog_node_of(v.id) for v in versions]

    interface, holders = asyncio.run(held_twice())

    assert interface["envelope"] == [1.0, 1.0, 1.0]
    assert holders == [key, key]


def test_a_feature_offered_through_a_turned_member_is_placed_by_the_turn(imported):
    payload, root = gripped_plate(QUARTER)
    assert send(imported, payload).status_code == 200

    found = imported.get("/catalog/items", params={"feature": "slot:width=4"})

    (item,) = found.json()["items"]
    (grip,) = [f for f in item["interface"]["features"] if f["name"] == "grip"]
    # The jaw, 1 along the clamp's x, is 1 along the root's y once the clamp is
    # turned a quarter about z.
    assert grip["frame"][:3] == pytest.approx([5.0, 3.0, 4.0])


def test_a_catalog_version_holds_one_catalog_node_the_last_recorded(tmp_path):
    store = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "arts")
    first, second = "a" * 64, "b" * 64

    async def recorded_twice():
        await store.init()
        project = await store.create_project("one")
        version = await store.add_version(project.id, "p", "result = 1", True)
        await store.record_catalog_node(version.id, first, {"node": "x"}, {})
        await store.record_catalog_node(version.id, second, {"node": "y"}, {})
        async with store._connect() as db:
            rows = await (
                await db.execute(
                    "SELECT key FROM node_owners WHERE owner = ?", (f"version:{version.id}",)
                )
            ).fetchall()
        return [row[0] for row in rows], await store.catalog_node_of(version.id)

    held, node = asyncio.run(recorded_twice())

    assert (held, node) == ([second], second)
