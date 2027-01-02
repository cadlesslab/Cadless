"""Importing a format-2 package through the app and the CLI, and opening its root.

A closure is kept by key under the format-2 store, held by whoever imported it,
and its root opened as one catalog item whose version's code is the closure's
flattened script. These tests send the fixture plate, a root placing a plate and
a clamp of two parts, and read back what each caller can see and remove.
"""

from __future__ import annotations

import asyncio
import functools
import hashlib
import json
import re
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from backend.app import create_app
from backend.routers import packages as packages_router
from cadless.assembly_guide import motion_payload
from cadless.catalog import cli as cli_module
from cadless.catalog import confined, importer
from cadless.catalog.cli import main
from cadless.catalog.flatten import Flattened, flatten
from cadless.catalog.holders import SHARED, received_root
from cadless.catalog.importer import imported_catalog_root, imported_item_store
from cadless.catalog.item import item_from_document
from cadless.catalog.ledger import Ledger
from cadless.catalog.manifest import read_source_json
from cadless.catalog.pack import (
    ITEM_DOCUMENT,
    ITEM_RECIPE,
    document_bytes,
    pack_closure,
    read_cls,
)
from cadless.catalog.resolvers import register_item_resolver, unregister_item_resolver
from cadless.config import settings
from cadless.identity import (
    LOCAL,
    Principal,
    register_principal_resolver,
    unregister_principal_resolver,
)
from cadless.scoped_store import ScopedStore
from cadless.script_runtime import run_script
from cadless.store import Store
from tests.cls_fixtures import FakeRebuild, packed, rebuild_without_a_worker, write_item
from tests.import_jobs import send, settled
from tests.item_fixtures import assembly, leaf, member
from tests.test_catalog_flatten import JAW, PLATE, QUARTER, SCREW, _float_params, _pose

META = {"content_version": "1.0.0", "license": "MIT", "title": "Fixture plate"}


@pytest.fixture(autouse=True)
def rebuilt(monkeypatch):
    """Every import here rebuilds its step through a stand-in for the build worker."""
    return rebuild_without_a_worker(monkeypatch)


@pytest.fixture(autouse=True)
def isolate(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    (tmp_path / "data").mkdir()
    monkeypatch.setattr(settings, "catalog_root", tmp_path / "catalog")


@pytest.fixture
def store(tmp_path):
    return Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "artifacts")


@pytest.fixture
def client(store):
    with TestClient(create_app(store=store)) as c:
        yield c


@pytest.fixture
def two_callers():
    """A build whose resolver tells callers apart by a header it trusts."""

    def resolve(request):
        return Principal(request.headers.get("x-test-user", "alice"), "Test user")

    register_principal_resolver(resolve)
    yield
    unregister_principal_resolver()


def plate_documents() -> dict[str, dict]:
    plate = leaf("plate", recipe=PLATE, params=_float_params(w=30.0))
    jaw = leaf("jaw", recipe=JAW, params=_float_params(w=4.0))
    screw = leaf("screw", recipe=SCREW, params=_float_params(r=1.0, h=8.0))
    clamp = assembly("clamp", [member("jaw", jaw), member("screw", screw, at=_pose(3, 0, 0))])
    root = assembly(
        "fixture-plate",
        [member("plate", plate), member("clamp", clamp, at=_pose(5, 2, 4, QUARTER))],
    )
    return {"plate": plate, "jaw": jaw, "screw": screw, "clamp": clamp, "root": root}


def fixture_plate() -> tuple[bytes, dict[str, dict]]:
    """The fixture plate as a format-2 package, and its documents by role."""
    docs = plate_documents()
    order = [docs[name] for name in ("root", "clamp", "plate", "jaw", "screw")]
    return pack_closure(order, docs["root"]["key"], meta=META), docs


def a_vise() -> tuple[bytes, dict[str, dict]]:
    """Another root, placing the fixture plate's plate and nothing else."""
    plate = plate_documents()["plate"]
    root = assembly("vise", [member("plate", plate)])
    return pack_closure([root, plate], root["key"], meta=META), {"plate": plate, "root": root}


def as_user(user: str) -> dict[str, str]:
    return {"x-test-user": user}


def held(client: TestClient, user: str = "alice") -> set[str]:
    answer = client.get("/packages/items", headers=as_user(user))
    assert answer.status_code == 200, answer.text
    return {item["key"] for item in answer.json()["items"]}


def stored_keys() -> set[str]:
    store = imported_item_store()
    return {path.name for path in store.iterdir()} if store.is_dir() else set()


def test_the_fixture_plate_imported_by_route_opens_as_an_item_whose_version_builds_it(
    client, store, rebuilt
):
    payload, docs = fixture_plate()
    items = {doc["key"]: item_from_document(doc) for doc in docs.values()}
    flat = flatten(items, docs["root"]["key"])

    answer = send(client, payload)

    assert answer.status_code == 200, answer.text
    result = answer.json()
    assert result["id"] == "fixture-plate"
    assert result["root"] == docs["root"]["key"]
    assert set(result["keys"]) == {doc["key"] for doc in docs.values()}
    assert stored_keys() == set(result["keys"])
    assert held(client) == set(result["keys"])
    # The version's code is the flattened script, and it is what the import rebuilt.
    (version,) = asyncio.run(store.list_versions(result["project_id"]))
    assert version.code == flat.code
    assert rebuilt.codes == [flat.code]
    parts = run_script(version.code, "<opened>")["result"].solids()
    assert len(parts) == 3


#: The flat motion a build measures for three parts, as the build worker writes
#: it beside the exports: what an imported closure kept before its own.
MEASURED = motion_payload([2, 1, 0], [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], []])


def a_released_kit() -> tuple[bytes, dict]:
    """A plate and a clamp placed whole, each member with a release: a closure
    whose authored motion is chaptered. The package, and the motion its
    flattened root carries."""
    plate = leaf("plate", recipe=PLATE, params=_float_params(w=30.0))
    jaw = leaf("jaw", recipe=JAW, params=_float_params(w=4.0))
    screw = leaf("screw", recipe=SCREW, params=_float_params(r=1.0, h=8.0))
    clamp = assembly(
        "clamp",
        [
            member("jaw", jaw, release=[1.0, 0.0, 0.0]),
            member("screw", screw, at=_pose(0, 6, 0), release=[0.0, 1.0, 0.0]),
        ],
    )
    root = assembly(
        "released-kit",
        [member("plate", plate), member("clamp", clamp, at=_pose(0, 0, 10), release=[0, 0, 1.0])],
    )
    documents = [root, clamp, plate, jaw, screw]
    items = {doc["key"]: item_from_document(doc) for doc in documents}
    motion = flatten(items, root["key"]).motion
    return pack_closure(documents, root["key"], meta=META), motion


def measured_three_parts(rebuilt: FakeRebuild) -> None:
    """Have the stand-in build three parts and measure :data:`MEASURED` for them."""
    rebuilt.parts = ["plate", "jaw", "screw"]
    rebuilt.files = {
        **{f"model_p{part}.glb": b"glTF" for part in range(3)},
        "assembly.json": json.dumps(MEASURED).encode(),
    }


def served_motion(client: TestClient, store: Store, project_id: int) -> dict:
    (version,) = asyncio.run(store.list_versions(project_id))
    answer = client.get(f"/versions/{version.id}/artifacts/assembly")
    assert answer.status_code == 200, answer.text
    return answer.json()


def test_an_imported_closure_serves_its_authored_chaptered_motion_not_the_measured_one(
    client, store, rebuilt
):
    payload, authored = a_released_kit()
    assert authored["motion"] == 2
    measured_three_parts(rebuilt)

    answer = send(client, payload)

    assert answer.status_code == 200, answer.text
    served = served_motion(client, store, answer.json()["project_id"])
    assert served == authored
    assert [chapter["name"] for chapter in served["chapters"]] == ["clamp", "released-kit"]


def test_an_imported_closure_with_no_authored_motion_keeps_the_measured_one(client, store, rebuilt):
    payload, docs = fixture_plate()
    items = {doc["key"]: item_from_document(doc) for doc in docs.values()}
    assert flatten(items, docs["root"]["key"]).motion is None
    measured_three_parts(rebuilt)

    answer = send(client, payload)

    assert answer.status_code == 200, answer.text
    assert served_motion(client, store, answer.json()["project_id"]) == MEASURED


def measured_parts(rebuilt: FakeRebuild, count: int, *, motion: bool = True) -> dict | None:
    """Have the stand-in build ``count`` parts, measuring a flat motion over them
    where ``motion`` is set, as a build of no more parts than it measures does;
    the motion it measures, or ``None``."""
    measured = motion_payload(list(range(count)), [[1.0, 0.0, 0.0]] * count) if motion else None
    rebuilt.parts = [f"p{part}" for part in range(count)]
    rebuilt.files = {f"model_p{part}.glb": b"glTF" for part in range(count)}
    if measured is not None:
        rebuilt.files["assembly.json"] = json.dumps(measured).encode()
    return measured


def clamps_instructed(count: int, text: str) -> tuple[bytes, dict]:
    """A root placing ``count`` distinct clamps whole, each instructed with
    ``text``, which the motion's record of each clamp repeats. The package, and
    the motion its flattened root carries."""
    plate = leaf("plate", recipe=PLATE, params=_float_params(w=30.0))
    jaw = leaf("jaw", recipe=JAW, params=_float_params(w=4.0))
    clamps = [
        assembly(
            f"clamp-{n}",
            [
                member("jaw", jaw, release=[1.0, 0.0, 0.0]),
                member("plate", plate, at=_pose(0, 6, 0), release=[0.0, 1.0, 0.0]),
            ],
            steps=[{"instruction": text, "members": ["jaw"]}],
        )
        for n in range(count)
    ]
    root = assembly(
        "instructed-kit",
        [
            member(f"c{n}", clamp, at=_pose(0, 0, 10 * n), release=[0, 0, 1.0])
            for n, clamp in enumerate(clamps)
        ],
    )
    documents = [root, *clamps, plate, jaw]
    items = {doc["key"]: item_from_document(doc) for doc in documents}
    return pack_closure(documents, root["key"], meta=META), flatten(items, root["key"]).motion


#: An instruction of 100,000 characters each three bytes in UTF-8: 300,000 bytes
#: written as it is, 600,000 escaped.
LONG_INSTRUCTION = "\uac00" * 100_000


def test_a_closure_whose_build_measures_no_motion_serves_the_authored_one(client, store, rebuilt):
    """A build past the parts it measures writes no motion: the authored one is kept alone."""
    payload, authored = a_released_kit()
    measured_parts(rebuilt, 3, motion=False)

    answer = send(client, payload)

    assert answer.status_code == 200, answer.text
    assert served_motion(client, store, answer.json()["project_id"]) == authored


def test_a_closure_whose_instructions_fit_only_unescaped_serves_its_authored_motion(
    client, store, rebuilt
):
    payload, authored = clamps_instructed(2, LONG_INSTRUCTION)
    measured_parts(rebuilt, 4)

    answer = send(client, payload)

    assert answer.status_code == 200, answer.text
    assert served_motion(client, store, answer.json()["project_id"]) == authored


def test_a_closure_whose_motion_is_past_the_cap_imports_with_the_measured_one(
    client, store, rebuilt
):
    """Four records of 300,000 bytes each: past the 1 MiB a motion may take."""
    payload, authored = clamps_instructed(4, LONG_INSTRUCTION)
    assert authored is not None
    measured = measured_parts(rebuilt, 8)

    answer = send(client, payload)

    assert answer.status_code == 200, answer.text
    assert served_motion(client, store, answer.json()["project_id"]) == measured


def test_a_closure_whose_instructions_alone_are_past_the_cap_writes_no_motion(monkeypatch):
    """Counted before the file is written: 1,200,000 characters are past 1 MiB
    however they are encoded, and the file is never made to find that out."""
    payload, authored = clamps_instructed(2, hashlib.shake_256(b"instructions").hexdigest(300_000))
    assert authored is not None
    written = []
    real = Flattened.assembly_json
    monkeypatch.setattr(Flattened, "assembly_json", lambda flat: written.append(flat) or real(flat))

    opening = importer.closure_as_item(read_cls(payload))

    assert opening.motion is None
    assert written == []


def test_a_root_placing_one_released_member_imports_with_no_motion(client, store, rebuilt):
    """One part is drawn whole, with nothing to move: its motion would not play."""
    plate = leaf("plate", recipe=PLATE, params=_float_params(w=30.0))
    root = assembly("lone-plate", [member("plate", plate, release=[0.0, 0.0, 1.0])])
    items = {doc["key"]: item_from_document(doc) for doc in (root, plate)}
    assert flatten(items, root["key"]).motion is not None
    rebuilt.parts = ["plate"]
    rebuilt.files = {"model.glb": b"glTF"}

    answer = send(client, pack_closure([root, plate], root["key"], meta=META))

    assert answer.status_code == 200, answer.text
    (version,) = asyncio.run(store.list_versions(answer.json()["project_id"]))
    assert client.get(f"/versions/{version.id}/artifacts/assembly").status_code == 404


def test_the_cli_keeps_an_imported_closure_s_authored_motion(store, tmp_path, rebuilt, capsys):
    payload, authored = a_released_kit()
    measured_three_parts(rebuilt)
    path = tmp_path / "released-kit.cls"
    path.write_bytes(payload)

    code = main(["import", str(path)], store=store, ledger=Ledger(tmp_path / "ledger.json"))

    assert code == 0, capsys.readouterr().out
    item = imported_catalog_root() / "mech-catalog" / "released-kit"
    (step,) = json.loads((item / "manifest.json").read_text())["steps"]
    assert json.loads((item / step["artifacts"]["assembly"]).read_text()) == authored


@pytest.mark.parametrize("quota", ["MOST_HELD_ITEMS_PER_SOURCE", "MOST_HELD_BYTES_PER_SOURCE"])
def test_an_import_past_the_sources_quota_is_refused_before_anything_is_written(
    client, monkeypatch, rebuilt, quota
):
    payload, docs = fixture_plate()
    vise, _ = a_vise()
    assert send(client, vise).status_code == 200
    # The vise's plate is held already, so only the four keys new to this source
    # count; one short of what it would then hold is past the quota.
    if quota == "MOST_HELD_ITEMS_PER_SOURCE":
        monkeypatch.setattr(importer, quota, 5)
    else:
        holding = client.get("/packages/items").json()["items"]
        new = importer.closure_as_item(importer.read_cls(payload)).sizes
        total = sum(item["bytes"] for item in holding) + sum(
            size for key, size in new.items() if key not in {i["key"] for i in holding}
        )
        monkeypatch.setattr(importer, quota, total - 1)
    before = stored_keys()

    answer = send(client, payload)

    assert answer.status_code == 413, answer.text
    assert "remove some of yours first" in answer.json()["detail"]
    assert stored_keys() == before
    assert held(client) == before
    assert not list(imported_catalog_root().glob("*/fixture-plate"))
    assert len(rebuilt.codes) == 1


def test_one_callers_held_keys_are_neither_seen_nor_removed_by_another(client, two_callers):
    payload, docs = fixture_plate()
    assert send(client, payload).status_code == 200
    keys = {doc["key"] for doc in docs.values()}

    assert held(client, "alice") == keys
    assert held(client, "bob") == set()
    plate = docs["plate"]["key"]
    refused = client.delete(f"/packages/items/{plate}", headers=as_user("bob"))
    assert refused.status_code == 404
    assert stored_keys() == keys
    assert held(client, "alice") == keys


def test_a_key_another_caller_holds_stays_stored_when_one_lets_go(client, two_callers):
    payload, docs = fixture_plate()
    vise, vise_docs = a_vise()
    assert send(client, payload).status_code == 200
    started = client.post(
        "/packages/import",
        content=vise,
        headers={"Content-Type": "application/octet-stream", **as_user("bob")},
    )
    assert settled_as(client, started, "bob").status_code == 200
    plate, clamp = docs["plate"]["key"], docs["clamp"]["key"]
    assert held(client, "bob") == {plate, vise_docs["root"]["key"]}

    assert client.delete(f"/packages/items/{plate}", headers=as_user("alice")).status_code == 204
    assert client.delete(f"/packages/items/{clamp}", headers=as_user("alice")).status_code == 204

    assert plate not in held(client, "alice")
    assert plate in stored_keys()  # bob still holds it
    assert clamp not in stored_keys()  # nobody does
    assert held(client, "bob") == {plate, vise_docs["root"]["key"]}


def settled_as(client: TestClient, started, user: str):
    """The answer the import ``started`` by ``user`` settles on, read as ``user``."""
    if started.status_code != 202:
        return started
    job_id = started.json()["id"]
    give_up = time.monotonic() + 60
    while time.monotonic() < give_up:
        job = client.get(f"/packages/import/{job_id}", headers=as_user(user)).json()
        if job["state"] == "done":
            return httpx.Response(200, json=job["result"])
        if job["state"] == "refused":
            return httpx.Response(job["status"], json={"detail": job["detail"]})
        time.sleep(0.01)
    raise AssertionError(f"import job {job_id} never settled")


def test_an_opening_whose_rebuild_fails_lets_go_of_the_holds_it_added(
    client, two_callers, monkeypatch
):
    vise, vise_docs = a_vise()
    assert send(client, vise).status_code == 200
    payload, docs = fixture_plate()

    def broken(self, code, *, export_dir, describe, config, export_scale):
        from cadless.pipeline import Rebuild  # noqa: PLC0415
        from cadless.worker import ExecResult  # noqa: PLC0415

        return Rebuild(ExecResult(ok=False, error="boom"), False, "boom", None, None)

    # The build worker is the boundary: a build of the root that fails there.
    monkeypatch.setattr(FakeRebuild, "__call__", broken)
    started = client.post(
        "/packages/import",
        content=payload,
        headers={"Content-Type": "application/octet-stream", **as_user("bob")},
    )

    # The items are kept and held before the root is rebuilt; once that is
    # refused, bob holds nothing and only the key alice still holds stays stored.
    answer = settled_as(client, started, "bob")

    assert answer.status_code == 400, answer.text
    assert held(client, "bob") == set()
    assert stored_keys() == {vise_docs["root"]["key"], vise_docs["plate"]["key"]}
    assert held(client, "alice") == stored_keys()


def test_the_cli_imports_the_fixture_plate_and_holds_it_for_this_machine(store, tmp_path, capsys):
    payload, docs = fixture_plate()
    path = tmp_path / "fixture-plate.cls"
    path.write_bytes(payload)
    asked = []
    real = confined._run

    def watched(request, wall, wait):
        asked.append(request["task"])
        return real(request, wall, wait)

    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(confined, "_run", watched)
        code = main(["import", str(path)], store=store, ledger=Ledger(tmp_path / "ledger.json"))

    assert code == 0, capsys.readouterr().out
    assert "fixture-plate: imported" in capsys.readouterr().out
    # The closure is opened in a confined process, by the command as by the route.
    assert "open" in asked
    assert set(asyncio.run(store.imported_held(owner=LOCAL.key))) == {
        d["key"] for d in docs.values()
    }
    assert "fixture-plate" in asyncio.run(store.catalog_item_ids()).values()


def test_the_cli_refuses_past_the_quota_and_writes_nothing(store, tmp_path, monkeypatch, capsys):
    payload, _ = fixture_plate()
    path = tmp_path / "fixture-plate.cls"
    path.write_bytes(payload)
    monkeypatch.setattr(importer, "MOST_HELD_ITEMS_PER_SOURCE", 4)

    code = main(["import", str(path)], store=store, ledger=Ledger(tmp_path / "ledger.json"))

    assert code == 1
    assert "refused" in capsys.readouterr().out
    assert stored_keys() == set()
    assert asyncio.run(store.imported_held(owner=LOCAL.key)) == {}


def test_the_stores_cap_says_nothing_of_what_another_caller_imported(
    client, two_callers, monkeypatch
):
    vise, _ = a_vise()
    assert send(client, vise).status_code == 200  # alice now holds the plate and the vise
    monkeypatch.setattr(importer, "MOST_STORED_ITEMS", 3)
    plate = plate_documents()["plate"]
    sharing = assembly("vise2", [member("plate", plate)])
    other = leaf("other", params={"w": {"type": "float", "value": 3}})
    apart = assembly("vise3", [member("other", other)])

    # Two closures of two items each, one sharing alice's plate and one sharing
    # nothing: bob is answered alike, so he learns nothing of what alice holds.
    # Alike at both of the route's answers: a job for each, since what the
    # store holds is counted where the items are read, and the same refusal
    # of each job.
    started = []
    answers = []
    for documents in ([sharing, plate], [apart, other]):
        started.append(
            client.post(
                "/packages/import",
                content=pack_closure(documents, documents[0]["key"], meta=META),
                headers={"Content-Type": "application/octet-stream", **as_user("bob")},
            )
        )
        answers.append(settled_as(client, started[-1], "bob"))

    assert [a.status_code for a in started] == [202, 202]
    assert [a.status_code for a in answers] == [413, 413]
    for answer in answers:
        # The package's own size and the caps, and nothing the store holds.
        assert re.fullmatch(
            r"this package was not imported: its 2 items of \d+ bytes would take the "
            r"imported item store past what it keeps, at most 3 items and \d+ bytes",
            answer.json()["detail"],
        )


def test_an_import_the_store_cannot_take_lets_go_of_the_holds_it_added(client, tmp_path):
    payload, _ = fixture_plate()
    # A file where the store's directory goes: nothing can be kept in it.
    imported_item_store().write_bytes(b"in the way")

    answer = send(client, payload)

    assert answer.status_code == 500, answer.text
    assert held(client) == set()


def test_the_cli_lets_go_of_its_holds_when_the_root_does_not_build(
    store, tmp_path, monkeypatch, capsys
):
    payload, _ = fixture_plate()
    path = tmp_path / "fixture-plate.cls"
    path.write_bytes(payload)

    def broken(self, code, *, export_dir, describe, config, export_scale):
        from cadless.pipeline import Rebuild  # noqa: PLC0415
        from cadless.worker import ExecResult  # noqa: PLC0415

        return Rebuild(ExecResult(ok=False, error="boom"), False, "boom", None, None)

    # The build worker is the boundary: a build of the root that fails there.
    monkeypatch.setattr(FakeRebuild, "__call__", broken)

    code = main(["import", str(path)], store=store, ledger=Ledger(tmp_path / "ledger.json"))

    assert code == 1
    assert "refused" in capsys.readouterr().out
    assert asyncio.run(store.imported_held(owner=LOCAL.key)) == {}
    assert stored_keys() == set()


def test_a_start_removes_the_items_nobody_holds(store):
    docs = plate_documents()
    kept, left = docs["plate"]["key"], docs["jaw"]["key"]
    for key in (kept, left):
        (imported_item_store() / key).mkdir(parents=True)
        (imported_item_store() / key / "item.json").write_text("{}")
    asyncio.run(store.init())
    asyncio.run(store.hold_imported({kept: 2}, owner="alice"))

    with TestClient(create_app(store=store)):
        pass

    assert stored_keys() == {kept}


def test_a_removal_waiting_past_its_turn_is_refused_as_busy(client, monkeypatch):
    payload, docs = fixture_plate()
    assert send(client, payload).status_code == 200
    monkeypatch.setattr(packages_router, "IMPORT_ADMISSION_TIMEOUT", 0.05)
    gate = client.app.state.import_gate
    client.portal.call(gate.acquire)
    try:
        answer = client.delete(f"/packages/items/{docs['plate']['key']}")
    finally:
        client.portal.call(gate.release)

    assert answer.status_code == 503, answer.text
    assert "Retry-After" in answer.headers
    assert docs["plate"]["key"] in held(client)


def test_the_held_keys_are_never_cached(client):
    answer = client.get("/packages/items")

    assert answer.headers["Cache-Control"] == "no-store"


def test_the_stores_totals_count_holds_not_keys(store):
    asyncio.run(store.init())
    asyncio.run(store.hold_imported({"a" * 64: 5}, owner="alice"))
    asyncio.run(store.hold_imported({"a" * 64: 5, "b" * 64: 7}, owner="bob"))

    # Alice's hold of a key bob holds too counts as his does: what bob imports
    # moves the total the same whether or not anyone else holds its keys.
    assert asyncio.run(store.imported_totals()) == (3, 17)


def test_the_quota_and_caps_are_checked_again_once_the_import_has_its_turn(
    client, monkeypatch, rebuilt
):
    payload, _ = fixture_plate()
    monkeypatch.setattr(importer, "MOST_HELD_ITEMS_PER_SOURCE", 5)
    gate = client.app.state.import_gate
    client.portal.call(gate.acquire)
    try:
        started = client.post(
            "/packages/import",
            content=payload,
            headers={"Content-Type": "application/octet-stream"},
        )
        assert started.status_code == 202, started.text
        # The quota fills while the import waits for its turn.
        filler = {f"{n:064x}": 1 for n in range(5)}
        client.portal.call(
            functools.partial(client.app.state.store.hold_imported, filler, owner=LOCAL.key)
        )
    finally:
        client.portal.call(gate.release)

    answer = settled_as(client, started, "alice")

    assert answer.status_code == 413, answer.text
    assert stored_keys() == set()
    assert rebuilt.codes == []


def test_keys_the_caller_already_holds_do_not_count_against_its_quota(client, monkeypatch):
    vise, _ = a_vise()
    assert send(client, vise).status_code == 200  # the plate and the vise
    payload, docs = fixture_plate()
    # The fixture plate's five keys, the plate among them: four new to this
    # caller, so six held in all, which this quota just allows.
    monkeypatch.setattr(importer, "MOST_HELD_ITEMS_PER_SOURCE", 6)

    answer = send(client, payload)

    assert answer.status_code == 200, answer.text
    assert len(held(client)) == 6


def test_a_refused_import_keeps_the_holds_the_caller_had_before(client, monkeypatch):
    vise, vise_docs = a_vise()
    assert send(client, vise).status_code == 200
    payload, _ = fixture_plate()

    def broken(self, code, *, export_dir, describe, config, export_scale):
        from cadless.pipeline import Rebuild  # noqa: PLC0415
        from cadless.worker import ExecResult  # noqa: PLC0415

        return Rebuild(ExecResult(ok=False, error="boom"), False, "boom", None, None)

    # The build worker is the boundary: a build of the root that fails there.
    monkeypatch.setattr(FakeRebuild, "__call__", broken)

    assert send(client, payload).status_code == 400

    # The plate is the fixture plate's too: the refused import let go only of
    # what it added, so the caller still holds the plate it had.
    assert held(client) == {vise_docs["plate"]["key"], vise_docs["root"]["key"]}
    assert stored_keys() == held(client)


def test_a_store_failing_partway_leaves_nothing_kept_and_nothing_held(client, monkeypatch):
    payload, docs = fixture_plate()
    third = [docs[r]["key"] for r in ("plate", "jaw", "screw", "clamp", "root")]
    real = Path.rename
    placed: list[str] = []

    def rename(self, target):
        # The filesystem is the boundary: every move of the third item into the
        # store fails, however often it is tried.
        if Path(target).parent == imported_item_store():
            name = Path(target).name
            if name not in placed:
                placed.append(name)
            if len(placed) >= 3 and name == placed[2]:
                raise OSError(28, "No space left on device")
        return real(self, target)

    monkeypatch.setattr(Path, "rename", rename)

    answer = send(client, payload)

    assert answer.status_code == 500, answer.text
    assert len(placed) == 3 and set(placed) <= set(third)
    assert stored_keys() == set()
    assert held(client) == set()


def test_the_cli_takes_back_the_item_it_placed_when_loading_it_fails(store, tmp_path, monkeypatch):
    payload, _ = fixture_plate()
    path = tmp_path / "fixture-plate.cls"
    path.write_bytes(payload)

    async def failing(store, ledger, item_dir, **kwargs):
        raise RuntimeError("the database went away")

    # Loading is where it fails, after the item is placed in the catalog.
    monkeypatch.setattr(cli_module, "load_house", failing)

    with pytest.raises(RuntimeError, match="went away"):
        main(["import", str(path)], store=store, ledger=Ledger(tmp_path / "ledger.json"))

    assert not list(imported_catalog_root().glob("*/fixture-plate"))
    assert asyncio.run(store.imported_held(owner=LOCAL.key)) == {}
    assert stored_keys() == set()


# --- The seam a build that fetches packages hands its bytes to ---------------


def _placing(store: Store, user: str = LOCAL.key):
    """What a build calling `place_package` passes: a request whose app holds the
    store and the import gate, and the store as ``user`` sees it."""
    asyncio.run(store.init())
    request = SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(import_gate=asyncio.Lock(), store=store))
    )
    return request, ScopedStore(store, Principal(user, "Test user"))


def _place(request, scoped, payload, **kwargs):
    kwargs.setdefault("origin", "the marketplace package listing-1")
    kwargs.setdefault("expected_digest", None)
    return asyncio.run(packages_router.place_package(request, scoped, payload, **kwargs))


def test_place_package_opens_a_format_2_package_as_an_item_whose_version_builds_it(store, rebuilt):
    payload, docs = fixture_plate()
    items = {doc["key"]: item_from_document(doc) for doc in docs.values()}
    flat = flatten(items, docs["root"]["key"])
    request, scoped = _placing(store, "alice")

    result = _place(request, scoped, payload)

    assert result["id"] == "fixture-plate"
    assert result["root"] == docs["root"]["key"]
    keys = {doc["key"] for doc in docs.values()}
    assert set(result["keys"]) == keys
    assert set(asyncio.run(scoped.imported_held())) == keys
    # One version, the flattened script, rebuilt, at the domain's scale, holding
    # the root's node rather than a ladder's.
    (version,) = asyncio.run(store.list_versions(result["project_id"]))
    assert version.code == flat.code
    assert rebuilt.codes == [flat.code]
    assert version.export_scale == 1.0
    assert asyncio.run(store.catalog_node_of(version.id)) == docs["root"]["key"]
    project = asyncio.run(store.get_project(result["project_id"]))
    assert project.current_version_id == version.id


def test_place_package_checks_a_format_2_digest_and_records_the_callers_provenance(store, rebuilt):
    payload, docs = fixture_plate()
    request, scoped = _placing(store, "alice")
    digest = importer.read_cls(payload).canonical_digest

    result = _place(
        request,
        scoped,
        payload,
        recorded={"depot": {"catalog_id": "listing-1"}},
        expected_digest=digest,
    )
    with pytest.raises(HTTPException) as refused:
        _place(request, scoped, payload, expected_digest="0" * 64, overwrite=True)

    assert (result["digest"], result["digest_confirmed"]) == (digest, True)
    assert refused.value.status_code == 400, refused.value.detail
    source = read_source_json(importer.imported_item_dir("fixture-plate", holder="alice"))
    assert source["depot"] == {"catalog_id": "listing-1"}
    assert source["closure"] == {"root": docs["root"]["key"], "digest": digest}
    assert source["installed_by"] == "alice"


def test_place_package_refuses_a_closure_past_the_callers_quota_and_holds_nothing(
    store, monkeypatch, rebuilt
):
    payload, _ = fixture_plate()
    monkeypatch.setattr(importer, "MOST_HELD_ITEMS_PER_SOURCE", 4)
    request, scoped = _placing(store)

    with pytest.raises(HTTPException) as refused:
        _place(request, scoped, payload)

    assert refused.value.status_code == 413, refused.value.detail
    assert asyncio.run(scoped.imported_held()) == {}
    assert stored_keys() == set()
    assert rebuilt.codes == []


def test_place_package_replaces_an_opened_closure_only_when_asked(store, rebuilt):
    payload, docs = fixture_plate()
    request, scoped = _placing(store)
    first = _place(request, scoped, payload)

    with pytest.raises(HTTPException) as refused:
        _place(request, scoped, payload)
    second = _place(request, scoped, payload, overwrite=True)

    assert refused.value.status_code == 409, refused.value.detail
    assert second["id"] == first["id"] == "fixture-plate"
    assert len(list(imported_catalog_root().glob("*/fixture-plate"))) == 1
    assert set(asyncio.run(scoped.imported_held())) == {doc["key"] for doc in docs.values()}


def test_place_package_fills_a_thin_closure_from_the_registered_resolver_or_names_what_is_missing(
    store, rebuilt
):
    _, docs = a_vise()
    plate, root = docs["plate"], docs["root"]
    payload = pack_closure([root, plate], root["key"], meta=META, thin={plate["key"]})
    request, scoped = _placing(store)

    with pytest.raises(HTTPException) as refused:
        _place(request, scoped, payload)
    assert refused.value.status_code == 400
    assert plate["key"] in refused.value.detail
    assert stored_keys() == set()

    files = {
        ITEM_DOCUMENT: document_bytes(plate),
        ITEM_RECIPE: plate["body"]["recipe"].encode("utf-8"),
    }
    register_item_resolver(lambda key: files if key == plate["key"] else None)
    try:
        result = _place(request, scoped, payload)
    finally:
        unregister_item_resolver()

    assert result["root"] == root["key"]
    assert set(asyncio.run(scoped.imported_held())) == {plate["key"], root["key"]}


def _same_id_other_closure() -> tuple[bytes, dict[str, dict]]:
    """A root under the fixture plate's id whose closure keys apart from it."""
    plate = leaf("plate", recipe=PLATE, params=_float_params(w=31.0))
    root = assembly("fixture-plate", [member("plate", plate)])
    return pack_closure([root, plate], root["key"], meta=META), {"plate": plate, "root": root}


def _format_one(tmp_path: Path) -> bytes:
    return packed(write_item(tmp_path / "authored"))


def _counting_closure_writes(monkeypatch) -> list[int]:
    """Count the closures written into the format-2 store."""
    calls: list[int] = []
    real = packages_router.import_closure

    def counted(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(packages_router, "import_closure", counted)
    return calls


@pytest.mark.parametrize("fmt", [1, 2])
def test_place_package_replaces_only_the_callers_own_copy_of_an_id(
    store, rebuilt, tmp_path, monkeypatch, fmt
):
    if fmt == 1:
        first, newer = _format_one(tmp_path / "a"), _format_one(tmp_path / "b")
        item_id = "l-bracket"
    else:
        first, _ = fixture_plate()
        newer, _ = _same_id_other_closure()
        item_id = "fixture-plate"
    request, alice = _placing(store, "alice")
    bob = ScopedStore(store, Principal("bob", "Bob"))
    placed = _place(request, alice, first)

    # Bob's copy of the id is his own, beside alice's: nothing of hers is his
    # to replace, and nothing of hers stands in his way.
    theirs = _place(request, bob, newer, overwrite=True)
    again = _place(request, alice, newer, overwrite=True)

    assert theirs["id"] == again["id"] == item_id
    assert asyncio.run(store.get_project(placed["project_id"])) is None
    owners = {
        asyncio.run(store.get_project(pid)).owner: pid
        for pid in asyncio.run(store.catalog_item_ids())
    }
    assert owners == {"alice": again["project_id"], "bob": theirs["project_id"]}
    for who in ("alice", "bob"):
        assert len(list(received_root(who).glob(f"*/{item_id}"))) == 1
    assert not list(imported_catalog_root().glob(f"*/{item_id}"))


def test_an_item_recording_no_installer_is_replaced_only_by_this_machines_own_user(
    store, rebuilt, tmp_path
):
    payload = _format_one(tmp_path)
    request, alice = _placing(store, "alice")
    local = ScopedStore(store, LOCAL)
    _place(request, local, payload)
    # As an item placed in the shared catalogue before installers were recorded has it.
    source_path = importer.imported_item_dir("l-bracket", holder=SHARED) / "source.json"
    source = json.loads(source_path.read_text())
    del source["installed_by"]
    source_path.write_text(json.dumps(source))

    with pytest.raises(HTTPException) as refused:
        _place(request, alice, payload, overwrite=True)
    replaced = _place(request, local, payload, overwrite=True)

    assert refused.value.status_code == 403, refused.value.detail
    assert replaced["id"] == "l-bracket"
    assert (
        read_source_json(importer.imported_item_dir("l-bracket", holder=SHARED))["installed_by"]
        == LOCAL.key
    )


def test_place_package_refuses_a_taken_id_before_writing_any_of_the_closure(
    store, rebuilt, monkeypatch
):
    first, _ = fixture_plate()
    newer, newer_docs = _same_id_other_closure()
    request, alice = _placing(store, "alice")
    _place(request, alice, first)
    held_before = asyncio.run(alice.imported_held())
    writes = _counting_closure_writes(monkeypatch)

    with pytest.raises(HTTPException) as refused:
        _place(request, alice, newer)

    assert refused.value.status_code == 409, refused.value.detail
    assert writes == []
    assert asyncio.run(alice.imported_held()) == held_before
    assert newer_docs["plate"]["key"] not in stored_keys()


def test_the_route_refuses_a_taken_root_id_in_the_request(client):
    payload, _ = fixture_plate()
    assert send(client, payload).status_code == 200

    started = client.post(
        "/packages/import", content=payload, headers={"Content-Type": "application/octet-stream"}
    )

    assert started.status_code == 409, started.text


@pytest.mark.parametrize("fmt", [1, 2])
def test_place_package_gives_up_its_wait_for_the_gate_at_its_deadline(
    store, rebuilt, tmp_path, monkeypatch, fmt
):
    payload = _format_one(tmp_path) if fmt == 1 else fixture_plate()[0]
    request, scoped = _placing(store)
    monkeypatch.setattr(packages_router, "IMPORT_TURN_SECS", 0.2)

    async def go():
        await request.app.state.import_gate.acquire()
        try:
            return await asyncio.wait_for(
                packages_router.place_package(
                    request, scoped, payload, origin="o", expected_digest=None
                ),
                10,
            )
        finally:
            request.app.state.import_gate.release()

    with pytest.raises(HTTPException) as refused:
        asyncio.run(go())

    assert refused.value.status_code == 503, refused.value.detail
    assert "Retry-After" in refused.value.headers
    assert rebuilt.codes == []
    assert asyncio.run(scoped.imported_held()) == {}


def test_place_package_stops_waiting_for_the_gate_when_the_app_begins_closing(store, rebuilt):
    payload, _ = fixture_plate()
    request, scoped = _placing(store)

    async def go():
        await request.app.state.import_gate.acquire()
        try:
            placing = asyncio.ensure_future(
                packages_router.place_package(
                    request, scoped, payload, origin="o", expected_digest=None
                )
            )
            await asyncio.sleep(0.5)
            packages_router.import_jobs(request.app).begin_closing()
            return await asyncio.wait_for(placing, 60)
        finally:
            request.app.state.import_gate.release()

    with pytest.raises(HTTPException) as refused:
        asyncio.run(go())

    assert refused.value.status_code == 503, refused.value.detail
    assert "shutting down" in refused.value.detail
    assert rebuilt.codes == []


def test_place_package_takes_a_place_among_the_packages_arriving(store, rebuilt, monkeypatch):
    payload, _ = fixture_plate()
    request, scoped = _placing(store)
    monkeypatch.setattr(packages_router, "IMPORT_ADMISSION_TIMEOUT", 0.1)

    async def go():
        full = asyncio.BoundedSemaphore(packages_router.MAX_CONCURRENT_IMPORTS)
        for _ in range(packages_router.MAX_CONCURRENT_IMPORTS):
            await full.acquire()
        request.app.state.import_admissions = full
        try:
            return await packages_router.place_package(
                request, scoped, payload, origin="o", expected_digest=None
            )
        finally:
            assert full.locked()

    with pytest.raises(HTTPException) as refused:
        asyncio.run(go())

    assert refused.value.status_code == 503, refused.value.detail
    assert "Retry-After" in refused.value.headers
    assert rebuilt.codes == []


def test_place_package_gives_its_place_back_when_it_is_done(store, rebuilt):
    payload, _ = fixture_plate()
    request, scoped = _placing(store)

    _place(request, scoped, payload)
    with pytest.raises(HTTPException):
        _place(request, scoped, payload)

    admissions = request.app.state.import_admissions
    assert admissions._value == packages_router.MAX_CONCURRENT_IMPORTS


@pytest.mark.parametrize(
    "recorded",
    [
        {"depot": {"catalog_id": "x" * 20_000}},
        {"depot": {"catalog_id": float("nan")}},
        {"depot": {"catalog_id": object()}},
        {1: {"catalog_id": "listing-1"}},
        ["depot"],
        {"installed_by": "alice"},
    ],
    ids=["too-large", "nan", "not-json", "key-not-text", "not-a-mapping", "engine-key"],
)
def test_place_package_refuses_a_recorded_it_cannot_keep(store, rebuilt, tmp_path, recorded):
    request, scoped = _placing(store)

    with pytest.raises((ValueError, HTTPException)) as refused:
        _place(request, scoped, _format_one(tmp_path), recorded=recorded)

    if isinstance(refused.value, HTTPException):
        assert refused.value.status_code == 400, refused.value.detail
    assert rebuilt.codes == []
    assert not list(imported_catalog_root().glob("*/l-bracket"))


# --- Removing a received item: only its installer may ------------------------


def _forget_installer(item_id: str) -> None:
    """Make the item read as one placed before installers were recorded."""
    source_path = importer.imported_item_dir(item_id, holder=SHARED) / "source.json"
    source = json.loads(source_path.read_text())
    del source["installed_by"]
    source_path.write_text(json.dumps(source))


def test_a_received_item_is_removed_only_by_the_caller_who_installed_it(client, two_callers):
    payload, _ = fixture_plate()
    assert send(client, payload).status_code == 200  # placed by alice

    # Not bob's to see, so not his to remove: the same answer as an id nobody holds.
    refused = client.delete("/catalog/fixture-plate", headers=as_user("bob"))

    assert refused.status_code == 404, refused.text
    assert "alice" not in refused.json()["detail"]
    assert importer.imported_item_dir("fixture-plate", holder="alice") is not None
    assert "fixture-plate" in client.portal.call(client.app.state.store.catalog_item_ids).values()
    removed = client.delete("/catalog/fixture-plate", headers=as_user("alice"))
    assert removed.status_code == 204, removed.text
    assert importer.imported_item_dir("fixture-plate", holder="alice") is None


def test_an_item_recording_no_installer_is_not_removed_by_a_named_caller(client):
    payload, _ = fixture_plate()
    assert send(client, payload).status_code == 200  # by this machine's own user: shared
    _forget_installer("fixture-plate")
    register_principal_resolver(lambda request: Principal("alice", "Test user"))
    try:
        refused = client.delete("/catalog/fixture-plate")
    finally:
        unregister_principal_resolver()

    assert refused.status_code == 403, refused.text
    assert importer.imported_item_dir("fixture-plate", holder=SHARED) is not None


def test_an_item_recording_no_installer_is_removed_by_this_machines_own_user(client):
    payload, _ = fixture_plate()
    assert send(client, payload).status_code == 200
    _forget_installer("fixture-plate")

    removed = client.delete("/catalog/fixture-plate")

    assert removed.status_code == 204, removed.text
    assert importer.imported_item_dir("fixture-plate", holder=SHARED) is None


def test_a_removal_gives_up_its_wait_for_the_gate_at_its_deadline(client, monkeypatch):
    monkeypatch.setattr(packages_router, "IMPORT_TURN_SECS", 0.3)
    payload, _ = fixture_plate()
    assert send(client, payload).status_code == 200
    gate = client.app.state.import_gate
    client.portal.call(gate.acquire)
    try:
        refused = client.delete("/catalog/fixture-plate")
    finally:
        client.portal.call(gate.release)

    assert refused.status_code == 503, refused.text
    assert "Retry-After" in refused.headers
    assert "Nothing was" in refused.json()["detail"]
    assert importer.imported_item_dir("fixture-plate", holder=SHARED) is not None


def test_one_caller_holds_at_most_one_place_among_the_packages_arriving(
    store, rebuilt, monkeypatch
):
    payload, _ = fixture_plate()
    request, alice = _placing(store, "alice")
    bob = ScopedStore(store, Principal("bob", "Bob"))
    monkeypatch.setattr(packages_router, "IMPORT_TURN_SECS", 1.0)

    async def go():
        gate = request.app.state.import_gate
        await gate.acquire()
        try:
            first = asyncio.ensure_future(
                packages_router.place_package(
                    request, alice, payload, origin="o", expected_digest=None
                )
            )
            await asyncio.sleep(0.3)
            answers = []
            for who in (alice, bob):
                try:
                    await packages_router.place_package(
                        request, who, payload, origin="o", expected_digest=None
                    )
                except HTTPException as exc:
                    answers.append(exc)
            first_answer = await asyncio.gather(first, return_exceptions=True)
            return answers, first_answer[0]
        finally:
            gate.release()

    (second, others), first = asyncio.run(go())

    assert second.status_code == 429, second.detail
    assert "Retry-After" in second.headers
    # Another caller is not held to alice's place: bob waited for the gate.
    assert others.status_code == 503, others.detail
    assert first.status_code == 503
    assert request.app.state.import_admissions._value == packages_router.MAX_CONCURRENT_IMPORTS


# --- a kit's reading and the import gate ---------------------------------------------------


def test_a_removal_does_not_wait_behind_a_kit_still_being_read(client, rebuilt, monkeypatch):
    """Reading a kit's code is the long part of its import, and of a sender's
    making: it is done before the import gate is asked for, so what else waits
    on that gate, a catalogue removal here, is not kept behind it."""
    payload, _ = fixture_plate()
    assert send(client, payload).status_code == 200
    reading, go_on = threading.Event(), threading.Event()
    real = packages_router.opened

    def held(package):
        reading.set()
        assert go_on.wait(60)
        return real(package)

    monkeypatch.setattr(packages_router, "opened", held)
    # A removal kept waiting is answered as busy within the test, not after it.
    monkeypatch.setattr(packages_router, "IMPORT_TURN_SECS", 3.0)
    vise, _ = a_vise()
    started = client.post(
        "/packages/import", content=vise, headers={"Content-Type": "application/octet-stream"}
    )
    try:
        assert started.status_code == 202, started.text
        assert reading.wait(60)
        removed = client.delete("/catalog/fixture-plate")
    finally:
        go_on.set()

    assert removed.status_code in (200, 204), removed.text
    assert settled(client, started).status_code == 200


def test_an_import_whose_turn_at_reading_does_not_come_is_a_busy_job_to_send_again(
    client, rebuilt, monkeypatch
):
    monkeypatch.setattr(confined, "MOST_WAIT_IN_A_JOB", 0.05)
    payload, _ = fixture_plate()

    with confined._ONE_AT_A_TIME:
        answer = send(client, payload)

    assert answer.status_code == 503, answer.text
    assert "busy reading other code" in answer.json()["detail"]
    assert "Retry-After" in answer.headers
    assert send(client, payload).status_code == 200


def test_a_system_that_cannot_limit_a_reading_answers_that_imports_are_not_available(
    client, rebuilt, monkeypatch
):
    """Said as what it is, a thing this machine does not do, rather than as a
    failure of the request."""
    monkeypatch.setattr(confined, "unsupported", lambda: "packages cannot be imported here")
    payload, _ = fixture_plate()

    answer = send(client, payload)

    assert answer.status_code == 501, answer.text
    assert answer.json()["detail"] == "packages cannot be imported here"


def test_a_kit_s_opened_step_is_held_to_the_kit_s_own_ceiling_on_what_it_keeps(client, monkeypatch):
    # Held to a package's ceiling, lowered here to less than the stand-in's
    # files, the kit would be refused once built: its step has its own.
    monkeypatch.setattr(importer._rebuild_caps, "MOST_KEPT_BYTES", 10)
    payload, _ = fixture_plate()

    answer = send(client, payload)

    assert answer.status_code == 200, answer.text
