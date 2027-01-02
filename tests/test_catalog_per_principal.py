"""Each principal's own received catalogue, on a build that hosts several people.

The marketplace is the one shared place; what a principal receives from it is
theirs, as a local install's catalogue is its user's. What this machine's own
user places — the command line on a hosted build — stays in the shared
catalogue, in front of everyone. These go through the API with a resolver
registered the way an add-on registers one.
"""

from __future__ import annotations

import asyncio
import shutil
import time
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from backend.app import create_app
from backend.routers import packages as packages_router
from cadless.catalog import importer
from cadless.catalog.holders import SHARED, received_root
from cadless.catalog.importer import import_package, read_cls
from cadless.catalog.ledger import Ledger
from cadless.catalog.loader import load_house
from cadless.config import settings
from cadless.identity import (
    SYSTEM_KEY,
    UNSCOPED,
    Principal,
    register_principal_resolver,
)
from cadless.identity import unregister_principal_resolver as _unregister
from cadless.scoped_store import ScopedStore
from cadless.store import Store
from tests.cls_fixtures import packed, rebuild_without_a_worker, write_item
from tests.depot_origin import DEPOT_CATALOG_ID
from tests.import_jobs import SETTLE_WITHIN_SECS

HEADER = "X-Test-Principal"
ALICE, BOB = "platform:alice", "platform:bob"


def _by_header(request):
    return Principal(request.headers.get(HEADER, "platform:anonymous"))


def as_(who: str) -> dict[str, str]:
    return {HEADER: who}


@pytest.fixture
def hosted(tmp_path, monkeypatch):
    """A build hosting several people, with nothing bundled."""
    monkeypatch.setattr(settings, "catalog_root", tmp_path / "catalog")
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    (tmp_path / "data").mkdir()
    rebuild_without_a_worker(monkeypatch)
    store = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "artifacts")
    asyncio.run(store.init())
    register_principal_resolver(_by_header)
    try:
        with TestClient(create_app(store=store)) as client:
            yield client, store
    finally:
        _unregister()


def _bracket(tmp_path: Path, *, size: int = 10) -> bytes:
    """A package of the item ``l-bracket``; ``size`` tells two of them apart."""
    source = f"from build123d import Box\n\nresult = Box({size}, 10, 10)\n"
    return packed(write_item(tmp_path / f"authored-{size}", step_source=source))


def _started(client: TestClient, payload: bytes, who: str) -> httpx.Response:
    return client.post(
        "/packages/import",
        content=payload,
        headers={"Content-Type": "application/octet-stream", **as_(who)},
    )


def _settled(client: TestClient, started: httpx.Response, who: str) -> httpx.Response:
    """What ``who``'s import settles on, read as ``who``: a job is its starter's."""
    if started.status_code != 202:
        return started
    job_id = started.json()["id"]
    give_up = time.monotonic() + SETTLE_WITHIN_SECS
    while True:
        job = client.get(f"/packages/import/{job_id}", headers=as_(who)).json()
        if job["state"] == "done":
            return httpx.Response(200, json=job["result"])
        if job["state"] == "refused":
            return httpx.Response(job["status"], json={"detail": job["detail"]})
        assert time.monotonic() < give_up, f"import job {job_id} never settled"
        time.sleep(0.01)


def place(client: TestClient, payload: bytes, who: str) -> httpx.Response:
    return _settled(client, _started(client, payload, who), who)


def listed(client: TestClient, who: str) -> dict[str, dict]:
    answer = client.get("/catalog", headers=as_(who))
    assert answer.status_code == 200, answer.text
    return {item["house_id"]: item for item in answer.json()["items"]}


def _shared(client: TestClient, store: Store, tmp_path: Path) -> int:
    """Put ``l-bracket`` in the shared catalogue, as the command line does."""
    placed = import_package(read_cls(_bracket(tmp_path, size=8)), origin="a file")
    ledger = Ledger(Path(store.db_path).parent / "catalog-ledger.json")
    return client.portal.call(load_house, store, ledger, placed.item_dir)


def test_a_principal_s_received_item_is_listed_and_found_for_them_alone(hosted, tmp_path):
    client, _ = hosted

    assert place(client, _bracket(tmp_path), ALICE).status_code == 200

    assert "l-bracket" in listed(client, ALICE)
    assert "l-bracket" not in listed(client, BOB)
    # With the details their own ledger keeps of it.
    assert listed(client, ALICE)["l-bracket"]["steps"] == 1
    for who, expected in ((ALICE, 1), (BOB, 0)):
        searched = client.get("/catalog", params={"q": "bracket"}, headers=as_(who)).json()
        assert len(searched["items"]) == expected
        found = client.get("/catalog/items", params={"limit": 50}, headers=as_(who)).json()
        ids = {s["catalog_item_id"] for item in found["items"] for s in item["sources"]}
        assert ("l-bracket" in ids) is bool(expected)


def test_a_second_principal_receives_the_same_id_and_keeps_it_when_the_first_removes_theirs(
    hosted, tmp_path
):
    client, store = hosted
    alice = place(client, _bracket(tmp_path), ALICE)
    bob = place(client, _bracket(tmp_path, size=12), BOB)
    assert (alice.status_code, bob.status_code) == (200, 200), (alice.text, bob.text)

    removed = client.delete("/catalog/l-bracket", headers=as_(ALICE))

    assert removed.status_code == 204, removed.text
    assert "l-bracket" not in listed(client, ALICE)
    kept = listed(client, BOB)["l-bracket"]
    assert kept["project_id"] == bob.json()["project_id"]
    assert asyncio.run(store.get_project(alice.json()["project_id"])) is None
    assert importer.imported_item_dir("l-bracket", holder=BOB) is not None
    assert importer.imported_item_dir("l-bracket", holder=ALICE) is None


def test_two_principals_placing_one_id_at_once_each_get_their_own_copy(hosted, tmp_path):
    client, store = hosted
    started = {
        ALICE: _started(client, _bracket(tmp_path), ALICE),
        BOB: _started(client, _bracket(tmp_path, size=12), BOB),
    }

    answers = {who: _settled(client, job, who) for who, job in started.items()}

    assert {who: a.status_code for who, a in answers.items()} == {ALICE: 200, BOB: 200}
    for who, size in ((ALICE, 10), (BOB, 12)):
        project = asyncio.run(store.get_project(answers[who].json()["project_id"]))
        assert project.owner == who
        (version,) = asyncio.run(store.list_versions(project.id))
        assert f"Box({size}," in version.code
        ledger = Ledger(Path(store.db_path).parent / "catalog-ledger.json").for_holder(who)
        assert ledger.get("l-bracket") is not None


def test_a_principal_customises_their_own_received_item_as_a_copy_of_it(hosted, tmp_path):
    """Their item's files are rebuilt ones, vouched for by their own catalogue:
    neither a preview of it nor a copy of it is refused."""
    client, _ = hosted
    placed = place(client, _bracket(tmp_path), ALICE).json()

    shown = listed(client, ALICE)["l-bracket"]
    copied = client.post(f"/projects/{placed['project_id']}/clone", json={}, headers=as_(ALICE))

    assert shown["unverified"] is False
    assert copied.status_code == 201, copied.text
    assert copied.json()["is_catalog"] is False


def _placing(store: Store, who: str):
    """``place_package``'s arguments as a request from ``who`` has them."""
    request = SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(import_gate=asyncio.Lock(), store=store))
    )
    return request, ScopedStore(store, Principal(who, ""))


def test_a_principal_s_held_origins_name_their_own_items(hosted, tmp_path, depot_origin):
    client, store = hosted
    request, scoped = _placing(store, ALICE)
    client.portal.call(
        partial(
            packages_router.place_package,
            request,
            scoped,
            _bracket(tmp_path),
            origin="a listing",
            expected_digest=None,
            recorded={"depot": {"catalog_id": DEPOT_CATALOG_ID}},
        )
    )

    held = {
        who: client.get("/catalog/origins/depot", headers=as_(who)).json()["items"]
        for who in (ALICE, BOB)
    }

    assert [item["catalog_id"] for item in held[ALICE]] == [DEPOT_CATALOG_ID]
    assert held[BOB] == []


def test_a_principal_s_replacement_changes_only_their_copy(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "catalog_root", tmp_path / "catalog")
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    rebuild_without_a_worker(monkeypatch)
    store = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "artifacts")
    asyncio.run(store.init())

    def put(who: str, size: int, **kwargs):
        request, scoped = _placing(store, who)
        return asyncio.run(
            packages_router.place_package(
                request,
                scoped,
                _bracket(tmp_path, size=size),
                origin="a listing",
                expected_digest=None,
                **kwargs,
            )
        )

    put(ALICE, 10)
    bob = put(BOB, 12)
    replaced = put(ALICE, 14, overwrite=True)

    codes = {
        who: asyncio.run(store.list_versions(pid))[-1].code
        for who, pid in ((ALICE, replaced["project_id"]), (BOB, bob["project_id"]))
    }
    assert "Box(14," in codes[ALICE]
    assert "Box(12," in codes[BOB]


def test_an_item_of_the_shared_catalogue_is_everyones_and_none_of_theirs_to_change(
    hosted, tmp_path
):
    client, store = hosted
    shared_pid = _shared(client, store, tmp_path)

    taken = place(client, _bracket(tmp_path), ALICE)
    refused = client.delete("/catalog/l-bracket", headers=as_(ALICE))

    assert taken.status_code == 409, taken.text
    assert refused.status_code == 403, refused.text
    for who in (ALICE, BOB):
        item = listed(client, who)["l-bracket"]
        assert (item["project_id"], item["removable"], item["unverified"]) == (
            shared_pid,
            False,
            False,
        )
    assert asyncio.run(store.get_project(shared_pid)).owner == SYSTEM_KEY
    assert importer.imported_item_dir("l-bracket", holder=SHARED) is not None
    assert received_root(SHARED) == settings.data_dir / "imported-catalog"


def test_a_shared_item_naming_a_principal_as_installer_is_not_theirs_to_replace(hosted, tmp_path):
    """One an earlier release placed for them and a start could not move: it is
    read by everyone, so replacing it is not theirs, as removing it is not."""
    client, store = hosted
    placed = import_package(
        read_cls(_bracket(tmp_path, size=8)), origin="a file", installed_by=ALICE
    )
    ledger = Ledger(Path(store.db_path).parent / "catalog-ledger.json")
    shared_pid = client.portal.call(load_house, store, ledger, placed.item_dir)
    request, scoped = _placing(store, ALICE)

    with pytest.raises(HTTPException) as refused:
        client.portal.call(
            partial(
                packages_router.place_package,
                request,
                scoped,
                _bracket(tmp_path, size=14),
                origin="a listing",
                expected_digest=None,
                overwrite=True,
            )
        )

    assert refused.value.status_code == 403
    assert importer.imported_item_dir("l-bracket", holder=SHARED) == placed.item_dir
    assert importer.imported_item_dir("l-bracket", holder=ALICE) is None
    assert listed(client, BOB)["l-bracket"]["project_id"] == shared_pid


def test_a_principal_s_own_copy_is_the_one_listed_beside_a_bundled_one_of_its_id(hosted, tmp_path):
    """A later image ships an item of an id a visitor already received."""
    client, store = hosted
    own = place(client, _bracket(tmp_path), ALICE).json()["project_id"]
    bundled = write_item(settings.domain_catalog_dir("mechanical"))
    ledger = Ledger(Path(store.db_path).parent / "catalog-ledger.json")
    bundled_pid = client.portal.call(load_house, store, ledger, bundled)

    rows = client.get("/catalog", headers=as_(ALICE)).json()["items"]
    removed = client.delete("/catalog/l-bracket", headers=as_(ALICE))
    after = listed(client, ALICE)["l-bracket"]

    assert [(r["project_id"], r["removable"]) for r in rows if r["house_id"] == "l-bracket"] == [
        (own, True)
    ]
    assert removed.status_code == 204, removed.text
    assert (after["project_id"], after["removable"]) == (bundled_pid, False)


def test_a_principal_removes_their_own_copy_whose_files_are_gone_beside_a_shared_one(
    hosted, tmp_path
):
    """What is left of their own copy is judged by their own catalogue: the
    shared one holding an item of the id says nothing of it."""
    client, store = hosted
    settings.catalog_root.mkdir()  # the catalog the app ships, there to be read
    own = place(client, _bracket(tmp_path), ALICE).json()["project_id"]
    shared_pid = _shared(client, store, tmp_path)
    shutil.rmtree(importer.imported_item_dir("l-bracket", holder=ALICE))

    row = listed(client, ALICE)["l-bracket"]
    removed = client.delete("/catalog/l-bracket", headers=as_(ALICE))

    assert (row["project_id"], row["files_missing"], row["removable"]) == (own, True, True)
    # Nothing of theirs is left to vouch for it, whatever the shared one is.
    assert row["unverified"] is True
    assert removed.status_code == 204, removed.text
    assert listed(client, ALICE)["l-bracket"]["project_id"] == shared_pid


def _own_catalogue_item(store: Store, owner: str) -> tuple[int, int]:
    """A catalogue project filed under ``owner``, as their received item loads."""

    async def make():
        project = await store.create_project("Alice's kit", catalog_item_id="kit", owner=owner)
        version = await store.add_version(project.id, "make it", "result = 1\n", True, owner=owner)
        return project.id, version.id

    return asyncio.run(make())


# Every route that changes a project, as its owner would call it. The node
# routes change a version through one gate, which the node API's own tests hold
# for a catalogue project its owner reads.
WRITES = [
    ("patch", "/projects/{pid}", {"name": "mine now"}),
    ("delete", "/projects/{pid}", None),
    ("post", "/projects/{pid}/revert", {}),
    ("post", "/projects/{pid}/current", {"version_id": "{vid}"}),
    ("post", "/versions/{vid}/rerun", None),
    ("post", "/versions/{vid}/reparametrize", {"params": {}}),
    ("post", "/projects/{pid}/generate", {"prompt": "taller"}),
    ("post", "/projects/{pid}/chat", {"message": "taller"}),
]


@pytest.mark.parametrize(("method", "path", "body"), WRITES, ids=[f"{m} {p}" for m, p, _ in WRITES])
def test_a_principal_s_own_catalogue_item_is_read_only_to_them(hosted, method, path, body):
    client, store = hosted
    pid, vid = _own_catalogue_item(store, ALICE)
    url = path.format(pid=pid, vid=vid)
    if body is not None:
        body = {k: (vid if v == "{vid}" else v) for k, v in body.items()}
        answer = client.request(method.upper(), url, json=body, headers=as_(ALICE))
    else:
        answer = client.request(method.upper(), url, headers=as_(ALICE))
    assert answer.status_code == 403, answer.text
    assert "read-only" in answer.json()["detail"]


def test_a_start_loads_each_principal_s_items_under_them_and_gives_them_theirs(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(settings, "catalog_root", tmp_path / "catalog")
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    rebuild_without_a_worker(monkeypatch)
    # On disk before the start: one item in alice's own catalogue, and one an
    # earlier release placed in the shared catalogue for bob.
    import_package(read_cls(_bracket(tmp_path)), origin="a file", holder=ALICE)
    shared = write_item(tmp_path / "authored-shared", "bobs-kit")
    import_package(read_cls(packed(shared)), origin="a file", installed_by=BOB)
    store = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "artifacts")
    register_principal_resolver(_by_header)
    try:
        with TestClient(create_app(store=store)) as client:
            seen = {who: listed(client, who) for who in (ALICE, BOB, "platform:carol")}
    finally:
        _unregister()

    assert sorted(seen[ALICE]) == ["l-bracket"]
    assert sorted(seen[BOB]) == ["bobs-kit"]
    assert seen["platform:carol"] == {}
    owners = {
        item: asyncio.run(store.get_project(pid)).owner
        for pid, item in asyncio.run(store.catalog_item_ids()).items()
    }
    assert owners == {"l-bracket": ALICE, "bobs-kit": BOB}


def _start_counting_marks(tmp_path: Path, monkeypatch, principals: list[str]) -> int:
    """How often a start reads every catalog item the store marks, whoever's,
    with each of ``principals`` holding an item of their own. A read of one
    holder's rows is not counted: those grow with what that holder holds."""
    monkeypatch.setattr(settings, "catalog_root", tmp_path / "catalog")
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    payload = _bracket(tmp_path)
    for who in principals:
        import_package(read_cls(payload), origin="a file", holder=who)
    store = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "artifacts")
    reads = 0
    marks = Store.catalog_item_ids

    async def counted(self, *args, **kwargs):
        nonlocal reads
        reads += kwargs.get("owner", UNSCOPED) is UNSCOPED
        return await marks(self, *args, **kwargs)

    monkeypatch.setattr(Store, "catalog_item_ids", counted)
    with TestClient(create_app(store=store)):
        pass
    monkeypatch.setattr(Store, "catalog_item_ids", marks)
    assert len(asyncio.run(store.catalog_item_ids())) == len(principals)
    return reads


def test_a_start_reads_the_marked_items_no_more_often_for_more_principals(tmp_path, monkeypatch):
    """Whoever can make accounts can make principals: a start's cost in reads
    of the whole catalog must not grow with them."""
    rebuild_without_a_worker(monkeypatch)
    one = _start_counting_marks(tmp_path / "one", monkeypatch, [ALICE])
    three = _start_counting_marks(tmp_path / "three", monkeypatch, [ALICE, BOB, "platform:carol"])

    assert three == one
