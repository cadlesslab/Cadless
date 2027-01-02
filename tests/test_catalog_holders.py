"""Whose received catalogue a directory is: the shared one, or one principal's."""

import asyncio
import json
import logging
import sqlite3

import pytest

from cadless.catalog import holders, importer, loader
from cadless.catalog.holders import (
    SHARED,
    claim_root,
    holder_for,
    holder_of,
    holder_roots,
    received_root,
    received_roots_seen_by,
)
from cadless.catalog.importer import (
    CatalogImportConflict,
    import_package,
    imported_catalog_root,
    read_cls,
)
from cadless.catalog.ledger import Ledger, LedgerBusy, LedgerUnreadable
from cadless.catalog.loader import load_house, remove_imported_house
from cadless.config import settings
from cadless.identity import LOCAL, SYSTEM_KEY
from cadless.scoped_store import BuildStore
from cadless.store import Store
from tests.cls_fixtures import packed, rebuild_without_a_worker, write_item
from tests.test_catalog_import import package


def test_this_machine_and_the_build_hold_the_shared_catalogue_where_it_always_was():
    assert holder_for(LOCAL.key) == SHARED
    assert holder_for(SYSTEM_KEY) == SHARED
    assert received_root(SHARED) == settings.data_dir / "imported-catalog"
    assert received_root(SHARED) == imported_catalog_root()


def test_any_other_principal_holds_a_catalogue_of_its_own():
    assert holder_for("platform:alice") == "platform:alice"
    alice, bob = received_root("platform:alice"), received_root("platform:bob")
    assert alice != bob
    assert received_root(SHARED) not in (alice, bob)
    assert not alice.is_relative_to(received_root(SHARED))


def test_a_key_that_reads_as_a_path_is_one_folder_under_the_root():
    key = "../" * 40 + "a/b"
    key = key + "x" * (200 - len(key))
    root = received_root(key)
    assert root.parent == settings.data_dir / holders.PRINCIPALS_DIRNAME
    assert "/" not in root.name and ".." not in root.name


def test_a_principal_sees_its_own_received_root_before_the_shared_one():
    assert received_roots_seen_by("platform:alice") == (
        received_root("platform:alice"),
        received_root(SHARED),
    )
    assert received_roots_seen_by(SHARED) == (received_root(SHARED),)


def test_a_claimed_root_is_listed_with_the_key_that_claimed_it():
    claim_root("platform:alice")
    claim_root("platform:bob")
    listed = dict(holder_roots())
    assert listed[SHARED] == received_root(SHARED)
    assert listed["platform:alice"] == received_root("platform:alice")
    assert listed["platform:bob"] == received_root("platform:bob")
    assert list(dict(holder_roots()))[0] == SHARED


def test_a_folder_whose_owner_does_not_digest_to_its_name_is_passed_over(caplog):
    root = claim_root("platform:alice")
    (root / holders.OWNER_FILE).write_text(json.dumps({"key": "platform:mallory"}))
    stray = received_root("platform:x").parent / "p-not-a-digest"
    stray.mkdir()
    with caplog.at_level(logging.WARNING):
        listed = dict(holder_roots())
    assert set(listed) == {SHARED}
    with pytest.raises(ValueError):
        holder_of(root / "parts" / "bracket")


def test_claiming_a_root_another_key_names_is_refused():
    root = claim_root("platform:alice")
    (root / holders.OWNER_FILE).write_text(json.dumps({"key": "platform:mallory"}))
    with pytest.raises(ValueError):
        claim_root("platform:alice")


def test_which_holder_a_directory_belongs_to():
    claim_root("platform:alice")
    assert holder_of(received_root(SHARED) / "parts" / "bracket") == SHARED
    assert holder_of(received_root("platform:alice") / "parts" / "bracket") == "platform:alice"
    assert holder_of(settings.catalog_root / "parts" / "bracket") is None


def test_each_holder_keeps_a_ledger_of_its_own_beside_the_shared_one(tmp_path):
    shared = Ledger(tmp_path / "catalog-ledger.json")
    assert shared.for_holder(SHARED).path == shared.path
    alice = shared.for_holder("platform:alice")
    bob = shared.for_holder("platform:bob")
    assert alice.path.parent.parent == tmp_path
    assert len({shared.path, alice.path, bob.path}) == 3
    alice.record("bracket", 1, name="Alice's")
    assert shared.get("bracket") is None and bob.get("bracket") is None


@pytest.fixture
def importing(monkeypatch, tmp_path):
    """Imports rebuilt by a stand-in, beside no bundled catalogue."""
    rebuild_without_a_worker(monkeypatch)
    monkeypatch.setattr(settings, "catalog_root", tmp_path / "bundled")


def test_two_principals_each_receive_an_item_of_one_id_into_their_own_roots(importing, tmp_path):
    alice = import_package(package(tmp_path), origin="a file", holder="platform:alice")
    bob = import_package(package(tmp_path), origin="a file", holder="platform:bob")
    assert alice.item_dir.is_relative_to(received_root("platform:alice"))
    assert bob.item_dir.is_relative_to(received_root("platform:bob"))
    assert dict(holder_roots()).keys() >= {"platform:alice", "platform:bob"}
    assert not imported_catalog_root().exists() or not any(imported_catalog_root().iterdir())


def test_a_principal_is_refused_an_id_the_shared_catalogue_holds(importing, tmp_path):
    import_package(package(tmp_path), origin="a file")
    with pytest.raises(CatalogImportConflict):
        import_package(package(tmp_path), origin="a file", holder="platform:alice")


def test_the_shared_catalogue_is_not_refused_an_id_a_principal_holds(importing, tmp_path):
    import_package(package(tmp_path), origin="a file", holder="platform:alice")
    shared = import_package(package(tmp_path), origin="a file")
    assert shared.item_dir.is_relative_to(imported_catalog_root())


def _store(tmp_path) -> Store:
    store = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "artifacts")
    asyncio.run(store.init())
    return store


def test_each_holder_loads_and_removes_only_its_own_copy(importing, tmp_path):
    store, ledger = _store(tmp_path), Ledger(tmp_path / "catalog-ledger.json")
    alice = import_package(package(tmp_path), origin="a file", holder="platform:alice")
    bob = import_package(package(tmp_path), origin="a file", holder="platform:bob")
    alice_pid = asyncio.run(load_house(store, ledger, alice.item_dir))
    bob_pid = asyncio.run(load_house(store, ledger, bob.item_dir))
    assert asyncio.run(store.get_project(alice_pid)).owner == "platform:alice"
    assert asyncio.run(store.get_project(bob_pid)).owner == "platform:bob"
    assert ledger.get("l-bracket") is None
    assert ledger.for_holder("platform:alice").get("l-bracket") is not None

    assert asyncio.run(remove_imported_house(store, ledger, "l-bracket", holder="platform:alice"))

    assert asyncio.run(store.get_project(alice_pid)) is None
    assert not alice.item_dir.exists()
    assert asyncio.run(store.get_project(bob_pid)) is not None
    assert bob.item_dir.exists()
    assert ledger.for_holder("platform:bob").get("l-bracket") is not None


def test_a_shared_item_is_read_by_every_principal_and_removed_by_none_of_them(importing, tmp_path):
    store, ledger = _store(tmp_path), Ledger(tmp_path / "catalog-ledger.json")
    shared = import_package(package(tmp_path), origin="a file")
    pid = asyncio.run(load_house(store, ledger, shared.item_dir))
    assert asyncio.run(store.get_project(pid)).owner == SYSTEM_KEY
    assert (
        asyncio.run(store.project_id_for_catalog_item("l-bracket", owner="platform:alice")) == pid
    )

    assert not asyncio.run(
        remove_imported_house(store, ledger, "l-bracket", holder="platform:alice")
    )
    assert shared.item_dir.exists()
    assert asyncio.run(store.get_project(pid)) is not None


def test_a_start_puts_back_a_principal_s_copy_a_cut_short_replacement_set_aside(
    importing, tmp_path
):
    store, ledger = _store(tmp_path), Ledger(tmp_path / "catalog-ledger.json")
    alice = import_package(package(tmp_path), origin="a file", holder="platform:alice")
    pid = asyncio.run(load_house(store, ledger, alice.item_dir))
    asyncio.run(
        store.set_catalog_item_id(pid, loader._SET_ASIDE + "l-bracket", owner="platform:alice")
    )

    asyncio.run(loader.settle_set_aside(store, ledger))

    held = store.project_id_for_catalog_item("l-bracket", owner="platform:alice", own=True)
    assert asyncio.run(held) == pid


def test_a_principal_s_copy_loads_beside_a_shared_one_of_its_id(importing, tmp_path):
    """The principal's copy arrived first, and the shared catalogue received the
    same id after; loading the principal's must not take the build's row for its
    own."""
    store, ledger = _store(tmp_path), Ledger(tmp_path / "catalog-ledger.json")
    alice = import_package(package(tmp_path), origin="a file", holder="platform:alice")
    shared = import_package(package(tmp_path), origin="a file")
    shared_pid = asyncio.run(load_house(store, ledger, shared.item_dir))

    alice_pid = asyncio.run(load_house(store, ledger, alice.item_dir))

    assert alice_pid != shared_pid
    assert asyncio.run(store.get_project(alice_pid)).owner == "platform:alice"
    assert asyncio.run(store.get_project(shared_pid)).owner == SYSTEM_KEY


def _placed_before(tmp_path, name: str, installed_by: str | None):
    """An item an earlier release placed in the shared catalogue and loaded there."""
    return import_package(
        read_cls(packed(write_item(tmp_path / f"authored-{name}", name))),
        origin="a file",
        installed_by=installed_by,
    )


def _as_before(tmp_path):
    """Three items an earlier release placed: for a principal, for this machine's
    own user, and before placers were recorded; all shared, all loaded."""
    store, ledger = _store(tmp_path), Ledger(tmp_path / "catalog-ledger.json")
    placed = {
        "alices": _placed_before(tmp_path, "alices", "platform:alice"),
        "locals": _placed_before(tmp_path, "locals", LOCAL.key),
        "nobodys": _placed_before(tmp_path, "nobodys", None),
    }
    pids = {name: asyncio.run(load_house(store, ledger, p.item_dir)) for name, p in placed.items()}
    return store, ledger, pids


def test_a_start_gives_a_principal_what_an_earlier_release_placed_for_them(importing, tmp_path):
    store, ledger, pids = _as_before(tmp_path)

    given = asyncio.run(loader.move_received_to_holders(store, ledger))
    again = asyncio.run(loader.move_received_to_holders(store, ledger))

    assert (given, again) == (["alices"], [])
    owners = {name: asyncio.run(store.get_project(pid)).owner for name, pid in pids.items()}
    assert owners == {"alices": "platform:alice", "locals": SYSTEM_KEY, "nobodys": SYSTEM_KEY}
    assert importer.imported_item_dir("alices", holder="platform:alice") is not None
    assert importer.imported_item_dir("alices", holder=SHARED) is None
    assert sorted(ledger.entries()) == ["locals", "nobodys"]
    assert ledger.for_holder("platform:alice").get("alices") is not None
    # A start's load of it finds it loaded, as it was, under its principal.
    moved = importer.imported_item_dir("alices", holder="platform:alice")
    assert asyncio.run(load_house(store, ledger, moved)) is None
    assert sorted(asyncio.run(store.catalog_item_ids())) == sorted(pids.values())


def test_a_start_finishes_giving_what_a_stopped_one_only_moved(importing, tmp_path):
    store, ledger, pids = _as_before(tmp_path)
    moved = loader._move_to_installers(ledger)  # and then the process stopped
    assert moved == [("alices", "platform:alice")]

    given = asyncio.run(loader.move_received_to_holders(store, ledger))

    assert given == ["alices"]
    assert asyncio.run(store.get_project(pids["alices"])).owner == "platform:alice"
    assert ledger.get("alices") is None
    assert ledger.for_holder("platform:alice").get("alices") is not None


def test_a_start_keeps_the_builds_project_over_one_a_principal_loaded_meanwhile(
    importing, tmp_path
):
    """A start moved the item and could neither file its rows nor put it back:
    its loads made the principal a project of their own, beside the build's,
    which every copy made of the item links to."""
    store, ledger, pids = _as_before(tmp_path)
    loader._move_to_installers(ledger)
    theirs = asyncio.run(
        load_house(store, ledger, importer.imported_item_dir("alices", holder="platform:alice"))
    )

    asyncio.run(loader.move_received_to_holders(store, ledger))

    assert asyncio.run(store.get_project(theirs)) is None
    assert asyncio.run(store.get_project(pids["alices"])).owner == "platform:alice"
    assert asyncio.run(store.catalog_item_ids()) == {
        pids["alices"]: "alices",
        pids["locals"]: "locals",
        pids["nobodys"]: "nobodys",
    }
    assert ledger.get("alices") is None


def test_an_item_that_cannot_be_filed_is_put_back_and_given_at_a_later_start(
    importing, tmp_path, monkeypatch
):
    store, ledger, pids = _as_before(tmp_path)
    refiles = BuildStore.set_catalog_item_id

    async def full(self, project_id, item_id):
        raise sqlite3.OperationalError("database or disk is full")

    monkeypatch.setattr(BuildStore, "set_catalog_item_id", full)
    given = asyncio.run(loader.move_received_to_holders(store, ledger))

    assert given == []
    assert importer.imported_item_dir("alices", holder=SHARED) is not None
    assert importer.imported_item_dir("alices", holder="platform:alice") is None
    assert asyncio.run(store.get_project(pids["alices"])).owner == SYSTEM_KEY
    # Its shared entry goes last, so what finds the build's row is still there.
    assert ledger.get("alices")["step_count"] >= 1

    monkeypatch.setattr(BuildStore, "set_catalog_item_id", refiles)
    assert asyncio.run(loader.move_received_to_holders(store, ledger)) == ["alices"]
    assert asyncio.run(store.get_project(pids["alices"])).owner == "platform:alice"


def test_a_start_gives_a_principal_their_item_though_its_ledger_entry_was_lost(importing, tmp_path):
    """The ledger lost the entry (a write that failed, a ledger moved aside):
    what says whose the build's row is comes from the item's own files."""
    store, ledger, pids = _as_before(tmp_path)
    ledger.remove("alices")

    given = asyncio.run(loader.move_received_to_holders(store, ledger))

    assert given == ["alices"]
    assert asyncio.run(store.get_project(pids["alices"])).owner == "platform:alice"
    assert ledger.get("alices") is None
    # Its details went with the entry, so none are claimed for it.
    assert ledger.for_holder("platform:alice").get("alices") is None
    moved = importer.imported_item_dir("alices", holder="platform:alice")
    assert asyncio.run(load_house(store, ledger, moved)) is None
    assert sorted(asyncio.run(store.catalog_item_ids())) == sorted(pids.values())


def test_an_item_whose_installer_cannot_be_written_down_stays_shared(
    importing, tmp_path, monkeypatch
):
    store, ledger, pids = _as_before(tmp_path)
    ledger.remove("alices")

    def busy(self, house_id, entry):
        raise LedgerBusy("another writer")

    monkeypatch.setattr(Ledger, "put_back", busy)

    given = asyncio.run(loader.move_received_to_holders(store, ledger))

    assert given == []
    assert importer.imported_item_dir("alices", holder=SHARED) is not None
    assert importer.imported_item_dir("alices", holder="platform:alice") is None
    assert asyncio.run(store.get_project(pids["alices"])).owner == SYSTEM_KEY


def test_what_a_start_moved_goes_back_when_the_ledger_cannot_be_read(
    importing, tmp_path, monkeypatch
):
    store, ledger, pids = _as_before(tmp_path)

    def unreadable(self):
        raise LedgerUnreadable("not json")

    monkeypatch.setattr(Ledger, "entries", unreadable)
    with pytest.raises(LedgerUnreadable):
        asyncio.run(loader.move_received_to_holders(store, ledger))

    assert importer.imported_item_dir("alices", holder=SHARED) is not None
    assert importer.imported_item_dir("alices", holder="platform:alice") is None
    assert asyncio.run(store.get_project(pids["alices"])).owner == SYSTEM_KEY


def test_a_holder_s_ledger_is_found_from_the_shared_one_only(tmp_path):
    """Found from a principal's own, it would be a ledger nobody reads."""
    alices = Ledger(tmp_path / "catalog-ledger.json").for_holder("platform:alice")

    with pytest.raises(ValueError):
        alices.for_holder("platform:bob")


def _busy_once(monkeypatch):
    """Make the next removal of a ledger entry find the ledger busy."""
    removes = Ledger.remove
    calls = 0

    def busy_once(self, house_id):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise LedgerBusy("another writer")
        removes(self, house_id)

    monkeypatch.setattr(Ledger, "remove", busy_once)


def test_an_item_whose_project_is_given_stays_given_though_its_entry_cannot_be_cleared(
    importing, tmp_path, monkeypatch
):
    store, ledger, pids = _as_before(tmp_path)
    _busy_once(monkeypatch)

    asyncio.run(loader.move_received_to_holders(store, ledger))

    assert importer.imported_item_dir("alices", holder="platform:alice") is not None
    assert importer.imported_item_dir("alices", holder=SHARED) is None
    assert asyncio.run(loader.move_received_to_holders(store, ledger)) == ["alices"]
    assert asyncio.run(store.get_project(pids["alices"])).owner == "platform:alice"
    assert ledger.get("alices") is None
    assert sorted(asyncio.run(store.catalog_item_ids())) == sorted(pids.values())


def test_a_principal_s_own_item_behind_a_stale_shared_entry_is_never_made_shared(
    importing, tmp_path, monkeypatch
):
    """An earlier removal left the shared entry of an id the principal has
    since received for themselves."""
    store, ledger = _store(tmp_path), Ledger(tmp_path / "catalog-ledger.json")
    placed = import_package(
        read_cls(packed(write_item(tmp_path / "authored", "kit"))),
        origin="a file",
        holder="platform:alice",
    )
    pid = asyncio.run(load_house(store, ledger, placed.item_dir))
    ledger.put_back("kit", {"step_count": 1, "source": {importer.INSTALLED_BY: "platform:alice"}})
    _busy_once(monkeypatch)

    asyncio.run(loader.move_received_to_holders(store, ledger))

    assert importer.imported_item_dir("kit", holder="platform:alice") == placed.item_dir
    assert importer.imported_item_dir("kit", holder=SHARED) is None
    assert asyncio.run(store.get_project(pid)).owner == "platform:alice"
