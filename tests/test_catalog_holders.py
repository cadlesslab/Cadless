"""Whose received catalogue a directory is: the shared one, or one principal's."""

import json
import logging

import pytest

from cadless.catalog import holders
from cadless.catalog.holders import (
    SHARED,
    claim_root,
    holder_for,
    holder_of,
    holder_roots,
    received_root,
    received_roots_seen_by,
)
from cadless.catalog.importer import CatalogImportConflict, import_package, imported_catalog_root
from cadless.catalog.ledger import Ledger
from cadless.config import settings
from cadless.identity import LOCAL, SYSTEM_KEY
from tests.cls_fixtures import rebuild_without_a_worker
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
