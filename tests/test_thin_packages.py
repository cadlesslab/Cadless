"""A thin package: items listed by key with no files, filled from the importer's holds or fetched.

The engine fetches from nowhere of its own: a build registers a resolver. What
one answers is read as an item the package carries would be, and refused before
anything is written where it is not the item the package names.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend.app import create_app
from cadless.catalog.cli import main
from cadless.catalog.importer import (
    CatalogImportError,
    closure_as_item,
    imported_catalog_root,
    imported_item_store,
)
from cadless.catalog.ledger import Ledger
from cadless.catalog.pack import (
    ITEM_DOCUMENT,
    ITEM_RECIPE,
    document_bytes,
    pack_closure,
    read_cls,
)
from cadless.catalog.resolvers import register_item_resolver, unregister_item_resolver
from cadless.config import settings
from cadless.store import Store
from tests.cls_fixtures import rebuild_without_a_worker
from tests.import_jobs import send
from tests.item_fixtures import assembly, leaf, member
from tests.test_catalog_flatten import PLATE, _float_params

META = {"content_version": "1.0.0", "license": "MIT", "title": "Vise"}


@pytest.fixture(autouse=True)
def isolate(monkeypatch, tmp_path):
    rebuild_without_a_worker(monkeypatch)
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    (tmp_path / "data").mkdir()
    monkeypatch.setattr(settings, "catalog_root", tmp_path / "catalog")
    yield
    unregister_item_resolver()


@pytest.fixture
def client(tmp_path):
    store = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "artifacts")
    with TestClient(create_app(store=store)) as made:
        yield made


def _plate(w: float = 30.0) -> dict:
    return leaf("plate", recipe=PLATE, params=_float_params(w=w))


def _vise(plate: dict, name: str = "vise") -> dict:
    return assembly(name, [member("plate", plate)])


def _files(document: dict) -> dict[str, bytes]:
    return {
        ITEM_DOCUMENT: document_bytes(document),
        ITEM_RECIPE: document["body"]["recipe"].encode("utf-8"),
    }


def _thin_vise(plate: dict, name: str = "vise") -> tuple[bytes, dict]:
    """A vise package carrying its root and naming its plate by key alone."""
    root = _vise(plate, name)
    return pack_closure([root, plate], root["key"], meta=META, thin={plate["key"]}), root


def _stored() -> set[str]:
    store = imported_item_store()
    return {path.name for path in store.iterdir()} if store.is_dir() else set()


def _never_fetched(key):
    raise AssertionError(f"{key} was fetched")


def test_a_thin_package_whose_items_the_importer_holds_imports_without_fetching(client):
    plate = _plate()
    full = _vise(plate, "first-vise")
    assert send(client, pack_closure([full, plate], full["key"], meta=META)).status_code == 200
    register_item_resolver(_never_fetched)
    payload, root = _thin_vise(plate)

    answer = send(client, payload)

    assert answer.status_code == 200, answer.text
    assert answer.json()["root"] == root["key"]
    assert _stored() == {full["key"], plate["key"], root["key"]}


def test_an_item_a_thin_package_names_is_fetched_through_the_registered_resolver(client):
    plate = _plate()
    asked = []

    def fetch(key):
        asked.append(key)
        return _files(plate) if key == plate["key"] else None

    register_item_resolver(fetch)
    payload, root = _thin_vise(plate)

    answer = send(client, payload)

    assert answer.status_code == 200, answer.text
    assert asked == [plate["key"]]
    assert _stored() == {plate["key"], root["key"]}


def test_a_fetched_item_whose_key_does_not_match_is_refused_and_nothing_is_written(client):
    plate, other = _plate(30.0), _plate(31.0)
    # The same size, so the key is what tells them apart.
    assert sum(map(len, _files(plate).values())) == sum(map(len, _files(other).values()))
    register_item_resolver(lambda key: _files(other))
    payload, _root = _thin_vise(plate)

    answer = send(client, payload)

    assert answer.status_code >= 400
    assert f"keys as {other['key']}" in answer.json()["detail"]
    assert _stored() == set()
    assert not list(imported_catalog_root().glob("*/vise"))


def test_with_no_resolver_a_thin_package_is_refused_naming_the_missing_keys(client):
    plate = _plate()
    payload, _root = _thin_vise(plate)

    answer = send(client, payload)

    assert answer.status_code >= 400
    detail = answer.json()["detail"]
    assert "does not carry" in detail and plate["key"] in detail
    assert _stored() == set()


# ---- the command line ---------------------------------------------------------


def _cli_import(tmp_path, payload: bytes, name: str) -> int:
    path = tmp_path / f"{name}.cls"
    path.write_bytes(payload)
    store = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "artifacts")
    return main(["import", str(path)], store=store, ledger=Ledger(tmp_path / "ledger.json"))


def test_the_cli_refuses_a_thin_package_it_cannot_fill_naming_the_key(tmp_path, capsys):
    plate = _plate()
    payload, _root = _thin_vise(plate)

    code = _cli_import(tmp_path, payload, "vise")

    out = capsys.readouterr().out
    assert code == 1, out
    assert "refused" in out and plate["key"] in out
    assert _stored() == set()


def test_the_cli_fills_a_thin_package_from_what_this_machine_holds(tmp_path, capsys):
    plate = _plate()
    full = _vise(plate, "first-vise")
    assert _cli_import(tmp_path, pack_closure([full, plate], full["key"], meta=META), "a") == 0
    register_item_resolver(_never_fetched)
    payload, root = _thin_vise(plate)

    code = _cli_import(tmp_path, payload, "vise")

    assert code == 0, capsys.readouterr().out
    assert root["key"] in _stored()


def test_an_unfilled_thin_package_is_refused_as_not_carried_not_failed():
    payload, _root = _thin_vise(_plate())

    with pytest.raises(CatalogImportError, match="does not carry it"):
        closure_as_item(read_cls(payload))
