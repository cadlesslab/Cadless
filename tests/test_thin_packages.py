"""A thin package: items listed by key with no files, filled from the importer's holds or fetched.

The engine fetches from nowhere of its own: a build registers a resolver. What
one answers is read as an item the package carries would be, and refused before
anything is written where it is not the item the package names.
"""

from __future__ import annotations

import threading
import time

import pytest
from fastapi.testclient import TestClient

from backend.app import create_app
from backend.routers import packages as packages_router
from cadless.catalog import importer
from cadless.catalog.cli import main
from cadless.catalog.importer import (
    MOST_ITEM_DOCUMENT_BYTES,
    CatalogImportError,
    CatalogImportTooLarge,
    CatalogImportUnavailable,
    closure_as_item,
    fill_thin,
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
from cadless.identity import Principal, register_principal_resolver, unregister_principal_resolver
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


# ---- what a source answers, and how long it takes -----------------------------


def _filled_by(fetch, plates=1):
    """``fill_thin`` of a package naming ``plates`` plates by key, each fetched by ``fetch``."""
    found = [_plate(30.0 + n) for n in range(plates)]
    root = assembly("vise", [member(f"plate{n}", p) for n, p in enumerate(found)])
    payload = pack_closure([root, *found], root["key"], meta=META, thin={p["key"] for p in found})
    by_key = {p["key"]: p for p in found}
    register_item_resolver(lambda key: fetch(key, by_key[key]))
    return fill_thin(read_cls(payload), set())


def test_a_fetched_document_past_its_cap_is_refused_as_it_arrives():
    def padded(key, plate):
        return {**_files(plate), ITEM_DOCUMENT: b" " * (MOST_ITEM_DOCUMENT_BYTES + 1)}

    with pytest.raises(CatalogImportTooLarge, match=ITEM_DOCUMENT):
        _filled_by(padded)


def test_fetching_stops_once_the_answers_together_are_past_the_cap(monkeypatch):
    asked = []

    def fetch(key, plate):
        asked.append(key)
        return _files(plate)

    one = sum(map(len, _files(_plate(30.0)).values()))
    monkeypatch.setattr(importer, "MOST_FETCHED_BYTES", one + one // 2)

    with pytest.raises(CatalogImportTooLarge, match="together"):
        _filled_by(fetch, plates=3)
    assert len(asked) == 2


@pytest.fixture
def hung(monkeypatch):
    """A resolver that answers nothing until the test is over, and a deadline of a
    fifth of a second; every call it leaves running is let go of afterwards."""
    monkeypatch.setattr(importer, "MOST_FETCH_SECONDS", 0.2)
    release = threading.Event()
    asked = []

    def fetch(key, plate=None):
        asked.append(key)
        release.wait(30)
        return None

    yield fetch, asked
    release.set()
    give_up = time.monotonic() + 10
    while importer._abandoned and time.monotonic() < give_up:
        time.sleep(0.01)


def test_a_fill_past_the_deadline_returns_by_it_unavailable_and_asks_no_further(hung):
    fetch, asked = hung
    started = time.monotonic()

    with pytest.raises(CatalogImportUnavailable, match="seconds"):
        _filled_by(fetch, plates=3)

    assert time.monotonic() - started < 5
    assert len(asked) == 1


def test_fills_are_refused_while_too_many_calls_run_on_past_their_deadline(hung, monkeypatch):
    fetch, asked = hung
    monkeypatch.setattr(importer, "MOST_ABANDONED_FETCHES", 1)
    with pytest.raises(CatalogImportUnavailable, match="seconds"):
        _filled_by(fetch)

    with pytest.raises(CatalogImportUnavailable, match="unanswered"):
        _filled_by(fetch)
    assert len(asked) == 1


def test_an_import_whose_source_hangs_gives_back_its_place(client, hung, monkeypatch):
    fetch, _asked = hung
    # One place, so a place the hung import kept would turn the next one away.
    monkeypatch.setattr(packages_router, "MAX_CONCURRENT_IMPORTS", 1)
    register_item_resolver(fetch)
    payload, _root = _thin_vise(_plate())
    started = time.monotonic()

    first = send(client, payload)
    assert time.monotonic() - started < 5
    plate = _plate(31.0)
    other = _vise(plate, "other-vise")
    second = send(client, pack_closure([other, plate], other["key"], meta=META))

    assert first.status_code == 500, first.text
    assert "seconds" in first.text
    assert second.status_code == 200, second.text


@pytest.mark.parametrize(
    ("failure", "refusal"),
    [(TimeoutError, CatalogImportUnavailable), (RuntimeError, CatalogImportError)],
    ids=["timed-out", "failed"],
)
def test_a_resolver_that_raises_is_refused_not_failed(failure, refusal):
    def broken(key, plate):
        raise failure("no answer")

    with pytest.raises(refusal, match="could not be fetched"):
        _filled_by(broken)


def test_a_resolver_that_fails_is_answered_as_a_refusal_by_the_route(client):
    plate = _plate()

    def broken(key):
        raise RuntimeError("the source broke")

    register_item_resolver(broken)
    payload, _root = _thin_vise(plate)

    answer = send(client, payload)

    assert answer.status_code == 400, answer.text
    assert "could not be fetched" in answer.text
    assert _stored() == set()


# ---- whose holds fill an item --------------------------------------------------


def _send_as(client, payload: bytes, user: str):
    """``send`` as ``user``: the import and every read of its job."""
    client.headers["x-test-user"] = user
    try:
        return send(client, payload)
    finally:
        del client.headers["x-test-user"]


@pytest.fixture
def two_callers():
    register_principal_resolver(
        lambda request: Principal(request.headers.get("x-test-user", "alice"), "Test user")
    )
    yield
    unregister_principal_resolver()


def test_an_item_another_caller_holds_is_fetched_not_read_from_the_store(client, two_callers):
    plate = _plate()
    full = _vise(plate, "first-vise")
    assert (
        _send_as(client, pack_closure([full, plate], full["key"], meta=META), "alice").status_code
        == 200
    )
    asked = []

    def fetch(key):
        asked.append(key)
        return _files(plate)

    register_item_resolver(fetch)
    payload, _root = _thin_vise(plate)

    answer = _send_as(client, payload, "bob")

    assert answer.status_code == 200, answer.text
    assert asked == [plate["key"]]


def test_an_answer_carrying_a_file_outside_an_items_layout_is_refused():
    def extra(key, plate):
        return {**_files(plate), "artifacts/thumbnail.png": b"\x89PNG"}

    with pytest.raises(CatalogImportError, match="something other than"):
        _filled_by(extra)


def test_a_package_naming_more_items_than_an_import_fetches_is_refused_before_any(monkeypatch):
    asked = []
    monkeypatch.setattr(importer, "MOST_FETCHED_ITEMS", 2)

    def fetch(key, plate):
        asked.append(key)
        return _files(plate)

    with pytest.raises(CatalogImportTooLarge, match="at most 2"):
        _filled_by(fetch, plates=3)
    assert asked == []


def test_a_failing_resolver_is_logged_by_its_kind_not_its_words(caplog):
    def broken(key, plate):
        raise RuntimeError("token=private-source-detail")

    with caplog.at_level("WARNING", logger="cadless.catalog.importer"):
        with pytest.raises(CatalogImportError):
            _filled_by(broken)

    assert "RuntimeError" in caplog.text
    assert "private-source-detail" not in caplog.text
