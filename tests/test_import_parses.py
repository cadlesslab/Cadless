"""How often the API process parses a kit's whole script over one import.

A parse of a script near its ceiling is seconds in one stretch, in which the
process doing it answers nothing else, and a kit's script is parsed whole each
time it is keyed or its params are read. The confined child bounds what one
parse may take; this holds how many of them one import asks of the API.
"""

from __future__ import annotations

import builtins
import threading

import pytest
from fastapi.testclient import TestClient

from backend.app import create_app
from cadless.catalog.pack import pack_closure
from cadless.config import settings
from cadless.store import Store
from tests.cls_fixtures import FakeRebuild, rebuild_without_a_worker
from tests.import_jobs import send
from tests.kit_fixtures import kit_documents

META = {"content_version": "1.0.0", "license": "MIT", "title": "Kit"}

#: The whole-script parses one import may ask of the API process: its params
#: read and its key computed where the step is rebuilt, the key's canonical
#: text read back, and its params read where the item is loaded.
MOST_WHOLE_SCRIPT_PARSES = 4


@pytest.fixture(autouse=True)
def isolate(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    monkeypatch.setattr(settings, "catalog_root", tmp_path / "bundled")
    (tmp_path / "data").mkdir()


def test_an_import_parses_a_kit_s_whole_script_at_most_four_times_in_the_api(monkeypatch, tmp_path):
    """Eight before: the key library parsed its source once for each thing it read
    from it, the rebuild asked it for the helpers apart from the key, and the
    load read the params twice. On a script of 1.28 MiB dense in formatted
    strings each is 2.5 s or more with the API answering nothing."""
    documents = kit_documents(10, group=4)
    fake = rebuild_without_a_worker(monkeypatch)
    # What the stand-in parses to name its toolchain is the build worker's
    # work, done in the worker's process: not counted.
    outside = threading.local()
    naming = FakeRebuild.toolchain_for

    def named(code):
        outside.counting = False
        try:
            return naming(code)
        finally:
            outside.counting = True

    monkeypatch.setattr(FakeRebuild, "toolchain_for", staticmethod(named))
    parsed: list[str] = []
    compiling = builtins.compile

    def counted(source, *args, **kwargs):
        if isinstance(source, str) and getattr(outside, "counting", True):
            parsed.append(source)
        return compiling(source, *args, **kwargs)

    monkeypatch.setattr(builtins, "compile", counted)
    store = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "arts")

    with TestClient(create_app(store=store)) as client:
        answer = send(client, pack_closure(documents, documents[0]["key"], meta=META))

    monkeypatch.setattr(builtins, "compile", compiling)
    assert answer.status_code == 200, answer.text
    (script,) = fake.codes
    recipes = [doc["body"]["recipe"] for doc in documents if doc["body"]["kind"] == "solid"]
    # Whole: the script itself, or a text of its size, as its canonical form
    # is. No recipe of the kit comes near.
    assert max(len(recipe) for recipe in recipes) < len(script) // 2
    whole = [source for source in parsed if len(source) >= len(script) // 2]
    assert script in whole
    assert len(whole) <= MOST_WHOLE_SCRIPT_PARSES, len(whole)
