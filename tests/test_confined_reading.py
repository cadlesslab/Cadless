"""Reading a package's code in a process of its own, held in memory and in time.

An import's parse work is a sender's to size: the child that does it is limited
in the memory it may map and the processor time it may use, and killed at a
deadline. What comes back is what the same work answers in this process, or a
refusal that says which of the three the code needed more of.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import time

import pytest

from cadless.catalog import confined
from cadless.catalog.flatten import FlattenRefused, flatten, flatten_closure
from cadless.catalog.importer import (
    OPENED_STEP,
    CatalogImportError,
    CatalogImportTooLarge,
    CatalogImportUnavailable,
    closure_as_item,
)
from cadless.catalog.item import item_from_document
from cadless.catalog.pack import pack_closure, read_cls, verify_steps
from cadless.config import settings
from cadless.node_tree import to_closure
from cadless.validation import validate_code
from tests.cls_fixtures import archive
from tests.item_fixtures import RECIPE, assembly, leaf, member
from tests.kit_fixtures import kit_documents
from tests.test_catalog_flatten import _kit_parts, _kit_tree

KIB = 1024
META = {"content_version": "1.0.0", "license": "MIT", "title": "Kit"}
HEAD = "from build123d import Box\nparams = {'w': 1.0}\n"
TAIL = "result = Box(params['w'], 1, 1)\n"
LESS = "it needs fewer formatted strings, or less in one piece"


@pytest.fixture(autouse=True)
def isolate(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    monkeypatch.setattr(settings, "catalog_root", tmp_path / "bundled")
    (tmp_path / "data").mkdir()


def _kit(*recipes: str) -> bytes:
    """A kit of one leaf for each recipe. The first carries a comment no archive
    packs to nothing: a package that expands far past its size is refused unread."""
    noise = "".join(hashlib.sha256(str(n).encode()).hexdigest() for n in range(400))
    pieces = [
        leaf(f"piece-{n}", recipe=recipe + (f"# {noise}\n" if n == 0 else ""))
        for n, recipe in enumerate(recipes)
    ]
    root = assembly("kit", [member(f"p{n}", piece) for n, piece in enumerate(pieces)])
    return pack_closure([root, *pieces], root["key"], meta=META)


def _formatting(size: int) -> str:
    """A recipe of ``size`` bytes of formatted strings, four fields to a line: a
    parse reads each field in time that grows with the text after it."""
    line = "s{n:06d} = f'{{a}}-{{a}}-{{a}}-{{a}}'\n"
    count = (size - len(HEAD) - len(TAIL) - 6) // len(line.format(n=0))
    return HEAD + "a = 1\n" + "".join(line.format(n=n) for n in range(count)) + TAIL


def _dense(size: int) -> str:
    """A recipe of ``size`` bytes of two-byte statements: a parse holds a kilobyte
    for every few bytes of it."""
    body = "def f():\n    v = 1\n    " + "v;" * ((size - len(HEAD) - len(TAIL) - 40) // 2) + "v\n"
    return HEAD + body + TAIL


def _of_dicts(size: int) -> str:
    """A recipe of ``size`` bytes of dict displays, one a line: as many braces as a
    script dense in formatted fields, and as quick to read as any other code."""
    line = "d{n:06d} = {{}}, {{}}, {{}}, {{}}, {{}}, {{}}\n"
    count = (size - len(HEAD) - len(TAIL)) // len(line.format(n=0))
    return HEAD + "".join(line.format(n=n) for n in range(count)) + TAIL


# --- what comes back is what the same work answers here -----------------------------------


def test_an_opening_read_in_a_confined_process_is_the_one_read_here():
    documents = kit_documents(10, group=4)
    package = read_cls(pack_closure(documents, documents[0]["key"], meta=META))

    here, there = closure_as_item(package), confined.opened(package)

    assert there.package.entries == here.package.entries
    assert there.package.canonical_digest == here.package.canonical_digest
    assert there.package.opening is True
    assert (there.sizes, there.root, there.motion) == (here.sizes, here.root, here.motion)


def test_a_refusal_made_in_a_confined_process_is_the_one_made_here():
    package = read_cls(_kit("import os\n" + RECIPE))
    with pytest.raises(CatalogImportError) as here:
        closure_as_item(package)

    with pytest.raises(CatalogImportError) as there:
        confined.opened(package)

    assert str(there.value) == str(here.value)
    assert type(there.value) is type(here.value) is CatalogImportError


def test_the_gates_verdict_on_a_packages_steps_is_the_one_given_here():
    meta = {
        "format_version": 1,
        "content_version": "1.0.0",
        "license": "MIT",
        "title": "Two",
        "included_fields": ["steps"],
    }
    package = read_cls(
        archive(
            {
                "cls.json": json.dumps(meta).encode(),
                "steps/01.py": RECIPE.encode(),
                "steps/02.py": b"import os\nresult = os.getcwd()\n",
            }.items()
        )
    )

    there = confined.verified(package)

    assert there == verify_steps(package)
    assert [refusal.path for refusal in there] == ["steps/02.py"]


def test_a_verifier_has_a_package_gated_once_however_often_it_is_asked(monkeypatch):
    package = read_cls(_kit(RECIPE))
    asked = []
    monkeypatch.setattr(confined, "verified", lambda package: asked.append(package) or [])
    verify = confined.gated_once()

    assert verify(package) == verify(package) == []
    assert asked == [package]


def test_one_script_is_gated_in_a_confined_process_as_it_is_here():
    refused = "import os\nresult = os.getcwd()\n"

    assert confined.gated(RECIPE).ok
    assert confined.gated(refused).reasons == validate_code(refused).reasons != []


def test_a_script_written_in_a_confined_process_is_the_one_written_here():
    documents = kit_documents(10, group=4)
    items = {document["key"]: item_from_document(document) for document in documents}
    here = flatten(items, documents[0]["key"])

    there = confined.flatten(items, documents[0]["key"])

    assert (there.code, there.params) == (here.code, here.params)

    _, layout = _kit_parts()
    sent = to_closure(_kit_tree(layout))
    here = flatten_closure(sent.items, sent.root, sent.parts)
    there = confined.flatten_closure(sent.items, sent.root, sent.parts)
    assert (there.code, there.params) == (here.code, here.params)


def test_a_script_refused_in_a_confined_process_is_refused_as_it_is_here():
    documents = kit_documents(10, group=4)
    items = {document["key"]: item_from_document(document) for document in documents}

    with pytest.raises(FlattenRefused, match="took more than 0 seconds"):
        confined.flatten(items, documents[0]["key"], seconds=0.0)


# --- the limits -------------------------------------------------------------------------


def test_code_dense_in_formatted_fields_is_cut_off_by_the_readings_processor_time(monkeypatch):
    """Nothing counts fields: the reading is stopped where it has used what it was
    given, mid-parse, which no clock read between pieces of work could do."""
    monkeypatch.setattr(confined, "MOST_READ_CPU_SECONDS", 1)
    monkeypatch.setattr(confined, "_STARTING_SECONDS", 0)
    package = read_cls(_kit(_formatting(400 * KIB)))

    with pytest.raises(CatalogImportTooLarge, match="takes longer to read than an import"):
        confined.opened(package)


def test_code_of_as_many_braces_in_dict_displays_is_read():
    """What costs is a formatted field, not a brace: a recipe of dict displays holds
    as many, and opens."""
    recipe = _of_dicts(150 * KIB)
    assert recipe.count("{") > _formatting(150 * KIB).count("{")

    opening = confined.opened(read_cls(_kit(recipe)))

    assert opening.package.entries[OPENED_STEP].count(b"\ndef _flat_recipe_") == 1


def test_code_slower_to_parse_once_than_a_reading_allows_is_refused_naming_it(monkeypatch):
    """Whatever keys, stores, loads or builds code an import took parses it again,
    in one stretch that holds its process: one parse is timed here, of every
    recipe, every step and every script written, and what is past the bound is
    refused wherever it came from."""
    monkeypatch.setattr(confined, "MOST_PARSE_SECONDS", 0.0)
    slow = "takes more than 0 seconds to parse once"

    with pytest.raises(CatalogImportTooLarge, match=f"item 'piece-0''s recipe {slow}"):
        confined.opened(read_cls(_kit(RECIPE)))

    meta = {
        "format_version": 1,
        "content_version": "1.0.0",
        "license": "MIT",
        "title": "One",
        "included_fields": ["steps"],
    }
    entries = {"cls.json": json.dumps(meta).encode(), "steps/01.py": RECIPE.encode()}
    with pytest.raises(CatalogImportTooLarge, match=f"steps/01.py {slow}"):
        confined.verified(read_cls(archive(entries.items())))

    assert confined.gated(RECIPE).reasons == [f"it {slow}, the most code read here may: " + LESS]

    documents = kit_documents(10, group=4)
    items = {document["key"]: item_from_document(document) for document in documents}
    with pytest.raises(FlattenRefused, match=f"the script written {slow}"):
        confined.flatten(items, documents[0]["key"])


def test_code_within_the_parse_bound_is_read(monkeypatch):
    assert confined.MOST_PARSE_SECONDS == 5.0
    assert confined.gated(RECIPE).ok


def test_code_that_needs_more_memory_to_read_than_a_reading_is_given_is_refused_saying_so(
    monkeypatch,
):
    monkeypatch.setattr(confined, "MOST_READ_MEMORY_BYTES", 64 * KIB * KIB)
    package = read_cls(_kit(_dense(300 * KIB)))

    with pytest.raises(CatalogImportTooLarge, match="needs more memory to read than an import"):
        confined.opened(package)


def test_a_reading_not_done_by_its_deadline_is_killed_and_refused(monkeypatch):
    started = []
    real = subprocess.Popen

    def watched(*args, **kwargs):
        started.append(real(*args, **kwargs))
        return started[-1]

    monkeypatch.setattr(confined.subprocess, "Popen", watched)
    monkeypatch.setattr(confined, "MOST_READ_WALL_SECONDS", 0.05)
    package = read_cls(_kit(RECIPE))
    began = time.monotonic()

    with pytest.raises(CatalogImportTooLarge, match="takes longer to read than an import"):
        confined.opened(package)

    assert time.monotonic() - began < 30
    assert [child.returncode for child in started] == [-9]


def test_a_script_not_written_by_its_deadline_is_refused_as_past_its_clock(monkeypatch):
    monkeypatch.setattr(confined, "WALL_TO_CPU", 0.0)
    monkeypatch.setattr(confined, "_STARTING_SECONDS", 0)
    documents = kit_documents(10, group=4)
    items = {document["key"]: item_from_document(document) for document in documents}

    with pytest.raises(FlattenRefused, match="took more than 60 seconds"):
        confined.flatten(items, documents[0]["key"])


def test_a_reading_that_answers_nothing_readable_is_this_machines_failure_not_the_packages(
    monkeypatch,
):
    """Whatever the child wrote is taken as plain values or not at all: it has read
    a sender's code."""
    monkeypatch.setattr(confined, "_run", lambda request, wall: {"ok": True, "entries": "x"})

    with pytest.raises(CatalogImportUnavailable):
        confined.opened(read_cls(_kit(RECIPE)))


def test_one_reading_runs_at_a_time(monkeypatch):
    """What a machine holds for code it is reading is one child's, whoever asks."""
    import threading

    running, most = [], []
    real = subprocess.Popen

    class Counted:
        def __init__(self, *args, **kwargs):
            running.append(1)
            most.append(len(running))
            self._child = real(*args, **kwargs)

        def communicate(self, *args, **kwargs):
            try:
                return self._child.communicate(*args, **kwargs)
            finally:
                running.clear()

        def __getattr__(self, name):
            return getattr(self._child, name)

    monkeypatch.setattr(confined.subprocess, "Popen", Counted)
    threads = [threading.Thread(target=confined.gated, args=(RECIPE,)) for _ in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(120)

    assert most == [1, 1, 1]
