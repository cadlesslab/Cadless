"""Reading a package's code in a process of its own, held in memory and in time.

An import's parse work is a sender's to size: the child that does it is limited
in the memory it may map and the processor time it may use, and killed at a
deadline. What comes back is what the same work answers in this process, or a
refusal that says which of the three the code needed more of.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import subprocess
import sys
import threading
import time

import pytest

from cadless.catalog import _confined_child, confined
from cadless.catalog import flatten as flatten_module
from cadless.catalog.domains import Domain, register_domain, unregister_domain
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
    # The runtime's names as this process reads them, so a test that answers
    # for the child need not answer for the reading of them too.
    monkeypatch.setattr(confined, "_names", flatten_module.runtime_names())
    # And no failed reading of them left for the tests that follow, here or in
    # another module: one is not tried again for a minute.
    monkeypatch.setattr(confined, "_names_failed", None)
    # Each reading starts its own child here, so a test sees the ones it
    # caused; the child kept ready has its own tests below.
    confined.end_spare()
    monkeypatch.setattr(confined, "KEEP_ONE_READY", False)
    yield
    confined.end_spare()


def _answers(monkeypatch) -> list[dict]:
    """What each child answered, and what it was asked, as this process is told."""
    told = []
    real = confined._run

    def watched(request, wall, wait):
        found = real(request, wall, wait)
        told.append({"task": request["task"], "request": dict(request), "found": dict(found)})
        return found

    monkeypatch.setattr(confined, "_run", watched)
    return told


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


def test_an_item_filed_under_a_domain_an_extension_registered_is_read(monkeypatch):
    """A domain is data registered in the process an extension is loaded into, and
    the child that reads a package starts with the built-in ones alone: every
    kit filed under an extension's domain was refused as of no domain known.
    The child is handed the domains its parent has."""
    domain = Domain(key="w-jewellery", label="Jewellery", sort_order=900)
    register_domain(domain)
    try:
        piece = leaf("ring", recipe=RECIPE, domain="w-jewellery")
        root = assembly("set", [member("r", piece)], domain="w-jewellery")
        package = read_cls(pack_closure([root, piece], root["key"], meta=META))

        opening = confined.opened(package)

        assert opening.root == root["key"]
    finally:
        unregister_domain("w-jewellery")


def _formatting(size: int) -> str:
    """A recipe of ``size`` bytes of formatted strings, four fields to a line: a
    parse reads each field in time that grows with the text after it."""
    line = "s{n:06d} = f'{{a}}-{{a}}-{{a}}-{{a}}'\n"
    count = (size - len(HEAD) - len(TAIL) - 6) // len(line.format(n=0))
    return HEAD + "a = 1\n" + "".join(line.format(n=n) for n in range(count)) + TAIL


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
    monkeypatch.setattr(confined, "MOST_SCRIPT_PARSE_SECONDS", 0.0)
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


def test_every_reading_is_held_to_the_parse_bound_decided(monkeypatch):
    """Policy lock: two seconds is the longest one parse may hold the API's
    process once the code is accepted, measured as 2.2 seconds through the
    route. Raised, every accepted recipe may stall every other request for
    that long, eight times over."""
    assert confined.MOST_PARSE_SECONDS == 2.0
    told = _answers(monkeypatch)
    documents = kit_documents(4, group=2)
    items = {document["key"]: item_from_document(document) for document in documents}

    assert confined.gated(RECIPE).ok
    confined.opened(read_cls(_kit(RECIPE)))
    confined.flatten(items, documents[0]["key"])

    assert [(each["task"], each["request"]["parse"]) for each in told] == [
        ("script", 2.0),
        ("open", 2.0),
        ("flatten", 2.0),
    ]
    # A script gated inside a request takes a request's turn; the rest are jobs'.
    assert [each["request"]["turn"] for each in told] == ["request", "job", "job"]


def test_a_parse_is_refused_past_its_bound_and_passed_within_it(monkeypatch):
    clock = iter([0.0, 1.9, 10.0, 12.1])
    monkeypatch.setattr(_confined_child.time, "thread_time", lambda: next(clock))

    with pytest.raises(_confined_child._Slow, match="the second"):
        _confined_child._refuse_slow([("the first", RECIPE), ("the second", RECIPE)], 2.0)


def test_a_script_is_written_without_loading_the_modelling_library(monkeypatch):
    """A change to one node of an assembly has its script written again: loading
    the library to learn its names was seven seconds of every such change."""
    told = _answers(monkeypatch)
    documents = kit_documents(4, group=2)
    items = {document["key"]: item_from_document(document) for document in documents}
    _, layout = _kit_parts()
    sent = to_closure(_kit_tree(layout))

    confined.flatten(items, documents[0]["key"])
    confined.flatten_closure(sent.items, sent.root, sent.parts)
    confined.opened(read_cls(_kit(RECIPE)))
    confined.gated(RECIPE)

    assert [(each["task"], each["found"]["kernel"]) for each in told] == [
        ("flatten", False),
        ("flatten", False),
        ("open", False),
        ("script", False),
    ]


def test_the_runtime_s_names_are_read_once_by_a_child_and_are_the_ones_read_here(monkeypatch):
    monkeypatch.setattr(confined, "_names", None)
    told = _answers(monkeypatch)

    first = confined.runtime_names()
    again = confined.runtime_names()

    assert first == flatten_module.runtime_names()
    assert again is first
    assert [each["task"] for each in told] == ["names"]
    # Nothing of a sender's goes with the asking: its turn and its limits.
    assert told[0]["request"] == {
        "task": "names",
        "turn": "job",
        "memory": confined.MOST_NAMES_MEMORY_BYTES,
        "cpu": confined.MOST_NAMES_CPU_SECONDS,
        "nice": confined.NICENESS,
    }


def test_names_that_do_not_come_back_as_names_are_this_machine_s_failure(monkeypatch):
    monkeypatch.setattr(confined, "_names", None)
    monkeypatch.setattr(
        confined, "_run", lambda request, wall, wait: {"ok": True, "names": {"names": [1]}}
    )

    with pytest.raises(CatalogImportUnavailable):
        confined.runtime_names()
    assert confined._names is None


STARRED = "from build123d import *\nparams = {'w': 1.0}\nresult = Box(params['w'], 1, 1)\n"
SHARING = (
    "from build123d import Box, UNITS_PER_METER\nparams = {'w': 1.0}\n"
    "table = UNITS_PER_METER\nresult = Box(params['w'], 1, 1)\n"
)
SHADOWING = (
    "from build123d import Box\nparams = {'w': 1.0}\n"
    "n = abs(-1)\nabs = 3\nresult = Box(params['w'], n, abs)\n"
)


def _kit_items(*recipes: str) -> tuple[dict, str]:
    pieces = [leaf(f"piece-{n}", recipe=recipe) for n, recipe in enumerate(recipes)]
    root = assembly("kit", [member(f"p{n}", piece) for n, piece in enumerate(pieces)])
    documents = [root, *pieces]
    return {d["key"]: item_from_document(d) for d in documents}, root["key"]


def _handed(monkeypatch) -> None:
    """Have this process flatten on names handed over, as the child does."""
    names = flatten_module.runtime_names()
    monkeypatch.setattr(flatten_module, "_handed", names)
    flatten_module._exports.cache_clear()
    flatten_module._runtime_names.cache_clear()


@pytest.fixture
def unhanded():
    yield
    flatten_module._exports.cache_clear()
    flatten_module._runtime_names.cache_clear()


def test_a_script_written_on_names_handed_over_is_the_one_written_on_the_runtime(
    monkeypatch, unhanded
):
    """The three things a flatten reads of the runtime: what a ``*`` binds, what
    every leaf would share, and the names a recipe may not bind."""
    items, root = _kit_items(STARRED, RECIPE)
    here = flatten(items, root)
    refusals = {}
    for name, recipe in (("sharing", SHARING), ("shadowing", SHADOWING)):
        with pytest.raises(FlattenRefused) as refused:
            flatten(*_kit_items(recipe, RECIPE))
        refusals[name] = str(refused.value)
    assert "every leaf shares" in refusals["sharing"]
    assert "which the runtime provides" in refusals["shadowing"]

    _handed(monkeypatch)

    there = flatten(items, root)
    assert (there.code, there.params) == (here.code, here.params)
    assert "import Box" in there.code and "import *" not in there.code
    for name, recipe in (("sharing", SHARING), ("shadowing", SHADOWING)):
        with pytest.raises(FlattenRefused) as refused:
            flatten(*_kit_items(recipe, RECIPE))
        assert str(refused.value) == refusals[name]


def test_only_a_package_s_code_is_sent_to_be_read(monkeypatch):
    """What a package carries beside its code can be a hundred megabytes: sent, it
    is copied once to send and held again by the child for the whole reading."""
    told = _answers(monkeypatch)
    meta = {
        "format_version": 1,
        "content_version": "1.0.0",
        "license": "MIT",
        "title": "One",
        "included_fields": ["steps"],
    }
    entries = {
        "cls.json": json.dumps(meta).encode(),
        "steps/01.py": RECIPE.encode(),
        "artifacts/model.stl": b"solid " + bytes(4096),
    }
    stepped = read_cls(archive(entries.items()))
    assert "artifacts/model.stl" in stepped.entries
    kit = read_cls(_kit(RECIPE))

    confined.verified(stepped)
    confined.opened(kit)

    assert sorted(told[0]["request"]["entries"]) == ["cls.json", "steps/01.py"]
    sent = told[1]["request"]["entries"]
    assert sorted(name.rpartition("/")[2] for name in sent) == [
        "cls.json",
        "item.json",
        "item.json",
        "recipe.py",
    ]


def test_an_opening_whose_script_holds_params_no_version_records_is_refused(monkeypatch):
    """The route takes an opening as gated on the child's word, so the child holds
    its script to all a check of the opening's one step would."""
    captured = {}
    monkeypatch.setattr(
        confined, "_run", lambda request, wall, wait: captured.update(request) or {"ok": False}
    )
    with pytest.raises(CatalogImportError):
        confined.opened(read_cls(_kit(RECIPE)))
    _handed(monkeypatch)
    assert _confined_child.answer(captured)["ok"] is True

    monkeypatch.setattr(_confined_child, "unrecordable", lambda params: "it holds what is not")
    refused = _confined_child.answer(captured)

    assert refused["ok"] is False
    assert "steps/01.py: it holds what is not" in refused["detail"]
    flatten_module._exports.cache_clear()
    flatten_module._runtime_names.cache_clear()


def test_a_script_s_processor_time_is_twice_its_clock(monkeypatch):
    """Policy lock: the clock is read before the script's last gate, which runs to
    its end or to this. Larger, a script refused for its time holds a processor
    for that much longer first; at one, a script just inside its clock is cut
    off in its last gate and told as too slow."""
    assert confined.FLATTEN_CPU_TO_CLOCK == 2
    sent = []
    monkeypatch.setattr(
        confined,
        "_run",
        lambda request, wall, wait: sent.append(request) or {"ok": True, "code": "", "params": {}},
    )

    confined.flatten({}, "root", seconds=7.0)

    assert sent[0]["cpu"] == 14.0


def test_code_that_needs_more_memory_to_read_than_a_reading_is_given_is_refused_saying_so(
    monkeypatch,
):
    # Code that opens where it is given the memory: only the limit refuses it.
    monkeypatch.setattr(confined, "MOST_READ_MEMORY_BYTES", 48 * KIB * KIB)
    package = read_cls(_kit(_of_dicts(300 * KIB)))

    with pytest.raises(
        CatalogImportTooLarge, match="could not be read within the memory an import allows"
    ):
        confined.opened(package)


def test_a_reading_not_done_by_its_deadline_is_killed_and_answered_as_busy(monkeypatch):
    """The deadline is three times and more the processor time a reading may
    use, which ends it first where the code is what takes long. One that
    reaches the deadline had less than a third of a processor: that is this
    machine's load and says nothing of the package, which is not refused for it."""
    started = []
    real = subprocess.Popen

    def watched(*args, **kwargs):
        started.append(real(*args, **kwargs))
        return started[-1]

    monkeypatch.setattr(confined.subprocess, "Popen", watched)
    monkeypatch.setattr(confined, "MOST_READ_WALL_SECONDS", 0.05)
    package = read_cls(_kit(RECIPE))
    began = time.monotonic()

    with pytest.raises(confined.ReadingBusy, match="too busy to finish reading"):
        confined.opened(package)

    assert time.monotonic() - began < 30
    assert [child.returncode for child in started] == [-9]


def test_a_script_not_written_by_its_deadline_is_answered_as_busy(monkeypatch):
    monkeypatch.setattr(confined, "WALL_TO_CPU", 0.0)
    monkeypatch.setattr(confined, "_STARTING_SECONDS", 0)
    monkeypatch.setattr(confined, "MOST_READ_WALL_SECONDS", 0.0)
    documents = kit_documents(10, group=4)
    items = {document["key"]: item_from_document(document) for document in documents}

    with pytest.raises(confined.ReadingBusy, match="too busy to finish reading"):
        confined.flatten(items, documents[0]["key"])


def test_a_reading_killed_at_its_deadline_having_had_its_clock_s_processor_time_is_refused(
    monkeypatch,
):
    """Killed at the wall, a reading is answered as busy where it was given too
    little of a processor. One that had all its clock asks for and is still
    running is code that takes too long: answered as busy too, it was sent
    again and read as long again, for ever, where its clock would have refused
    it at its next look."""
    monkeypatch.setattr(confined, "WALL_TO_CPU", 0.0)
    monkeypatch.setattr(confined, "_STARTING_SECONDS", 0)
    monkeypatch.setattr(confined, "MOST_READ_WALL_SECONDS", 0.05)
    documents = kit_documents(10, group=4)
    items = {document["key"]: item_from_document(document) for document in documents}
    clock = flatten_module.MOST_LOAD_SECONDS

    monkeypatch.setattr(confined, "_processor_seconds", lambda child: clock)
    with pytest.raises(FlattenRefused, match=f"took more than {clock:g} seconds"):
        confined.flatten(items, documents[0]["key"], seconds=clock)
    # An opening's clock is its own, short of all the child may use.
    assert flatten_module.MOST_OPENING_SECONDS < confined.MOST_READ_CPU_SECONDS
    monkeypatch.setattr(
        confined, "_processor_seconds", lambda child: flatten_module.MOST_OPENING_SECONDS
    )
    with pytest.raises(CatalogImportTooLarge, match="takes longer to read than an import"):
        confined.opened(read_cls(_kit(RECIPE)))

    monkeypatch.setattr(confined, "_processor_seconds", lambda child: clock - 0.5)
    with pytest.raises(confined.ReadingBusy, match="too busy to finish reading"):
        confined.flatten(items, documents[0]["key"], seconds=clock)
    monkeypatch.setattr(
        confined, "_processor_seconds", lambda child: flatten_module.MOST_OPENING_SECONDS - 0.5
    )
    with pytest.raises(confined.ReadingBusy, match="too busy to finish reading"):
        confined.opened(read_cls(_kit(RECIPE)))


def test_the_processor_time_of_a_running_child_is_read_from_the_system():
    child = subprocess.Popen(  # noqa: S603 - this interpreter, spinning
        [sys.executable, "-c", "while True: pass"]
    )
    try:
        deadline = time.monotonic() + 20
        while (confined._processor_seconds(child) or 0.0) < 0.2:
            assert time.monotonic() < deadline
            time.sleep(0.05)
    finally:
        child.kill()
        child.wait()
    assert confined._processor_seconds(child) is None


def test_a_reading_that_answers_nothing_readable_is_this_machines_failure_not_the_packages(
    monkeypatch,
):
    """Whatever the child wrote is taken as plain values or not at all: it has read
    a sender's code."""
    monkeypatch.setattr(confined, "_run", lambda request, wall, wait: {"ok": True, "entries": "x"})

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


# --- what the child is started with, and when ---------------------------------------------


def _started(monkeypatch) -> list[dict]:
    """What each child is started with, and the child, as this process starts them."""
    started = []
    real = subprocess.Popen

    def watched(*args, **kwargs):
        child = real(*args, **kwargs)
        started.append({**kwargs, "child": child})
        return child

    monkeypatch.setattr(confined.subprocess, "Popen", watched)
    return started


def test_a_child_is_kept_ready_for_the_next_reading_and_each_answers_one(monkeypatch):
    """Starting a child is half a second of loading, which a change to one node
    would wait for each time: one is started as each reading ends. It has read
    nothing, and beside a child that is reading there is none."""
    monkeypatch.setattr(confined, "KEEP_ONE_READY", True)
    started = _started(monkeypatch)
    others = []
    real = confined._started

    def watched():
        others.append([each["child"].poll() for each in started])
        return real()

    monkeypatch.setattr(confined, "_started", watched)

    assert confined.gated(RECIPE).ok
    first = confined._spare
    assert first is not None and first.poll() is None
    assert confined.gated(RECIPE).ok

    assert [each["child"] for each in started][1] is first
    assert len(started) == 3
    assert [each["child"].poll() for each in started] == [0, 0, None]
    # Every child was started with the ones before it ended.
    assert others == [[], [0], [0, 0]]
    for each in started:
        assert set(each["env"]) == {"PATH", "LANG", "PYTHONDONTWRITEBYTECODE", "PYTHONPATH"}

    confined.end_spare()
    assert confined._spare is None
    assert started[2]["child"].poll() is not None


def test_a_ready_child_that_has_ended_is_replaced(monkeypatch):
    monkeypatch.setattr(confined, "KEEP_ONE_READY", True)
    assert confined.gated(RECIPE).ok
    confined._spare.kill()
    confined._spare.wait()

    assert confined.gated(RECIPE).ok


def test_the_child_is_handed_nothing_of_this_process_s_environment(monkeypatch):
    """It parses a sender's text: a credential this process holds in its environment
    is not in the child's, which is started somewhere it reads no settings file
    from, and it still reads."""
    monkeypatch.setenv("CADLESS_ANTHROPIC_API_KEY", "a-secret-of-this-process")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "another")
    started = _started(monkeypatch)

    assert confined.gated(RECIPE).ok
    documents = kit_documents(4, group=2)
    confined.opened(read_cls(pack_closure(documents, documents[0]["key"], meta=META)))

    assert len(started) == 2
    for child in started:
        assert set(child["env"]) == {"PATH", "LANG", "PYTHONDONTWRITEBYTECODE", "PYTHONPATH"}
        assert "secret" not in "".join(child["env"].values())
        assert child["cwd"] == os.path.abspath(os.sep)


def test_the_child_lowers_its_own_priority(monkeypatch):
    """A reading is minutes of one processor, shared with the process that answers
    requests: the child runs at a lower priority than the process that started it."""
    started = _started(monkeypatch)
    seen = []
    done = threading.Event()

    def watch():
        while not done.is_set():
            for child in started:
                with contextlib.suppress(OSError):
                    seen.append(os.getpriority(os.PRIO_PROCESS, child["child"].pid))
            time.sleep(0.01)

    watching = threading.Thread(target=watch)
    watching.start()
    try:
        confined.opened(read_cls(_kit(_of_dicts(100 * KIB))))
    finally:
        done.set()
        watching.join()

    assert max(seen) == os.getpriority(os.PRIO_PROCESS, 0) + confined.NICENESS
    # Policy lock: lower, and it shares a processor evenly with the process
    # that answers requests; at 10, a kit's reading beside a busy process on
    # one processor was killed at its wall deadline.
    assert confined.NICENESS == 5


def test_a_reading_whose_turn_does_not_come_is_refused_as_busy_with_nothing_read(monkeypatch):
    """One reading of a kind at a time, and a bounded wait for it: a request waits
    a short while, a job as long as the one reading ahead of it can take."""
    started = _started(monkeypatch)
    monkeypatch.setattr(confined, "MOST_WAIT_IN_A_REQUEST", 0.05)
    monkeypatch.setattr(confined, "MOST_WAIT_IN_A_JOB", 0.05)
    documents = kit_documents(4, group=2)
    items = {document["key"]: item_from_document(document) for document in documents}

    with confined._ONE_AT_A_TIME:
        with pytest.raises(confined.ReadingBusy, match="busy reading other code"):
            confined.gated(RECIPE)
        with pytest.raises(confined.ReadingBusy):
            confined.opened(read_cls(_kit(RECIPE)))
        # Not as a tree no script can hold: the tree was not read.
        with pytest.raises(confined.ReadingBusy, match="busy reading other code"):
            confined.flatten(items, documents[0]["key"])
        with pytest.raises(confined.ReadingBusy, match="busy reading other code"):
            confined.flatten_closure(items, documents[0]["key"])

    assert started == []
    assert confined.gated(RECIPE).ok


def _asked_of_the_child(monkeypatch) -> list[tuple[str, str, float, float]]:
    """Have every reading answered here, and return each as its task, its kind of
    turn, the wall it was given and the wait for its turn."""
    asked: list[tuple[str, str, float, float]] = []

    def answered(request, wall, wait):
        asked.append((request["task"], request["turn"], wall, wait))
        if request["task"] == "names":
            return {"names": flatten_module.runtime_names()}
        return {"ok": True, "code": "", "params": {}, "passed": True, "reasons": []}

    monkeypatch.setattr(confined, "_run", answered)
    return asked


def test_a_wait_for_a_turn_is_read_when_the_reading_is_asked_for(monkeypatch):
    """Bound when the module loaded, a wait could not be moved after: a test that
    set a short one waited the real one, and so would an operator's."""
    asked = _asked_of_the_child(monkeypatch)
    monkeypatch.setattr(confined, "_names", None)
    monkeypatch.setattr(confined, "MOST_WAIT_IN_A_REQUEST", 0.25)
    monkeypatch.setattr(confined, "MOST_WAIT_IN_A_JOB", 0.5)

    confined.flatten({}, "root")
    monkeypatch.setattr(confined, "_names", None)
    confined.flatten_closure({}, "root")
    monkeypatch.setattr(confined, "_names", None)
    confined.runtime_names()
    confined.gated(RECIPE)

    assert [(task, turn, wait) for task, turn, _, wait in asked] == [
        ("names", "job", 0.5),
        ("flatten", "job", 0.5),
        ("names", "request", 0.25),
        ("flatten", "request", 0.25),
        ("names", "job", 0.5),
        ("script", "request", 0.25),
    ]


def test_no_job_s_reading_is_given_longer_by_the_wall_than_a_job_waits_for_its_turn(
    monkeypatch,
):
    """A job waits for its turn "as long as the one reading ahead of it can take":
    true only while no job's reading may run longer. A load's writing of a
    kit's script had 930 s where the wait was 720 s; it now has the wall the
    import that wrote the script was read under, so a slow host does not drop
    at the load the tree of a kit it just imported."""
    asked = _asked_of_the_child(monkeypatch)
    monkeypatch.setattr(confined, "_names", None)

    confined.flatten({}, "root", seconds=flatten_module.MOST_LOAD_SECONDS)
    # Their answers are not ones to read back: what each was asked on is.
    with pytest.raises(CatalogImportUnavailable):
        confined.opened(read_cls(_kit(RECIPE)))
    with pytest.raises(CatalogImportUnavailable):
        confined.verified(read_cls(_kit(RECIPE)))
    confined.flatten_closure({}, "root")
    confined.gated(RECIPE)

    walls = {(task, turn): wall for task, turn, wall, _ in asked}
    assert walls == {
        ("names", "job"): 180.0,
        ("flatten", "job"): 1800.0,
        ("open", "job"): 1800.0,
        ("gate", "job"): 1800.0,
        # A request's: three times its clock and the start, for a script and a gate.
        ("flatten", "request"): 3 * flatten_module.MOST_FLATTEN_SECONDS + 30,
        ("script", "request"): 120.0,
    }
    assert all(
        wall <= confined.MOST_WAIT_IN_A_JOB for (_, turn), wall in walls.items() if turn == "job"
    )


def test_the_waits_for_a_turn_and_the_walls_are_the_ones_decided(monkeypatch):
    """Policy lock: a request's wait is what a caller holding a connection is kept
    for; a job's is one whole reading, which is given half an hour by the wall
    so that a host of a fraction of a processor finishes a kit it can read.
    Losing it, a wait grows with nobody having decided how long a request may
    hang behind another caller's code, or a slow host is refused again."""
    assert confined.MOST_WAIT_IN_A_REQUEST == 10.0
    assert confined.MOST_WAIT_IN_A_JOB == confined.MOST_READ_WALL_SECONDS == 1800.0
    assert confined.MOST_REQUEST_READ_WALL_SECONDS == 120.0


def test_holding_the_turns_whole_waits_a_bounded_time_and_then_holds_neither(monkeypatch):
    """Entered while a reading runs, it waited for ever, which the lock under it
    refuses with an overflow: it waits a bounded time and says busy."""
    monkeypatch.setattr(confined, "_WHOLE_WAIT_SECONDS", 0.05)
    confined._ONE_AT_A_TIME.take(confined.REQUEST, 1.0)
    try:
        with pytest.raises(confined.ReadingBusy):
            with confined._ONE_AT_A_TIME:
                pytest.fail("held beside a reading")
        assert not confined._ONE_AT_A_TIME.held(confined.JOB)
    finally:
        confined._ONE_AT_A_TIME.give(confined.REQUEST)


def test_code_is_read_only_where_the_child_s_memory_is_limited_or_the_operator_allows():
    """A system that does not say what a process holds gives the child nothing to
    set its limit from. It then reads no code, rather than read it unbounded,
    unless the operator has said it may."""
    assert _confined_child.may_read(None, False) is False
    assert _confined_child.may_read(None, True) is True
    assert _confined_child.may_read(1 << 30, False) is True


def test_a_child_that_could_not_limit_itself_is_told_as_this_machine_s_and_how_to_allow_it(
    monkeypatch,
):
    monkeypatch.setattr(
        confined, "_run", lambda request, wall, wait: {"ok": False, "kind": "unlimited"}
    )

    with pytest.raises(confined.ReadingUnsupported, match="CADLESS_READ_CODE_UNLIMITED=1"):
        confined.opened(read_cls(_kit(RECIPE)))
    with pytest.raises(confined.ReadingUnsupported):
        confined.gated(RECIPE)


def test_the_child_is_told_whether_the_operator_allows_reading_unlimited(monkeypatch):
    sent = []
    monkeypatch.setattr(
        confined,
        "_run",
        lambda request, wall, wait: sent.append(request) or {"ok": False, "kind": "unlimited"},
    )
    for allowed in ("0", "1"):
        monkeypatch.setenv(confined.UNLIMITED_VARIABLE, allowed)
        with pytest.raises(confined.ReadingUnsupported):
            confined.gated(RECIPE)

    assert [request["unlimited"] for request in sent] == [False, True]


def test_a_system_with_no_process_limits_reads_no_code_and_says_so(monkeypatch):
    started = _started(monkeypatch)
    monkeypatch.setattr(confined.importlib.util, "find_spec", lambda name: None)

    with pytest.raises(confined.ReadingUnsupported, match="cannot be imported on this system"):
        confined.opened(read_cls(_kit(RECIPE)))

    assert started == []


# --- a reading that failed is not a refusal of what was read --------------------------------


@pytest.mark.parametrize(
    ("answer", "raised"),
    [
        ({"ok": False, "kind": "unlimited"}, confined.ReadingUnsupported),
        ({"ok": True, "code": 3, "params": {}}, CatalogImportUnavailable),
        ({"ok": False, "kind": "error", "detail": "x"}, CatalogImportUnavailable),
        ({"ok": False}, CatalogImportUnavailable),
    ],
)
def test_a_script_s_reading_that_failed_is_not_told_as_a_tree_no_script_holds(
    monkeypatch, answer, raised
):
    monkeypatch.setattr(confined, "_run", lambda request, wall, wait: dict(answer))

    for write in (confined.flatten, confined.flatten_closure):
        with pytest.raises(raised) as told:
            write({}, "root")
        assert not isinstance(told.value, FlattenRefused)


@pytest.mark.parametrize(
    "answer",
    [
        {"ok": False, "kind": "memory"},
        {"ok": False, "kind": "time"},
        {"ok": False, "kind": "slow", "detail": "the script written", "most": 5.0},
        {"ok": False, "kind": "refused", "detail": "the recipe of 'p0' binds 'abs'"},
    ],
)
def test_a_script_the_child_refused_is_a_tree_no_script_holds(monkeypatch, answer):
    monkeypatch.setattr(confined, "_run", lambda request, wall, wait: dict(answer))

    with pytest.raises(FlattenRefused):
        confined.flatten_closure({}, "root")


# --- the runtime's names: plausible, held, and not read again at once -----------------------


def test_names_with_nothing_in_them_are_not_the_runtime_s(monkeypatch):
    """In the right shape and empty, they would let a recipe bind what the runtime
    provides, and write out no star import."""
    real = flatten_module.runtime_names()
    assert confined._are_names(real)

    assert not confined._are_names({"names": [], "exports": {}})
    assert not confined._are_names({**real, "names": []})
    assert not confined._are_names({**real, "names": [n for n in real["names"] if n != "print"]})
    assert not confined._are_names({**real, "exports": {**real["exports"], "math": {}}})
    assert not confined._are_names(
        {**real, "exports": {k: v for k, v in real["exports"].items() if k != "copy"}}
    )
    assert not confined._are_names({**real, "exports": {**real["exports"], "os": {"x": False}}})


def test_a_failed_reading_of_the_names_is_not_tried_again_within_a_minute(monkeypatch):
    asked = []
    clock = [1000.0]

    def failing(request, wall, wait):
        asked.append(request["task"])
        return {"ok": False, "kind": "memory"}

    monkeypatch.setattr(confined, "_names", None)
    monkeypatch.setattr(confined, "_names_failed", None)
    monkeypatch.setattr(confined, "_run", failing)
    monkeypatch.setattr(confined.time, "monotonic", lambda: clock[0])

    for _ in range(3):
        with pytest.raises(CatalogImportUnavailable):
            confined.runtime_names()
    assert asked == ["names"]

    clock[0] += confined.NAMES_RETRY_SECONDS + 1
    with pytest.raises(CatalogImportUnavailable):
        confined.runtime_names()
    assert asked == ["names", "names"]


def test_a_busy_machine_is_not_a_failed_reading_of_the_names(monkeypatch):
    monkeypatch.setattr(confined, "_names", None)
    monkeypatch.setattr(confined, "_names_failed", None)

    with confined._ONE_AT_A_TIME, pytest.raises(confined.ReadingBusy):
        confined.runtime_names(0.05)

    assert confined._names_failed is None
    assert confined.runtime_names() == flatten_module.runtime_names()


def test_the_child_that_reads_the_names_is_held_to_its_limits(monkeypatch):
    """It reads nothing of a sender's and is held all the same: with too little
    address space to load the modelling library it ends, and no names are had."""
    assert confined.MOST_NAMES_MEMORY_BYTES == 4 * KIB * KIB * KIB
    assert (confined.MOST_NAMES_CPU_SECONDS, confined.MOST_NAMES_WALL_SECONDS) == (60, 180.0)
    monkeypatch.setattr(confined, "_names", None)
    monkeypatch.setattr(confined, "_names_failed", None)
    monkeypatch.setattr(confined, "MOST_NAMES_MEMORY_BYTES", 600 * KIB * KIB)

    with pytest.raises(CatalogImportUnavailable):
        confined.runtime_names()


# --- whose turn it is -----------------------------------------------------------------------


class _Held:
    """A child that answers when it is let: what a reading waits on, without one."""

    def __init__(self, order: list, go: threading.Event) -> None:
        self._order, self._go = order, go
        self.returncode = 0

    def communicate(self, sent=None, timeout=None):
        if sent is None:
            # Reaped, once it was killed.
            return b"", b""
        request = __import__("pickle").loads(sent)
        self._order.append(request["code"])
        assert self._go.wait(30)
        return json.dumps({"ok": True, "passed": True, "reasons": []}).encode(), b""

    def kill(self):
        self._go.set()

    def poll(self):
        return self.returncode


def _asked(code: str, turn: str, done: list) -> threading.Thread:
    def ask():
        try:
            confined._run({"task": "script", "code": code, "turn": turn}, 30.0, 30.0)
            done.append(code)
        except confined.ReadingBusy as busy:
            done.append((code, str(busy)))

    thread = threading.Thread(target=ask)
    thread.start()
    return thread


def _waiting(kind: str, count: int) -> None:
    deadline = time.monotonic() + 10
    while len(confined._ONE_AT_A_TIME._waiting[kind]) != count:
        assert time.monotonic() < deadline
        time.sleep(0.005)


def _fake_children(monkeypatch) -> tuple[list, list]:
    """Have each reading run a child that answers when its event is set: the codes
    in the order they were read, and one event a reading."""
    order: list = []
    gates: list = []

    def ready(kind):
        gates.append(threading.Event())
        return _Held(order, gates[-1])

    monkeypatch.setattr(confined, "_ready", ready)
    return order, gates


def _reading(order: list, count: int) -> None:
    deadline = time.monotonic() + 10
    while len(order) != count:
        assert time.monotonic() < deadline
        time.sleep(0.005)


def test_a_request_s_reading_runs_beside_a_job_s_that_is_running(monkeypatch):
    """Two imports reading one after the other kept every node edit waiting past
    its ten seconds for as long as they read: a request's reading has a lane of
    its own, and waits for no job's."""
    order, gates = _fake_children(monkeypatch)
    done: list = []
    threads = [_asked("job-0", confined.JOB, done)]
    _reading(order, 1)
    threads.append(_asked("job-1", confined.JOB, done))
    _waiting(confined.JOB, 1)

    threads.append(_asked("request-0", confined.REQUEST, done))
    # Read while the first job's reading is still held, and ahead of no one.
    _reading(order, 2)
    assert order == ["job-0", "request-0"]
    assert done == []
    _waiting(confined.JOB, 1)

    gates[1].set()
    threads[2].join(30)
    assert done == ["request-0"]
    gates[0].set()
    _reading(order, 3)
    gates[2].set()
    for thread in threads:
        thread.join(30)
    assert order == ["job-0", "request-0", "job-1"]


@pytest.mark.parametrize("kind", [confined.REQUEST, confined.JOB])
def test_two_readings_of_one_kind_run_one_after_the_other_first_come_first(monkeypatch, kind):
    """What a machine holds for code being read is one child of each kind, not one
    for each caller: a second request waits for the first, a second job for the
    first, and each kind is served in the order it came."""
    order, gates = _fake_children(monkeypatch)
    done: list = []
    threads = [_asked("first", kind, done)]
    _reading(order, 1)
    for number, name in enumerate(["second", "third", "fourth"], start=1):
        threads.append(_asked(name, kind, done))
        _waiting(kind, number)
    # Held for longer than a thread takes to start its child, were it let.
    time.sleep(0.1)
    assert order == ["first"]

    for index in range(4):
        _reading(order, index + 1)
        assert len(gates) == index + 1
        gates[index].set()
    for thread in threads:
        thread.join(30)

    assert order == done == ["first", "second", "third", "fourth"]


def _asked_by(owner, code: str, done: list, wait: float = 30.0) -> threading.Thread:
    def ask():
        request = {"task": "script", "code": code, "turn": confined.REQUEST, "owner": owner}
        try:
            confined._run(request, 30.0, wait)
            done.append(code)
        except confined.ReadingBusy as busy:
            done.append((code, str(busy)))

    thread = threading.Thread(target=ask)
    thread.start()
    return thread


def test_an_owner_s_readings_queued_first_do_not_run_ahead_of_another_owner_waiting(monkeypatch):
    """One account's readings, however many it has asked for, are one place in the
    request lane to another account: served in the order they came, three of
    one account's heavy gates were read before the one another account waited
    its ten seconds for."""
    order, gates = _fake_children(monkeypatch)
    done: list = []
    threads = [_asked_by("a", "a1", done)]
    _reading(order, 1)
    for number, (owner, name) in enumerate([("a", "a2"), ("a", "a3"), ("b", "b1")], start=1):
        threads.append(_asked_by(owner, name, done))
        _waiting(confined.REQUEST, number)

    for index in range(4):
        _reading(order, index + 1)
        gates[index].set()
    for thread in threads:
        thread.join(30)

    assert order == done == ["a1", "b1", "a2", "a3"]
    # Who was served when is kept for the owners it still orders, not for
    # every account that ever asked.
    assert set(confined._ONE_AT_A_TIME._served[confined.REQUEST]) == {"a"}


def test_an_owner_with_a_reading_in_the_lane_is_not_queued_again_while_another_waits(monkeypatch):
    """With another account waiting, an account that has a reading running or
    waiting is answered as busy at once for the next it asks for: it is not
    queued behind the other to be read while still others arrive."""
    order, gates = _fake_children(monkeypatch)
    done: list = []
    running = _asked_by("a", "a1", done)
    _reading(order, 1)
    other = _asked_by("b", "b1", done)
    _waiting(confined.REQUEST, 1)

    again = _asked_by("a", "a2", done)
    again.join(10)

    assert done == [("a2", done[0][1])] and "has a reading" in done[0][1]
    assert len(confined._ONE_AT_A_TIME._waiting[confined.REQUEST]) == 1
    for index in range(2):
        _reading(order, index + 1)
        gates[index].set()
    for thread in (running, other):
        thread.join(30)
    assert order == ["a1", "b1"]


def test_readings_asked_for_with_no_owner_are_served_as_they_came_among_owners(monkeypatch):
    """A caller that names no owner is held to no account's place: each of its
    readings is served in the order it came, as before owners were named."""
    order, gates = _fake_children(monkeypatch)
    done: list = []
    threads = [_asked_by(None, "first", done)]
    _reading(order, 1)
    for number, name in enumerate(["second", "third"], start=1):
        threads.append(_asked_by(None, name, done))
        _waiting(confined.REQUEST, number)

    for index in range(3):
        _reading(order, index + 1)
        gates[index].set()
    for thread in threads:
        thread.join(30)

    assert order == done == ["first", "second", "third"]


def test_readings_of_no_owner_are_one_owner_s_turn_among_owners(monkeypatch):
    """Each counted as an owner never served, the readings that name no owner
    went ahead of every owner that had been: an owner's reading waited its ten
    seconds out while forty of them were read."""
    order, gates = _fake_children(monkeypatch)
    done: list = []
    threads = [_asked_by("a", "a1", done)]
    _reading(order, 1)
    threads.append(_asked_by(None, "n1", done))
    _waiting(confined.REQUEST, 1)
    gates[0].set()
    _reading(order, 2)
    for number, (owner, name) in enumerate([(None, "n2"), (None, "n3"), ("a", "a2")], start=1):
        threads.append(_asked_by(owner, name, done))
        _waiting(confined.REQUEST, number)

    for index in range(1, 5):
        _reading(order, index + 1)
        gates[index].set()
    for thread in threads:
        thread.join(30)

    assert order == done == ["a1", "n1", "a2", "n2", "n3"]


def test_the_owner_of_a_reading_is_not_sent_to_the_child(monkeypatch):
    order, gates = _fake_children(monkeypatch)
    sent: list = []
    real = _Held.communicate

    def watched(self, blob=None, timeout=None):
        if blob is not None:
            sent.append(__import__("pickle").loads(blob))
            self._go.set()
        return real(self, blob, timeout)

    monkeypatch.setattr(_Held, "communicate", watched)

    confined._run({"task": "script", "code": "x", "turn": confined.REQUEST, "owner": "a"}, 30, 30)

    assert sent == [{"task": "script", "code": "x", "turn": confined.REQUEST}]


def test_a_request_s_gate_and_flatten_are_asked_for_in_their_owner_s_name(monkeypatch):
    asked = []

    def run(request, wall, wait):
        asked.append((request["task"], request.get("owner"), request["cpu"], wall))
        raise confined.ReadingBusy("busy")

    monkeypatch.setattr(confined, "_run", run)
    monkeypatch.setattr(confined, "runtime_names", lambda *_: [])

    with pytest.raises(confined.ReadingBusy):
        confined.gated("result = 1\n", owner="a")
    with pytest.raises(confined.ReadingBusy):
        confined.flatten_closure({}, "k", owner="a")
    with pytest.raises(confined.ReadingBusy):
        confined.gated("result = 1\n")

    # Policy lock: a request's gate reads one recipe, of at most the 512 KiB a
    # request may send, which was gated in 6 s of processor time at its
    # slowest shape. Thirty seconds, and so 120 by the wall: at the 240 s a
    # job's reading has, one account's gates held the lane for minutes each.
    assert confined.MOST_REQUEST_READ_CPU_SECONDS == 30
    assert asked == [
        ("script", "a", 30, 120.0),
        ("flatten", "a", asked[1][2], asked[1][3]),
        ("script", None, 30, 120.0),
    ]


def test_a_reading_that_gave_up_its_wait_leaves_nothing_waiting_and_keeps_no_turn(monkeypatch):
    """A caller whose wait ran out is gone from its lane: left there, it would be
    the oldest for good, and nothing of its kind would be read again."""
    order, gates = _fake_children(monkeypatch)
    done: list = []
    thread = _asked("running", confined.REQUEST, done)
    _reading(order, 1)

    with pytest.raises(confined.ReadingBusy, match="busy reading other code"):
        confined._run({"task": "script", "code": "late", "turn": confined.REQUEST}, 30.0, 0.05)

    assert not confined._ONE_AT_A_TIME._waiting[confined.REQUEST]
    after = _asked("after", confined.REQUEST, done)
    _waiting(confined.REQUEST, 1)
    gates[0].set()
    _reading(order, 2)
    gates[1].set()
    thread.join(30)
    after.join(30)
    assert order == done == ["running", "after"]
    assert not confined._ONE_AT_A_TIME.held(confined.REQUEST)


def test_holding_the_turns_whole_holds_both_kinds_and_gives_both_back():
    """What a test, or anything that must have no reading beside it, holds."""
    with confined._ONE_AT_A_TIME:
        for kind in (confined.REQUEST, confined.JOB):
            assert confined._ONE_AT_A_TIME.held(kind)
            with pytest.raises(confined.ReadingBusy):
                confined._ONE_AT_A_TIME.take(kind, 0.01)
    for kind in (confined.REQUEST, confined.JOB):
        assert not confined._ONE_AT_A_TIME.held(kind)


def test_the_child_kept_ready_is_a_request_s_and_none_stands_beside_one_reading(monkeypatch):
    """The half second saved is a node edit's, whose caller holds a connection
    open: a job's reading starts its own child and leaves the one kept, and one
    is started as a job's reading ends only where no request's is running, so a
    machine never holds a third child beside two that read."""
    monkeypatch.setattr(confined, "KEEP_ONE_READY", True)
    started: list = []
    go = threading.Event()

    class Child(_Held):
        def __init__(self) -> None:
            super().__init__([], go)
            started.append(self)

        def poll(self):
            return None

    monkeypatch.setattr(confined, "_started", Child)
    spare = Child()
    monkeypatch.setattr(confined, "_spare", spare)
    done: list = []

    job = _asked("job", confined.JOB, done)
    while len(started) != 2:
        time.sleep(0.005)
    # The job's reading started its own and left the request's where it was.
    assert confined._spare is spare
    request = _asked("request", confined.REQUEST, done)
    while confined._spare is not None:
        time.sleep(0.005)
    while confined._reading[confined.REQUEST] is not spare:
        time.sleep(0.005)
    assert len(started) == 2

    # A job's reading that ends beside a request's starts none...
    confined._make_ready(confined.JOB)
    assert confined._spare is None and len(started) == 2
    # ...and a request's that ends starts the next.
    go.set()
    job.join(30)
    request.join(30)
    assert sorted(done) == ["job", "request"]
    assert len(started) == 3 and confined._spare is started[2]


# --- closing --------------------------------------------------------------------------------


@pytest.fixture
def reopened():
    yield
    confined.reopen()


def test_a_closing_that_comes_as_the_next_child_is_about_to_be_started_starts_none(
    monkeypatch, reopened
):
    """Closing ends the child kept ready under the lock one is started under. A
    reading that ended just before looked at the closing ahead of that lock:
    it then started a child after the closing had ended the last, and that
    child outlived the process's reading."""
    monkeypatch.setattr(confined, "KEEP_ONE_READY", True)
    monkeypatch.setattr(confined, "_spare", None)
    started: list = []
    monkeypatch.setattr(confined, "_started", lambda: started.append("child") or "child")
    real = confined._children

    class ClosedAsItIsTaken:
        def __enter__(self):
            confined._ONE_AT_A_TIME.close(True)
            return real.__enter__()

        def __exit__(self, *exc):
            return real.__exit__(*exc)

    monkeypatch.setattr(confined, "_children", ClosedAsItIsTaken())

    confined._make_ready(confined.REQUEST)

    assert started == [] and confined._spare is None


def test_closing_tells_every_waiting_reading_at_once_and_stops_both_that_are_running(
    monkeypatch, reopened
):
    """A job's reading waits half an hour for its turn and runs for as long, in a
    thread nothing can cancel: a process that is closing does not wait for
    either, of either kind. Nothing a reading does is written but its answer."""
    order, gates = _fake_children(monkeypatch)
    done: list = []
    threads = [_asked("job running", confined.JOB, done)]
    _reading(order, 1)
    threads.append(_asked("request running", confined.REQUEST, done))
    _reading(order, 2)
    threads.append(_asked("job waiting", confined.JOB, done))
    _waiting(confined.JOB, 1)
    threads.append(_asked("request waiting", confined.REQUEST, done))
    _waiting(confined.REQUEST, 1)
    began = time.monotonic()

    confined.close()
    for thread in threads:
        thread.join(30)

    assert time.monotonic() - began < 5
    assert order == ["job running", "request running"]
    assert sorted(done) == [
        (name, confined._CLOSING)
        for name in ("job running", "job waiting", "request running", "request waiting")
    ]
    assert confined._reading == {confined.REQUEST: None, confined.JOB: None}
    with pytest.raises(confined.ReadingBusy, match="shutting down"):
        confined.gated(RECIPE)

    confined.reopen()
    monkeypatch.undo()
    assert confined.gated(RECIPE).ok


def test_a_closing_that_comes_as_a_reading_starts_does_not_leave_its_child_running(
    monkeypatch, reopened
):
    """Between a reading's turn and the line that records its child, a closing
    finds no child to kill: the reading sees the closing once its child is
    recorded, and stops it, rather than read on in a process that is closing."""
    go = threading.Event()
    child = _Held([], go)

    def ready(kind):
        confined.close()
        return child

    monkeypatch.setattr(confined, "_ready", ready)
    began = time.monotonic()

    with pytest.raises(confined.ReadingBusy, match="shutting down"):
        confined._run({"task": "script", "code": "late", "turn": confined.JOB}, 30.0, 30.0)

    assert time.monotonic() - began < 5
    # Killed, and asked nothing.
    assert go.is_set() and child._order == []
    assert confined._reading[confined.JOB] is None


def test_ending_the_ready_child_does_not_wait_for_a_reading(monkeypatch):
    order, gates = _fake_children(monkeypatch)
    done: list = []
    thread = _asked("running", confined.JOB, done)
    while not order:
        time.sleep(0.005)
    began = time.monotonic()

    confined.end_spare()

    assert time.monotonic() - began < 2
    gates[0].set()
    thread.join(30)
    assert done == ["running"]


def test_a_child_is_kept_ready_unless_said_otherwise():
    """Policy lock: without it every reading starts a process first, half a second
    a change to a node waits for; with it one process of 65 MiB stands idle.
    (This module turns it off for its other tests, so each sees the children it
    caused: the default is read from a process that has not.)"""
    shown = subprocess.run(
        [
            __import__("sys").executable,
            "-c",
            "from cadless.catalog import confined; print(confined.KEEP_ONE_READY)",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert shown.stdout.strip() == "True"


# --- a script's own bound on one parse ------------------------------------------------------


def test_a_kit_s_script_has_its_own_bound_on_one_parse_and_a_load_s_has_a_margin(monkeypatch):
    """This process parses a kit's script whole, to key its rebuild and read its
    params, so the script is bounded too: by its ceiling's share of a recipe's
    bound, since a script of ordinary code with formatted strings takes 2.7 s
    at its ceiling. A load writes the script again to find the item's tree, and
    must not refuse the one an import just took."""
    assert confined.MOST_SCRIPT_PARSE_SECONDS == 5.0
    assert confined.LOAD_PARSE_MARGIN == 1.5
    sent = []
    monkeypatch.setattr(
        confined,
        "_run",
        lambda request, wall, wait: sent.append(request) or {"ok": True, "code": "", "params": {}},
    )

    confined.flatten({}, "root")
    confined.flatten_closure({}, "root")

    assert [(each["turn"], each["parse_script"]) for each in sent] == [
        ("job", 7.5),
        ("request", 5.0),
    ]
    assert confined._limits(1)["parse_script"] == 5.0


def test_the_script_is_held_to_its_bound_and_a_recipe_to_its_own(monkeypatch):
    package = read_cls(_kit(RECIPE))
    monkeypatch.setattr(confined, "MOST_SCRIPT_PARSE_SECONDS", 0.0)

    with pytest.raises(
        CatalogImportTooLarge, match="its script takes more than 0 seconds to parse once"
    ):
        confined.opened(package)

    monkeypatch.setattr(confined, "MOST_SCRIPT_PARSE_SECONDS", 5.0)
    monkeypatch.setattr(confined, "MOST_PARSE_SECONDS", 0.0)
    with pytest.raises(
        CatalogImportTooLarge, match="recipe takes more than 0 seconds to parse once"
    ):
        confined.opened(package)
    documents = kit_documents(4, group=2)
    items = {document["key"]: item_from_document(document) for document in documents}
    # A script written again is held to the script's bound alone.
    assert confined.flatten(items, documents[0]["key"]).code
