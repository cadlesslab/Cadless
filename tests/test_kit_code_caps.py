"""The code caps a kit of hundreds of recipes is held to.

One recipe, or one step a package brings, may hold 512 KiB. A kit's script and a
package's code together have ceilings of their own above that, since a kit of
hundreds of small recipes holds more than any one of them may: the two pilot
kits these were set for are generated here by shape, and open. Those two are
marked ``slow``: ``make test`` leaves them out and CI runs them.
"""

from __future__ import annotations

import asyncio
import hashlib
import threading

import pytest
from fastapi.testclient import TestClient

from backend.app import create_app
from backend.routers import packages
from cadless.catalog import confined, importer, loader
from cadless.catalog import flatten as flatten_module
from cadless.catalog import rebuild as caps
from cadless.catalog.flatten import FlattenRefused, flatten, flatten_closure
from cadless.catalog.holders import SHARED
from cadless.catalog.importer import (
    OPENED_STEP,
    CatalogImportError,
    CatalogImportTooLarge,
    check_package,
    closure_as_item,
    import_package,
)
from cadless.catalog.item import item_from_document
from cadless.catalog.ledger import Ledger
from cadless.catalog.pack import pack_closure, read_cls
from cadless.config import settings
from cadless.node_tree import to_closure
from cadless.store import Store
from tests.cls_fixtures import FakeRebuild, archive, rebuild_without_a_worker
from tests.import_jobs import send, settled, settled_job
from tests.item_fixtures import RECIPE, assembly, leaf, member
from tests.kit_fixtures import LARGER_PILOT_SHAPE, SMALLER_PILOT_SHAPE, kit_documents, shaped_kit
from tests.test_catalog_flatten import _kit_parts, _kit_tree

KIB = 1024
META = {"content_version": "1.0.0", "license": "MIT", "title": "Kit"}

#: What the caps were before a kit of hundreds of recipes was let in.
WAS_MOST_CODE_BYTES = 256 * KIB
WAS_MOST_PACKAGE_CODE_BYTES = 1024 * KIB


@pytest.fixture(autouse=True)
def isolate(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    monkeypatch.setattr(settings, "catalog_root", tmp_path / "bundled")
    (tmp_path / "data").mkdir()


def _items(documents: list[dict]) -> dict:
    return {document["key"]: item_from_document(document) for document in documents}


def _recipes(documents: list[dict]) -> set[str]:
    return {doc["body"]["recipe"] for doc in documents if doc["body"]["kind"] == "solid"}


def _noise(size: int) -> str:
    """``size`` characters no archive packs to nothing: a package that expands far
    past its size is refused before its code is looked at."""
    return "".join(hashlib.sha256(str(n).encode()).hexdigest() for n in range(size // 64 + 1))[
        :size
    ]


def _padded(recipe: str, size: int) -> str:
    """``recipe`` as exactly ``size`` bytes, the rest a comment."""
    return f"{recipe}# {_noise(size - len(recipe.encode()) - 3)}\n"


def _tagged_kit(tag_bytes: int) -> bytes:
    """A kit of two leaves whose script holds ``tag_bytes`` for each, as a text
    param's value: a script far larger than its recipes, and as quick to read."""
    recipe = "from build123d import Box\nparams = {{'tag': 'p'}}\nresult = Box(1, 1, {n})\n"
    tag = {"tag": {"type": "str", "value": _noise(tag_bytes)}}
    pieces = [leaf(f"piece-{n}", recipe=recipe.format(n=n + 1), params=tag) for n in range(2)]
    root = assembly("kit", [member(f"p{n}", piece) for n, piece in enumerate(pieces)])
    return pack_closure([root, *pieces], root["key"], meta=META)


def _one_recipe_kit(recipe: str) -> bytes:
    plate = leaf("plate", recipe=recipe)
    root = assembly("kit", [member("p", plate)])
    return pack_closure([root, plate], root["key"], meta=META)


# --- the two pilot kits, by shape ------------------------------------------------------


#: How far under each ceiling a kit of the larger pilot's shape must stay: the
#: room a kit somewhat larger than the ones the ceilings were set for still has.
HEADROOM = 1.3


def test_a_small_kit_of_the_pilots_shape_opens_and_imports():
    """The pilots' shape at a size read in seconds: recipes that open with helpers
    drawn from one pool, placed in groups, some twice."""
    documents = shaped_kit(28, pool=12, each=4, own=6, notes=3, group=6, again=9)
    recipes = _recipes(documents)

    opening = closure_as_item(read_cls(pack_closure(documents, documents[0]["key"], meta=META)))

    script = opening.package.entries[OPENED_STEP]
    assert script.count(b"\ndef _flat_recipe_") == len(recipes) == 28
    assert script.count(b"_flat_part(_flat_solids[") == 28 + 9
    rebuilt = FakeRebuild()
    result = import_package(
        opening.package, origin="a test", rebuild=rebuilt, motion=opening.motion
    )
    assert rebuilt.codes == [script.decode()]
    assert (result.item_dir / OPENED_STEP).read_bytes() == script


@pytest.mark.slow
def test_a_kit_of_the_smaller_pilot_s_shape_opens_as_one_script():
    """163 items and 151 distinct recipes, 88 functions shared: with each of those
    written once its script is past the 256 KiB a script held."""
    documents = shaped_kit(**SMALLER_PILOT_SHAPE)
    recipes = _recipes(documents)
    assert (len(documents), len(recipes)) == (163, 151)

    flat = flatten(
        _items(documents), documents[0]["key"], seconds=flatten_module.MOST_OPENING_SECONDS
    )

    assert WAS_MOST_CODE_BYTES < len(flat.code.encode()) <= caps.MOST_SCRIPT_BYTES
    assert flat.code.count("\ndef _flat_shared_") == 88
    assert flat.code.count("\ndef _flat_recipe_") == 151


@pytest.mark.slow
def test_a_kit_of_the_larger_pilot_s_shape_imports_with_room_under_each_ceiling():
    """315 items, 291 distinct recipes and 517 parts, 134 functions shared: its
    recipes are past the 1 MiB a package's code held together, and its script
    past what one step may hold still."""
    documents = shaped_kit(**LARGER_PILOT_SHAPE)
    recipes = _recipes(documents)
    assert (len(documents), len(recipes)) == (315, 291)
    brought = sum(len(recipe.encode()) for recipe in recipes)
    assert WAS_MOST_PACKAGE_CODE_BYTES < brought
    assert brought * HEADROOM <= caps.MOST_PACKAGE_CODE_BYTES

    opening = closure_as_item(read_cls(pack_closure(documents, documents[0]["key"], meta=META)))

    script = opening.package.entries[OPENED_STEP]
    assert caps.MOST_CODE_BYTES < len(script)
    assert len(script) * HEADROOM <= caps.MOST_SCRIPT_BYTES
    assert script.count(b"\ndef _flat_shared_") == 134
    assert script.count(b"_flat_part(_flat_solids[") == 517
    rebuilt = FakeRebuild()
    result = import_package(
        opening.package, origin="a test", rebuild=rebuilt, motion=opening.motion
    )
    assert rebuilt.codes == [script.decode()]
    assert (result.item_dir / OPENED_STEP).read_bytes() == script


# --- one recipe, one step ----------------------------------------------------------------


def test_a_kits_ceiling_clocks_and_reading_limits_are_the_ones_costed():
    """Policy lock: each is a decision about what one import, load or node edit may
    cost this machine, measured at the value held here
    (``docs/extending/catalog.md``, "What the code caps cost"). Losing it, one
    moves with nobody having costed the reading at the new value, or the
    container's memory against it."""
    assert caps.MOST_SCRIPT_BYTES == 1280 * KIB
    assert flatten_module.MOST_RECIPE_BYTES == caps.MOST_PACKAGE_CODE_BYTES
    assert flatten_module.MOST_FLATTEN_SECONDS == 150.0
    assert flatten_module.MOST_OPENING_SECONDS == 150.0
    assert flatten_module.MOST_LOAD_SECONDS == 300.0
    assert confined.MOST_READ_MEMORY_BYTES == 384 * KIB * KIB
    assert confined.MOST_READ_CPU_SECONDS == 240
    assert confined.MOST_READ_WALL_SECONDS == 1800.0
    assert confined.MOST_REQUEST_READ_WALL_SECONDS == 120.0


def test_a_script_within_256_kib_is_still_written_with_every_recipe_whole():
    """Policy lock: which way a script is written is a stored format, and the line
    between the two ways stays where the script's cap stood. Moved up with the
    ceiling, every kit opened shared between the two would flatten to another
    script at its next load, and lose its tree."""
    assert flatten_module.WHOLE_WITHIN_BYTES == WAS_MOST_CODE_BYTES


def test_a_recipe_of_512_kib_opens_where_256_kib_was_the_bound():
    opening = closure_as_item(read_cls(_one_recipe_kit(_padded(RECIPE, 512 * KIB))))

    assert opening.package.entries[OPENED_STEP].count(b"\ndef _flat_recipe_") == 1


def test_a_recipe_a_byte_past_512_kib_is_refused_naming_the_bound():
    recipe = _padded(RECIPE, 512 * KIB + 1)

    with pytest.raises(CatalogImportTooLarge, match="at most 524288 bytes of code an item"):
        closure_as_item(read_cls(_one_recipe_kit(recipe)))


def test_a_flatten_reads_no_recipe_past_512_kib(monkeypatch):
    """Whoever calls it: a node edit's tree is not a package, and its recipes are
    held to the same cap before one is parsed."""

    def unreached(*args, **kwargs):
        raise AssertionError("resolved a tree holding a recipe past the cap")

    monkeypatch.setattr(flatten_module, "resolve", unreached)
    plate = leaf("plate", recipe=_padded(RECIPE, 512 * KIB + 1))
    root = assembly("kit", [member("p", plate)])

    with pytest.raises(FlattenRefused, match="more than 524288 bytes, the most one recipe may"):
        flatten(_items([root, plate]), root["key"])


def test_the_step_that_opens_a_closure_is_held_to_the_script_s_ceiling_only_as_the_engine_s_own():
    """A kit's script may be past what one step holds, and the package the engine
    opens it with is checked as its own. The same bytes read as a package
    somebody sent are a step past a step's cap: nothing a package says of itself
    gives it the ceiling."""
    opening = closure_as_item(read_cls(_tagged_kit(300 * KIB)))
    assert 512 * KIB < len(opening.package.entries[OPENED_STEP]) < 1280 * KIB

    check_package(opening.package, rebuild=FakeRebuild(), holder=SHARED)

    sent = read_cls(archive(opening.package.entries.items()))
    assert sent.meta["closure"] == opening.package.meta["closure"]
    with pytest.raises(CatalogImportTooLarge, match="at most 524288 bytes of code a step"):
        check_package(sent, rebuild=FakeRebuild(), holder=SHARED)


def test_the_engine_s_own_opening_is_rebuilt_whole_past_a_step_s_cap():
    opening = closure_as_item(read_cls(_tagged_kit(300 * KIB)))
    rebuilt = FakeRebuild()

    import_package(opening.package, origin="a test", rebuild=rebuilt, motion=opening.motion)

    assert [len(code.encode()) > 512 * KIB for code in rebuilt.codes] == [True]


# --- the ceilings ----------------------------------------------------------------------


def test_a_script_past_its_ceiling_is_refused_naming_the_bound_before_a_recipe_is_read(
    monkeypatch,
):
    def unreached(*args, **kwargs):
        raise AssertionError("resolved a tree already past the ceiling")

    monkeypatch.setattr(flatten_module, "resolve", unreached)
    recipe = "from build123d import Box\nparams = {'tag': 'p'}\nresult = Box(1, 1, 1)\n"
    half = {"tag": {"type": "str", "value": "t" * (caps.MOST_SCRIPT_BYTES // 2)}}
    pieces = [leaf(f"piece-{n}", recipe=recipe + f"# {n}\n", params=half) for n in range(2)]
    root = assembly("kit", [member(f"p{n}", piece) for n, piece in enumerate(pieces)])

    with pytest.raises(
        FlattenRefused, match=f"more than {caps.MOST_SCRIPT_BYTES} bytes, the most a kit's script"
    ):
        flatten(_items([root, *pieces]), root["key"])


def test_recipes_past_what_a_package_may_hold_together_are_refused_naming_the_bound(
    monkeypatch,
):
    """Five recipes of 420 KiB: each within a recipe's cap, 2,150,400 bytes together."""
    pieces = [leaf(f"piece-{n}", recipe=_padded(RECIPE + f"# {n}\n", 420 * KIB)) for n in range(5)]
    root = assembly("kit", [member(f"p{n}", piece) for n, piece in enumerate(pieces)])
    documents = [root, *pieces]

    with pytest.raises(CatalogImportTooLarge, match="at most 2097152 bytes of code together"):
        closure_as_item(read_cls(pack_closure(documents, root["key"], meta=META)))

    def unreached(*args, **kwargs):
        raise AssertionError("resolved a tree whose recipes are past what is read")

    monkeypatch.setattr(flatten_module, "resolve", unreached)
    with pytest.raises(FlattenRefused, match="recipes hold more than 2097152 bytes together"):
        flatten(_items(documents), root["key"])


# --- the clock -------------------------------------------------------------------------


def _small_kit() -> tuple[list[dict], str]:
    documents = kit_documents(10, group=4)
    return documents, documents[0]["key"]


def test_a_flatten_is_held_to_the_seconds_its_caller_gives():
    documents, root = _small_kit()

    with pytest.raises(FlattenRefused, match="took more than 0 seconds"):
        flatten(_items(documents), root, seconds=0.0)

    _, layout = _kit_parts()
    sent = to_closure(_kit_tree(layout))
    with pytest.raises(FlattenRefused, match="took more than 0 seconds"):
        flatten_closure(sent.items, sent.root, sent.parts, seconds=0.0)


def test_an_opening_past_its_clock_is_refused(monkeypatch):
    documents, root = _small_kit()
    monkeypatch.setattr(importer, "MOST_OPENING_SECONDS", 0.0)

    with pytest.raises(CatalogImportError, match="took more than 0 seconds") as refused:
        closure_as_item(read_cls(pack_closure(documents, root, meta=META)))
    assert not isinstance(refused.value, CatalogImportTooLarge)


def test_what_an_opening_spent_reading_its_recipes_counts_against_its_clock(monkeypatch):
    """One budget for the whole opening: the recipes are read and gated before the
    flatten starts, and that is as much of what an opening costs."""
    documents, root = _small_kit()
    asked = {}
    real = importer.flatten

    def watched(items, key, *, seconds, spent):
        asked.update(seconds=seconds, spent=spent)
        return real(items, key, seconds=seconds, spent=spent)

    monkeypatch.setattr(importer, "flatten", watched)
    closure_as_item(read_cls(pack_closure(documents, root, meta=META)))
    assert asked["seconds"] == flatten_module.MOST_OPENING_SECONDS
    assert asked["spent"] > 0.0

    with pytest.raises(FlattenRefused, match="took more than 5 seconds"):
        flatten(_items(documents), root, seconds=5.0, spent=5.0)


def _readings(monkeypatch) -> list[dict]:
    """Every request this process sends a confined reading, as it sends them."""
    sent = []
    real = confined._run

    def watched(request, wall, wait):
        # Not the reading of the runtime's names, made once for a process
        # whichever reading comes first.
        if request["task"] != "names":
            sent.append(dict(request))
        return real(request, wall, wait)

    monkeypatch.setattr(confined, "_run", watched)
    return sent


def test_an_import_s_load_reads_no_code_again_and_so_cannot_lose_its_rebuild_to_a_busy_lane(
    monkeypatch, tmp_path
):
    """The opening wrote the item's script from its closure moments before, in
    this import: the load takes the item to be that closure's root on that,
    and flattens nothing to check it. It flattened the closure again with the
    import gate held, and where the job lane was busy for the two minutes it
    waited there, an import whose rebuild had finished was taken back whole."""
    documents, root = _small_kit()
    rebuild_without_a_worker(monkeypatch)
    sent = _readings(monkeypatch)
    real = packages._write_in
    held = []

    async def with_the_job_lane_busy(*args, **kwargs):
        confined._ONE_AT_A_TIME.take(confined.JOB, 5.0)
        held.append(True)
        try:
            return await real(*args, **kwargs)
        finally:
            confined._ONE_AT_A_TIME.give(confined.JOB)

    monkeypatch.setattr(packages, "_write_in", with_the_job_lane_busy)
    monkeypatch.setattr(packages, "MOST_WAIT_AT_THE_GATE", 0.05)
    store = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "arts")

    with TestClient(create_app(store=store)) as client:
        answer = send(client, pack_closure(documents, root, meta=META))
        found = client.get("/catalog/items", params={"limit": 50})

    assert held == [True]
    assert answer.status_code == 200, answer.text
    assert answer.json()["opened_tree"] is True
    assert [item["key"] for item in found.json()["items"]] == [root]
    assert [request["task"] for request in sent] == ["open"]


def test_a_load_that_holds_something_waits_as_it_is_told_and_is_killed_at_its_own_clock(
    monkeypatch, tmp_path
):
    """A load that has no opening to go on reads the closure again: a start's,
    or an import of an item whose closure was stored before. Told a wait, it
    holds something others wait behind, so it waits that long for its turn and
    is killed three times its clock on, not the half hour a job's reading has."""
    documents, root = _small_kit()
    rebuild_without_a_worker(monkeypatch)
    store = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "arts")
    with TestClient(create_app(store=store)) as client:
        assert send(client, pack_closure(documents, root, meta=META)).status_code == 200
    confined.reopen()
    asked = {}
    real = confined._run

    def watched(request, wall, wait):
        if request["task"] == "flatten":
            asked[wait] = (request["seconds"], wall)
        return real(request, wall, wait)

    monkeypatch.setattr(confined, "_run", watched)
    (item_dir,) = [path.parent for path in importer.imported_catalog_root().rglob("manifest.json")]
    ledger = Ledger(tmp_path / "ledger.json")

    async def loaded_again(**told):
        other = Store(
            db_path=tmp_path / f"{len(asked)}.sqlite", artifacts_dir=tmp_path / f"arts-{len(asked)}"
        )
        await other.init()
        return await loader.load_house(other, ledger, item_dir, **told)

    asyncio.run(loaded_again(wait=7.0))
    asyncio.run(loaded_again())

    # Twice the opening's: a kit an import took just inside its clock must not
    # lose its tree to the same clock at a load.
    clock = flatten_module.MOST_LOAD_SECONDS
    assert clock == 2 * flatten_module.MOST_OPENING_SECONDS
    assert asked == {
        7.0: (clock, 3 * clock + 30),
        confined.MOST_WAIT_IN_A_JOB: (clock, confined.MOST_READ_WALL_SECONDS),
    }


def _with_no_opening_to_go_on(monkeypatch) -> None:
    """Have an import's load read the item's closure, as it does for an item
    whose closure an earlier import stored: one this import did not open."""
    real = packages._write_in

    async def unopened(*args, opened=None, **kwargs):
        return await real(*args, **kwargs)

    monkeypatch.setattr(packages, "_write_in", unopened)


def test_an_import_whose_load_cannot_read_the_closure_says_the_tree_was_not_opened(
    monkeypatch, tmp_path
):
    """The item is then its one step alone, with no members or interface: the
    import still lands, and its answer says which of the two it loaded as."""
    documents, root = _small_kit()
    rebuild_without_a_worker(monkeypatch)
    _with_no_opening_to_go_on(monkeypatch)

    def refused(items, key, *, seconds, wait=None):
        raise FlattenRefused(f"it took more than {seconds:g} seconds to read its recipes")

    monkeypatch.setattr(loader, "flatten", refused)
    store = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "arts")

    with TestClient(create_app(store=store)) as client:
        answer = send(client, pack_closure(documents, root, meta=META))

    assert answer.status_code == 200, answer.text
    assert answer.json()["root"] == root
    assert answer.json()["opened_tree"] is False


def test_an_import_whose_load_had_no_turn_at_reading_is_taken_back_not_kept_untreed(
    monkeypatch, tmp_path
):
    """The item's node is written once: a load that could not have the closure read
    writes none, and the import is answered as busy with nothing kept, rather
    than kept for good as its one step alone."""
    documents, root = _small_kit()
    rebuild_without_a_worker(monkeypatch)
    _with_no_opening_to_go_on(monkeypatch)
    real = loader.flatten
    busy = [True]

    def at_load(items, key, *, seconds, wait=None):
        if busy[0]:
            raise confined.ReadingBusy("this machine is busy reading other code")
        return real(items, key, seconds=seconds, wait=wait)

    monkeypatch.setattr(loader, "flatten", at_load)
    store = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "arts")

    with TestClient(create_app(store=store)) as client:
        refused = send(client, pack_closure(documents, root, meta=META))
        listed = client.get("/catalog/items", params={"limit": 50}).json()["items"]
        busy[0] = False
        again = send(client, pack_closure(documents, root, meta=META))

    assert refused.status_code == 503, refused.text
    assert "Retry-After" in refused.headers
    assert "busy reading other code" in refused.json()["detail"]
    assert listed == []
    assert again.status_code == 200, again.text
    assert again.json()["opened_tree"] is True


def test_a_start_that_cannot_read_a_closure_writes_no_node_and_asks_again_next_time(
    monkeypatch, tmp_path
):
    """An item already loaded keeps its place: only its node waits for the next start."""
    from types import SimpleNamespace

    recorded = []

    class Held:
        async def get_project(self, project_id):
            return SimpleNamespace(current_version_id=7)

        async def get_version(self, version_id):
            return SimpleNamespace(id=7, code="result = 1", bbox=None)

        async def catalog_node_of(self, version_id):
            return None

        async def record_catalog_node(self, *args):
            recorded.append(args)

    def unread(*args):
        raise confined.ReadingBusy("this machine is busy reading other code")

    monkeypatch.setattr(loader, "_node_of", unread)
    manifest = SimpleNamespace(id="kit")

    asyncio.run(loader._hold_catalog_node(Held(), 1, tmp_path, manifest))
    # A load is stopped by it instead, before it has written anything.
    with pytest.raises(confined.ReadingBusy):
        asyncio.run(loader._node_read(tmp_path, manifest, "result = 1", None))

    assert recorded == []


def test_an_app_that_stops_does_not_wait_for_an_import_waiting_to_read(monkeypatch, tmp_path):
    """A job waits half an hour for its turn at reading, in a thread nothing
    cancels: a stopping app tells it so, and it settles refused, nothing kept."""
    import time

    documents, root = _small_kit()
    rebuild_without_a_worker(monkeypatch)
    store = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "arts")
    waiting = confined._ONE_AT_A_TIME._waiting[confined.JOB]

    with confined._ONE_AT_A_TIME:
        with TestClient(create_app(store=store)) as client:
            started = client.post(
                "/packages/import",
                content=pack_closure(documents, root, meta=META),
                headers={"Content-Type": "application/octet-stream"},
            )
            assert started.status_code == 202, started.text
            deadline = time.monotonic() + 30
            while not waiting:
                assert time.monotonic() < deadline
                time.sleep(0.01)
            began = time.monotonic()
        stopped_in = time.monotonic() - began

    assert stopped_in < 30
    assert not waiting
    confined.reopen()
    assert asyncio.run(store.catalog_item_ids()) == {}


# --- an import reads a kit's code in its job, not in its request ----------------------------


def test_a_kit_is_answered_with_a_job_before_any_of_its_code_is_read(monkeypatch, tmp_path):
    documents, root = _small_kit()
    rebuild_without_a_worker(monkeypatch)
    reading, go_on = threading.Event(), threading.Event()
    real = packages.opened

    def held(package):
        reading.set()
        assert go_on.wait(60)
        return real(package)

    monkeypatch.setattr(packages, "opened", held)
    store = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "arts")

    with TestClient(create_app(store=store)) as client:
        started = client.post(
            "/packages/import",
            content=pack_closure(documents, root, meta=META),
            headers={"Content-Type": "application/octet-stream"},
        )
        assert started.status_code == 202, started.text
        assert reading.wait(60)
        pending = client.get(f"/packages/import/{started.json()['id']}").json()
        go_on.set()
        answer = settled(client, started)

    assert pending["state"] == "pending"
    assert answer.status_code == 200, answer.text


def test_a_kit_whose_code_the_gate_refuses_is_a_refused_job_with_the_sentence_a_request_gave(
    monkeypatch, tmp_path
):
    plate = leaf("plate", recipe="import os\n" + RECIPE)
    root = assembly("kit", [member("p", plate)])
    payload = pack_closure([root, plate], root["key"], meta=META)
    with pytest.raises(CatalogImportError) as in_process:
        closure_as_item(read_cls(payload))
    rebuild_without_a_worker(monkeypatch)
    store = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "arts")

    with TestClient(create_app(store=store)) as client:
        started = client.post(
            "/packages/import",
            content=payload,
            headers={"Content-Type": "application/octet-stream"},
        )
        job = settled_job(client, started)

    assert started.status_code == 202, started.text
    assert (job["state"], job["status"]) == ("refused", 400)
    assert job["detail"] == str(in_process.value)
    assert "was refused and was not imported" in job["detail"]


def test_a_kit_past_a_code_cap_is_still_refused_by_the_request_itself(monkeypatch, tmp_path):
    """What the bytes already say costs nothing to refuse, and is refused before a
    job is made: a recipe past its cap, and recipes past what a package may hold."""
    rebuild_without_a_worker(monkeypatch)
    monkeypatch.setattr(
        packages, "opened", lambda package: pytest.fail("read the code of a package past a cap")
    )
    store = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "arts")

    with TestClient(create_app(store=store)) as client:
        started = client.post(
            "/packages/import",
            content=_one_recipe_kit(_padded(RECIPE, caps.MOST_CODE_BYTES + 1)),
            headers={"Content-Type": "application/octet-stream"},
        )

    assert started.status_code == 413, started.text
    assert f"at most {caps.MOST_CODE_BYTES} bytes of code an item" in started.json()["detail"]
