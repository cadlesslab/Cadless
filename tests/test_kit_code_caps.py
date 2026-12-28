"""The code caps a kit of hundreds of recipes is held to.

One recipe, or one step a package brings, may hold 512 KiB. A kit's script and a
package's code together have ceilings of their own above that, since a kit of
hundreds of small recipes holds more than any one of them may: the two pilot
kits these were set for are generated here by shape, and open.
"""

from __future__ import annotations

import hashlib

import pytest
from fastapi.testclient import TestClient

from backend.app import create_app
from cadless.catalog import flatten as flatten_module
from cadless.catalog import importer
from cadless.catalog import rebuild as caps
from cadless.catalog.flatten import FlattenRefused, flatten, flatten_closure
from cadless.catalog.importer import (
    OPENED_STEP,
    CatalogImportError,
    CatalogImportTooLarge,
    check_package,
    closure_as_item,
    import_package,
)
from cadless.catalog.item import item_from_document
from cadless.catalog.pack import pack_closure, read_cls
from cadless.config import settings
from cadless.node_tree import to_closure
from cadless.store import Store
from tests.cls_fixtures import FakeRebuild, archive, rebuild_without_a_worker
from tests.import_jobs import send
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


def test_a_kit_of_the_smaller_pilot_s_shape_opens_as_one_script():
    """163 items, 151 distinct recipes of 746,354 bytes, 88 functions shared: its
    script, 383,189 bytes with each written once, was past the 256 KiB one held."""
    documents = shaped_kit(**SMALLER_PILOT_SHAPE)
    recipes = _recipes(documents)
    assert (len(documents), len(recipes)) == (163, 151)
    assert sum(len(recipe.encode()) for recipe in recipes) >= 746_354

    flat = flatten(
        _items(documents), documents[0]["key"], seconds=flatten_module.MOST_OPENING_SECONDS
    )

    size = len(flat.code.encode())
    assert WAS_MOST_CODE_BYTES < 383_189 <= size <= caps.MOST_SCRIPT_BYTES
    assert flat.code.count("\ndef _flat_shared_") == 88
    assert flat.code.count("\ndef _flat_recipe_") == 151


def test_a_kit_of_the_larger_pilot_s_shape_imports(monkeypatch):
    """314 items, 291 distinct recipes of 1,294,833 bytes, 517 parts, 134 functions
    shared: past the 1 MiB a package's code held together before a recipe was
    read, and its script, 771,174 bytes, past what one step may hold still."""
    documents = shaped_kit(**LARGER_PILOT_SHAPE)
    recipes = _recipes(documents)
    assert (len(documents), len(recipes)) == (315, 291)
    brought = sum(len(recipe.encode()) for recipe in recipes)
    assert WAS_MOST_PACKAGE_CODE_BYTES < 1_294_833 <= brought <= caps.MOST_PACKAGE_CODE_BYTES

    opening = closure_as_item(read_cls(pack_closure(documents, documents[0]["key"], meta=META)))

    script = opening.package.entries[OPENED_STEP]
    assert caps.MOST_CODE_BYTES < 771_174 <= len(script) <= caps.MOST_SCRIPT_BYTES
    assert script.count(b"\ndef _flat_shared_") == 134
    assert script.count(b"_flat_part(_flat_solids[") == 517
    rebuilt = FakeRebuild()
    result = import_package(
        opening.package, origin="a test", rebuild=rebuilt, motion=opening.motion
    )
    assert rebuilt.codes == [script.decode()]
    assert (result.item_dir / OPENED_STEP).read_bytes() == script


# --- one recipe, one step ----------------------------------------------------------------


def test_the_code_caps_are_the_ones_costed():
    """Policy lock: each is a decision about what one import may cost this process
    and the worker, measured at the value held here (``docs/extending/catalog.md``,
    "What the code caps cost"). Losing it, a cap moves with nobody having costed
    the parse, the gate and the flatten at the new one."""
    assert caps.MOST_CODE_BYTES == 512 * KIB
    assert caps.MOST_SCRIPT_BYTES == 1280 * KIB
    assert caps.MOST_PACKAGE_CODE_BYTES == 2048 * KIB
    assert flatten_module.MOST_RECIPE_BYTES == caps.MOST_PACKAGE_CODE_BYTES
    assert flatten_module.MOST_FLATTEN_SECONDS == 60.0
    assert flatten_module.MOST_OPENING_SECONDS == 180.0
    assert flatten_module.MOST_FIELD_WORK == 40_000_000_000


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

    check_package(opening.package, rebuild=FakeRebuild())

    sent = read_cls(archive(opening.package.entries.items()))
    assert sent.meta["closure"] == opening.package.meta["closure"]
    with pytest.raises(CatalogImportTooLarge, match="at most 524288 bytes of code a step"):
        check_package(sent, rebuild=FakeRebuild())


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

    with pytest.raises(FlattenRefused, match="more than 1310720 bytes, the most a kit's script"):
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


def _braced_kit(braces: int) -> tuple[dict, str]:
    """A kit of one leaf whose script holds ``braces`` opening braces, as a text
    param's value."""
    recipe = "from build123d import Box\nparams = {'tag': 'p'}\nresult = Box(1, 1, 1)\n"
    piece = leaf("piece", recipe=recipe, params={"tag": {"type": "str", "value": "{" * braces}})
    root = assembly("kit", [member("p", piece)])
    return _items([root, piece]), root["key"]


def test_a_script_past_256_kib_too_dense_in_formatted_fields_is_refused_before_it_is_parsed(
    monkeypatch,
):
    """Python's parser reads each formatted field in time that grows with the text
    after it, so a large script dense in them takes minutes to parse, in one
    stretch no clock interrupts: it is refused off a count of its text."""
    gated = []
    real = flatten_module._gated
    monkeypatch.setattr(
        flatten_module, "_gated", lambda code, what: gated.append(what) or real(code, what)
    )
    items, root = _braced_kit(400 * KIB)

    with pytest.raises(FlattenRefused, match="braces and formatted strings.*fewer f-strings"):
        flatten(items, root)

    assert "the script written" not in gated


def test_a_script_within_256_kib_is_written_however_dense_in_braces():
    """No script that could be written before is refused for its fields: 220 KiB of
    braces in a script of its size is past what a larger script is given."""
    items, root = _braced_kit(220 * KIB)

    code = flatten(items, root).code

    assert code.count("{") * len(code.encode()) > flatten_module.MOST_FIELD_WORK
    assert len(code.encode()) <= 256 * KIB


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


def test_a_kit_is_opened_and_loaded_on_the_opening_s_clock_not_a_request_s(monkeypatch, tmp_path):
    """An import and the load after it read a whole kit, on a clock sized for one;
    a flatten answered in its request keeps the shorter. With the shorter spent
    before it starts, the kit still opens, and its load still finds its stored
    script to be its closure's: the item is the closure's root, by key."""
    documents, root = _small_kit()
    rebuild_without_a_worker(monkeypatch)
    monkeypatch.setattr(flatten_module, "MOST_FLATTEN_SECONDS", 0.0)
    with pytest.raises(FlattenRefused):
        flatten(_items(documents), root)
    store = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "arts")

    with TestClient(create_app(store=store)) as client:
        answer = send(client, pack_closure(documents, root, meta=META))
        found = client.get("/catalog/items", params={"limit": 50})

    assert answer.status_code == 200, answer.text
    assert [item["key"] for item in found.json()["items"]] == [root]
