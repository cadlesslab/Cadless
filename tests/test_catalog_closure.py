"""Package format 2: a closure of items by key, written, read and imported.

Format 1 carries one item and its ladder of steps. Format 2 carries an item and
every item it places, to any depth, each under its own key. These tests write a
closure with the engine's writer, read it back, and import it; the refusals that
need a package no writer would make are built by hand.
"""

from __future__ import annotations

import io
import json
import pathlib
import shutil
import zipfile

import pytest

from cadless.catalog import rebuild
from cadless.catalog.holders import SHARED
from cadless.catalog.importer import (
    CatalogImportError,
    CatalogImportTooLarge,
    import_closure,
    imported_item_store,
    stage_package,
)
from cadless.catalog.manifest import NOT_OPENABLE, load_manifest
from cadless.catalog.pack import (
    ClsError,
    PackError,
    closure_order,
    document_bytes,
    pack_closure,
    read_cls,
)
from cadless.config import settings
from tests.item_fixtures import IDENTITY, RECIPE, assembly, feature, keyed, leaf, member

META = {"content_version": "1.0.0", "license": "MIT", "title": "Kit"}


@pytest.fixture(autouse=True)
def isolate(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    monkeypatch.setattr(settings, "catalog_root", tmp_path / "bundled")
    (tmp_path / "data").mkdir()


def a_kit():
    """A root placing a plate twice and a bracket item that itself places the plate."""
    plate = leaf("plate", features=[feature("seat")])
    bracket = assembly("bracket", [member("plate", plate)])
    # The bracket offers its plate's seat, so the root's offer through it holds.
    bracket = keyed(
        {
            **bracket,
            "interface": {
                **bracket["interface"],
                "offers": [{"path": ["plate"], "feature": "seat"}],
            },
        }
    )
    root = assembly(
        "kit",
        [member("left", plate), member("right", plate), member("bracket", bracket)],
        offers=[{"path": ["bracket", "plate"], "feature": "seat"}],
    )
    return plate, bracket, root


def packed_kit(**overrides) -> bytes:
    plate, bracket, root = a_kit()
    return pack_closure([root, bracket, plate], root["key"], meta=META, **overrides)


def hand_packed(entries: dict[str, bytes], meta: dict) -> bytes:
    """Exactly these entries and this ``cls.json``, for the packages no writer makes."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as out:
        for name, blob in {**entries, "cls.json": json.dumps(meta).encode()}.items():
            info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            out.writestr(info, blob)
    return buffer.getvalue()


def opened(payload: bytes) -> tuple[dict[str, bytes], dict]:
    package = read_cls(payload)
    entries = {k: v for k, v in package.entries.items() if k != "cls.json"}
    return entries, json.loads(package.entries["cls.json"])


def relisted(entries: dict[str, bytes], meta: dict) -> dict:
    """``meta`` with each item's bytes counted again from ``entries``."""
    for item in meta["items"]:
        prefix = f"items/{item['key']}/"
        item["bytes"] = sum(len(b) for n, b in entries.items() if n.startswith(prefix))
    return meta


# --- writing and reading ------------------------------------------------------ #


def test_a_closure_is_written_under_each_items_key_and_read_back():
    plate, bracket, root = a_kit()
    package = read_cls(packed_kit())
    assert package.format_version == 2
    assert package.root == root["key"]
    assert [item.key for item in package.closure()][-1] == root["key"]
    assert {item.key: set(item.deps) for item in package.closure()} == {
        plate["key"]: set(),
        bracket["key"]: {plate["key"]},
        root["key"]: {plate["key"], bracket["key"]},
    }
    recipe = package.entries[f"items/{plate['key']}/steps/recipe.py"].decode()
    assert recipe == plate["body"]["recipe"]
    assert json.loads(package.entries[f"items/{root['key']}/item.json"]) == root


def test_the_writer_refuses_a_document_whose_key_is_not_its_own():
    plate = {**leaf(), "name": "edited"}
    with pytest.raises(PackError, match="keys as"):
        pack_closure([plate], plate["key"], meta=META)


def test_the_writer_refuses_documents_that_are_not_the_roots_closure():
    _, _, root = a_kit()
    with pytest.raises(PackError, match="does not carry"):
        pack_closure([root], root["key"], meta=META)


def test_a_format_1_package_carrying_items_is_refused():
    entries, meta = opened(packed_kit())
    with pytest.raises(ClsError, match="items/"):
        read_cls(hand_packed(entries, {**meta, "format_version": 1}))


def test_a_closure_carrying_a_format_1_step_is_refused():
    entries, meta = opened(packed_kit())
    with pytest.raises(ClsError, match="format 2 layout"):
        read_cls(hand_packed({**entries, "steps/01.py": b"result = 1\n"}, meta))


def test_a_signed_closure_is_refused():
    entries, meta = opened(packed_kit())
    with pytest.raises(ClsError, match="signatures are defined for format 1"):
        read_cls(hand_packed({**entries, "signature": b"{}"}, meta))


def test_an_item_file_outside_its_three_places_is_refused():
    plate, _, _ = a_kit()
    entries, meta = opened(packed_kit())
    entries[f"items/{plate['key']}/notes.txt"] = b"hi"
    with pytest.raises(ClsError, match="format 2 layout"):
        read_cls(hand_packed(entries, relisted(entries, meta)))


def test_an_entry_that_climbs_out_of_its_item_is_refused():
    plate, _, _ = a_kit()
    entries, meta = opened(packed_kit())
    entries[f"items/{plate['key']}/artifacts/../../../evil.py"] = b"x"
    with pytest.raises(ClsError, match="traversal"):
        read_cls(hand_packed(entries, meta))


def test_an_items_stated_bytes_must_be_what_its_own_entries_hold():
    entries, meta = opened(packed_kit())
    meta["items"][0]["bytes"] += 1
    with pytest.raises(ClsError, match="bytes"):
        read_cls(hand_packed(entries, meta))


def test_an_artifact_counts_toward_its_own_items_bytes_only():
    plate, _, root = a_kit()
    package = read_cls(packed_kit(artifacts={plate["key"]: {"model.glb": b"g" * 100}}))
    sizes = {item.key: item.bytes for item in package.closure()}
    alone = {item.key: item.bytes for item in read_cls(packed_kit()).closure()}
    assert sizes[plate["key"]] == alone[plate["key"]] + 100
    assert sizes[root["key"]] == alone[root["key"]]


def test_a_dependency_the_package_does_not_carry_is_refused():
    plate, _, root = a_kit()
    entries, meta = opened(packed_kit())
    entries = {n: b for n, b in entries.items() if not n.startswith(f"items/{plate['key']}/")}
    meta["items"] = [item for item in meta["items"] if item["key"] != plate["key"]]
    with pytest.raises(ClsError, match="does not carry"):
        read_cls(hand_packed(entries, meta))


def test_an_item_the_root_does_not_reach_is_refused():
    stray = leaf("stray", params={"w": {"type": "float", "value": 3}})
    _, bracket, root = a_kit()
    plate = leaf("plate", features=[feature("seat")])
    with pytest.raises(PackError, match="does not reach"):
        pack_closure([root, bracket, plate, stray], root["key"], meta=META)


def test_a_cycle_is_refused():
    a, b = "a" * 64, "b" * 64

    class Listed:
        def __init__(self, *deps):
            self.deps = deps

    with pytest.raises(ValueError, match="itself"):
        closure_order({a: Listed(b), b: Listed(a)}, a)


def test_a_recipe_that_is_not_utf8_is_refused_when_the_package_is_opened():
    plate, _, _ = a_kit()
    entries, meta = opened(packed_kit())
    entries[f"items/{plate['key']}/steps/recipe.py"] = b"\xff\xfe"
    with pytest.raises(ClsError, match="utf-8"):
        read_cls(hand_packed(entries, relisted(entries, meta)))


# --- importing ---------------------------------------------------------------- #


def test_a_closure_is_stored_by_key_and_not_opened():
    plate, bracket, root = a_kit()
    result = import_closure(read_cls(packed_kit(artifacts={plate["key"]: {"model.glb": b"g"}})))
    assert result.root == root["key"]
    assert set(result.stored) == {plate["key"], bracket["key"], root["key"]}
    assert (result.openable, result.reason) == (False, NOT_OPENABLE)
    stored = imported_item_store() / plate["key"]
    assert sorted(p.relative_to(stored).as_posix() for p in stored.rglob("*") if p.is_file()) == [
        "item.json",
        "steps/recipe.py",
    ]
    assert load_manifest(stored).key == plate["key"]


def test_an_item_the_store_already_holds_is_not_written_again():
    plate, _, _ = a_kit()
    import_closure(read_cls(packed_kit()))
    document = imported_item_store() / plate["key"] / "item.json"
    before = document.stat()
    result = import_closure(read_cls(packed_kit()))
    assert plate["key"] in result.held
    assert plate["key"] not in result.stored
    assert (document.stat().st_ino, document.stat().st_mtime_ns) == (
        before.st_ino,
        before.st_mtime_ns,
    )


def test_a_key_whose_directory_does_not_read_back_as_it_is_replaced():
    plate, _, _ = a_kit()
    damaged = imported_item_store() / plate["key"]
    damaged.mkdir(parents=True)
    (damaged / "item.json").write_bytes(b"not the plate")
    result = import_closure(read_cls(packed_kit()))
    assert plate["key"] in result.stored
    assert load_manifest(damaged).key == plate["key"]


def test_a_key_another_import_places_first_is_kept_as_it_placed_it(monkeypatch, tmp_path):
    plate, _, _ = a_kit()
    import_closure(read_cls(packed_kit()))
    target = imported_item_store() / plate["key"]
    theirs = tmp_path / "theirs"
    shutil.copytree(target, theirs)
    shutil.rmtree(target)
    real = pathlib.Path.rename

    def racing(self, destination):
        # Another import puts the same key in place between this one's check and
        # its move.
        if pathlib.Path(destination) == target and not target.exists():
            shutil.copytree(theirs, target)
        return real(self, destination)

    monkeypatch.setattr(pathlib.Path, "rename", racing)
    result = import_closure(read_cls(packed_kit()))
    assert plate["key"] in result.held
    assert load_manifest(target).key == plate["key"]


def test_what_is_stored_is_the_imports_own_writing_of_the_checked_document():
    plate, _, _ = a_kit()
    entries, meta = opened(packed_kit())
    name = f"items/{plate['key']}/item.json"
    entries[name] = json.dumps(json.loads(entries[name]), separators=(",", ":")).encode()
    import_closure(read_cls(hand_packed(entries, relisted(entries, meta))))
    stored = (imported_item_store() / plate["key"] / "item.json").read_bytes()
    assert stored == document_bytes(plate)


@pytest.mark.parametrize(
    ("spoil", "said"),
    [
        (lambda raw: raw.decode().encode("utf-16"), "UTF-8"),
        (lambda raw: raw.decode().encode("utf-32"), "UTF-8"),
        (lambda raw: b"\xef\xbb\xbf" + raw, "byte order mark"),
        (lambda raw: raw.replace(b'"kind":"solid"', b'"kind":"solid","kind":"solid"'), "twice"),
        (lambda raw: raw.replace(b'"envelope":null', b'"envelope":[NaN,1,1]'), "NaN"),
    ],
)
def test_a_document_not_written_strictly_is_refused(spoil, said):
    plate, _, _ = a_kit()
    entries, meta = opened(packed_kit())
    name = f"items/{plate['key']}/item.json"
    entries[name] = spoil(entries[name])
    with pytest.raises(CatalogImportError, match=said):
        import_closure(read_cls(hand_packed(entries, relisted(entries, meta))))


def test_a_recipe_stated_twice_in_one_body_is_refused_whichever_one_a_reader_keeps():
    plate, _, _ = a_kit()
    entries, meta = opened(packed_kit())
    name = f"items/{plate['key']}/item.json"
    evil = json.dumps("import os\nparams = {'w': 1.0}\nresult = os.getcwd()\n").encode()
    entries[name] = entries[name].replace(b'"kind":"solid"', b'"kind":"solid","recipe":' + evil)
    with pytest.raises(CatalogImportError, match="twice"):
        import_closure(read_cls(hand_packed(entries, relisted(entries, meta))))


CRLF_RECIPE = RECIPE.replace("\n", "\r\n")


def test_a_recipe_with_crlf_line_ends_is_stored_and_reads_back():
    plate = leaf("plate", recipe=CRLF_RECIPE)
    root = assembly("kit", [member("p", plate)])
    import_closure(read_cls(pack_closure([root, plate], root["key"], meta=META)))
    stored = imported_item_store() / plate["key"]
    assert (stored / "steps" / "recipe.py").read_bytes() == CRLF_RECIPE.encode()
    assert load_manifest(stored).key == plate["key"]


def test_a_crlf_recipe_file_beside_an_lf_document_is_refused():
    plate, _, _ = a_kit()
    entries, meta = opened(packed_kit())
    name = f"items/{plate['key']}/steps/recipe.py"
    entries[name] = entries[name].replace(b"\n", b"\r\n")
    with pytest.raises(CatalogImportError, match="recipe"):
        import_closure(read_cls(hand_packed(entries, relisted(entries, meta))))


def test_an_import_past_the_stores_item_cap_is_refused(monkeypatch):
    from cadless.catalog import importer

    monkeypatch.setattr(importer, "MOST_STORED_ITEMS", 2)
    with pytest.raises(CatalogImportTooLarge, match="at most 2 items"):
        import_closure(read_cls(packed_kit()))
    assert not list(imported_item_store().iterdir())


def test_an_import_past_the_stores_byte_cap_is_refused(monkeypatch):
    from cadless.catalog import importer

    import_closure(read_cls(packed_kit()))
    other = leaf("other", params={"w": {"type": "float", "value": 3}})
    root = assembly("kit2", [member("o", other)])
    size = sum(p.stat().st_size for p in imported_item_store().rglob("*") if p.is_file())
    monkeypatch.setattr(importer, "MOST_STORED_BYTES", size + 10)
    with pytest.raises(CatalogImportTooLarge, match="bytes"):
        import_closure(read_cls(pack_closure([root, other], root["key"], meta=META)))


def test_a_document_past_its_byte_cap_is_refused(monkeypatch):
    from cadless.catalog import importer

    monkeypatch.setattr(importer, "MOST_ITEM_DOCUMENT_BYTES", 64)
    with pytest.raises(CatalogImportTooLarge, match="document"):
        import_closure(read_cls(packed_kit()))


def test_an_item_id_past_its_length_cap_is_refused():
    plate = leaf("p" * 129)
    root = assembly("kit", [member("p", plate)])
    with pytest.raises(CatalogImportError, match="longer than 128"):
        import_closure(read_cls(pack_closure([root, plate], root["key"], meta=META)))


@pytest.mark.parametrize("item_id", ["plate\x1f", "pla\u200bte", " plate", "pla\u00a0te"], ids=repr)
def test_an_item_id_holding_what_cannot_be_seen_is_refused(item_id):
    """Any item of a closure, not its root alone: each is stored and shown by its id."""
    plate = leaf(item_id)
    root = assembly("kit", [member("p", plate)])
    with pytest.raises(CatalogImportError, match="cannot be seen where an id is shown"):
        import_closure(read_cls(pack_closure([root, plate], root["key"], meta=META)))


def test_an_item_listed_under_another_id_is_refused():
    entries, meta = opened(packed_kit())
    meta["items"][0]["id"] = "someone-else"
    with pytest.raises(CatalogImportError, match="listed as 'someone-else'"):
        import_closure(read_cls(hand_packed(entries, meta)))


def test_a_members_item_carrying_a_recipe_is_refused():
    _, bracket, _ = a_kit()
    entries, meta = opened(packed_kit())
    entries[f"items/{bracket['key']}/steps/recipe.py"] = RECIPE.encode()
    with pytest.raises(CatalogImportError, match="not a solid"):
        import_closure(read_cls(hand_packed(entries, relisted(entries, meta))))


def test_a_joint_end_no_member_holds_is_refused():
    plate = leaf("plate", features=[feature("seat")])
    joint = {
        "ends": [{"path": ["a"], "feature": "seat"}, {"path": ["b"], "feature": "nope"}],
        "fit": None,
    }
    root = assembly("kit", [member("a", plate), member("b", plate)], joints=[joint])
    with pytest.raises(CatalogImportError, match="joins 'nope'"):
        import_closure(read_cls(pack_closure([root, plate], root["key"], meta=META)))


def test_a_listing_past_its_item_cap_is_refused(monkeypatch):
    from cadless.catalog import pack

    monkeypatch.setattr(pack, "MAX_CLOSURE_ITEMS", 2)
    with pytest.raises(ClsError, match="at most 2"):
        read_cls(packed_kit())


def test_an_item_past_its_dep_cap_is_refused(monkeypatch):
    from cadless.catalog import pack

    monkeypatch.setattr(pack, "MAX_ITEM_DEPS", 1)
    with pytest.raises(ClsError, match="more than 1 deps"):
        read_cls(packed_kit())


def test_a_cls_json_past_its_byte_cap_is_refused(monkeypatch):
    from cadless.catalog import pack

    monkeypatch.setattr(pack, "MAX_META_BYTES", 100)
    with pytest.raises(ClsError, match="larger than 100 bytes"):
        read_cls(packed_kit())


def test_a_listing_item_with_a_field_of_its_own_is_refused():
    entries, meta = opened(packed_kit())
    meta["items"][0]["extra"] = 1
    with pytest.raises(ClsError, match="exactly"):
        read_cls(hand_packed(entries, meta))


def test_a_dep_listed_twice_is_refused():
    _, bracket, _ = a_kit()
    entries, meta = opened(packed_kit())
    for item in meta["items"]:
        if item["key"] == bracket["key"]:
            item["deps"] = item["deps"] * 2
    with pytest.raises(ClsError, match="twice"):
        read_cls(hand_packed(entries, meta))


def test_a_listed_item_with_no_document_is_refused_when_opened():
    plate, _, _ = a_kit()
    entries, meta = opened(packed_kit())
    del entries[f"items/{plate['key']}/item.json"]
    with pytest.raises(ClsError, match="carries no item.json"):
        read_cls(hand_packed(entries, relisted(entries, meta)))


def test_the_writer_refuses_a_member_with_no_reference_key():
    plate = leaf("plate")
    placed = member("p", plate)
    del placed["ref"]["key"]
    root = assembly("kit", [member("q", plate)])
    root["body"]["members"].append(placed)
    root = keyed(root)
    with pytest.raises(PackError, match="no reference key"):
        pack_closure([root, plate], root["key"], meta=META)


def test_a_format_1_package_with_an_items_directory_entry_is_refused():
    entries, meta = opened(packed_kit())
    format_one = {"steps/01.py": b"result = 1\n", "items/": b""}
    with pytest.raises(ClsError, match="items/"):
        read_cls(hand_packed(format_one, {**meta, "format_version": 1}))


def test_a_format_1_packages_items_files_are_refused_before_they_are_decompressed(monkeypatch):
    from cadless.catalog import pack

    entries, meta = opened(packed_kit())
    read = []
    real = pack._read_member

    def reading(archive, info, **kwargs):
        read.append(info.filename)
        return real(archive, info, **kwargs)

    monkeypatch.setattr(pack, "_read_member", reading)
    with pytest.raises(ClsError, match="items/"):
        read_cls(hand_packed(entries, {**meta, "format_version": 1}))
    assert read == ["cls.json"]


def test_an_item_whose_document_does_not_key_as_its_key_is_refused():
    plate, _, _ = a_kit()
    entries, meta = opened(packed_kit())
    name = f"items/{plate['key']}/item.json"
    edited = json.loads(entries[name])
    edited["name"] = "Swapped"
    entries[name] = json.dumps(edited).encode()
    with pytest.raises(CatalogImportError, match="keys as"):
        import_closure(read_cls(hand_packed(entries, relisted(entries, meta))))
    assert not imported_item_store().exists() or not list(imported_item_store().iterdir())


def test_an_item_filed_under_another_items_key_is_refused():
    plate, bracket, _ = a_kit()
    entries, meta = opened(packed_kit())
    a, b = f"items/{plate['key']}/", f"items/{bracket['key']}/"
    entries = {
        (b + n[len(a) :] if n.startswith(a) else a + n[len(b) :] if n.startswith(b) else n): blob
        for n, blob in entries.items()
    }
    with pytest.raises(CatalogImportError, match="filed under"):
        import_closure(read_cls(hand_packed(entries, relisted(entries, meta))))


def test_a_recipe_file_other_than_the_documents_recipe_is_refused():
    plate, _, _ = a_kit()
    entries, meta = opened(packed_kit())
    entries[f"items/{plate['key']}/steps/recipe.py"] = b"params = {'w': 1.0}\nresult = 1\n"
    with pytest.raises(CatalogImportError, match="recipe"):
        import_closure(read_cls(hand_packed(entries, relisted(entries, meta))))


def test_listed_deps_must_be_the_items_the_document_places():
    _, bracket, _ = a_kit()
    entries, meta = opened(packed_kit())
    for item in meta["items"]:
        if item["key"] == bracket["key"]:
            item["deps"] = []
    with pytest.raises(CatalogImportError, match="deps"):
        import_closure(read_cls(hand_packed(entries, meta)))


def test_a_recipe_the_code_gate_refuses_is_refused():
    recipe = "import os\n\nparams = {'w': 1.0}\n\nresult = os.getcwd()\n"
    plate = leaf("plate", recipe=recipe, params={"w": {"type": "float", "value": 1}})
    root = assembly("kit", [member("p", plate)])
    payload = pack_closure([root, plate], root["key"], meta=META)
    with pytest.raises(CatalogImportError, match="recipe.py"):
        import_closure(read_cls(payload))
    assert not imported_item_store().exists() or not list(imported_item_store().iterdir())


def test_a_recipe_past_the_code_cap_is_refused(monkeypatch):
    monkeypatch.setattr(rebuild, "MOST_CODE_BYTES", 40)
    with pytest.raises(CatalogImportTooLarge, match="plate"):
        import_closure(read_cls(packed_kit()))


def test_a_recipe_past_the_code_cap_is_refused_before_any_document_is_read(monkeypatch):
    from cadless.catalog import importer

    read = []
    monkeypatch.setattr(importer, "item_from_document", lambda doc: read.append(doc))
    monkeypatch.setattr(rebuild, "MOST_CODE_BYTES", 40)
    with pytest.raises(CatalogImportTooLarge):
        import_closure(read_cls(packed_kit()))
    assert read == []


def test_a_document_stating_another_recipe_than_its_file_is_refused_before_it_is_read(
    monkeypatch,
):
    from cadless.catalog import importer

    read = []
    monkeypatch.setattr(importer, "item_from_document", lambda doc: read.append(doc))
    plate, _, _ = a_kit()
    entries, meta = opened(packed_kit())
    entries[f"items/{plate['key']}/steps/recipe.py"] = b"params = {'w': 1.0}\nresult = 1\n"
    with pytest.raises(CatalogImportError, match="recipe"):
        import_closure(read_cls(hand_packed(entries, relisted(entries, meta))))
    assert read == []


def test_a_shared_items_recipe_counts_once_toward_the_packages_code(monkeypatch):
    # The plate is placed three times in two items; its recipe is built once.
    size = len(leaf("plate")["body"]["recipe"].encode())
    monkeypatch.setattr(rebuild, "MOST_PACKAGE_CODE_BYTES", size)
    assert import_closure(read_cls(packed_kit())).root


def test_a_packages_recipes_together_past_the_cap_are_refused(monkeypatch):
    monkeypatch.setattr(rebuild, "MOST_PACKAGE_CODE_BYTES", 10)
    with pytest.raises(CatalogImportTooLarge, match="together"):
        import_closure(read_cls(packed_kit()))


def test_placed_params_must_fit_the_placed_items_declared_types():
    plate = leaf("plate")
    root = assembly("kit", [member("p", plate, params={"w": "wide"})])
    with pytest.raises(CatalogImportError, match="'w'"):
        import_closure(read_cls(pack_closure([root, plate], root["key"], meta=META)))


def test_placed_params_must_be_ones_the_placed_item_declares():
    plate = leaf("plate")
    root = assembly("kit", [member("p", plate, params={"depth": 2.0})])
    with pytest.raises(CatalogImportError, match="depth"):
        import_closure(read_cls(pack_closure([root, plate], root["key"], meta=META)))


def test_a_member_in_metres_is_refused_with_a_sentence():
    plate = leaf("plate", units="m")
    root = assembly("kit", [member("p", plate)])
    with pytest.raises(CatalogImportError, match="millimetres"):
        import_closure(read_cls(pack_closure([root, plate], root["key"], meta=META)))


def test_a_reference_naming_another_id_than_the_items_is_refused():
    plate = leaf("plate")
    placed = member("p", plate)
    placed["ref"]["id"] = "not-the-plate"
    root = assembly("kit", [placed])
    with pytest.raises(CatalogImportError, match="not-the-plate"):
        import_closure(read_cls(pack_closure([root, plate], root["key"], meta=META)))


def test_an_offer_no_member_holds_is_refused():
    plate = leaf("plate")
    root = assembly("kit", [member("p", plate)], offers=[{"path": ["p"], "feature": "seat"}])
    with pytest.raises(CatalogImportError, match="seat"):
        import_closure(read_cls(pack_closure([root, plate], root["key"], meta=META)))


def test_an_offer_through_a_copy_of_a_pattern_reads_the_patterns_item():
    plate = leaf("plate", features=[feature("seat")])
    root = assembly(
        "kit",
        [member("p", plate, pattern=[IDENTITY, IDENTITY])],
        offers=[{"path": ["p[1]"], "feature": "seat"}],
    )
    assert import_closure(read_cls(pack_closure([root, plate], root["key"], meta=META))).root


def test_a_closure_is_not_staged_as_a_catalog_item():
    with pytest.raises(CatalogImportError, match="format 2"):
        stage_package(read_cls(packed_kit()), origin="a file", holder=SHARED)


# --- what holds a key, and two imports of one key at once ------------------- #


def _good_copies(tmp_path) -> dict[str, pathlib.Path]:
    """A good stored copy of each item of the kit, kept outside the store, and the store emptied."""
    import_closure(read_cls(packed_kit()))
    copies = {}
    for stored in imported_item_store().iterdir():
        copies[stored.name] = tmp_path / "copies" / stored.name
        shutil.copytree(stored, copies[stored.name])
        shutil.rmtree(stored)
    return copies


def _is_good(key: str) -> bool:
    stored = imported_item_store() / key
    names = sorted(p.relative_to(stored).as_posix() for p in stored.rglob("*"))
    solid = (stored / "steps").exists()
    expected = ["item.json", "steps", "steps/recipe.py"] if solid else ["item.json"]
    return (
        names == expected
        and not any(p.is_symlink() for p in stored.rglob("*"))
        and (load_manifest(stored).key == key)
    )


def _plate_key() -> str:
    return a_kit()[0]["key"]


def _bracket_key() -> str:
    return a_kit()[1]["key"]


def _symlinked_document(copies, target):
    shutil.copytree(copies[target.name], target)
    (target / "item.json").unlink()
    (target / "item.json").symlink_to(copies[target.name] / "item.json")


def _no_recipe(copies, target):
    shutil.copytree(copies[target.name], target)
    shutil.rmtree(target / "steps")


def _an_extra_entry(copies, target):
    shutil.copytree(copies[target.name], target)
    (target / "notes.txt").write_text("extra")


def _symlinked_steps(copies, target):
    shutil.copytree(copies[target.name], target)
    shutil.rmtree(target / "steps")
    (target / "steps").symlink_to(copies[target.name] / "steps")


def _symlinked_recipe(copies, target):
    shutil.copytree(copies[target.name], target)
    (target / "steps" / "recipe.py").unlink()
    (target / "steps" / "recipe.py").symlink_to(copies[target.name] / "steps" / "recipe.py")


def _another_items_files(copies, target):
    shutil.copytree(copies[_bracket_key()], target)


def _a_dangling_link(copies, target):
    target.symlink_to(target.parent / "nowhere")


def _a_plain_file(copies, target):
    target.write_text("in the way")


@pytest.mark.parametrize(
    "plant",
    [
        _symlinked_document,
        _no_recipe,
        _an_extra_entry,
        _symlinked_steps,
        _symlinked_recipe,
        _another_items_files,
        _a_dangling_link,
        _a_plain_file,
    ],
)
def test_a_key_held_by_anything_but_exactly_its_item_is_replaced(plant, tmp_path):
    copies = _good_copies(tmp_path)
    key = _plate_key()
    imported_item_store().mkdir(exist_ok=True)
    plant(copies, imported_item_store() / key)
    result = import_closure(read_cls(packed_kit()))
    assert key in result.stored
    assert _is_good(key)


def test_a_members_item_holding_a_recipe_is_replaced(tmp_path):
    copies = _good_copies(tmp_path)
    key = _bracket_key()
    target = imported_item_store() / key
    shutil.copytree(copies[key], target)
    (target / "steps").mkdir()
    shutil.copy(copies[_plate_key()] / "steps" / "recipe.py", target / "steps" / "recipe.py")
    result = import_closure(read_cls(packed_kit()))
    assert key in result.stored
    assert _is_good(key)


def test_imports_of_one_key_at_once_all_succeed_and_keep_one_good_copy():
    import threading

    payload = packed_kit()
    threads, rounds = 8, 6
    start = threading.Barrier(threads)
    failures: list[BaseException] = []

    def importing():
        start.wait()
        for _ in range(rounds):
            try:
                import_closure(read_cls(payload))
            except BaseException as exc:  # noqa: BLE001 - every failure is the finding
                failures.append(exc)

    workers = [threading.Thread(target=importing) for _ in range(threads)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    assert failures == []
    assert all(_is_good(key) for key in (_plate_key(), _bracket_key(), a_kit()[2]["key"]))


def test_a_document_near_its_byte_cap_is_stored_and_imported_again(monkeypatch):
    from cadless.catalog import importer

    plate = leaf("plate", features=[feature("seat")])
    root = assembly("kit", [member(f"m{i}", plate) for i in range(200)])
    compact = json.dumps(root, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    monkeypatch.setattr(importer, "MOST_ITEM_DOCUMENT_BYTES", len(compact.encode()))
    import_closure(read_cls(pack_closure([root, plate], root["key"], meta=META)))
    stored = (imported_item_store() / root["key"] / "item.json").read_bytes()
    assert stored == compact.encode()
    again = json.loads(stored)
    shutil.rmtree(imported_item_store())
    result = import_closure(read_cls(pack_closure([again, plate], root["key"], meta=META)))
    assert root["key"] in result.stored


def test_a_good_copy_placed_while_a_damaged_one_is_moved_aside_is_the_one_kept(
    monkeypatch, tmp_path
):
    from cadless.catalog import importer

    copies = _good_copies(tmp_path)
    key = _plate_key()
    target = imported_item_store() / key
    target.mkdir(parents=True)
    (target / "item.json").write_bytes(b"damaged")
    real = importer.set_aside

    def raced(item_dir, *, prefix):
        # Another import clears the damaged copy and places a good one just
        # before this one moves what it found aside.
        if item_dir == target:
            shutil.rmtree(target)
            shutil.copytree(copies[key], target)
            monkeypatch.setattr(importer, "set_aside", real)
        return real(item_dir, prefix=prefix)

    monkeypatch.setattr(importer, "set_aside", raced)
    result = import_closure(read_cls(packed_kit()))
    assert key in result.held
    assert _is_good(key)
