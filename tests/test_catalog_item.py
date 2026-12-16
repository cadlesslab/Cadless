"""The schema-2 item: one kind of item whose body is a solid or members.

Each refusal here is one the item model makes wherever a document is read, so a
package and a directory on disk are refused for the same things.
"""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path

import pytest

from cadless.catalog.item import ItemV2, copy_name, item_from_document
from cadless.catalog.ledger import Ledger
from cadless.catalog.loader import load_house
from cadless.catalog.manifest import CatalogManifest, load_manifest, openable
from cadless.store import Store
from tests.item_fixtures import IDENTITY, assembly, feature, keyed, leaf, member

TURNED = [0, 0, 0, 0, 0, 0.707107, 0.707107]


def test_a_leaf_reads_as_an_item_whose_body_is_its_solid():
    item = item_from_document(leaf())
    assert isinstance(item, ItemV2)
    assert item.body.kind == "solid"
    assert item.key == leaf()["key"]


def test_a_document_edited_after_it_was_keyed_is_refused():
    edited = leaf()
    edited["name"] = "Another name"
    with pytest.raises(ValueError, match="key"):
        item_from_document(edited)


def test_an_item_in_metres_is_refused_with_a_sentence_saying_why():
    with pytest.raises(ValueError, match="millimetres"):
        item_from_document(leaf(units="m"))


def test_an_unregistered_domain_is_refused():
    with pytest.raises(ValueError, match="domain"):
        item_from_document(leaf(domain="no-such-domain"))


@pytest.mark.parametrize(
    "name", ["a/b", "a[1]", "a]", "a b", "a\tb", "a..b", "..", ".", "", "a" * 129]
)
def test_a_member_name_that_is_not_path_safe_is_refused(name):
    with pytest.raises(ValueError, match="member name"):
        item_from_document(assembly("kit", [member(name, leaf())]))


def test_a_path_safe_member_name_is_taken():
    item = item_from_document(assembly("kit", [member("front-wheel_2.left", leaf())]))
    assert item.body.members[0].name == "front-wheel_2.left"


def test_two_members_of_one_name_are_refused():
    with pytest.raises(ValueError, match="unique"):
        item_from_document(assembly("kit", [member("w", leaf()), member("w", leaf())]))


def test_a_patterns_copies_are_named_apart_from_every_member_name():
    kit = item_from_document(
        assembly("kit", [member("w", leaf(), pattern=[IDENTITY, IDENTITY, IDENTITY])])
    )
    assert kit.body.members[0].copy_names() == ["w[0]", "w[1]", "w[2]"]
    assert copy_name("w", 1) == "w[1]"


def test_a_display_name_is_kept_apart_from_the_name():
    item = item_from_document(
        assembly("kit", [member("front-wheel", leaf(), display_name="Front wheel")])
    )
    placed = item.body.members[0]
    assert (placed.name, placed.display_name) == ("front-wheel", "Front wheel")


def test_a_placement_with_a_pose_and_a_pattern_is_refused():
    placed = member("w", leaf(), pattern=[IDENTITY])
    placed["at"] = list(IDENTITY)
    with pytest.raises(ValueError, match="pattern"):
        item_from_document(assembly("kit", [placed]))


def test_a_pose_whose_turn_is_not_a_unit_quaternion_is_refused():
    with pytest.raises(ValueError, match="pose"):
        item_from_document(assembly("kit", [member("w", leaf(), at=[0, 0, 0, 0, 0, 0, 2])]))


def test_a_unit_pose_is_taken():
    item = item_from_document(assembly("kit", [member("w", leaf(), at=TURNED)]))
    assert item.body.members[0].at is not None


def test_an_offer_written_as_one_string_is_refused():
    with pytest.raises(ValueError):
        item_from_document(assembly("kit", [member("w", leaf())], offers=["w/seat"]))


def test_an_offer_through_no_member_of_the_body_is_refused():
    offer = {"path": ["nobody"], "feature": "seat"}
    with pytest.raises(ValueError, match="nobody"):
        item_from_document(assembly("kit", [member("w", leaf())], offers=[offer]))


def test_an_offer_may_name_one_copy_of_a_pattern():
    offer = {"path": ["w[1]"], "feature": "seat"}
    item = item_from_document(
        assembly("kit", [member("w", leaf(), pattern=[IDENTITY, IDENTITY])], offers=[offer])
    )
    assert item.interface.offers[0].path == ["w[1]"]


def test_a_step_naming_no_member_is_refused():
    step = {"instruction": "Put it on.", "members": ["ghost"], "pose": {}}
    with pytest.raises(ValueError, match="ghost"):
        item_from_document(assembly("kit", [member("w", leaf())], steps=[step]))


def test_two_features_of_one_name_are_refused():
    with pytest.raises(ValueError, match="feature"):
        item_from_document(leaf(features=[feature("seat"), feature("seat")]))


def test_declared_params_must_be_the_names_in_the_recipes_literal():
    with pytest.raises(ValueError, match="must be the names in the recipe's params literal"):
        item_from_document(leaf(params={"h": {"type": "float", "value": 1}}))


def test_a_declared_value_that_does_not_fit_its_type_is_refused():
    recipe = "from build123d import Box\n\nparams = {'n': 2}\n\nresult = Box(params['n'], 1, 1)\n"
    with pytest.raises(ValueError, match="'n'"):
        item_from_document(leaf(recipe=recipe, params={"n": {"type": "int", "value": 2.5}}))


def test_a_recipes_literal_value_that_does_not_fit_the_declared_type_is_refused():
    recipe = "from build123d import Box\n\nparams = {'n': 2.5}\n\nresult = Box(params['n'], 1, 1)\n"
    with pytest.raises(ValueError, match="literal"):
        item_from_document(leaf(recipe=recipe, params={"n": {"type": "int", "value": 2}}))


def test_a_recipe_with_no_params_literal_is_refused():
    with pytest.raises(ValueError, match="recipe"):
        item_from_document(
            leaf(recipe="from build123d import Box\n\nresult = Box(1, 1, 1)\n", params={})
        )


def test_a_field_the_schema_does_not_define_is_refused():
    with pytest.raises(ValueError):
        item_from_document(keyed({**leaf(), "extra": 1}))


def _written(directory: Path, document: dict, recipe: str | None = None) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "item.json").write_text(json.dumps(document))
    if recipe is not None:
        (directory / "steps").mkdir(exist_ok=True)
        (directory / "steps" / "recipe.py").write_text(recipe)
    return directory


def test_load_manifest_reads_a_schema_2_item_as_one(tmp_path):
    document = leaf()
    loaded = load_manifest(_written(tmp_path, document, document["body"]["recipe"]))
    assert isinstance(loaded, ItemV2)


def test_load_manifest_reads_a_schema_2_manifest_json_as_one(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps(assembly("kit", [member("w", leaf())])))
    assert isinstance(load_manifest(tmp_path), ItemV2)


def test_load_manifest_refuses_a_recipe_file_other_than_the_items_recipe(tmp_path):
    with pytest.raises(ValueError, match=r"recipe\.py"):
        load_manifest(_written(tmp_path, leaf(), "params = {'w': 1}\nresult = 2\n"))


def test_load_manifest_refuses_a_schema_it_has_not_got(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({**leaf(), "schema": 3}))
    with pytest.raises(ValueError, match="schema 3, which this engine cannot read"):
        load_manifest(tmp_path)


def test_a_schema_2_item_is_not_opened_as_a_catalog_item(tmp_path):
    document = leaf()
    loaded = load_manifest(_written(tmp_path, document, document["body"]["recipe"]))
    with pytest.raises(ValueError, match="cannot be opened"):
        openable(loaded)


def test_a_schema_1_manifest_is_opened_as_it_was():
    manifest = CatalogManifest(id="x", name="X", steps=[])
    assert openable(manifest) is manifest


def test_a_member_name_of_the_longest_length_is_taken():
    item = item_from_document(assembly("kit", [member("a" * 128, leaf())]))
    assert len(item.body.members[0].name) == 128


@pytest.mark.parametrize("display", ["", "\u200b", "a\u202eb", "x" * 129])
def test_a_display_name_that_shows_nothing_or_is_no_name_is_refused(display):
    with pytest.raises(ValueError, match="display name"):
        item_from_document(assembly("kit", [member("w", leaf(), display_name=display)]))


def test_an_empty_pattern_is_refused():
    with pytest.raises(ValueError, match="at least 1"):
        item_from_document(assembly("kit", [member("w", leaf(), pattern=[])]))


def test_a_stated_motion_is_refused():
    kit = assembly("kit", [member("w", leaf())])
    kit["body"]["motion"] = {"order": ["w"]}
    with pytest.raises(ValueError, match="motion"):
        item_from_document(keyed(kit))


def test_a_joint_through_no_member_of_the_body_is_refused():
    joint = {
        "ends": [{"path": ["w"], "feature": "a"}, {"path": ["ghost"], "feature": "b"}],
        "fit": None,
    }
    with pytest.raises(ValueError, match="a joint goes through 'ghost'"):
        item_from_document(assembly("kit", [member("w", leaf())], joints=[joint]))


def test_an_offer_whose_deeper_segment_is_no_member_name_is_refused():
    offer = {"path": ["w", "a b"], "feature": "seat"}
    with pytest.raises(ValueError, match="'a b', which is no member name"):
        item_from_document(assembly("kit", [member("w", leaf())], offers=[offer]))


def test_a_pose_not_in_its_canonical_form_is_refused():
    with pytest.raises(ValueError, match="canonical form"):
        item_from_document(
            assembly("kit", [member("w", leaf(), at=[0, 0, 0, 0, 0, 0.7071068, 0.7071068])])
        )


def test_a_steps_pose_not_in_its_canonical_form_is_refused():
    step = {
        "instruction": "Hold it.",
        "members": ["w"],
        "pose": {"w": [0.0000001, 0, 0, 0, 0, 0, 1]},
    }
    with pytest.raises(ValueError, match="canonical form"):
        item_from_document(assembly("kit", [member("w", leaf())], steps=[step]))


@pytest.mark.parametrize(
    "spoil",
    [
        lambda d: d["interface"].update(envelope=[1, 2, "3"]),
        lambda d: d["interface"]["features"][0]["sizes"].update(diameter="5"),
    ],
)
def test_a_value_of_the_wrong_type_is_refused_not_converted(spoil):
    document = leaf(features=[feature("seat")])
    spoil(document)
    with pytest.raises(ValueError, match="valid number"):
        item_from_document(keyed(document))


@pytest.mark.parametrize(
    "spoil",
    [
        lambda d: d["interface"].update(envelope=[1, math.inf, 1]),
        lambda d: d["interface"]["features"][0]["sizes"].update(diameter=math.nan),
    ],
)
def test_a_number_that_is_not_finite_is_refused(spoil):
    document = leaf(features=[feature("seat")])
    spoil(document)
    with pytest.raises(ValueError, match="not finite"):
        item_from_document(document)


def test_a_release_heading_that_is_not_finite_is_refused():
    document = assembly("kit", [member("w", leaf())])
    document["body"]["members"][0]["release"] = [math.inf, 0, 0]
    with pytest.raises(ValueError, match="not finite"):
        item_from_document(document)


def _many(n: int) -> list:
    return list(range(n))


@pytest.mark.parametrize(
    ("field", "most"),
    [("members", 1024), ("steps", 256), ("joints", 1024), ("pattern", 1024)],
)
def test_a_body_list_past_its_cap_is_refused(field, most):
    plate = leaf(features=[feature("seat")])
    names = [f"m{i}" for i in range(most + 1)]
    members = (
        [member(name, plate) for name in names] if field == "members" else [member("w", plate)]
    )
    if field == "pattern":
        members = [member("w", plate, pattern=[list(IDENTITY)] * (most + 1))]
    steps = (
        [{"instruction": "s", "members": [], "pose": {}}] * (most + 1) if field == "steps" else []
    )
    end = {"path": ["w"], "feature": "seat"}
    joints = [{"ends": [end, end], "fit": None}] * (most + 1) if field == "joints" else []
    with pytest.raises(ValueError, match=f"at most {most}"):
        item_from_document(assembly("kit", members, steps=steps, joints=joints))


@pytest.mark.parametrize(("field", "most"), [("features", 256), ("offers", 256)])
def test_an_interface_list_past_its_cap_is_refused(field, most):
    if field == "features":
        document = leaf(features=[feature(f"f{i}") for i in range(most + 1)])
    else:
        offers = [{"path": ["w"], "feature": f"f{i}"} for i in range(most + 1)]
        document = assembly("kit", [member("w", leaf())], offers=offers)
    with pytest.raises(ValueError, match=f"at most {most}"):
        item_from_document(document)


def test_an_item_json_that_states_no_schema_is_refused(tmp_path):
    document = leaf()
    del document["schema"]
    (tmp_path / "item.json").write_text(json.dumps(document))
    with pytest.raises(ValueError, match="no schema"):
        load_manifest(tmp_path)


def test_an_item_json_whose_schema_is_true_is_refused(tmp_path):
    (tmp_path / "item.json").write_text(json.dumps({**leaf(), "schema": True}))
    with pytest.raises(ValueError, match="Input should be 2"):
        load_manifest(tmp_path)


def test_an_item_json_with_a_byte_order_mark_is_refused(tmp_path):
    (tmp_path / "item.json").write_bytes(b"\xef\xbb\xbf" + json.dumps(leaf()).encode())
    with pytest.raises(ValueError, match="byte order mark"):
        load_manifest(tmp_path)


def test_a_crlf_recipe_copy_beside_an_lf_document_is_refused(tmp_path):
    document = leaf()
    _written(tmp_path, document)
    (tmp_path / "steps").mkdir()
    (tmp_path / "steps" / "recipe.py").write_bytes(
        document["body"]["recipe"].replace("\n", "\r\n").encode()
    )
    with pytest.raises(ValueError, match=r"recipe\.py"):
        load_manifest(tmp_path)


def test_load_house_refuses_a_schema_2_item(tmp_path):
    (tmp_path / "item").mkdir()
    (tmp_path / "item" / "manifest.json").write_text(json.dumps(leaf()))
    store = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "arts")
    with pytest.raises(ValueError, match="cannot be opened"):
        asyncio.run(load_house(store, Ledger(tmp_path / "ledger.json"), tmp_path / "item"))


@pytest.mark.parametrize(
    ("spoil", "most"),
    [
        (
            lambda d: d.update(params={f"p{i}": {"type": "int", "value": 1} for i in range(257)}),
            256,
        ),
        (lambda d: d["interface"]["features"][0].update(sizes={f"s{i}": 1 for i in range(65)}), 64),
    ],
)
def test_a_leaf_map_past_its_cap_is_refused(spoil, most):
    document = leaf(features=[feature("seat")])
    spoil(document)
    with pytest.raises(ValueError, match=f"at most {most}"):
        item_from_document(keyed(document))


@pytest.mark.parametrize(
    ("spoil", "most"),
    [
        (
            lambda d: d["body"]["members"][0]["ref"].update(
                params={f"p{i}": 1 for i in range(257)}
            ),
            256,
        ),
        (lambda d: d["body"]["steps"].append({"instruction": "s", "members": ["w"] * 2049}), 2048),
        (
            lambda d: d["body"]["steps"].append(
                {"instruction": "s", "pose": {f"n{i}": list(IDENTITY) for i in range(2049)}}
            ),
            2048,
        ),
        (lambda d: d["interface"]["offers"].append({"path": ["w"] * 65, "feature": "f"}), 64),
    ],
)
def test_a_body_map_or_path_past_its_cap_is_refused(spoil, most):
    document = assembly("kit", [member("w", leaf())])
    spoil(document)
    with pytest.raises(ValueError, match=f"at most {most}"):
        item_from_document(keyed(document))


def test_a_schema_2_manifest_json_naming_a_field_twice_is_refused(tmp_path):
    text = json.dumps(leaf())
    (tmp_path / "manifest.json").write_text(
        text.replace('"units": "mm"', '"units": "m", "units": "mm"')
    )
    with pytest.raises(ValueError, match="twice"):
        load_manifest(tmp_path)
