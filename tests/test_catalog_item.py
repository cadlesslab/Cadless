"""The schema-2 item: one kind of item whose body is a solid or members.

Each refusal here is one the item model makes wherever a document is read, so a
package and a directory on disk are refused for the same things.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cadless.catalog.domains import get_domain
from cadless.catalog.item import ItemV2, copy_name, export_scale_of, item_from_document
from cadless.catalog.manifest import CatalogManifest, load_manifest, openable
from tests.item_fixtures import IDENTITY, assembly, feature, keyed, leaf, member

TURNED = [0, 0, 0, 0, 0, 0.7071068, 0.7071068]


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


def test_a_schema_2_item_is_built_at_its_own_units_not_its_domains():
    # The house domain is authored in metres; an item that states millimetres is
    # not scaled again where it enters.
    item = item_from_document(leaf(domain="house"))
    assert get_domain("house").export_scale == 1000.0
    assert export_scale_of(item) == 1.0


def test_an_unregistered_domain_is_refused():
    with pytest.raises(ValueError, match="domain"):
        item_from_document(leaf(domain="no-such-domain"))


@pytest.mark.parametrize("name", ["a/b", "a[1]", "a]", "a b", "a\tb", "a..b", "..", ".", ""])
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
