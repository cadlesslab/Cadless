"""A build's layout as the members nodes that place its solids."""

from __future__ import annotations

import hashlib
import json

import pytest

from cadless.item_key import ItemKeyError
from cadless.members import IDENTITY, build_nodes

BODY, WHEEL = "b" * 64, "w" * 64
_UNTURNED = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]


def _placing(name, solid, path=(), ids=(), color=None, at=(0.0, 0.0, 0.0)):
    location = list(_UNTURNED)
    location[3], location[7], location[11] = at
    return {
        "name": name,
        "path": list(path),
        "group_ids": list(ids),
        "color": color,
        "solid": solid,
        "location": location,
    }


#: A car: its body, and an axle holding a wheel twice, all under the car's own name.
_CAR = [
    _placing("body", 0, ("car",), (0,), color=[0.5, 0.5, 0.5, 1.0]),
    _placing("wheel", 1, ("car", "axle"), (0, 1), at=(0.0, 5.0, -0.5)),
    _placing("wheel", 1, ("car", "axle"), (0, 1), at=(0.0, -5.0, -0.5)),
]


def _key(document: dict) -> str:
    # Keyed apart from the module: none of these documents holds a number
    # canonical JSON writes otherwise than json.dumps does once ints are ints.
    def plain(value):
        if isinstance(value, float) and value.is_integer():
            return int(value)
        if isinstance(value, list):
            return [plain(v) for v in value]
        if isinstance(value, dict):
            return {k: plain(v) for k, v in value.items()}
        return value

    text = json.dumps(plain(document), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def _members(*members):
    return {"definitions": 2, "kind": "members", "members": list(members)}


def test_each_group_is_a_node_and_the_build_is_its_root():
    axle = _members(
        {"name": "wheel", "key": WHEEL, "pose": [0, 5, -0.5, 0, 0, 0, 1]},
        {"name": "wheel", "key": WHEEL, "pose": [0, -5, -0.5, 0, 0, 0, 1]},
    )
    car = _members(
        {"name": "body", "key": BODY, "pose": [0, 0, 0, 0, 0, 0, 1], "color": [0.5, 0.5, 0.5, 1]},
        {"name": "axle", "key": _key(axle), "pose": [0, 0, 0, 0, 0, 0, 1]},
    )
    root = _members({"name": "car", "key": _key(car), "pose": [0, 0, 0, 0, 0, 0, 1]})

    built = build_nodes(_CAR, [BODY, WHEEL])

    assert built.root == _key(root)
    assert [node.key for node in built.nodes] == [_key(axle), _key(car), _key(root)]


def test_each_member_is_a_row_named_by_its_place():
    built = build_nodes(_CAR, [BODY, WHEEL])
    axle = built.nodes[0].key

    assert [(row.name, row.child, row.pose) for row in built.rows if row.parent == axle] == [
        ("0", WHEEL, (0.0, 5.0, -0.5, 0.0, 0.0, 0.0, 1.0)),
        ("1", WHEEL, (0.0, -5.0, -0.5, 0.0, 0.0, 0.0, 1.0)),
    ]
    assert {row.parent for row in built.rows} == {node.key for node in built.nodes}


def test_a_group_is_placed_where_its_parent_is():
    built = build_nodes(_CAR, [BODY, WHEEL])

    car = built.nodes[1].key
    assert [row.pose for row in built.rows if row.parent == car][1] == IDENTITY


def test_a_build_with_no_groups_holds_its_parts_itself():
    parts = [_placing("top", 0), _placing("leg", 1, at=(5.0, 0.0, 0.0))]

    built = build_nodes(parts, [BODY, WHEEL])

    assert len(built.nodes) == 1
    assert [member["key"] for member in built.nodes[0].document["members"]] == [BODY, WHEEL]


def test_two_groups_alike_are_one_node_placed_twice():
    parts = [
        _placing("wheel", 0, ("axle",), (0,)),
        _placing("wheel", 0, ("axle",), (1,)),
    ]

    built = build_nodes(parts, [WHEEL])

    axle, root = built.nodes
    assert [row.child for row in built.rows if row.parent == root.key] == [axle.key, axle.key]


def test_a_group_s_place_is_where_its_first_part_is():
    parts = [
        _placing("front", 0, ("wheels",), (0,)),
        _placing("body", 1),
        _placing("back", 0, ("wheels",), (0,), at=(-5.0, 0.0, 0.0)),
    ]

    built = build_nodes(parts, [WHEEL, BODY])

    root = built.nodes[-1].document
    assert [member["name"] for member in root["members"]] == ["wheels", "body"]
    assert [member["name"] for member in built.nodes[0].document["members"]] == ["front", "back"]


def test_a_part_s_name_or_colour_moves_the_root():
    plain = build_nodes(_CAR, [BODY, WHEEL]).root
    renamed = [{**_CAR[0], "name": "chassis"}, *_CAR[1:]]
    recoloured = [{**_CAR[0], "color": None}, *_CAR[1:]]

    assert len({plain, build_nodes(renamed, [BODY, WHEEL]).root}) == 2
    assert len({plain, build_nodes(recoloured, [BODY, WHEEL]).root}) == 2


def test_a_location_that_scales_has_no_node():
    parts = [_placing("top", 0), {**_placing("leg", 1), "location": [2.0, *_UNTURNED[1:]]}]

    with pytest.raises(ItemKeyError, match="location"):
        build_nodes(parts, [BODY, WHEEL])
