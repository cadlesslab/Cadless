"""A build's layout as the members nodes that place its solids."""

from __future__ import annotations

import hashlib
import json

import pytest

from cadless.assembly_tree import (
    MAX_DEPTH,
    MAX_LAYOUT_BYTES,
    MAX_PARTS,
    NAME_MAX,
    layout_bytes,
    parts_record,
)
from cadless.item_key import ItemKeyError
from cadless.members import build_nodes, kit_record, node_count
from tests.kit_helpers import UNTURNED, placing

BODY, WHEEL = "b" * 64, "w" * 64


#: A car: its body, and an axle holding a wheel twice, all under the car's own name.
_CAR = [
    placing("body", 0, ("car",), (0,), color=[0.5, 0.5, 0.5, 1.0]),
    placing("wheel", 1, ("car", "axle"), (0, 1), at=(0.0, 5.0, -0.5)),
    placing("wheel", 1, ("car", "axle"), (0, 1), at=(0.0, -5.0, -0.5)),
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


def test_a_group_holding_only_a_group_is_counted_as_a_node():
    """The car holds nothing but its axle, and is still a node of its own."""
    parts = [placing("wheel", 0, ("car", "axle"), (0, 1))]

    assert node_count(parts) == len(build_nodes(parts, [WHEEL]).nodes) == 3


def test_two_groups_sharing_a_name_are_counted_as_two_nodes():
    """Groups are told apart by the build, not by their names."""
    parts = [placing("wheel", 0, ("axle",), (0,)), placing("wheel", 0, ("axle",), (1,))]

    assert node_count(parts) == 3


def test_each_member_is_a_row_named_by_its_place():
    built = build_nodes(_CAR, [BODY, WHEEL])
    axle = built.nodes[0].key

    assert [(row.name, row.child, row.pose) for row in built.rows if row.parent == axle] == [
        ("0", WHEEL, (0.0, 5.0, -0.5, 0.0, 0.0, 0.0, 1.0)),
        ("1", WHEEL, (0.0, -5.0, -0.5, 0.0, 0.0, 0.0, 1.0)),
    ]
    assert {row.parent for row in built.rows} == {node.key for node in built.nodes}


def test_a_group_is_placed_at_no_pose_wherever_the_build_s_first_part_is():
    parts = [
        placing("body", 0, at=(-2.0, -4.0, -1.0)),
        placing("wheel", 1, ("axle",), (0,), at=(0.0, 5.0, 0.0)),
    ]

    built = build_nodes(parts, [BODY, WHEEL])

    root = built.nodes[-1].key
    assert [row.pose for row in built.rows if row.parent == root] == [
        (-2.0, -4.0, -1.0, 0.0, 0.0, 0.0, 1.0),
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
    ]


def test_a_build_with_no_groups_holds_its_parts_itself():
    parts = [placing("top", 0), placing("leg", 1, at=(5.0, 0.0, 0.0))]

    built = build_nodes(parts, [BODY, WHEEL])

    assert len(built.nodes) == 1
    assert [member["key"] for member in built.nodes[0].document["members"]] == [BODY, WHEEL]


def test_two_groups_alike_are_one_node_placed_twice():
    parts = [
        placing("wheel", 0, ("axle",), (0,)),
        placing("wheel", 0, ("axle",), (1,)),
    ]

    built = build_nodes(parts, [WHEEL])

    axle, root = built.nodes
    assert [row.child for row in built.rows if row.parent == root.key] == [axle.key, axle.key]


def test_a_group_s_place_is_where_its_first_part_is():
    parts = [
        placing("front", 0, ("wheels",), (0,)),
        placing("body", 1),
        placing("back", 0, ("wheels",), (0,), at=(-5.0, 0.0, 0.0)),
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
    parts = [placing("top", 0), {**placing("leg", 1), "location": [2.0, *UNTURNED[1:]]}]

    with pytest.raises(ItemKeyError, match="location"):
        build_nodes(parts, [BODY, WHEEL])


# --- a build's layout, as its worker leaves it -------------------------------

_KIT = [
    placing("top", 0, color=[1, 0, 0, 1]),
    placing("leg", 1, ("legs",), (0,), at=(5, 0, 0)),
    placing("leg", 1, ("legs",), (0,), at=(-5, 0, 0)),
]


def test_a_kit_record_keeps_each_part_s_place_in_the_build():
    record = kit_record([{**_KIT[0], "extra": 1}, *_KIT[1:]])

    assert record == [
        {**part, "color": None if part["color"] is None else [float(c) for c in part["color"]]}
        for part in _KIT
    ]


def _with(index, **changed):
    return [*_KIT[:index], {**_KIT[index], **changed}, *_KIT[index + 1 :]]


@pytest.mark.parametrize(
    "raw",
    [
        None,
        {"parts": _KIT},
        _KIT[:1],
        [*_KIT[:2], "a part"],
        _with(1, name=""),
        _with(1, path=["legs"] * 17, group_ids=list(range(17))),
        _with(1, group_ids=[]),
        _with(1, group_ids=[True]),
        _with(1, group_ids=[-1]),
        _with(0, color=[1, 0, 0]),
        _with(1, solid=True),
        _with(1, solid=-1),
        _with(1, solid=2),
        [_KIT[1], _KIT[0]],
        _with(1, location=[2, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0]),
        _with(1, location=UNTURNED[:11]),
        _with(1, location=placing("leg", 1, at=(0.0, 1.0e6 + 1, 0.0))["location"]),
        _with(1, location=placing("leg", 1, at=(1e300, 0.0, 0.0))["location"]),
        _with(2, path=["arms"]),
        [*_KIT, placing("foot", 2, ("legs", "feet"), (1, 0))],
        [*_KIT, placing("foot", 2, ("legs", "legs"), (0, 0))],
    ],
    ids=[
        "nothing",
        "not a list",
        "one part",
        "a part that is not a record",
        "an empty name",
        "a path past the depth",
        "fewer ids than names",
        "a flag for an id",
        "an id below zero",
        "a colour of three numbers",
        "a flag for a solid",
        "a solid below zero",
        "a solid skipped ahead",
        "solids out of the order they are first placed in",
        "a location that scales",
        "a location of eleven numbers",
        "a move past the farthest a part is placed",
        "a move no build makes",
        "one group under two names",
        "one group under two parents",
        "a group inside itself",
    ],
)
def test_a_kit_record_refuses_what_is_not_one(raw):
    assert kit_record(raw) is None


def test_a_kit_record_takes_as_many_parts_as_a_build_may_have():
    raw = [placing(f"p{n}", n) for n in range(MAX_PARTS)]

    assert len(kit_record(raw)) == MAX_PARTS
    assert kit_record([*raw, placing("more", 0)]) is None


def test_two_groups_may_share_a_name():
    raw = [
        placing("wheel", 0, ("axle",), (0,)),
        placing("wheel", 0, ("axle",), (1,), at=(0, 10, 0)),
    ]

    assert kit_record(raw) is not None


def test_the_layout_of_a_build_whose_part_list_is_kept_is_read():
    # As many parts as a build may have, as deep as a kept part list lets them
    # be, each named as long as it then lets, and every group id and number as
    # long as it runs: what a layout adds to a part list, at its largest.
    far = -987654.3210987654

    def parts(depth, length):
        return [
            {
                "name": "n" * length,
                "path": ["g"] * depth,
                "group_ids": [10**9 + level for level in range(depth)],
                "color": None,
                "solid": part,
                "location": [*UNTURNED[:3], far, *UNTURNED[4:7], far, *UNTURNED[8:11], far],
            }
            for part in range(MAX_PARTS)
        ]

    def kept(raw):
        listed = [
            {"index": n, **{k: part[k] for k in ("name", "path", "color")}}
            for n, part in enumerate(raw)
        ]
        return parts_record(listed) is not None

    depth = next(d for d in range(MAX_DEPTH, -1, -1) if kept(parts(d, 1)))
    # The longest name still kept, halving the range: a longer name only adds.
    shortest, longest = 1, NAME_MAX
    while shortest < longest:
        middle = (shortest + longest + 1) // 2
        shortest, longest = (
            (middle, longest) if kept(parts(depth, middle)) else (shortest, middle - 1)
        )
    written = layout_bytes(parts(depth, shortest))

    assert len(written) <= MAX_LAYOUT_BYTES
    assert kit_record(json.loads(written)["parts"]) is not None


def test_a_layout_of_names_too_long_for_a_kept_part_list_is_past_the_cap():
    name = "n" * NAME_MAX
    raw = [placing(name, n, [name] * MAX_DEPTH, list(range(MAX_DEPTH))) for n in range(MAX_PARTS)]

    assert len(layout_bytes(raw)) > MAX_LAYOUT_BYTES
