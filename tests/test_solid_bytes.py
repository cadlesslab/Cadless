"""A stored solid as bytes and back, for measuring it again (ADR-0011 rule 3)."""

import re

import pytest
from build123d import Box, Color, Compound, Cone, Cylinder, Line, Pos, Rot, Solid, Sphere

from cadless.solid_bytes import decode, encode


def test_a_solid_comes_back_as_it_went():
    solid = ((Pos(1.25, 0.5, 0) * Box(2, 3, 4)) - Cylinder(0.5, 5)).solids()[0]

    back = decode(encode(solid))

    assert back.volume == solid.volume
    assert back.bounding_box().min == solid.bounding_box().min
    assert back.bounding_box().max == solid.bounding_box().max
    # Nothing is lost on the way: written again, it is the same bytes.
    assert encode(back) == encode(solid)


def test_bytes_that_are_no_solid_are_refused():
    with pytest.raises(ValueError, match="not a solid"):
        decode(b"not a solid at all")


def test_bytes_that_hold_more_than_one_solid_are_refused():
    two = Compound(children=[Box(1, 1, 1), Pos(3, 0, 0) * Box(1, 1, 1)])

    with pytest.raises(ValueError, match="one solid"):
        decode(encode(two))


@pytest.mark.parametrize(
    "solid",
    [lambda: Sphere(5), lambda: Cone(5, 0, 10)],
    ids=["sphere", "pointed-cone"],
)
def test_a_solid_with_a_pole_or_an_apex_comes_back(solid):
    # Each has an edge that is a point, on one face: valid and closed all the same.
    built = solid().solids()[0]

    assert decode(encode(built)).volume == built.volume


def _never_read(monkeypatch) -> list:
    """What the kernel was handed to read: the test asks that it is nothing."""
    import cadless.solid_bytes as solid_bytes

    handed: list = []

    class Unread:
        @staticmethod
        def Read_s(*args):  # noqa: N802 - the kernel's name
            handed.append(args)
            raise RuntimeError("read")

    monkeypatch.setattr(solid_bytes, "BinTools", Unread)
    return handed


@pytest.mark.parametrize(
    ("section", "count"),
    [
        (b"Locations", b"2147483647"),
        (b"Polygon3D", b"2147483647"),
        (b"TShapes", b"2147483647"),
        (b"TShapes", b"0" * 25 + b"2147483647"),
        (b"TShapes", b"+2147483647"),
        (b"TShapes", b"9" * 5000),
    ],
    ids=["Locations", "Polygon3D", "TShapes", "zero-padded", "signed", "five-thousand-digits"],
)
def test_a_section_count_the_bytes_could_not_hold_is_refused_unread(monkeypatch, section, count):
    # One count raised in a box's bytes once drove the kernel to gigabytes before
    # it gave up: it makes room for each entry the count promises. The reader
    # skips a sign and leading zeros and reads every digit, so they hide nothing.
    data = encode(Box(1, 2, 3).solids()[0])
    inflated = re.sub(section + rb" \d+\n", section + b" " + count + b"\n", data, count=1)
    assert inflated != data
    handed = _never_read(monkeypatch)

    with pytest.raises(ValueError, match=section.decode()):
        decode(inflated)
    assert handed == []


def test_a_count_written_with_leading_zeros_reads_as_the_kernel_reads_it():
    solid = Box(1, 2, 3).solids()[0]
    padded = re.sub(rb"TShapes (\d+)\n", rb"TShapes " + b"0" * 30 + rb"\1\n", encode(solid))

    assert decode(padded).volume == solid.volume


def _labelled(shape, label, color=None):
    shape.label = label
    if color is not None:
        shape.color = Color(*color)
    return shape


def _car():
    wheel = Cylinder(1, 0.5, rotation=(90, 0, 0))
    body = _labelled(Pos(0, 0, 1) * Box(6, 3, 1), "body", (0.8, 0.1, 0.1, 1))
    wheels = [_labelled(Pos(x, y, 0) * wheel, "wheel") for x, y in [(-2, -2), (2, -2), (-2, 2)]]
    front = Compound(children=wheels[:2], label="axle")
    rear = Compound(children=wheels[2:], label="axle")
    return Compound(children=[body, front, rear], label="car")


def _rig():
    """Groups, one of them named and holding no solid: a build numbers it all the same."""
    guide = Compound(children=[Line((0, 0), (10, 0))], label="guide")
    body = Compound(children=[_labelled(Pos(5, 0, 0) * Box(1, 1, 1), "box")], label="body")
    return Compound(children=[_labelled(Box(2, 2, 2), "base"), guide, body], label="rig")


#: Builds whose results hold their parts in different ways, as the tree reads them.
_BUILDS = {
    "groups": _car,
    "a-group-of-no-solid": _rig,
    "one-named-solid": lambda: _labelled(Box(4, 2, 1), "brick", (0.2, 0.4, 0.9, 1)),
    "a-colour-holding-nought": lambda: _labelled(Box(4, 2, 1), "brick", (1, 0, 0, 1)),
    "one-solid": lambda: Box(1, 2, 3),
    "bare-root-of-one-named": lambda: Compound(children=[_labelled(Box(1, 2, 3), "body")]),
    "named-leaf-of-two": lambda: _labelled(
        Box(10, 2, 2) - Box(2, 4, 4), "plate", (0.5, 0.5, 0.5, 1)
    ),
    "leaf-of-two": lambda: Box(10, 2, 2) - Box(2, 4, 4),
    "turned": lambda: Compound(
        children=[_labelled(Pos(5, 0, 0) * Rot(10, 20, 30) * Box(1, 2, 3), "wedge"), Box(1, 1, 1)]
    ),
}


def _read(tree):
    """What a tree says of a build: its name, and each part with its groups and box.

    Group ids by the order they first appear: a build counts a group holding no
    solid, which nothing it writes shows, so only the groups' order is its own.
    """
    first: dict[int, int] = {}
    boxes = [part.solid.bounding_box() for part in tree.parts]
    return (
        tree.name,
        [
            (p.name, p.path, [first.setdefault(i, len(first)) for i in p.group_ids], p.color)
            for p in tree.parts
        ],
        [tuple(round(v, 6) for v in (*box.min, *box.max)) for box in boxes],
    )


@pytest.mark.parametrize("build", list(_BUILDS.values()), ids=list(_BUILDS))
def test_a_kit_reads_back_as_the_tree_it_was_written_from(build):
    from cadless.assembly_tree import build_tree
    from cadless.solid_bytes import decode_kit, encode_kit

    tree = build_tree(build())

    assert _read(build_tree(decode_kit(encode_kit(tree)))) == _read(tree)


def test_a_solid_turned_inside_out_whole_is_refused():
    # The checker passes it, and its volume is less than none: beside other
    # parts it would take from theirs.
    inside_out = Solid(Box(1, 2, 3).solids()[0].wrapped.Reversed())

    with pytest.raises(ValueError, match="not a valid closed solid"):
        decode(encode(inside_out))


def _kit():
    """A good kit of two parts placing one solid."""
    from cadless.assembly_tree import build_tree
    from cadless.solid_bytes import encode_kit

    box = Box(1, 1, 1)
    kit = encode_kit(build_tree(Compound(children=[box, Pos(3, 0, 0) * box])))
    assert len(kit["solids"]) == 1
    return kit


def _placed_at(*rows):
    def spoil(kit):
        kit["parts"][0]["location"] = [float(value) for row in rows for value in row]

    return spoil


def _placed_solid(kit):
    kit["solids"][0] = encode((Pos(1, 0, 0) * Box(1, 1, 1)).solids()[0])


def _location_past_any_float(kit):
    kit["parts"][0]["location"][3] = 10**400


def _colour_past_any_float(kit):
    kit["parts"][0]["color"] = [10**400, 0, 0, 1]


def _past_the_solids(kit):
    kit["parts"][1]["solid"] = 1


def _unplaced(kit):
    kit["solids"].append(encode(Box(2, 2, 2).solids()[0]))


def _ids_without_a_path(kit):
    kit["parts"][0]["group_ids"] = [0]


def _too_deep(kit):
    kit["parts"][0]["path"] = ["g"] * 17
    kit["parts"][0]["group_ids"] = list(range(17))


def _too_many(kit):
    kit["parts"] = [dict(kit["parts"][0]) for _ in range(2001)]


def _long_name(kit):
    kit["parts"][0]["name"] = "n" * 129


def _group_split(kit):
    # One group's parts with another's between them: put together, it is two.
    kit["parts"].append(dict(kit["parts"][0]))
    for part, path, ids in zip(kit["parts"], [["x"], ["y"], ["x"]], [[0], [1], [0]], strict=True):
        part |= {"path": path, "group_ids": ids}


def _groups_at_odds(kit):
    # One group, named two ways: put together it has one name, not both.
    kit["parts"][0] |= {"path": ["a"], "group_ids": [0]}
    kit["parts"][1] |= {"path": ["b"], "group_ids": [0]}


@pytest.mark.parametrize(
    ("spoil", "said"),
    [
        (_placed_solid, "sent placed"),
        (_past_the_solids, "places no solid that was sent"),
        (_unplaced, "solid 1 is placed by no part"),
        (_placed_at([0] * 4, [0] * 4, [0] * 4), "more than turn and move"),
        (_placed_at([2, 0, 0, 0], [0, 2, 0, 0], [0, 0, 2, 0]), "more than turn and move"),
        (_placed_at([1, 0.5, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]), "more than turn and move"),
        (_placed_at([-1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]), "mirrors"),
        (_placed_at([1, 0, 0, 2e6], [0, 1, 0, 0], [0, 0, 1, 0]), "past 1e\\+06 mm"),
        (_location_past_any_float, "not twelve finite numbers"),
        (_colour_past_any_float, "colour is not four numbers"),
        (_ids_without_a_path, "one count for each name"),
        (_too_deep, "more than 16 groups"),
        (_too_many, "more than 2000 parts"),
        (_long_name, "1 to 128 characters"),
        (_groups_at_odds, "do not read back"),
        (_group_split, "do not read back"),
    ],
    ids=[
        "placed-solid",
        "past-the-solids",
        "unplaced",
        "no-transformation",
        "scaled",
        "sheared",
        "mirrored",
        "far",
        "location-past-any-float",
        "colour-past-any-float",
        "ids-without-a-path",
        "too-deep",
        "too-many",
        "long-name",
        "groups-at-odds",
        "group-split",
    ],
)
def test_a_kit_that_does_not_read_is_refused_saying_why(spoil, said):
    from cadless.solid_bytes import decode_kit

    kit = _kit()
    decode_kit(_kit())
    spoil(kit)

    with pytest.raises(ValueError, match=said):
        decode_kit(kit)
