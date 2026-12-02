"""A stored solid as bytes and back, for measuring it again (ADR-0011 rule 3)."""

import re

import pytest
from build123d import Box, Compound, Cylinder, Pos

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


def _never_read(monkeypatch):
    """Fail the test if the kernel is handed the bytes at all."""
    import cadless.solid_bytes as solid_bytes

    class Unread:
        @staticmethod
        def Read_s(*_):  # noqa: N802 - the kernel's name
            raise AssertionError("the kernel was handed the bytes")

    monkeypatch.setattr(solid_bytes, "BinTools", Unread)


@pytest.mark.parametrize("section", [b"Locations", b"Polygon3D", b"TShapes"])
def test_a_section_count_the_bytes_could_not_hold_is_refused_unread(monkeypatch, section):
    # One count raised in a box's bytes once drove the kernel to gigabytes before
    # it gave up: it makes room for each entry the count promises.
    data = encode(Box(1, 2, 3).solids()[0])
    inflated = re.sub(section + rb" \d+\n", section + b" 2147483647\n", data, count=1)
    assert inflated != data
    _never_read(monkeypatch)

    with pytest.raises(ValueError, match=section.decode()):
        decode(inflated)


def _kit():
    """A good kit of two parts placing one solid."""
    from build123d import Compound

    from cadless.assembly_tree import build_tree
    from cadless.solid_bytes import encode_kit

    box = Box(1, 1, 1)
    kit = encode_kit(build_tree(Compound(children=[box, Pos(3, 0, 0) * box])))
    assert len(kit["solids"]) == 1
    return kit


def _placed_solid(kit):
    kit["solids"][0] = encode((Pos(1, 0, 0) * Box(1, 1, 1)).solids()[0])


def _past_the_solids(kit):
    kit["parts"][1]["solid"] = 1


def _unplaced(kit):
    kit["solids"].append(encode(Box(2, 2, 2).solids()[0]))


def _no_transformation(kit):
    kit["parts"][0]["location"] = [0.0] * 12


@pytest.mark.parametrize(
    ("spoil", "said"),
    [
        (_placed_solid, "sent placed"),
        (_past_the_solids, "places no solid that was sent"),
        (_unplaced, "solid 1 is placed by no part"),
        (_no_transformation, "no transformation"),
    ],
    ids=["placed-solid", "past-the-solids", "unplaced", "no-transformation"],
)
def test_a_kit_that_does_not_read_is_refused_saying_why(spoil, said):
    from cadless.solid_bytes import decode_kit

    kit = _kit()
    assert decode_kit(_kit()) is not None
    spoil(kit)

    with pytest.raises(ValueError, match=said):
        decode_kit(kit)
