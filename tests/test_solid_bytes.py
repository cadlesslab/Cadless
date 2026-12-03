"""A stored solid as bytes and back, for measuring it again (ADR-0011 rule 3)."""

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
