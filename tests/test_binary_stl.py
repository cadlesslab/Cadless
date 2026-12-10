"""Reading a binary STL's facets a block at a time."""

from __future__ import annotations

import io

import pytest

from cadless import binary_stl


def test_a_mesh_ending_before_its_count_is_not_read_as_anything():
    """A file that shrank since its length was read: the blocks it does hold
    would otherwise be read as the whole of it."""
    short = io.BytesIO(b"\0" * (2 * binary_stl.FACET.itemsize))

    with pytest.raises(ValueError, match="ended before"):
        list(binary_stl.facet_blocks(short, 3))
