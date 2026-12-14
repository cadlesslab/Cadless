"""Binary STL files: how one is laid out, and its facets read a block at a time.

A mesh this reads is the product of a build, so it is treated as untrusted
input to the process reading it. A file is a binary STL here only where its length agrees
with the facet count in its header, which neither an ASCII STL nor a truncated
binary one does, and what a pass over its facets holds is one block of them,
however large the file.
"""

from __future__ import annotations

import struct
from collections.abc import Iterator
from typing import BinaryIO

import numpy as np

#: The length in bytes of the header every binary STL opens with, before its
#: facet count.
HEADER = 80
COUNT = struct.Struct("<I")
#: Where the facets start.
FACETS_AT = HEADER + COUNT.size
#: One facet: its normal, its three corners, and its attribute count.
FACET = np.dtype([("normal", "<f4", (3,)), ("corners", "<f4", (3, 3)), ("attribute", "<u2")])

#: Facets read at a time by :func:`facet_blocks`.
BLOCK = 65_536


def length_of(count: int) -> int:
    """The length in bytes of a binary STL holding ``count`` facets."""
    return FACETS_AT + count * FACET.itemsize


def facet_count(opening: bytes, length: int) -> int | None:
    """The facet count a file of ``length`` bytes opening with ``opening`` holds,
    or ``None`` where it is not a binary STL: too short for a header, or a length
    that disagrees with the count in it."""
    if len(opening) < FACETS_AT:
        return None
    (count,) = COUNT.unpack_from(opening, HEADER)
    return count if length == length_of(count) else None


def facet_blocks(handle: BinaryIO, count: int) -> Iterator[np.ndarray]:
    """``count`` facets read from where ``handle`` stands, :data:`BLOCK` at a time,
    each block a writable array of :data:`FACET`.

    Raises ``ValueError`` where the file ends before them, so a file that shrank
    since its length was read is refused rather than taken for whole.
    """
    left = count
    while left:
        many = min(left, BLOCK)
        data = handle.read(many * FACET.itemsize)
        if len(data) != many * FACET.itemsize:
            raise ValueError("the mesh ended before the facets its header counts")
        yield np.frombuffer(bytearray(data), dtype=FACET)
        left -= many
