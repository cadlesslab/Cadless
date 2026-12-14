"""Text mesh files: the lines of an ASCII STL and of an OBJ that hold a mesh.

One reading of each format, so that a mesh one reader measures is not one
another refuses or reads differently. A mesh this reads is the product of a
build, so it is treated as untrusted input to the process reading it: each line
is matched where it lies in the bytes given, and no line is copied out of them
to be read.
"""

from __future__ import annotations

import re
from collections.abc import Iterator

# The lines read are found by one search over the whole text -- a vertex, or a
# face of three corners or more -- so a line that holds nothing costs no more
# than the search; read a line at a time, a file of empty lines cost seconds. A
# line found is read a word at a time: split whole, a face line of one corner
# after another made as many words as it has corners before any could be
# counted. Lines end at \n, \r\n or \r. The search opens on a line ending, which
# is what lets it skip ahead quickly, so the first line, which has none before
# it, is matched on its own.
_WORD = re.compile(rb"\S+")
# A vertex's three coordinates are taken by the search itself, and a vertex line
# without three is found too, as one with none, so that it is refused. What
# follows the three -- an OBJ's weight or colours, a comment -- is not read.
_XYZ = rb"(?:[ \t]+(\S+)[ \t]+(\S+)[ \t]+(\S+))?"
_STL_VERTEX = rb"[ \t]*vertex(?=[ \t\r\n]|\Z)" + _XYZ
_OBJ_VERTEX = rb"v(?=[ \t\r\n]|\Z)" + _XYZ
_OBJ_FACE = rb"f[ \t]+(\S+[ \t]+\S+[ \t]+\S[^\r\n]*)"
#: The group of an OBJ line that holds a face's corners.
_CORNERS = 4


def _search(line: bytes) -> tuple[re.Pattern[bytes], re.Pattern[bytes]]:
    return re.compile(line), re.compile(rb"[\r\n]" + line)


_STL_VERTICES = _search(_STL_VERTEX)
_OBJ_LINES = _search(rb"[ \t]*(?:" + _OBJ_VERTEX + rb"|" + _OBJ_FACE + rb")")
# The vertex lines alone, by the same grammar, for a reader that needs only where
# a mesh lies: the faces, most of an OBJ, are passed over inside the search.
_OBJ_VERTICES = _search(rb"[ \t]*" + _OBJ_VERTEX)


def _lines(search: tuple[re.Pattern[bytes], re.Pattern[bytes]], data: bytes):
    first, rest = search
    opening = first.match(data)
    if opening is not None:
        yield opening
    yield from rest.finditer(data)


def stl_vertices(data: bytes) -> Iterator[re.Match[bytes]]:
    """Each ``vertex`` line of the ASCII STL ``data``, for :func:`coordinates`."""
    return _lines(_STL_VERTICES, data)


def obj_lines(data: bytes) -> Iterator[re.Match[bytes]]:
    """Each vertex or face line of the OBJ ``data``, in order; :func:`is_face`
    tells which."""
    return _lines(_OBJ_LINES, data)


def obj_vertices(data: bytes) -> Iterator[re.Match[bytes]]:
    """Each vertex line of the OBJ ``data``, read as :func:`obj_lines` reads one.

    ``data`` opens at the start of a line, and a line it ends in the middle of is
    read as far as it goes.
    """
    return _lines(_OBJ_VERTICES, data)


def is_face(line: re.Match[bytes]) -> bool:
    """Whether a line :func:`obj_lines` found is a face rather than a vertex."""
    return line.start(_CORNERS) >= 0


def coordinates(line: re.Match[bytes]) -> tuple[float, float, float]:
    """The point a vertex line found here gives.

    Raises ``ValueError`` where it is short of three coordinates, or one of them
    is not a number.
    """
    x, y, z = line.group(1, 2, 3)
    if x is None:
        raise ValueError("a vertex short of three coordinates")
    return float(x), float(y), float(z)


def face_corners(data: bytes, line: re.Match[bytes], count: int) -> Iterator[int]:
    """The corners of a face line :func:`obj_lines` found in ``data``, each as an
    index into the ``count`` vertices given before it, read one at a time.

    A corner is written ``v``, ``v/vt``, ``v/vt/vn`` or ``v//vn``, and a negative
    ``v`` counts back from the last vertex given. Raises ``ValueError`` on one
    that is not a whole number, or names no vertex given before it.
    """
    for word in _WORD.finditer(data, line.start(_CORNERS), line.end(_CORNERS)):
        index = int(word.group().split(b"/", 1)[0])
        index = index - 1 if index > 0 else count + index
        if not 0 <= index < count:
            raise ValueError("a face names a corner the file has not given")
        yield index
