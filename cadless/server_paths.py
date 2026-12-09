"""Cutting where the server keeps a file out of what a person is told of it.

What a program or the system says of a file it could not read or write names
the file by where it sits on the server, and what it says can reach the person
who asked. The last part still says which file; the rest says where the server
keeps it, which is the server's own.
"""

from __future__ import annotations

import logging
import re
from itertools import islice

#: An absolute path. In quotes, as an exception quotes one, it is the whole of
#: what they hold, spaces and all. Otherwise it is a slash that does not come
#: straight after a word, dot, tilde, hyphen or another slash -- or one straight
#: after a colon, unless it opens a URL's "//" -- and does come before a name,
#: after any further slashes, running to the next whitespace, quote, comma or
#: closing bracket, so a path with a space in it outside quotes is cut only up to
#: the space. "1/2", "./a", "~/a", a URL and an operator -- the "/" or "//"
#: Python names when it cannot divide -- are left alone.
_SERVER_PATH = re.compile(
    r"""(?<=')/[^']+(?=')|(?<=")/[^"]+(?=")"""
    r"""|(?:(?<=:)(?!//)|(?<![\w.~:/-]))/(?=/*[\w.~$@#-])[^\s'",)\]]+"""
)


def no_paths(text: str) -> str:
    """``text`` with each absolute path cut to its last part."""
    return _SERVER_PATH.sub(lambda m: m.group(0).rstrip("/").rsplit("/", 1)[-1], text)


def paths_in(text: str, most: int) -> list[str]:
    """The first ``most`` absolute paths :func:`no_paths` cuts from ``text``."""
    return [found.group(0) for found in islice(_SERVER_PATH.finditer(text), most)]


#: The most of a text a person is told. What a failure says is as long as
#: whatever raised it chose, and cutting it costs in proportion to its length.
TOLD_MOST = 4000
#: The longest path Linux takes, by which more of a text is cut than is told.
_PATH_MOST = 4096
_SHORTENED = " …"


def told(text: str, *, end: bool = False) -> str:
    """``text`` as a person may read it: no longer than :data:`TOLD_MOST`, and
    with each absolute path in it cut to its last part.

    Shortened before it is cut, so a text of any length costs no more than one
    of that length. What is kept is its opening, chosen in the text as it came:
    as far as the bound, and on to the end of any path that opens before it, so
    that a quoted path across the bound is cut whole -- shortened part-way, a
    quoted path with a space in it loses the quote that closes it, and with it
    all that is cut of it. Only then cut, and marked as shortened within the
    bound, so that a text told once is told the same again. With ``end`` what is
    kept is its end, for a traceback, opening on a line of its own, since an end
    shortened part-way through a path is no path to cut; an end with no line in
    it is nothing.
    """
    if len(text) <= TOLD_MOST:
        return no_paths(text)
    if end:
        return no_paths(text[-TOLD_MOST:].partition("\n")[2])
    room = TOLD_MOST - len(_SHORTENED)
    window = text[: room + _PATH_MOST]
    reach = room
    for found in _SERVER_PATH.finditer(window):
        if found.start() >= room:
            break
        # One past its end, so the quote that closes a quoted path goes with it.
        reach = max(reach, found.end() + 1)
    return no_paths(window[:reach])[:room] + _SHORTENED


#: What of the paths a text names is logged where it is cut: the text can be as
#: long as whatever raised it chose, and the paths in it are what the server's
#: operator needs.
_LOGGED_PATHS = 10
_LOGGED_PATH_CHARS = 200


def told_logged(text: str, log: logging.Logger, what: str) -> str:
    """:func:`told` of ``text``, with the paths it cuts logged to ``log`` after ``what``."""
    cut = paths_in(text[:TOLD_MOST], _LOGGED_PATHS)
    if cut:
        log.warning(
            "%s naming the server's files: %r",
            what,
            [p[:_LOGGED_PATH_CHARS] for p in cut],
            stacklevel=2,
        )
    return told(text)
