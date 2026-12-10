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

#: A path that can be the server's. In quotes, as an exception quotes one, it is
#: the whole of what they hold, spaces and escaped quotes and all, from a quote
#: that is not itself escaped. A ``file:`` URL, in any case, is one whole, its
#: host included. Otherwise it is a slash that does not come straight after a
#: word, dot, tilde, hyphen or another slash -- or one straight after a colon,
#: unless it opens a URL's "//" -- and does come before a name, after any
#: further slashes. It runs to the next whitespace, quote, comma or closing
#: bracket, and on past spaces, non-breaking ones too, a comma or a closing
#: bracket where what follows opens on a word or an opening bracket and reaches
#: another slash before any whitespace or quote, unless what it ran to ends on a
#: colon, as a path a failure is said of does: a directory's name can hold a
#: space, a comma or a bracket, and a path cut short there leaves the rest of
#: the name, and the directories after it, in the text. A second path, "./a" or
#: "~/a" ends the first; a relative path after a space does not, so "/srv/x.stl
#: out/y.stl" is cut as one, to "y.stl", since it cannot be told from the rest
#: of a spaced name. A slash straight after a word, tilde or hyphen opens a path
#: too where it leads into a directory named as one at the top of a Linux or
#: macOS tree is, and on into another, wherever that sits, as a word glued to
#: the front of a path does, so "in src/lib/a/foo.py" is told as "in src foo.py"
#: while "in src/lib/foo.py" is kept; any other relative path is left alone,
#: since "10/20/30" or "w/h/d" in what a build says is none. A URL of any other
#: scheme is left whole as far as a query, a fragment or a comma, and a path
#: after one of those is cut as any is. "1/2", "a/b", "./a", "~/a" and an
#: operator -- the "/" or "//" Python names when it cannot divide -- are left
#: alone. Each branch opens only where a run of what it reads opens, so a text
#: costs what its length does, however it was written.
_NAME = r"""[^\s'",)\]]"""
_UNQUOTED = (
    r"/(?=/*[\w.~$@#-])" + _NAME + r"++"
    r"""(?:(?<!:)(?:[,)\]]+[ \xa0]*|[ \xa0]+)[\w(\[][^\s'"/]*/""" + _NAME + r"*+)*+"
)
_ROOTS = (
    "app|bin|boot|data|dev|etc|home|lib|lib64|media|mnt|nix|opt|proc|root|run|sbin"
    "|snap|srv|sys|tmp|usr|var|workspace|Users|Volumes"
)
_SERVER_PATH = re.compile(
    r"""(?<=')(?<!\\')/(?:[^'\\]|\\.)++(?=')|(?<=")(?<!\\")/(?:[^"\\]|\\.)++(?=")"""
    r"""|(?<![\w+.-])(?i:file):(?://[^/\s'"]*+)?(?=/)"""
    + _UNQUOTED
    + r"""|(?P<url>(?<![\w+.-])[A-Za-z][\w+.-]*+://[^\s'"<>?#,]*+)"""
    + r"|(?:(?<=:)(?!//)|(?<![\w.~:/-]))"
    + _UNQUOTED
    + r"|(?<=[\w~-])(?P<glued>(?=/(?:"
    + _ROOTS
    + r""")/[^/\s'"]++/)"""
    + _UNQUOTED
    + ")"
)

#: A key in a shape a provider's takes -- OpenAI's or Anthropic's, Groq's, xAI's,
#: Google's, an AWS access key or a Bedrock key -- as a provider names the key it
#: was refused: whole, with all but its ends starred out, or starred with no
#: prefix, which still says what key the server holds; a bearer token, as a
#: request's header names one; and a URL's password, with any user before it.
#: Each prefixed shape, and a bearer token, takes a key's length of what a key is
#: made of after its prefix, so that a word such as "xai-experiments", "ASIA-wide"
#: or "bearer authentication" is told as it was said; and no shape is shorter
#: than what names it, so that naming the keys in a text never tells more of it
#: than the bound.
_KEY = re.compile(
    r"(?<![A-Za-z0-9])(?:sk-[\w*-]{20,}+"
    r"|(?:gsk_|xai-)[A-Za-z0-9*]{20,}+"
    r"|ABSK[A-Za-z0-9+/=*]{20,}+"
    r"|AIza[\w*-]{30,}+"
    r"|A(?:KI|SI)A[A-Z0-9]{16}(?![A-Za-z0-9]))"
    r"|(?<![\w*])\*{4,}+[A-Za-z0-9]{3,8}+\b"
    r"|(?i:(?<![A-Za-z0-9])bearer\s++)[\w.~+/=*-]{20,}+"
    r"""|(?<=//)(?=[^\s/@'"<>]{7})[^\s/@'"<>:]*+:[^\s/@'"<>]++(?=@)"""
)
_KEY_TOLD = "[a key]"


def _cut(found: re.Match[str]) -> str:
    """What :data:`_SERVER_PATH` found, as it is told: a URL as it is, a path by
    its last part, set apart from a word it was glued to."""
    if found.group("url"):
        return found.group(0)
    name = found.group(0).rstrip("/").rsplit("/", 1)[-1]
    return f" {name}" if found.group("glued") else name


def no_paths(text: str) -> str:
    """``text`` with each path in it that can be the server's cut to its last part."""
    return _SERVER_PATH.sub(_cut, text)


def paths_in(text: str, most: int) -> list[str]:
    """The first ``most`` paths :func:`no_paths` cuts from ``text``."""
    paths = (found.group(0) for found in _SERVER_PATH.finditer(text) if not found.group("url"))
    return list(islice(paths, most))


#: The most of a text a person is told. What a failure says is as long as
#: whatever raised it chose, and cutting it costs in proportion to its length.
TOLD_MOST = 4000
#: The longest path Linux takes, by which more of a text is cut than is told.
_PATH_MOST = 4096
_SHORTENED = " …"


#: How many times a text is cut, at most, before what is cut is what is told. A
#: cut can make what is left read as another: a path's last part set beside stars
#: reads as a starred key, and a key named before a slash as a path's opening.
_CUTS_MOST = 4


def _said(text: str) -> str:
    """:func:`no_paths` of ``text`` with each key in it named as one, cut again
    until a cut changes nothing, so that what is told once is told the same again."""
    for _ in range(_CUTS_MOST):
        said = no_paths(_KEY.sub(_KEY_TOLD, text))
        if said == text:
            break
        text = said
    return text


def told(text: str, *, end: bool = False) -> str:
    """``text`` as a person may read it: no longer than :data:`TOLD_MOST`, with
    each path in it that can be the server's cut to its last part and each key in
    it named as one.

    Shortened before it is cut, so a text of any length costs no more than one
    of that length. What is kept is its opening, chosen in the text as it came:
    as far as the bound, and on to the end of any path or key that opens before
    it, so that one across the bound is cut whole -- shortened part-way, a quoted
    path with a space in it loses the quote that closes it, and with it all that
    is cut of it, and a key keeps too little of itself to be known as one. Only
    then cut, and marked as shortened within the bound, so that a text told once
    is told the same again. With ``end`` what is kept is its end, for a
    traceback, opening on a line of its own, since an end shortened part-way
    through a path is no path to cut; an end with no line in it is nothing.
    """
    if len(text) <= TOLD_MOST:
        return _said(text)
    if end:
        return _said(text[-TOLD_MOST:].partition("\n")[2])
    room = TOLD_MOST - len(_SHORTENED)
    window = text[: room + _PATH_MOST]
    reach = room
    for pattern in (_SERVER_PATH, _KEY):
        for found in pattern.finditer(window):
            if found.start() >= room:
                break
            # One past its end, so the quote that closes a quoted path goes with it.
            reach = max(reach, found.end() + 1)
    # Cut again once shortened: what the bound leaves of a word can read as a key.
    return _said(_said(window[:reach])[:room])[:room] + _SHORTENED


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
