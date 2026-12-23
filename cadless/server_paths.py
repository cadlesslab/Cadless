"""Cutting where the server keeps a file out of what a person is told of it.

What a program or the system says of a file it could not read or write names
the file by where it sits on the server, and what it says can reach the person
who asked. The last part still says which file; the rest says where the server
keeps it, which is the server's own.
"""

from __future__ import annotations

import json
import logging
import os
import re
from functools import lru_cache
from itertools import islice
from urllib.parse import quote, quote_plus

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
#: alone. A path written with "%2F" for each slash, as a URL carries one in its
#: query or its path, is cut to its last part as well, wherever it opens after
#: anything but a word, or after another escape, as a query escaped inside
#: another's value has one, but for an escaped colon or slash, so that an
#: escaped URL is left whole as one is, and "50%2F100" is left alone; and a path cut at its
#: last plain slash whose last part still holds an escaped one is cut there too.
#: Each branch opens only where a run of what it reads opens, so a text costs
#: what its length does, however it was written.
_NAME = r"""[^\s'",)\]]"""
#: A path runs on past a space or a closing bracket where a word follows that
#: reaches another slash before any space: ``My Data/x``, ``x (copy)/f`` and
#: ``Notes (draft/f``, a bracket left open, alike. One word is not taken: a
#: bracket holding a slash and then a space before it closes with no other
#: slash, and not followed by one, as an error read after a path is,
#: ``(Input/output error)``; a directory's ``(old/new versions)/`` is.
_AN_ASIDE = r"""[^\s'"/)\]]*/[^\s'"/)\]]*[ \xa0][^'"/()\[\]\n]*[)\]](?!/)"""
_UNQUOTED = (
    r"/(?=/*[\w.~$@#-])" + _NAME + r"++"
    r"""(?:(?<!:)(?:[,)\]]+[ \xa0]*|[ \xa0]+)"""
    r"""(?:\w|[(\[](?!""" + _AN_ASIDE + r"""))[^\s'"/]*/""" + _NAME + r"*+)*+"
)
_ENCODED = (
    r"(?:(?<![\w%])|(?<=%[0-9A-Fa-f]{2})(?<!%3[Aa])(?<!%2[Ff]))"
    r"(?i:%2F)(?:[\w.~$@#+-]|%[0-9A-Fa-f]{2})++"
)
_ENCODED_PATH = re.compile(_ENCODED)
_ENCODED_SLASH = re.compile("%2F", re.IGNORECASE)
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
    + r")|(?P<encoded>"
    + _ENCODED
    + ")"
)

#: A key in a shape a provider's takes -- OpenAI's or Anthropic's, Groq's,
#: xAI's, Hugging Face's, Replicate's, Google's, an AWS access key or a Bedrock
#: key -- as a provider names the key it was refused: whole, with all but its
#: ends starred out, masked -- dots, an ellipsis, stars or bullets straight
#: after its prefix or a hyphen or an underscore in it, before its last few
#: characters -- or starred with no prefix, which still says what key the server
#: holds; a bearer token, as a request's header names one; a URL's password,
#: with any user before it; and the value a URL's query or fragment gives under
#: a name a key usually goes by, the name kept, as a presigned URL or a
#: provider's own carries one. With its prefix kept, an AWS access key is named
#: only whole, and a Bedrock key only whole or with all but its ends starred
#: out. Each prefixed shape, and a bearer token, takes a key's length of what a
#: key is made of after its prefix, or a mask where a key's would be, so that a
#: word such as "xai-experiments", "hf_datasets...done", "ASIA-wide" or "bearer
#: authentication" is told as it was said; and no shape is shorter than what
#: names it, so that naming the keys in a text never tells more of it than the
#: bound. The run before a mask is bounded, as a key's prefix is short, so that
#: a text of prefixes with no mask costs what its length does.
_KEY = re.compile(
    r"(?<![A-Za-z0-9])(?:sk-[\w*-]{20,}+"
    r"|(?:gsk_|xai-|hf_|r8_)[A-Za-z0-9*]{20,}+"
    r"|(?:sk-|gsk_|xai-|hf_|r8_|AIza)(?:[\w-]{0,40}?[-_])?"
    r"(?:\.{3,}+|\u2026++|[*\u2022\u25cf\u00b7]{2,}+)[A-Za-z0-9]{3,}+"
    r"|ABSK[A-Za-z0-9+/=*]{20,}+"
    r"|AIza[\w*-]{30,}+"
    r"|A(?:KI|SI)A[A-Z0-9]{16}(?![A-Za-z0-9]))"
    r"|(?<![\w*])\*{4,}+[A-Za-z0-9]{3,8}+\b"
    r"|(?i:(?<![A-Za-z0-9])bearer\s++)[\w.~+/=*-]{20,}+"
    r"""|(?<=//)(?=[^\s/@'"<>]{7})[^\s/@'"<>:]*+:[^\s/@'"<>]++(?=@)"""
    r"|(?<=[?&;#])(?P<query>(?i:(?:api|access|secret|private|subscription)[_-]?key"
    r"|x-api-key|key|(?:access|auth|refresh|id|session|private)[_-]?token|token"
    r"|(?:client[_-]?)?secret|password|passwd|pwd|sig|signature"
    r"""|x-(?:amz|goog)-(?:signature|credential|security-token))=)"""
    r"""(?:[^\s&#;'"<>,:.)\]]|[,:.)\]](?=[^\s&#;'"<>,:.)\]])){7,}+"""
)
_KEY_TOLD = "[a key]"


def _named(found: re.Match[str]) -> str:
    """What :data:`_KEY` found, as it is told: named, a query's name kept."""
    return (found.group("query") or "") + _KEY_TOLD


#: An environment variable a key is held in, by its name: one with a word of it
#: ending on what names a credential, as AWS_SECRET_ACCESS_KEY, HF_TOKEN or
#: PGPASSWORD do. A vendor's SDK reads its key from there, and the Settings panel
#: puts one there, so a key the server holds is named whatever its shape -- an
#: AWS secret key, with slashes in it, or an Azure key, all hex, which no shape
#: can tell from a path or a digest -- and before any shape or path is read, so
#: no cut leaves part of one. Read at each telling rather than once, since a key
#: saved in the panel is put there while the server runs, and one variable at a
#: time, since one can be cleared while the rest are read. A value no longer
#: than what names it, or with no letter in it, is no key worth the name -- a
#: count of tokens goes by such a name too -- and would rename every word or
#: number it is. An ordinary word kept as a key is renamed wherever it occurs,
#: inside a longer word too: renaming more than the key is the side to fail on.
_HELD_IN = re.compile(r"(?:KEY|TOKEN|SECRET|PASSWORD|PASSWD)(?:_|$)", re.IGNORECASE)
_HELD_SHORTEST = len(_KEY_TOLD) + 1


def _worth_naming(written: str) -> bool:
    """Whether ``written`` is a key worth the name: longer than what names it,
    with a letter in it."""
    return len(written) >= _HELD_SHORTEST and any(c.isalpha() for c in written)


_ESCAPE = re.compile("%[0-9A-F]{2}")


@lru_cache(maxsize=64)
def _written(value: str) -> frozenset[str]:
    """``value`` as a text can carry it: as it is; escaped for a URL, keeping its
    slashes or not, or for a form, in either case of escape; escaped for a JSON
    string; and line by line where it runs over lines, since a text kept by its
    end can open on any of them. Kept while the same value is held, as a long
    one costs in proportion to its length to write out each way."""
    value = value.strip()
    if not _worth_naming(value):
        return frozenset()
    escaped = {quote(value), quote(value, safe=""), quote_plus(value)}
    escaped |= {_ESCAPE.sub(lambda found: found.group(0).lower(), e) for e in escaped}
    lines = (line.strip() for line in value.splitlines())
    return frozenset(
        {value, json.dumps(value)[1:-1], *escaped, *(line for line in lines if _worth_naming(line))}
    )


def _held() -> tuple[str, ...]:
    """The keys this process holds, each as a text can carry it, the longest first,
    so that a key holding another is named whole."""
    held: set[str] = set()
    for name in list(os.environ):
        value = os.environ.get(name)
        if value is not None and _HELD_IN.search(name):
            held |= _written(value)
    return tuple(sorted(held, key=lambda key: (-len(key), key)))


@lru_cache(maxsize=4)
def _held_as(keys: tuple[str, ...]) -> re.Pattern[str]:
    """``keys`` as one pattern, compiled once while the same keys are held."""
    return re.compile("|".join(map(re.escape, keys)))


def _holding() -> tuple[re.Pattern[str] | None, int]:
    """The keys this process holds as one pattern, or ``None`` where it holds
    none, and the length of the longest."""
    keys = _held()
    return (_held_as(keys), len(keys[0])) if keys else (None, 0)


def _past_keys(text: str, reach: int, held: re.Pattern[str] | None, longest: int) -> int:
    """``reach``, moved on past the end of any key in ``text`` -- held, or in a
    shape -- that opens before it and ends after it, so that what is kept of a
    text as far as it holds each key whole, to be named, and none in part.

    Chosen in the text as it came, before anything is named, since naming a key
    makes what follows it nearer: chosen after, what is kept could reach a key
    cut where reading stopped.
    """
    moved = reach
    for pattern in filter(None, (held, _KEY)):
        for found in pattern.finditer(text, 0, reach + max(_PATH_MOST, longest)):
            if found.start() >= reach:
                break
            # One past its end, so what a key is known by after it -- the "@" after
            # a URL's password -- goes with it.
            moved = max(moved, found.end() + 1)
    return moved


def _keys_named(text: str, held: re.Pattern[str] | None) -> str:
    """``text`` with each key in it named as one, those ``held`` first."""
    return _KEY.sub(_named, held.sub(_KEY_TOLD, text) if held else text)


def _cut(found: re.Match[str]) -> str:
    """What :data:`_SERVER_PATH` found, as it is told: a URL as it is but for a
    path written in it with escaped slashes, a path by its last part, set apart
    from a word it was glued to."""
    if found.group("url"):
        return _ENCODED_PATH.sub(_last_escaped, found.group(0))
    if found.group("encoded"):
        return _last_escaped(found)
    name = _last_part(found.group(0).rstrip("/").rsplit("/", 1)[-1])
    return f" {name}" if found.group("glued") else name


def _last_part(written: str) -> str:
    """The last part of ``written`` after an escaped slash, or all of it where
    none comes before a name."""
    parts = [part for part in _ENCODED_SLASH.split(written) if part]
    return parts[-1] if parts else written


def _last_escaped(found: re.Match[str]) -> str:
    """:func:`_last_part` of what :data:`_ENCODED` found."""
    return _last_part(found.group(0))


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


def _said(text: str, held: re.Pattern[str] | None) -> str:
    """:func:`no_paths` of :func:`_keys_named` of ``text``, cut again until a cut
    changes nothing, so that what is told once is told the same again."""
    for _ in range(_CUTS_MOST):
        said = no_paths(_keys_named(text, held))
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
    is cut of it, and a key keeps too little of itself to be known as one -- and
    on past any key, held or in a shape, that what is kept would then end in,
    wherever it opened. Only then cut, and marked as shortened within the bound,
    so that a text told once is told the same again. With ``end`` what is kept is its end, for a
    traceback, opening on a line of its own, since an end shortened part-way
    through a path is no path to cut; an end with no line in it is nothing.
    """
    held, longest = _holding()
    if len(text) <= TOLD_MOST:
        return _said(text, held)
    if end:
        return _said(text[-TOLD_MOST:].partition("\n")[2], held)
    room = TOLD_MOST - len(_SHORTENED)
    window = text[: room + max(_PATH_MOST, longest)]
    reach = room
    for pattern in filter(None, (held, _SERVER_PATH, _KEY)):
        for found in pattern.finditer(window):
            if found.start() >= room:
                break
            # One past its end, so the quote that closes a quoted path goes with it.
            reach = max(reach, found.end() + 1)
    reach = _past_keys(text, reach, held, longest)
    # Cut again once shortened: what the bound leaves of a word can read as a key.
    return _said(_said(text[:reach], held)[:room], held)[:room] + _SHORTENED


#: What of the paths a text names is logged where it is cut: the text can be as
#: long as whatever raised it chose, and the paths in it are what the server's
#: operator needs.
_LOGGED_PATHS = 10
_LOGGED_PATH_CHARS = 200


def told_logged(text: str, log: logging.Logger, what: str) -> str:
    """:func:`told` of ``text``, with the paths it cuts logged to ``log`` after
    ``what`` -- read once its keys are named, so that none is logged as a path."""
    held, longest = _holding()
    reach = _past_keys(text, TOLD_MOST, held, longest)
    cut = paths_in(_keys_named(text[:reach], held), _LOGGED_PATHS)
    if cut:
        log.warning(
            "%s naming the server's files: %r",
            what,
            [p[:_LOGGED_PATH_CHARS] for p in cut],
            stacklevel=2,
        )
    return told(text)
