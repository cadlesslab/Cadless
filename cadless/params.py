"""Structured parameter block.

Generated build123d scripts declare their editable dimensions in a single
module-level ``params = {...}`` literal that the body then references, e.g.::

    from build123d import *

    params = {"length": 40, "width": 20, "hole_dia": 6}
    plate = Box(params["length"], params["width"], 8)
    result = plate - Cylinder(radius=params["hole_dia"] / 2, height=8)

Because the block is a plain literal, we can (a) read the named dimensions out
of any generated script and (b) re-run the model with overridden values by
splicing a new literal in — a pure, deterministic substitution that needs no
second LLM call. Both operations are intentionally conservative: anything that
is not a clean module-level literal dict is treated as "no parameters" rather
than guessed at.
"""

from __future__ import annotations

import ast
import io
import json
import math
import reprlib

PARAMS_VARIABLE = "params"

# Literal value types accepted as parameter values / overrides.
_VALUE_TYPES = (int, float, str, bool)


def extract_params(code: str) -> dict:
    """Return the ``params`` literal from ``code``, or ``{}`` if there isn't one.

    Only a module-level ``params = {<literal dict>}`` assignment is recognised;
    unparseable code or a non-literal/non-dict value yields ``{}`` (so older
    scripts without a block remain valid, just non-parametric).
    """
    try:
        tree = ast.parse(code)
    # Read beside the code gate, on scripts it refuses as well: source the parser
    # cannot read at all -- a lone surrogate, nesting past the recursion limit,
    # an expression past the parser's stack -- is no block, as a syntax error is.
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return {}
    node = _find_params_assignment(tree)
    if node is None:
        return {}
    try:
        value = ast.literal_eval(node.value)
    # A literal by its shape can still be one no script could make: a set of
    # lists cannot be hashed. That is no block, as an unreadable one is.
    except (ValueError, SyntaxError, TypeError):
        return {}
    return value if isinstance(value, dict) else {}


# An integer past 640 digits is refused: 640 is the lowest limit a process can set
# on writing an integer in decimal or reading one back, so below it a version is
# recorded and read whatever the setting, and past the setting it cannot be.
_HUGE_INTEGER = 10**640

# How much of an entry's key a refusal shows: the key is the script's to choose,
# and the refusal goes back to whoever sent it.
_SHOWN = reprlib.Repr(maxstring=80)


def unrecordable(params: dict) -> str | None:
    """Why a version cannot record ``params``, or cannot give it back as it was
    written, naming the entry, or ``None``.

    A version records its params as JSON, which holds numbers, strings, booleans,
    ``None``, lists -- a tuple is recorded as one -- and dicts keyed by any of the
    first four. Asked where a script is checked, such a block is named there;
    passed, it was built and then failed to be recorded, ending the turn or
    failing every load of an item that held it. The entry is named by its key,
    which is shown only once it is known to be one a version records: a key
    that is not can be one no text can be made of.

    The record also takes what a version cannot give back. A lone surrogate is
    written as an escape, and no UTF-8 reply holds it. A number that is not
    finite is written as ``Infinity`` or ``NaN``, which no JSON reply allows, and
    back into a script as a name no literal is. Two keys that are one once made
    text, ``1`` and ``"1"``, are recorded as one entry. Recorded, such a block is
    one every reader of the version then fails on or reads as something else,
    so it is refused with the rest.
    """
    for name, value in params.items():
        if not _recordable_key(name):
            return f"`{PARAMS_VARIABLE}` is keyed by {_kind(name)}, which {_cannot(_kind(name))}"
        what = _unrecordable_in(value)
        if what is not None:
            if what.endswith(_SURROGATE):
                advice = "write the character itself, not its surrogate escapes"
            elif what.endswith(_NOT_FINITE):
                advice = "write it as a finite number"
            elif what.startswith(_MERGED):
                advice = "key them so they differ as text"
            elif what.startswith("a key"):
                advice = "key it by a string"
            elif what.startswith("an integer"):
                advice = "write it in 640 digits or fewer, or as a string"
            else:
                advice = "write it as a list, a number, a string or a boolean"
            return (
                f"`{PARAMS_VARIABLE}` entry {_SHOWN.repr(name)} holds {what}, which "
                f"{_cannot(what)}: {advice}"
            )
    merged = _merged_keys(params)
    if merged is not None:
        return (
            f"`{PARAMS_VARIABLE}` is keyed by {merged.removeprefix(_MERGED)}, which "
            f"{_cannot(merged)}: name them so they differ as text"
        )
    return None


_SURROGATE = "a string with a lone surrogate"
_NOT_FINITE = "a number that is not finite"
_MERGED = "the keys "


def _cannot(what: str) -> str:
    """What a version cannot do with ``what``: record it, tell it apart, or give
    it back as it was written."""
    if what.startswith(_MERGED):
        return "a version cannot tell apart"
    if what.endswith(_SURROGATE) or what.endswith(_NOT_FINITE):
        return "a version cannot give back"
    return "a version cannot record"


def _merged_keys(keys) -> str | None:
    """Two of ``keys``, all ones a version records, that it records as one, or ``None``.

    A key is recorded as text, so ``1`` and ``"1"`` become one key and one entry
    is lost.
    """
    seen: dict[str, object] = {}
    for key in keys:
        text = key if isinstance(key, str) else json.dumps(key)
        if text in seen:
            return f"{_MERGED}{_SHOWN.repr(seen[text])} and {_SHOWN.repr(key)}"
        seen[text] = key
    return None


def _encodes(text: str) -> bool:
    """Whether ``text`` encodes as UTF-8, which a string fails to only by a lone surrogate."""
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _recordable_key(key: object) -> bool:
    """Whether a version records a dict keyed by ``key`` and gives it back."""
    if isinstance(key, int):
        return abs(key) < _HUGE_INTEGER
    if isinstance(key, str):
        return _encodes(key)
    if isinstance(key, float):
        return math.isfinite(key)
    return key is None


def _unrecordable_in(value: object) -> str | None:
    """What in ``value`` a version cannot record or give back, or ``None``."""
    if isinstance(value, int):
        return None if abs(value) < _HUGE_INTEGER else _kind(value)
    if value is None:
        return None
    if isinstance(value, str):
        return None if _encodes(value) else _SURROGATE
    if isinstance(value, float):
        return None if math.isfinite(value) else _NOT_FINITE
    if isinstance(value, list | tuple):
        return next((what for item in value if (what := _unrecordable_in(item))), None)
    if isinstance(value, dict):
        for key, item in value.items():
            if not _recordable_key(key):
                return f"a key that is {_kind(key)}"
            if (what := _unrecordable_in(item)) is not None:
                return what
        return _merged_keys(value)
    return _kind(value)


def _kind(value: object) -> str:
    """``value``'s kind, as a refusal names it."""
    if isinstance(value, int):
        return "an integer of more than 640 digits"
    if isinstance(value, str):
        return _SURROGATE
    if isinstance(value, float):
        return _NOT_FINITE
    named = {set: "a set", bytes: "bytes", complex: "a complex number", tuple: "a tuple"}
    if type(value) in named:
        return named[type(value)]
    kind = type(value).__name__
    return f"an {kind}" if kind[0] in "aeiou" else f"a {kind}"


def apply_param_overrides(code: str, overrides: dict) -> str:
    """Return ``code`` with its ``params`` literal updated by ``overrides``.

    The substitution preserves the rest of the script verbatim. Raises
    ``ValueError`` if the script has no literal ``params`` dict, if an override
    names a parameter the script doesn't declare or by a name :func:`unrecordable`
    refuses, or if an override value is not a number, string, or boolean, or is
    one :func:`unrecordable` refuses.
    """
    tree = ast.parse(code)
    node = _find_params_assignment(tree)
    if node is None:
        raise ValueError("script has no `params` block to override")
    current = ast.literal_eval(node.value)
    if not isinstance(current, dict):
        raise ValueError("`params` is not a literal dict")

    # The names first, by their kind alone: the refusals below name what they
    # refuse, and a name holding a lone surrogate is one no reply can carry.
    unrecorded = unrecordable(dict.fromkeys(overrides))
    if unrecorded is not None:
        raise ValueError(unrecorded)
    unknown = [k for k in overrides if k not in current]
    if unknown:
        raise ValueError("unknown parameter(s): " + ", ".join(sorted(unknown)))
    bad = [k for k, v in overrides.items() if not isinstance(v, _VALUE_TYPES)]
    if bad:
        raise ValueError(
            "override values must be numbers, strings, or booleans: " + ", ".join(sorted(bad))
        )
    # The values last, once each is known to be one: nested as deep as a request
    # likes, a value would be walked into further than any stack goes.
    unrecorded = unrecordable(overrides)
    if unrecorded is not None:
        raise ValueError(unrecorded)

    merged = {**current, **overrides}  # existing keys keep their position
    return _splice(code, node, f"{PARAMS_VARIABLE} = {merged!r}")


def _find_params_assignment(tree: ast.Module) -> ast.Assign | None:
    """First module-level ``params = {<dict>}`` assignment, if any."""
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == PARAMS_VARIABLE
            and isinstance(node.value, ast.Dict)
        ):
            return node
    return None


def _splice(code: str, node: ast.AST, replacement: str) -> str:
    """Replace the source span of ``node`` with ``replacement``."""
    # The lines Python's tokenizer counts, ended by \n, \r\n or \r alone:
    # str.splitlines also ends one at a form feed, U+2028 and others, which would
    # land the replacement in whatever text holds them, a docstring or a comment.
    lines = io.StringIO(code, newline="").readlines()
    start = _offset(lines, node.lineno, node.col_offset)
    end = _offset(lines, node.end_lineno, node.end_col_offset)
    return code[:start] + replacement + code[end:]


def _offset(lines: list[str], lineno: int, col: int) -> int:
    """Character offset into the source for a 1-based line and a 0-based column.

    The column is counted in UTF-8 bytes, as the syntax tree gives it.
    """
    line = lines[lineno - 1]
    within = len(line.encode("utf-8")[:col].decode("utf-8"))
    return sum(len(text) for text in lines[: lineno - 1]) + within
