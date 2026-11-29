"""Search-and-replace blocks: how an edit hands back only the lines it changed.

A reply carries one or more blocks of the form::

    <<<<<<< SEARCH
    lines copied from the script, exactly
    =======
    the lines that take their place
    >>>>>>> REPLACE

Applying them is all or nothing. Blocks apply in the order written, each to
the script as the blocks before it left it, and each search text must occur
there exactly once, starting a line. Anything less exact would turn a model's
slip into a quiet edit of the wrong lines, which is worse than asking again.

In order rather than each against the original, because a reply cannot take a
block back: a model that reconsiders halfway writes a second block that edits
the lines its first one wrote. Applied in order, that is the edit it settled
on; applied to the original, its search text is nowhere to be found.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

BLOCK_START = "<<<<<<< SEARCH"
DIVIDER = "======="
BLOCK_END = ">>>>>>> REPLACE"

#: The run of brackets a line written as a marker begins with, exactly or not:
#: a pattern, public so that whatever reads a reply for something else can stop
#: where a block begins.
MARKER_RUN = r"(?:<{3,}|>{3,})"

#: What every start and end marker begins with. A line that begins so and is
#: not exactly a marker is one the model meant as a marker and wrote otherwise.
_MARKER_HEADS = ("<<<<<<<", ">>>>>>>")

#: A marker written with another run of three or more brackets, or in another
#: case. The word must stand alone or be followed by a space, so a doctest line
#: such as ``>>> search(part)`` is the script's and not a marker.
_MARKER_SHAPE = re.compile(MARKER_RUN + r"[ \t]*(?:search|replace)(?:[ \t].*)?", re.IGNORECASE)

#: A line written like part of a block in any looser way: a marker word with
#: only punctuation around it, or a run of brackets or equals signs alone.
_BLOCKISH = re.compile(r"\W*(?:search|replace)\W*|[<>=]{3,}", re.IGNORECASE)

#: How much of a line that is not a marker an error quotes back. The line is the
#: model's to write, and the error is carried into the next prompt and stored.
_QUOTED_MOST = 80


@dataclass(frozen=True)
class Block:
    """One change: the exact lines to find, and what replaces them."""

    search: str
    replace: str


class PatchError(ValueError):
    """The blocks cannot be applied; the message is worded for the model."""


def _meant_as_marker(marker: str) -> bool:
    """Whether a stripped line is meant as a start or end marker: exact, begun
    with seven brackets, or of ``_MARKER_SHAPE``."""
    return marker.startswith(_MARKER_HEADS) or _MARKER_SHAPE.fullmatch(marker) is not None


def _indent(line: str) -> str:
    return line[: len(line) - len(line.lstrip(" \t"))]


def looks_like_blocks(text: str) -> bool:
    """Whether any line of ``text`` is written like part of a block, however loosely.

    For a reply :func:`parse_blocks` found no block in: one with such a line
    that is not a script either is blocks the parser cannot read.
    """
    return any(_BLOCKISH.fullmatch(line.strip()) for line in text.splitlines())


def parse_blocks(text: str) -> list[Block]:
    """Every block in ``text``, in the order written; empty when it holds none.

    A marker is a line of its own, read without the spaces around it. One pass
    over the lines, so the time it takes grows with the reply and no faster: the
    reply is the model's to write, and a pattern that backtracks across the
    markers of blocks never closed takes time that grows far faster than the
    reply does.

    A block's divider and end are read only at the indentation its start has.
    A script line reading ``=======``, a docstring's underline say, indented
    otherwise is then the script's own; at the start's indentation a second
    divider cannot be told from the first, so it fails the block, as does an
    end indented otherwise.

    Whatever the model meant as a block and did not write as one is a
    :class:`PatchError`, never a line passed over: a block left open, another
    begun inside it, an end with no start, a marker written with another run of
    three or more brackets or in another case, or, in a reply that has blocks, a
    divider outside them.
    Passing one over would apply the blocks around it and hand back part of the
    edit as the whole of it, or, with no block left, take the reply's patch text
    for a script. A divider in a reply with no block is left alone: a whole
    script may underline a heading in a docstring with one.
    """
    blocks: list[Block] = []
    search: list[str] | None = None
    replace: list[str] | None = None
    indent = ""
    stray_after: int | None = None
    misindented = False
    lines = text.replace("\r\n", "\n").replace("\r", "\n").splitlines(keepends=True)
    for line in lines:
        marker = line.strip()
        n = len(blocks) + 1
        if _meant_as_marker(marker) and marker not in (BLOCK_START, BLOCK_END):
            quoted = marker if len(marker) <= _QUOTED_MOST else marker[:_QUOTED_MOST] + "..."
            raise PatchError(
                f"{quoted!r} is not a marker; write {BLOCK_START} and {BLOCK_END} exactly"
            )
        if marker == BLOCK_START:
            if search is not None:
                raise PatchError(
                    f"block {n} is not closed with {BLOCK_END} before the next block begins; "
                    "end every block with that line"
                )
            search, indent, misindented = [], _indent(line), False
        elif marker == BLOCK_END and replace is None:
            if misindented:
                raise PatchError(
                    f"block {n}'s {DIVIDER} line is indented otherwise than its {BLOCK_START}; "
                    "indent a block's three markers alike"
                )
            where = "before its" if search is not None else "with no"
            raise PatchError(f"block {n} reaches {BLOCK_END} {where} {DIVIDER} line")
        elif search is None:
            if marker == DIVIDER and stray_after is None:
                stray_after = len(blocks)
            continue
        elif replace is None:
            if marker == DIVIDER and _indent(line) == indent:
                replace = []
            else:
                misindented = misindented or marker == DIVIDER
                search.append(line)
        elif marker == BLOCK_END:
            if _indent(line) != indent:
                raise PatchError(
                    f"block {n}'s {BLOCK_END} is indented otherwise than its {BLOCK_START}; "
                    "indent a block's three markers alike"
                )
            blocks.append(Block("".join(search), "".join(replace)))
            search = replace = None
        elif marker == DIVIDER and _indent(line) == indent:
            raise PatchError(
                f"block {n} has a second {DIVIDER} line; a block holds one, so quote no "
                f"line reading {DIVIDER} in a block, or write the whole script"
            )
        else:
            replace.append(line)
    if search is not None:
        raise PatchError(
            f"block {len(blocks) + 1} is not closed with {BLOCK_END}; end every block with that line"
        )
    if blocks and stray_after is not None:
        where = f"after block {stray_after}" if stray_after else "before block 1"
        raise PatchError(
            f"a {DIVIDER} line {where} belongs to no block; begin every block with {BLOCK_START}"
        )
    return blocks


def _places(script: str, search: str) -> tuple[int, bool]:
    """Where ``search`` first starts a line of ``script`` (-1 for nowhere), and whether it does again.

    Only a place that starts a line counts: a search for ``a = 1`` is not met
    by ``data = 1``. Overlapping places count: two equal lines are met twice in
    three, two places the block could mean, where ``str.count`` would report
    one. A second place is all it takes to refuse the block, so the search stops
    there.
    """
    # Searched with the newline before it, so every hit starts a line and the
    # search ends by the second; stepping past hits that start mid-line would
    # repeat the whole search once per hit.
    lines, needle = "\n" + script, "\n" + search
    first = lines.find(needle)
    return first, first != -1 and lines.find(needle, first + 1) != -1


def apply_blocks(script: str, blocks: list[Block]) -> str:
    """``script`` with every block applied, or :class:`PatchError` naming the first fault.

    A script that does not end on a newline is matched as though it did, so a
    block quoting its last line, newline and all, still finds it.
    """
    current = script if script.endswith("\n") else script + "\n"
    for n, block in enumerate(blocks, 1):
        if not block.search.strip():
            raise PatchError(f"block {n} has no search text; quote the lines it replaces")
        at, again = _places(current, block.search)
        if at == -1:
            raise PatchError(
                f"block {n}'s search text does not appear in the script as the blocks "
                "before it left it; copy the lines to replace exactly as they are, "
                "indentation included"
            )
        if again:
            raise PatchError(
                f"block {n}'s search text appears more than once in the script; "
                "include enough surrounding lines for it to appear once"
            )
        current = current[:at] + block.replace + current[at + len(block.search) :]
    return current
