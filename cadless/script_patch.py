"""Search-and-replace blocks: how an edit hands back only the lines it changed.

A reply carries one or more blocks of the form::

    <<<<<<< SEARCH
    lines copied from the script, exactly
    =======
    the lines that take their place
    >>>>>>> REPLACE

Applying them is all or nothing. Blocks apply in the order written, each to
the script as the blocks before it left it, and each search text must occur
there exactly once. Anything less exact would turn a model's slip into a quiet
edit of the wrong lines, which is worse than asking again.

In order rather than each against the original, because a reply cannot take a
block back: a model that reconsiders halfway writes a second block that edits
the lines its first one wrote. Applied in order, that is the edit it settled
on; applied to the original, its search text is nowhere to be found.
"""

from __future__ import annotations

from dataclasses import dataclass

BLOCK_START = "<<<<<<< SEARCH"
_DIVIDER = "======="
_BLOCK_END = ">>>>>>> REPLACE"


@dataclass(frozen=True)
class Block:
    """One change: the exact lines to find, and what replaces them."""

    search: str
    replace: str


class PatchError(ValueError):
    """The blocks cannot be applied; the message is worded for the model."""


def parse_blocks(text: str) -> list[Block]:
    """Every block in ``text``, in the order written; empty when it holds none.

    A marker is a whole line of its own, trailing spaces aside. One pass over
    the lines, so the time it takes grows with the reply and no faster: the
    reply is the model's to write, and a pattern that backtracks across the
    markers of blocks never closed can be kept busy for minutes. A block left
    open -- its end never written, or another begun inside it -- is a
    :class:`PatchError` rather than a block passed over, since applying the
    blocks that did close would hand back part of the edit as the whole of it.
    """
    blocks: list[Block] = []
    search: list[str] | None = None
    replace: list[str] | None = None
    for line in text.splitlines(keepends=True):
        marker = line.rstrip("\n").rstrip(" \t")
        if marker == BLOCK_START:
            if search is not None:
                raise PatchError(
                    f"block {len(blocks) + 1} is not closed with {_BLOCK_END} before the "
                    "next block begins; end every block with that line"
                )
            search = []
        elif search is None:
            continue
        elif replace is None:
            if marker == _DIVIDER:
                replace = []
            else:
                search.append(line)
        elif marker == _BLOCK_END:
            blocks.append(Block("".join(search), "".join(replace)))
            search = replace = None
        else:
            replace.append(line)
    if search is not None:
        raise PatchError(
            f"block {len(blocks) + 1} is not closed with {_BLOCK_END}; "
            "end every block with that line"
        )
    return blocks


def _places(script: str, search: str) -> tuple[int, bool]:
    """Where ``search`` first occurs in ``script`` (-1 for nowhere), and whether it occurs again.

    Overlapping occurrences count: "aa" twice in "aaa" is two places the block
    could mean, and ``str.count`` would report one. A second place is all it
    takes to refuse the block, so the search stops there.
    """
    first = script.find(search)
    return first, first != -1 and script.find(search, first + 1) != -1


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
