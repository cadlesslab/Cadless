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

import re
from dataclasses import dataclass

BLOCK_START = "<<<<<<< SEARCH"

_BLOCK = re.compile(
    r"^<<<<<<< SEARCH[ \t]*\n(.*?)^=======[ \t]*\n(.*?)^>>>>>>> REPLACE[ \t]*$",
    re.MULTILINE | re.DOTALL,
)


@dataclass(frozen=True)
class Block:
    """One change: the exact lines to find, and what replaces them."""

    search: str
    replace: str


class PatchError(ValueError):
    """The blocks cannot be applied; the message is worded for the model."""


def parse_blocks(text: str) -> list[Block]:
    """Every block in ``text``, in the order written; empty when it holds none."""
    return [Block(m.group(1), m.group(2)) for m in _BLOCK.finditer(text)]


def _occurrences(script: str, search: str) -> list[int]:
    # Overlapping occurrences count: "aa" twice in "aaa" is two places the
    # block could mean, and ``str.count`` would report one.
    found, at = [], script.find(search)
    while at != -1:
        found.append(at)
        at = script.find(search, at + 1)
    return found


def apply_blocks(script: str, blocks: list[Block]) -> str:
    """``script`` with every block applied, or :class:`PatchError` naming the first fault.

    A script that does not end on a newline is matched as though it did, so a
    block quoting its last line, newline and all, still finds it.
    """
    current = script if script.endswith("\n") else script + "\n"
    for n, block in enumerate(blocks, 1):
        if not block.search.strip():
            raise PatchError(f"block {n} has no search text; quote the lines it replaces")
        found = _occurrences(current, block.search)
        if not found:
            raise PatchError(
                f"block {n}'s search text does not appear in the script as the blocks "
                "before it left it; copy the lines to replace exactly as they are, "
                "indentation included"
            )
        if len(found) > 1:
            raise PatchError(
                f"block {n}'s search text appears {len(found)} times in the script; "
                "include enough surrounding lines for it to appear once"
            )
        at = found[0]
        current = current[:at] + block.replace + current[at + len(block.search) :]
    return current
