"""Search-and-replace blocks: how an edit hands back only the lines it changed.

A reply carries one or more blocks of the form::

    <<<<<<< SEARCH
    lines copied from the script, exactly
    =======
    the lines that take their place
    >>>>>>> REPLACE

Applying them is all or nothing. Each search text must occur exactly once in
the script it was written against, no two may overlap, and every block is
placed by where its search text sits in that original -- never in a script an
earlier block already changed, where a search text could match lines another
block wrote. Anything less exact would turn a model's slip into a quiet edit of
the wrong lines, which is worse than asking again.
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
    base = script if script.endswith("\n") else script + "\n"
    spans: list[tuple[int, int, int, str]] = []
    for n, block in enumerate(blocks, 1):
        if not block.search.strip():
            raise PatchError(f"block {n} has no search text; quote the lines it replaces")
        found = _occurrences(base, block.search)
        if not found:
            raise PatchError(
                f"block {n}'s search text does not appear in the script; copy the "
                "lines to replace exactly as they are, indentation included"
            )
        if len(found) > 1:
            raise PatchError(
                f"block {n}'s search text appears {len(found)} times in the script; "
                "include enough surrounding lines for it to appear once"
            )
        spans.append((found[0], found[0] + len(block.search), n, block.replace))
    spans.sort()
    for (_, end, first, _), (start, _, second, _) in zip(spans, spans[1:], strict=False):
        if start < end:
            first, second = sorted((first, second))
            raise PatchError(
                f"blocks {first} and {second} change lines that overlap; merge them into one block"
            )
    out, pos = [], 0
    for start, end, _, replace in spans:
        out += [base[pos:start], replace]
        pos = end
    out.append(base[pos:])
    return "".join(out)
