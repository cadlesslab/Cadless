"""Search-and-replace blocks: parsed from a reply, applied exactly or not at all."""

import pytest

from cadless.script_patch import Block, PatchError, apply_blocks, parse_blocks

SCRIPT = (
    "from build123d import *\n"
    "\n"
    "def leg():\n"
    "    return Box(4, 4, 70)\n"
    "\n"
    "def top():\n"
    "    return Box(120, 60, 4)\n"
    "\n"
    "result = Compound(children=[leg(), top()])\n"
)


def _reply(*blocks: tuple[str, str]) -> str:
    body = "".join(
        f"<<<<<<< SEARCH\n{search}=======\n{replace}>>>>>>> REPLACE\n" for search, replace in blocks
    )
    return f"Lengthen the legs.\n\n{body}"


def test_one_block_replaces_exactly_its_lines():
    blocks = parse_blocks(_reply(("    return Box(4, 4, 70)\n", "    return Box(4, 4, 90)\n")))
    assert blocks == [Block("    return Box(4, 4, 70)\n", "    return Box(4, 4, 90)\n")]
    assert apply_blocks(SCRIPT, blocks) == SCRIPT.replace("70)", "90)")


def test_a_later_block_can_change_the_lines_an_earlier_block_wrote():
    # What a model that reconsiders halfway writes: the second block corrects
    # the first. In order, the result is the edit it settled on.
    blocks = parse_blocks(
        _reply(
            ("    return Box(4, 4, 70)\n", "    return Box(4, 4, 80)\n"),
            ("    return Box(4, 4, 80)\n", "    return Box(4, 4, 90)\n"),
        )
    )
    assert apply_blocks(SCRIPT, blocks) == SCRIPT.replace("70)", "90)")


def test_a_block_quoting_lines_an_earlier_block_replaced_fails():
    blocks = parse_blocks(
        _reply(
            ("    return Box(4, 4, 70)\n", "    return Box(4, 4, 80)\n"),
            ("def leg():\n    return Box(4, 4, 70)\n", "def leg():\n    return Box(4, 4, 90)\n"),
        )
    )
    with pytest.raises(PatchError, match="block 2.*does not appear"):
        apply_blocks(SCRIPT, blocks)


def test_independent_blocks_each_change_their_own_lines():
    blocks = parse_blocks(
        _reply(
            ("    return Box(120, 60, 4)\n", "    return Box(140, 60, 4)\n"),
            ("    return Box(4, 4, 70)\n", "    return Box(4, 4, 90)\n"),
        )
    )
    expected = SCRIPT.replace("70)", "90)").replace("120,", "140,")
    assert apply_blocks(SCRIPT, blocks) == expected


def test_an_empty_replacement_deletes_the_lines():
    blocks = parse_blocks(_reply(("\ndef top():\n    return Box(120, 60, 4)\n", "")))
    assert "def top" not in apply_blocks(SCRIPT, blocks)


def test_blocks_inside_a_fence_are_found():
    reply = "```\n" + _reply(("    return Box(4, 4, 70)\n", "    return Box(4, 4, 90)\n")) + "```\n"
    assert len(parse_blocks(reply)) == 1


def test_a_reply_with_no_blocks_parses_to_none():
    assert parse_blocks("```python\nresult = Box(1, 1, 1)\n```") == []


def test_a_script_without_a_final_newline_still_matches_its_last_line():
    blocks = parse_blocks(_reply(("result = Box(1, 1, 1)\n", "result = Box(2, 2, 2)\n")))
    assert apply_blocks("result = Box(1, 1, 1)", blocks) == "result = Box(2, 2, 2)\n"


def test_search_text_the_script_does_not_hold_fails_naming_the_block():
    blocks = parse_blocks(
        _reply(
            ("    return Box(4, 4, 70)\n", "    return Box(4, 4, 90)\n"),
            ("    return Box(4, 4, 71)\n", "    return Box(4, 4, 91)\n"),
        )
    )
    with pytest.raises(PatchError, match="block 2.*does not appear"):
        apply_blocks(SCRIPT, blocks)


@pytest.mark.parametrize(
    ("script", "search"),
    [(SCRIPT, "    return Box("), ("x = 'aaa'\n", "aa")],
    ids=["twice", "overlapping-occurrences"],
)
def test_search_text_the_script_holds_more_than_once_fails(script, search):
    blocks = [Block(search, "z")]
    with pytest.raises(PatchError, match="block 1.*appears 2 times"):
        apply_blocks(script, blocks)


def test_a_block_whose_search_an_earlier_block_made_ambiguous_fails():
    # Block 1 writes a second copy of the line block 2 quotes; which one it
    # meant is a guess, so it fails rather than editing either.
    blocks = [
        Block("    return Box(120, 60, 4)\n", "    return Box(4, 4, 70)\n"),
        Block("    return Box(4, 4, 70)\n", "    return Box(4, 4, 90)\n"),
    ]
    with pytest.raises(PatchError, match="block 2.*appears 2 times"):
        apply_blocks(SCRIPT, blocks)


def test_a_block_with_no_search_text_fails():
    blocks = parse_blocks("<<<<<<< SEARCH\n=======\nprint('x')\n>>>>>>> REPLACE\n")
    with pytest.raises(PatchError, match="block 1 has no search text"):
        apply_blocks(SCRIPT, blocks)
