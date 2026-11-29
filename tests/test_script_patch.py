"""Search-and-replace blocks: parsed from a reply, applied exactly or not at all."""

import time

import pytest

from cadless.script_patch import (
    Block,
    PatchError,
    apply_blocks,
    parse_blocks,
)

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
    assert apply_blocks(SCRIPT, blocks) == SCRIPT.replace(
        "\ndef top():\n    return Box(120, 60, 4)\n", ""
    )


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
    [(SCRIPT, "    return Box("), ("a = 1\na = 1\na = 1\n", "a = 1\na = 1\n")],
    ids=["twice", "overlapping-occurrences"],
)
def test_search_text_the_script_holds_more_than_once_fails(script, search):
    blocks = [Block(search, "z")]
    with pytest.raises(PatchError, match="block 1.*appears more than once"):
        apply_blocks(script, blocks)


def test_a_block_whose_search_an_earlier_block_made_ambiguous_fails():
    # Block 1 writes a second copy of the line block 2 quotes; which one it
    # meant is a guess, so it fails rather than editing either.
    blocks = [
        Block("    return Box(120, 60, 4)\n", "    return Box(4, 4, 70)\n"),
        Block("    return Box(4, 4, 70)\n", "    return Box(4, 4, 90)\n"),
    ]
    with pytest.raises(PatchError, match="block 2.*appears more than once"):
        apply_blocks(SCRIPT, blocks)


def test_a_block_with_no_search_text_fails():
    blocks = parse_blocks("<<<<<<< SEARCH\n=======\nprint('x')\n>>>>>>> REPLACE\n")
    with pytest.raises(PatchError, match="block 1 has no search text"):
        apply_blocks(SCRIPT, blocks)


def test_a_block_never_closed_fails_rather_than_applying_the_others():
    reply = _reply(("    return Box(4, 4, 70)\n", "    return Box(4, 4, 90)\n"))
    with pytest.raises(PatchError, match="block 2 is not closed"):
        parse_blocks(reply + "<<<<<<< SEARCH\n    return Box(120, 60, 4)\n=======\n")


def test_a_block_begun_inside_an_open_block_fails():
    reply = "<<<<<<< SEARCH\nx = 1\n=======\nx = 2\n" + _reply(("y = 1\n", "y = 2\n"))
    with pytest.raises(PatchError, match="block 1 is not closed.*before the next block"):
        parse_blocks(reply)


def test_the_markers_of_blocks_never_closed_are_refused_without_a_long_search():
    # A pattern matched across the whole reply backtracks over every later
    # marker of a block that never closes, so its time grows far faster than
    # the reply does.
    reply = "<<<<<<< SEARCH\n=======\n" * 800
    started = time.monotonic()
    with pytest.raises(PatchError, match="not closed"):
        parse_blocks(reply)
    assert time.monotonic() - started < 1.0


@pytest.mark.parametrize(
    "start",
    ["<<<<<<< SEARCH  # the legs", "<<<<<<<SEARCH", "<<<<<<< search"],
    ids=["annotated", "no-space", "lower-case"],
)
def test_a_line_that_begins_like_a_marker_and_is_not_one_fails(start):
    # Passed over, the blocks around it would apply and hand back part of the
    # edit as all of it -- or, with none left, the reply's patch text as code.
    good = _reply(("    return Box(4, 4, 70)\n", "    return Box(4, 4, 90)\n"))
    reply = (
        good
        + f"{start}\n    return Box(120, 60, 4)\n=======\n    return Box(140, 60, 4)\n>>>>>>> REPLACE\n"
    )
    with pytest.raises(PatchError, match="is not a marker"):
        parse_blocks(reply)


def test_an_end_with_no_start_fails():
    reply = _reply(("    return Box(4, 4, 70)\n", "    return Box(4, 4, 90)\n"))
    reply += "    return Box(120, 60, 4)\n=======\n    return Box(140, 60, 4)\n>>>>>>> REPLACE\n"
    with pytest.raises(PatchError, match="block 2 reaches .* with no"):
        parse_blocks(reply)


def test_an_end_before_the_divider_fails():
    with pytest.raises(PatchError, match="block 1 reaches .* before its"):
        parse_blocks("<<<<<<< SEARCH\nx = 1\n>>>>>>> REPLACE\n")


def test_a_block_indented_as_a_whole_with_trailing_spaces_still_applies():
    reply = (
        "  <<<<<<< SEARCH \n    return Box(4, 4, 70)\n  ======= \n"
        "    return Box(4, 4, 90)\n  >>>>>>> REPLACE\t\n"
    )
    assert apply_blocks(SCRIPT, parse_blocks(reply)) == SCRIPT.replace("70)", "90)")


_DOCUMENTED = 'def leg():\n    """Leg\n    =======\n    """\n    return Box(4, 4, 70)\n'


def test_an_indented_divider_line_the_search_quotes_is_the_script_s():
    # A docstring's underline reads exactly as the divider does; indented
    # otherwise than the block's start, it is a line of the script.
    search = '    """Leg\n    =======\n    """\n    return Box(4, 4, 70)\n'
    reply = _reply((search, search.replace("70)", "90)")))
    assert apply_blocks(_DOCUMENTED, parse_blocks(reply)) == _DOCUMENTED.replace("70)", "90)")


def test_a_second_divider_at_the_block_s_indentation_fails():
    reply = "<<<<<<< SEARCH\nTitle\n=======\nx = 1\n=======\nx = 2\n>>>>>>> REPLACE\n"
    with pytest.raises(PatchError, match="second ======="):
        parse_blocks(reply)


def test_an_end_indented_otherwise_than_its_start_fails():
    reply = "<<<<<<< SEARCH\nx = 1\n=======\nx = 2\n    >>>>>>> REPLACE\n"
    with pytest.raises(PatchError, match="indented otherwise"):
        parse_blocks(reply)


@pytest.mark.parametrize(
    ("start", "end"),
    [
        ("<<<<<< SEARCH", ">>>>>> REPLACE"),
        ("<<< SEARCH", ">>> REPLACE"),
    ],
    ids=["six-brackets", "three-brackets"],
)
def test_a_block_written_with_other_brackets_or_case_fails(start, end):
    # Passed over, the exact block before it would apply alone.
    good = _reply(("    return Box(4, 4, 70)\n", "    return Box(4, 4, 90)\n"))
    reply = (
        good + f"{start}\n    return Box(120, 60, 4)\n=======\n    return Box(140, 60, 4)\n{end}\n"
    )
    with pytest.raises(PatchError, match="is not a marker"):
        parse_blocks(reply)


def test_a_doctest_line_in_a_whole_script_is_not_a_marker():
    assert (
        parse_blocks('"""\n>>> search(part)\n>>> replace_leg()\n"""\nresult = Box(1, 1, 1)\n') == []
    )


def test_a_reply_with_windows_line_ends_still_applies():
    reply = _reply(("    return Box(4, 4, 70)\n", "    return Box(4, 4, 90)\n")).replace(
        "\n", "\r\n"
    )
    assert apply_blocks(SCRIPT, parse_blocks(reply)) == SCRIPT.replace("70)", "90)")


def test_search_text_must_start_a_line():
    blocks = [Block("a = 1\n", "a = 2\n")]
    with pytest.raises(PatchError, match="block 1.*does not appear"):
        apply_blocks("data = 1\n", blocks)


def test_a_divider_outside_the_blocks_of_a_reply_that_has_them_fails():
    # The model dropped both markers of a block: applying the rest would hand
    # back part of the edit as all of it.
    good = _reply(("    return Box(4, 4, 70)\n", "    return Box(4, 4, 90)\n"))
    reply = good + "    return Box(120, 60, 4)\n=======\n    return Box(140, 60, 4)\n"
    with pytest.raises(PatchError, match="line after block 1 belongs to no block"):
        parse_blocks(reply)


def test_a_divider_indented_otherwise_than_its_start_is_named_as_such():
    reply = "<<<<<<< SEARCH\nx = 1\n    =======\nx = 2\n>>>>>>> REPLACE\n"
    with pytest.raises(PatchError, match="======= line is indented otherwise"):
        parse_blocks(reply)


def test_a_divider_in_a_reply_with_no_block_is_left_alone():
    assert parse_blocks('"""Legs\n=======\n"""\nresult = Box(1, 1, 1)\n') == []


def test_a_line_that_is_not_a_marker_is_quoted_only_in_part():
    with pytest.raises(PatchError) as raised:
        parse_blocks("<<<<<<< SEARCH " + "x" * 10_000 + "\n")
    assert len(str(raised.value)) < 300


def test_a_search_the_script_holds_mid_line_many_times_is_placed_without_a_long_search():
    # Stepping from one mid-line hit to the next repeats the whole search once
    # per hit, so its time grows with the product of the two lengths.
    started = time.perf_counter()
    patched = apply_blocks("a" * 160_000, [Block("a" * 80_000, "b")])
    assert time.perf_counter() - started < 1.0
    assert patched == "b" + "a" * 80_000 + "\n"
