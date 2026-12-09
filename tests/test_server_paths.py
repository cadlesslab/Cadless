import pytest

from cadless.server_paths import TOLD_MOST, no_paths, told


@pytest.mark.parametrize(
    ("said", "told"),
    [
        ("Error:/data/v0/x.stl", "Error:x.stl"),
        ("see https://help.example/a/b", "see https://help.example/a/b"),
        ("/data/x.stl,/data/y.stl", "x.stl,y.stl"),
        ("(see /data/v0/)", "(see v0)"),
        ("see ~/x/y and ../c/d", "see ~/x/y and ../c/d"),
        ("denied: '/srv/My Data/x.stl'", "denied: 'x.stl'"),
        ("a / b, 1/2 of it", "a / b, 1/2 of it"),
        ("operand type(s) for /: 'NoneType'", "operand type(s) for /: 'NoneType'"),
        ("operand type(s) for //: 'str'", "operand type(s) for //: 'str'"),
        ("operand type(s) for /=: 'str'", "operand type(s) for /=: 'str'"),
        ("x // y", "x // y"),
        ("at //srv/stage/model.step", "at model.step"),
        ("in /$HOME/stage/model.step", "in model.step"),
        ("in /@scope/stage/model.step", "in model.step"),
        ("in /#tmp/stage/model.step", "in model.step"),
    ],
    ids=[
        "after a colon",
        "a url",
        "a list",
        "in brackets",
        "a relative path",
        "quoted, with a space",
        "no path",
        "division",
        "floor division",
        "division in place",
        "floor division between names",
        "two slashes",
        "a name that is not a word",
        "a name opening on an at sign",
        "a name opening on a hash",
    ],
)
def test_what_is_cut_and_what_is_kept(said, told):
    assert no_paths(said) == told


def test_a_long_text_is_told_by_its_opening_within_the_bound():
    said = "denied: '/srv/a/model.step' " + "x" * 10_000

    once = told(said)

    assert once.startswith("denied: 'model.step' x") and once.endswith(" …")
    assert len(once) <= TOLD_MOST
    assert told(once) == once
    plain = told("x" * 10_000)
    assert len(plain) == TOLD_MOST and told(plain) == plain
    named = told("x" * 3990 + " '/srv/a/" + "m" * 30 + ".step' " + "y" * 100)
    assert len(named) == TOLD_MOST and told(named) == named


def test_a_quoted_path_across_where_a_long_text_is_shortened_is_cut_whole():
    said = "x" * 3980 + " '/srv/My Data/art/model.step' " + "y" * 100

    once = told(said)

    assert "Data" not in once and "srv" not in once, once[3970:]
    assert len(once) <= TOLD_MOST


def test_what_is_told_of_a_long_text_is_chosen_before_paths_are_cut_from_it():
    """Chosen after, what the cut takes out of the opening is made up from past
    the bound, where a path is split."""
    said = (
        ("'/" + "d" * 60 + "/f' ") * 122 + "z" * 16 + " '/srv/My Data/art/model.step' " + "y" * 100
    )

    once = told(said)

    assert "Data" not in once and "srv" not in once, once[-60:]


def test_a_quoted_path_as_long_as_a_path_can_be_is_cut_whole_across_the_bound():
    said = "x" * 3990 + " '/srv/" + "d" * 3900 + " e/model.step' " + "y" * 100

    assert "dddd" not in told(said)


def test_a_long_traceback_is_told_by_its_end_from_a_line_of_its_own():
    said = 'File "/srv/' + "d" * TOLD_MOST + '/child.py", line 3\nOSError: gone'

    assert told(said, end=True) == "OSError: gone"
