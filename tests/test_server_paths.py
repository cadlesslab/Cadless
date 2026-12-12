import time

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
        ("cannot open file:///srv/data/v0/model.step", "cannot open model.step"),
        ("cannot open file://host/srv/data/v0/model.step", "cannot open model.step"),
        ("denied: /srv/My Data/x.stl", "denied: x.stl"),
        ("bad /srv/data/a,b/c.step", "bad c.step"),
        ("(/srv/data/x (copy)/f.step)", "(f.step)"),
        ("[/srv/data/x]y/f.step]", "[f.step]"),
        (r"denied: '/srv/it\'s/x.step'", "denied: 'x.step'"),
        (r'denied: "/srv/say \"hi\"/x.step"', 'denied: "x.step"'),
        ("/srv/a/x.stl and /srv/b/y.stl", "x.stl and y.stl"),
        ("copied /srv/a/x.stl to ./out/y.stl", "copied x.stl to ./out/y.stl"),
        ("/data/x.stl, /data/y.stl", "x.stl, y.stl"),
        ("readfailed/srv/data/x.step", "readfailed x.step"),
        ("a box 10/20/30 mm, w/h/d", "a box 10/20/30 mm, w/h/d"),
        ("see https://example.com/home/a/b", "see https://example.com/home/a/b"),
        ("from http://x/srv/a to /srv/b/c", "from http://x/srv/a to c"),
        ("in a/b, and/or 1/2", "in a/b, and/or 1/2"),
        ("export_dir=/srv/data/x", "export_dir=x"),
        (
            "write failed on /data/x.step: Input/output error",
            "write failed on x.step: Input/output error",
        ),
        ("fillet radius r/2/3 too large", "fillet radius r/2/3 too large"),
        ("see http://localhost:11434/api/chat", "see http://localhost:11434/api/chat"),
        ("rejected sk-abcdefghij/x", "rejected sk-abcdefghij/x"),
        (
            "for 'http://w:8001/files?path=/srv/data/x.step'",
            "for 'http://w:8001/files?path=x.step'",
        ),
        ("http://w/a,/srv/data/y.step", "http://w/a,y.step"),
        ("http://w/a#/srv/data/y.step", "http://w/a#y.step"),
        ("readfailed/Users/me/data/x.step", "readfailed x.step"),
        ("cannot load catalog/data/house.json", "cannot load catalog/data/house.json"),
        ("see ../srv/data/x.step", "see ../srv/data/x.step"),
        ("cannot open FILE:///srv/data/v0/model.step", "cannot open model.step"),
        ("denied: /srv/My\u00a0Data/v0/x.stl", "denied: x.stl"),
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
        "a file url",
        "a file url naming a host",
        "a space in a directory, unquoted",
        "a comma in a directory",
        "brackets in a directory",
        "a square bracket in a directory",
        "an escaped quote in a quoted path",
        "an escaped double quote in a double-quoted path",
        "two paths in a sentence",
        "a path then a relative one",
        "a list with spaces",
        "a word glued to the front",
        "numbers and letters between slashes",
        "a url naming a top directory",
        "a url, then a path",
        "relative, of two parts",
        "after an equals sign",
        "a path a failure is said of",
        "a radius by its fractions",
        "a url with a port",
        "a key, by the cut alone",
        "a path in a url's query",
        "a path after a url and a comma",
        "a path in a url's fragment",
        "a word glued to a macos home",
        "a relative path through a top directory's name",
        "a relative path up into a top directory's name",
        "a file url in capitals",
        "a non-breaking space in a directory",
    ],
)
def test_what_is_cut_and_what_is_kept(said, told):
    assert no_paths(said) == told
    assert no_paths(told) == told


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


def test_a_provider_s_echo_of_the_key_it_was_given_is_not_told():
    said = (
        "AuthenticationError: Error code: 401 - {'error': {'message': 'Incorrect API key "
        "provided: sk-proj-***************************************abcd. You can find your "
        "API key at https://platform.openai.com/account/api-keys.'}}"
    )

    once = told(said)

    assert "abcd" not in once and "sk-proj" not in once, once
    assert "Incorrect API key provided" in once
    assert told(once) == once


def test_a_key_across_where_a_long_text_is_shortened_is_named_whole():
    once = told("x" * 3990 + " sk-" + "Z" * 40 + " " + "y" * 100)

    assert "ZZZ" not in once, once[-20:]
    assert len(once) <= TOLD_MOST and told(once) == once


def test_a_key_before_a_slash_is_told_the_same_again():
    once = told("rejected sk-abcdefghijklmnopqrstuvwxyz/x")

    assert "abcdefghij" not in once and told(once) == once


@pytest.mark.parametrize(
    "said",
    ["denied ****/srv/data/home", "x" * 3985 + " ****/srv/a/homesrvsk " + "y" * 100],
    ids=["a path cut beside stars", "a word the bound leaves beside stars"],
)
def test_what_a_cut_leaves_reading_as_a_key_is_told_the_same_again(said):
    once = told(said)

    assert told(once) == once


@pytest.mark.parametrize(
    "said",
    [
        "a task-asking-for-xai-experiments",
        "the ASIA-pacific-region-map",
        "the bearer authentication failed",
        "Bearer assembly",
        "AKIA" + "Q" * 17,
        "the region ASIA_PACIFIC_SOUTHEAST",
        "a risk-assessment-for-every-part",
        "requires sk-learn-compatible input",
    ],
    ids=[
        "xai in a word",
        "asia in a word",
        "bearer in prose",
        "bearer and a word",
        "aws too long",
        "asia as a region",
        "sk inside a word",
        "sk opening a short word",
    ],
)
def test_a_word_shaped_like_a_key_s_prefix_is_told_as_said(said):
    assert told(said) == said


@pytest.mark.parametrize(
    "said",
    [("****ab " * 600)[:TOLD_MOST], ("http://a:b@h " * 320)[:TOLD_MOST]],
    ids=["short starred ends", "short url passwords"],
)
def test_naming_the_keys_in_a_text_never_tells_more_of_it_than_the_bound(said):
    once = told(said)

    assert len(once) <= TOLD_MOST and told(once) == once


def test_a_key_named_whole_is_not_told():
    once = told("rejected sk-ant-api03-" + "Q" * 40 + " for this account")

    assert (
        "QQQQ" not in once and once.startswith("rejected ") and once.endswith(" for this account")
    )


@pytest.mark.parametrize(
    "said",
    [
        "a!" * 4000,
        "a&" * 4000,
        "/" + "\\a" * 4000,
        '"/' + "\\a" * 4000,
        "a." * 4000,
        "x/tmp" * 1600,
        "sk" * 4000,
        "'/" + "\\'/" * 2600,
        '"/' + '\\"/' * 2600,
    ],
    ids=[
        "bangs",
        "ampersands",
        "escapes",
        "quoted escapes",
        "dots",
        "glued roots",
        "keys",
        "escaped quotes and slashes",
        "escaped double quotes and slashes",
    ],
)
def test_a_text_built_to_be_slow_to_cut_costs_what_any_does(said):
    """A failure's words are as the build that raised it chose them."""
    spent = time.thread_time()
    told(said)

    assert time.thread_time() - spent < 0.1


@pytest.mark.parametrize(
    "key",
    [
        "gsk_" + "Q" * 40,
        "xai-" + "Q" * 40,
        "AIza" + "Q" * 35,
        "AKIA" + "Q" * 16,
        "ASIA" + "Q" * 16,
        "ABSK" + "Q" * 60,
        "Bearer " + "Q" * 30,
        "x_sk-" + "Q" * 30,
        "****QQQQ",
        "http://user:" + "Q" * 8 + "@proxy:3128",
        "redis://:" + "Q" * 8 + "@cache:6379/0",
    ],
    ids=[
        "groq",
        "xai",
        "google",
        "aws",
        "aws, for a session",
        "bedrock",
        "bearer",
        "glued to a word",
        "starred, no prefix",
        "a url's password",
        "a url's password with no user",
    ],
)
def test_a_key_of_any_provider_s_shape_is_not_told(key):
    once = told(f"refused: {key} is invalid")

    assert "QQQQ" not in once and once.startswith("refused: ") and once.endswith(" is invalid")
    assert told(once) == once
