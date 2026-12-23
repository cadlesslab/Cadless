import logging
import time
import types
from collections.abc import Mapping

import pytest

from cadless import server_paths
from cadless.server_paths import TOLD_MOST, no_paths, told, told_logged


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
        (
            "could not read /srv/data/x.stl (Input/output error)",
            "could not read x.stl (Input/output error)",
        ),
        ("[/srv/data/x]y/f.step]", "[f.step]"),
        ("denied: /srv/Notes (draft/secret/f.stl", "denied: f.stl"),
        ("denied: /srv/Projects (old/new versions)/b.stl", "denied: b.stl"),
        ("denied: /srv/Notes [draft/secret/f.stl", "denied: f.stl"),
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
        "an error in brackets after a path",
        "a square bracket in a directory",
        "a bracket opened in a directory and never closed",
        "a bracket holding a slash and a space in a directory",
        "a square bracket opened in a directory and never closed",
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
        "running xai-experiments...v2 now",
        "loading hf_datasets...done",
        "requires sk-learn\u2026or numpy",
        "a duplicate key=abcdefgh in the table",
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
        "xai in a word, with dots",
        "hf in a word, with dots",
        "sk in a word, with an ellipsis",
        "a key named outside a url",
    ],
)
def test_a_word_shaped_like_a_key_s_prefix_is_told_as_said(said):
    assert told(said) == said


@pytest.mark.parametrize(
    "said",
    [
        ("****ab " * 600)[:TOLD_MOST],
        ("http://a:b@h " * 320)[:TOLD_MOST],
        ("sk-\u2026ab " * 700)[:TOLD_MOST],
    ],
    ids=["short starred ends", "short url passwords", "short masks"],
)
def test_naming_the_keys_in_a_text_never_tells_more_of_it_than_the_bound(said):
    once = told(said)

    assert len(once) <= TOLD_MOST and told(once) == once


def test_a_key_named_whole_is_not_told():
    once = told("rejected sk-ant-api03-" + "Q" * 40 + " for this account")

    assert (
        "QQQQ" not in once and once.startswith("rejected ") and once.endswith(" for this account")
    )


#: What cutting one of the texts below may cost in this thread's processor time.
#: Each is some thousands of characters: a cut that reads it once stays far under
#: this on a busy machine, and one that went back over the text for each
#: character it reads takes seconds. The cost is the least of three cuts, so
#: a moment the machine spends elsewhere is not counted against it.
_MOST_CUT_SECS = 0.5


def _cut_cost(said: str) -> float:
    costs = []
    for _ in range(3):
        spent = time.thread_time()
        told(said)
        costs.append(time.thread_time() - spent)
    return min(costs)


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
    assert _cut_cost(said) < _MOST_CUT_SECS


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


@pytest.mark.parametrize(
    "name",
    [
        "AWS_SECRET_ACCESS_KEY",
        "HF_TOKEN",
        "AZURE_OPENAI_API_KEY",
        "PGPASSWORD",
        "APP_SECRET_FILE",
        "my_api_key",
    ],
)
def test_a_key_the_server_holds_is_not_told_whatever_its_shape(monkeypatch, name):
    # An AWS secret key holds slashes, and an Azure key is hex: no shape names
    # either.
    held = "wJalrXUtnFEMI/K7MDENG/bPxRfiCYzz0123abcdef"
    monkeypatch.setenv(name, held)

    once = told(f"refused: {held} for this account")

    assert once == "refused: [a key] for this account"
    assert told(once) == once


def test_a_key_the_server_holds_is_named_before_a_path_in_it_is_cut(monkeypatch):
    # Cut first, this one would leave its two ends told either side of a space.
    held = "Ab12Cd34/tmp/Ef56/Gh78Ij90"
    monkeypatch.setenv("A_PROVIDER_TOKEN", held)

    assert told(f"refused: {held}") == "refused: [a key]"


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("CADLESS_AGENT_TOKEN_BUDGET", "16000000"),
        ("CADLESS_EDIT_MAX_TOKENS", "a-setting"),
        ("SHORT_KEY", "abc1234"),
    ],
    ids=["all digits", "not named as a credential", "as long as what names it"],
)
def test_a_value_the_environment_holds_that_is_no_key_is_told_as_said(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    said = f"a box of {value} parts"

    assert told(said) == said


def test_a_held_key_across_where_a_long_text_is_shortened_is_named_whole(monkeypatch):
    held = "Q1" * 30
    monkeypatch.setenv("A_PROVIDER_TOKEN", held)

    once = told("x" * 3980 + " " + held + " " + "y" * 100)

    assert "Q1Q1" not in once, once[-30:]
    assert len(once) <= TOLD_MOST and told(once) == once


@pytest.mark.parametrize(
    "key",
    [
        "hf_" + "Q" * 34,
        "r8_" + "Q" * 37,
        "sk-proj-...QQQQ",
        "sk-proj-****QQQQ",
        "sk-ant-api03-…QQQQ",
        "gsk_...QQQQ",
        "sk-proj-\u2022\u2022\u2022\u2022QQQQ",
        "sk-proj-....QQQQ",
        "hf_...QQQQ",
    ],
    ids=[
        "hugging face",
        "replicate",
        "dotted mask",
        "short starred",
        "ellipsis mask",
        "groq mask",
        "bullet mask",
        "four dots",
        "hugging face mask",
    ],
)
def test_a_key_of_a_further_shape_or_masked_is_not_told(key):
    once = told(f"refused: {key} is invalid")

    assert once == "refused: [a key] is invalid", once
    assert told(once) == once


@pytest.mark.parametrize(
    ("said", "told_as"),
    [
        (
            "GET https://api.example/v1/chat?key=QQQQQQQQQQQQ&model=x failed",
            "GET https://api.example/v1/chat?key=[a key]&model=x failed",
        ),
        (
            "for 'https://api.example/v1?model=x&api_key=QQQQQQQQQQQQ'",
            "for 'https://api.example/v1?model=x&api_key=[a key]'",
        ),
        (
            "https://b.s3.amazonaws.com/x?X-Amz-Credential=QQQQQQQQ%2Fy&X-Amz-Signature=QQQQQQQQQQ",
            "https://b.s3.amazonaws.com/x?X-Amz-Credential=[a key]&X-Amz-Signature=[a key]",
        ),
        (
            "see https://h/a?page=1234567&sort=ascending",
            "see https://h/a?page=1234567&sort=ascending",
        ),
        ("see https://h/a?key=abcdef", "see https://h/a?key=abcdef"),
        ("see https://h/a?key=QQQQQQQ", "see https://h/a?key=[a key]"),
        ("(see https://h/a?key=QQQQQQQQ)", "(see https://h/a?key=[a key])"),
        ("at https://h/a;token=QQQQQQQQ", "at https://h/a;token=[a key]"),
        ("at https://h/a?key=AIzaQQQQ: 400.", "at https://h/a?key=[a key]: 400."),
        ("at https://h/a?password=abcdefgh)ij now", "at https://h/a?password=[a key] now"),
        ("at https://h/a?x=1&amp;access_key=QQQQQQQQ", "at https://h/a?x=1&amp;access_key=[a key]"),
        (
            "back to https://cb/#access_token=QQQQQQQQ&token_type=bearer",
            "back to https://cb/#access_token=[a key]&token_type=bearer",
        ),
    ],
    ids=[
        "a key",
        "an api key",
        "a presigned url",
        "no key named",
        "too short to be one",
        "as short as one can be",
        "in brackets",
        "after a semicolon",
        "before a colon",
        "with a bracket inside it",
        "after an escaped ampersand",
        "in a fragment",
    ],
)
def test_a_key_in_a_url_s_query_is_not_told(said, told_as):
    once = told(said)

    assert once == told_as
    assert told(once) == once


@pytest.mark.parametrize(
    ("said", "told_as"),
    [
        ("cannot read %2Fsrv%2Fdata%2Fx.step", "cannot read x.step"),
        (
            "for 'http://w:8001/files?path=%2fsrv%2fdata%2fx.step'",
            "for 'http://w:8001/files?path=x.step'",
        ),
        ("at http://w:8001/files/%2Fsrv%2Fdata%2Fx.step", "at http://w:8001/files/x.step"),
        ("a size of 50%2F100 parts", "a size of 50%2F100 parts"),
        ("at %2F%2Fsrv%2Fstage%2Fmodel.step", "at model.step"),
        ("for ?path=/srv%2Fdata%2Fx.step", "for ?path=x.step"),
        ("state=path%3D%2Fsrv%2Fdata%2Fx.step", "state=path%3Dx.step"),
        ("a stray %2F%2F here", "a stray %2F%2F here"),
        (
            "redirect_uri=https%3A%2F%2Fapp.example.com%2Fcallback",
            "redirect_uri=https%3A%2F%2Fapp.example.com%2Fcallback",
        ),
    ],
    ids=[
        "encoded",
        "encoded, in lower case, in a query",
        "encoded, in a url's path",
        "no path",
        "two escaped slashes",
        "escaped after a plain slash",
        "escaped inside an escaped query",
        "escaped slashes with no name",
        "an escaped url",
    ],
)
def test_a_path_written_percent_encoded_is_cut(said, told_as):
    once = told(said)

    assert once == told_as
    assert told(once) == once


@pytest.mark.parametrize(
    "said",
    [
        "%2Fa" * 3000,
        "?key=" * 1000,
        "sk-..." * 1000,
        "%2F%2" * 2000,
        "&x-amz-signature" * 300,
        "hf_-" * 2024,
        "hf_" * 3000,
        "r8_" * 3000,
        "gsk_" * 2500,
        "xai-" * 2500,
        ";token=" * 1000,
        "%2F" * 2700,
        "%41%2F" * 1400,
    ],
    ids=[
        "encoded slashes",
        "query keys",
        "masks",
        "broken escapes",
        "signature names",
        "prefixes and hyphens",
        "hugging face prefixes",
        "replicate prefixes",
        "groq prefixes",
        "xai prefixes",
        "semicolon keys",
        "escaped slashes alone",
        "escapes after escapes",
    ],
)
def test_a_text_built_to_be_slow_to_cut_by_the_further_shapes_costs_what_any_does(said):
    assert _cut_cost(said) < _MOST_CUT_SECS


def test_the_longest_key_held_is_named_whole_where_another_is_part_of_it(monkeypatch):
    monkeypatch.setenv("A_TOKEN", "abcdefgh12345678")
    monkeypatch.setenv("B_TOKEN", "abcdefgh")

    assert told("refused abcdefgh12345678 now") == "refused [a key] now"


def test_a_held_key_as_short_as_one_can_be_named_is_named(monkeypatch):
    monkeypatch.setenv("SOME_KEY", "abc12345")

    assert told("refused abc12345 now") == "refused [a key] now"


def test_a_held_key_over_lines_told_whole_is_named_once(monkeypatch):
    monkeypatch.setenv("A_PEM_SECRET", "\nfirst-line-Aa11\nsecond-line-Bb22Cc\n")

    assert told("refused first-line-Aa11\nsecond-line-Bb22Cc now") == "refused [a key] now"


def test_a_key_the_server_holds_is_named_before_a_shape_in_it(monkeypatch):
    held = "Zz9/sk-" + "Q" * 24 + "/Yy-end8"
    monkeypatch.setenv("A_PROVIDER_TOKEN", held)

    assert told(f"refused: {held} now") == "refused: [a key] now"


def test_a_held_key_where_a_long_text_is_shortened_is_named_whole_after_a_path(monkeypatch):
    # The path opens before the bound and, read before the key is named, ends at
    # the space in it.
    held = 'Zq7W m2Kp/9Xc4+Vb"\u00e9QOqJed'
    monkeypatch.setenv("X_TOKEN", held)

    once = told("x" * 3987 + " /srv/data/" + held + " tail " + "y" * 3000)

    assert "Zq7W" not in once and "9Xc4" not in once, once[-40:]
    assert len(once) <= TOLD_MOST and told(once) == once


def test_a_held_key_past_what_is_read_of_a_long_text_is_not_told_in_part(monkeypatch):
    held = "wJalrXUtnFEMIK7MDENGbPxRfiCYEXAMPLEKEY99"
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", held)

    # A path running from the opening to where reading stops, which the key spans.
    once = told(" " + "/a" * 4040 + "/" + held + " tail")

    assert "wJalr" not in once, once[-40:]


def test_keys_named_before_a_long_text_is_shortened_bring_no_cut_key_into_it(monkeypatch):
    # Named first, the held keys would make the text read so short that all of
    # it is kept, the password cut where reading stopped with it.
    held = "Tk9Lm3Qp7Rs1Vw5Xz2Bc8Df4Gh6Jk0Np2Qr4St6V"
    monkeypatch.setenv("SERVICE_TOKEN", held)
    opening = "refused " + (held + " ") * 130
    url = "redis://admin:Hunter2Hunter2Hunter2Pw@cache:6379"
    said = opening + "f" * (8073 - len(opening) - 1) + " " + url + " " + "y" * 100

    once = told(said)

    assert "Hunter2" not in once, once[-40:]
    assert len(once) <= TOLD_MOST and told(once) == once


def test_a_key_across_the_bound_is_not_logged_in_part_as_a_path(caplog):
    opening = " https://h/x?X-Amz-Security-Token="
    said = "x" * (3996 - len(opening)) + opening + "%2FIQoJQQQQQQQQ&a=1 at /srv/data/x.step"

    with caplog.at_level(logging.WARNING):
        told_logged(said, logging.getLogger("a.t"), "a")

    assert "%2FI" not in caplog.text


def test_a_url_s_password_across_the_bound_is_told_by_neither_the_text_nor_the_log(caplog):
    # Read as a password only with the "@" after it, which lies past the bound.
    said = "x" * 3970 + " /a/redis://u:Hunter2Hunter2Pw@h:1 at /srv/data/x.step " + "y" * 3000
    other = "x" * 3977 + " /srv/data/a redis://u:Pass,word1234XYZ@h:1 tail " + "y" * 3000

    with caplog.at_level(logging.WARNING):
        told_logged(said, logging.getLogger("a.t"), "a")

    assert "Hunter2" not in caplog.text
    assert "word1234" not in told(other) and "Hunter2" not in told(said)


def test_a_held_key_longer_than_a_path_after_one_at_the_bound_is_named_whole(monkeypatch):
    held = "Zq7W " + "Kx9" * 3000
    monkeypatch.setenv("A_PROVIDER_TOKEN", held)

    once = told("x" * 3987 + " /srv/data/" + held + " tail")

    assert "Zq7W" not in once and "Kx9Kx9" not in once, once[-40:]


def test_a_held_key_past_what_is_read_for_the_log_is_not_logged_in_part(monkeypatch, caplog):
    held = "/Ab9" * 750
    monkeypatch.setenv("A_PROVIDER_TOKEN", held)

    with caplog.at_level(logging.WARNING):
        told_logged("x " + " ".join([held] * 3), logging.getLogger("a.t"), "a")

    assert "Ab9" not in caplog.text


def test_a_held_key_is_named_in_a_text_kept_by_its_end(monkeypatch):
    held = "Zq7Wm2Kp9Xc4Vb8Ty1Lr6Nd3"
    monkeypatch.setenv("HF_TOKEN", held)

    once = told("x" * 5000 + "\nTraceback:\n  refused " + held + "\n", end=True)

    assert held not in once and "refused [a key]" in once


@pytest.mark.parametrize(
    "written",
    [
        "Zq7W%20m2Kp%2F9Xc4%2BVb%22%C3%A9",
        "Zq7W+m2Kp%2F9Xc4%2BVb%22%C3%A9",
        'Zq7W m2Kp/9Xc4+Vb\\"\\u00e9',
        "second-line-Bb22Cc",
        "Zq7W%20m2Kp/9Xc4%2BVb%22%C3%A9",
        "Zq7W%20m2Kp%2f9Xc4%2bVb%22%c3%a9",
    ],
    ids=[
        "escaped for a url",
        "escaped for a form",
        "escaped for json",
        "one of its lines",
        "escaped for a url, its slashes kept",
        "escaped in lower case",
    ],
)
def test_a_held_key_written_escaped_or_line_by_line_is_not_told(monkeypatch, written):
    monkeypatch.setenv("A_PROVIDER_KEY", 'Zq7W m2Kp/9Xc4+Vb"\u00e9')
    monkeypatch.setenv("A_PEM_SECRET", "first-line-Aa11\nsecond-line-Bb22Cc")

    assert told(f"refused: {written} now") == "refused: [a key] now"


def test_a_held_key_longer_than_a_path_across_the_bound_is_named_whole(monkeypatch):
    held = "Q1" * 3000
    monkeypatch.setenv("A_PROVIDER_TOKEN", held)

    once = told("x" * 3989 + " " + held + " " + "y" * 100)

    assert "Q1" not in once, once[-30:]
    assert len(once) <= TOLD_MOST and told(once) == once


def test_a_variable_cleared_while_the_keys_are_read_is_passed_over(monkeypatch):
    class Clearing(Mapping):
        """An environment one of whose variables is cleared once it is listed."""

        def __iter__(self):
            return iter(["GONE_TOKEN", "HF_TOKEN"])

        def __len__(self):
            return 2

        def __getitem__(self, name):
            if name == "GONE_TOKEN":
                raise KeyError(name)
            return "Zq7Wm2Kp9Xc4Vb8Ty1Lr6Nd3"

    monkeypatch.setattr(server_paths, "os", types.SimpleNamespace(environ=Clearing()))

    assert told("refused Zq7Wm2Kp9Xc4Vb8Ty1Lr6Nd3") == "refused [a key]"


def test_a_held_key_across_the_bound_is_not_logged_as_a_path(monkeypatch, caplog):
    held = "Ab12Cd34/tmp/Ef56/Gh78Ij90"
    monkeypatch.setenv("A_PROVIDER_TOKEN", held)

    with caplog.at_level(logging.WARNING):
        # The bound falls in its last part, leaving "/tmp/Ef56/G" to read as a path.
        told_logged("x" * 3980 + " " + held + " at /srv/data/x.step", logging.getLogger("a.t"), "a")

    assert "Ef56" not in caplog.text


def test_a_key_in_a_query_is_not_logged_as_a_path(caplog):
    said = "for https://h/x?X-Amz-Security-Token=%2FIQoJQQQQQQQQ&a=1 at /srv/data/x.step"

    with caplog.at_level(logging.WARNING):
        told_logged(said, logging.getLogger("a.test"), "a build")

    assert "IQoJ" not in caplog.text and "/srv/data/x.step" in caplog.text
