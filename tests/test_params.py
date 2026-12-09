"""Structured parameter block tests: extraction + override splicing.

Pure string/AST manipulation — no build123d, no Bedrock.
"""

import asyncio

import pytest

from cadless.params import apply_param_overrides, extract_params, unrecordable
from cadless.store import Store

WITH_PARAMS = """\
from build123d import *

params = {"length": 40, "width": 20, "hole_dia": 6}
plate = Box(params["length"], params["width"], 8)
result = plate - Cylinder(radius=params["hole_dia"] / 2, height=8)
"""

NO_PARAMS = """\
from build123d import *

result = Box(10, 10, 10)
"""

MULTILINE_PARAMS = """\
from build123d import *

params = {
    "size": 20,
    "fillet": 2,
}
result = fillet(Box(params["size"], params["size"], params["size"]).edges(),
                radius=params["fillet"])
"""


# ---- extract_params -------------------------------------------------------


def test_extract_params_reads_literal_dict():
    assert extract_params(WITH_PARAMS) == {"length": 40, "width": 20, "hole_dia": 6}


def test_extract_params_absent_returns_empty():
    assert extract_params(NO_PARAMS) == {}


def test_extract_params_handles_multiline_literal():
    assert extract_params(MULTILINE_PARAMS) == {"size": 20, "fillet": 2}


def test_extract_params_ignores_non_literal_dict():
    # A params built from an expression is not a safe literal -> {}.
    code = "from build123d import *\nparams = dict(a=1)\nresult = Box(1, 1, 1)\n"
    assert extract_params(code) == {}


def test_extract_params_syntax_error_returns_empty():
    assert extract_params("def (:\n") == {}


# ---- apply_param_overrides ------------------------------------------------


def test_extract_params_reads_a_literal_that_cannot_be_built_as_no_params():
    # A set of lists is a literal by its shape and cannot be made: no block.
    assert extract_params("params = {'holes': {[1, 2]}}\nresult = 1\n") == {}


_LONG = 10**640
_PAST_ANY = 10**5000
_RECORDABLE = [
    {},
    {"w": 40, "h": 2.5, "name": "a", "on": True, "none": None, "big": _LONG - 1},
    {"holes": [1, 2], "pairs": ((1, 2), (3, 4)), "by": {"a": 1, 2: [3.0]}},
    {"by": {1.5: 1, None: 2, True: 3, _LONG - 1: 4}},
]
_UNRECORDABLE = [
    ({"holes": {1, 2}}, "entry 'holes' holds a set, which a version cannot record: write"),
    ({"tag": b"x"}, "'tag' holds bytes"),
    ({"z": 1j}, "'z' holds a complex number"),
    ({"e": ...}, "'e' holds an ellipsis"),
    ({"rows": [[1, {2}]]}, "'rows' holds a set"),
    ({"by": {"a": {1}}}, "'by' holds a set"),
    ({"t": (1, {2})}, "'t' holds a set"),
    ({"by": {(1, 2): 3}}, "'by' holds a key that is a tuple, which a version cannot record: key"),
    ({(1, 2): 3}, "keyed by a tuple"),
    ({"n": _PAST_ANY}, "'n' holds an integer of more than 640 digits"),
    ({"n": [-_PAST_ANY]}, "'n' holds an integer of more than 640 digits"),
    ({_PAST_ANY: 1}, "keyed by an integer of more than 640 digits"),
    ({-_PAST_ANY: 1}, "keyed by an integer of more than 640 digits"),
    ({"by": {_PAST_ANY: 1}}, "'by' holds a key that is an integer of more than 640 digits"),
    ({(_PAST_ANY, 1): 2}, "keyed by a tuple"),
]


@pytest.mark.parametrize(("params", "said"), _UNRECORDABLE)
def test_unrecordable_names_what_a_version_cannot_record(params, said):
    assert said in unrecordable(params)


@pytest.mark.parametrize("params", _RECORDABLE + [params for params, _ in _UNRECORDABLE])
def test_unrecordable_answers_as_a_version_s_record_does(params, tmp_path):
    """What it names is what a version cannot be recorded with."""

    async def record():
        store = Store(db_path=tmp_path / "db.sqlite")
        await store.init()
        project = await store.create_project("p")
        try:
            await store.add_version(project.id, "x", "result = 1\n", True, parameters=params)
        except (TypeError, ValueError):
            return False
        return True

    assert (unrecordable(params) is None) is asyncio.run(record())


@pytest.mark.parametrize("params", [{"n": _LONG}, {"n": [-_LONG]}, {"by": {_LONG: 1}}])
def test_unrecordable_refuses_an_integer_no_process_could_set_itself_to_read(params):
    """Recorded here, a version holding one would not be read back by a process
    whose limit on digits is set lower, and 640 is as low as one can be set."""
    assert "an integer of more than 640 digits" in unrecordable(params)


def test_apply_overrides_updates_value_and_preserves_rest():
    out = apply_param_overrides(WITH_PARAMS, {"hole_dia": 10})
    assert extract_params(out) == {"length": 40, "width": 20, "hole_dia": 10}
    # body is preserved verbatim
    assert 'plate = Box(params["length"], params["width"], 8)' in out
    # still parses
    compile(out, "<test>", "exec")


def test_apply_overrides_preserves_key_order():
    out = apply_param_overrides(WITH_PARAMS, {"length": 99})
    assert list(extract_params(out)) == ["length", "width", "hole_dia"]


def test_apply_overrides_multiline_block():
    out = apply_param_overrides(MULTILINE_PARAMS, {"size": 30})
    assert extract_params(out) == {"size": 30, "fillet": 2}
    assert 'radius=params["fillet"]' in out  # trailing body intact


def test_apply_overrides_unknown_param_raises():
    with pytest.raises(ValueError, match="unknown parameter"):
        apply_param_overrides(WITH_PARAMS, {"depth": 5})


def test_apply_overrides_non_literal_value_raises():
    with pytest.raises(ValueError, match="numbers, strings, or booleans"):
        apply_param_overrides(WITH_PARAMS, {"length": [1, 2, 3]})


def test_apply_overrides_no_params_block_raises():
    with pytest.raises(ValueError, match="no `params` block"):
        apply_param_overrides(NO_PARAMS, {"length": 5})


# str.splitlines ends a line at each of these; Python's tokenizer, which gives the
# literal its line number, ends a line at none of them.
NOT_LINE_ENDS = ["\x0b", "\x0c", "\x1c", "\x1d", "\x1e", "\x85", "\u2028", "\u2029"]


@pytest.mark.parametrize("char", NOT_LINE_ENDS)
@pytest.mark.parametrize(
    "above", ['"""A plate.{char}Sized by params."""\n', "# A plate.{char}Sized by params.\n"]
)
def test_apply_overrides_lands_in_the_literal_past_text_python_reads_as_one_line(
    char: str, above: str
):
    code = above.format(char=char) + 'params = {"w": 10}\nresult = params["w"]\n'
    out = apply_param_overrides(code, {"w": 20})
    assert out == code.replace('params = {"w": 10}', "params = {'w': 20}")


def test_apply_overrides_lands_in_the_literal_after_non_ascii_text_on_its_line():
    # The literal's column is counted in UTF-8 bytes; the text in characters.
    code = 'label = "caf\u00e9 \u20ac"; params = {"w": 10}\nresult = params["w"]\n'
    out = apply_param_overrides(code, {"w": 20})
    assert out == code.replace('params = {"w": 10}', "params = {'w': 20}")


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"])
def test_apply_overrides_counts_every_line_ending_python_counts(newline: str):
    code = newline.join(["x = 1", 'params = {"w": 10}', 'result = params["w"]', ""])
    out = apply_param_overrides(code, {"w": 20})
    assert out == code.replace('params = {"w": 10}', "params = {'w': 20}")


@pytest.mark.parametrize(
    "code",
    ["x = " + "-" * 6_000 + "1\n", "x = " + " + ".join(["1"] * 12_000) + "\n", "s = '\ud800'\n"],
    ids=["past-the-parser-s-stack", "past-the-recursion-limit", "a-lone-surrogate"],
)
def test_extract_params_reads_source_the_parser_cannot_read_as_no_params(code):
    """Read beside the gate, which refuses such source rather than raising."""
    assert extract_params(code) == {}


def test_an_override_a_version_cannot_record_is_refused():
    with pytest.raises(ValueError, match="more than 640 digits"):
        apply_param_overrides("params = {'w': 1}\nresult = 1\n", {"w": 10**640})


def test_a_refusal_shows_no_more_of_a_key_than_a_glance_takes():
    said = unrecordable({"k" * 100_000: {1}})

    assert len(said) < 300


def test_an_integer_too_long_is_told_how_to_write_it():
    said = unrecordable({"n": 10**640})

    assert said.endswith("write it in 640 digits or fewer, or as a string")
