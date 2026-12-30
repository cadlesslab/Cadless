"""The item key library: canonical forms and the keys built from them."""

from __future__ import annotations

import ast
import builtins
import enum
import gc
import hashlib
import itertools
import json
import math
import os
import platform
import random
import re
import shutil
import struct
import subprocess
import sys
import time
import warnings
import weakref
from collections.abc import Callable
from importlib import metadata
from pathlib import Path

import pytest

import cadless
from cadless import item_key as item_key_module
from cadless import params as params_module
from cadless.item_key import (
    DEFINITIONS_VERSION,
    HELPER_SOURCES,
    REQUIREMENTS_ENTRY,
    RUN_AND_BAKE_FILES,
    SHIPPED_FONTS,
    ItemKeyError,
    canonical_params,
    canonical_pose,
    canonical_recipe,
    helpers_called,
    is_toolchain,
    item_key,
    jcs,
    leaf_key,
    location_pose,
    part_key,
    read_recipe,
    requirements_digest,
    runtime_digest,
    toolchain_identity,
    typed_params,
)
from cadless.params import PARAMS_VARIABLE


def _double(bits: str) -> float:
    return struct.unpack(">d", bytes.fromhex(bits))[0]


@pytest.mark.parametrize(
    ("value", "text"),
    [(2.0, "2"), (4.5, "4.5"), (0.002, "0.002"), (1e-7, "1e-7"), (1e21, "1e+21"), (-1.0, "-1")],
)
def test_a_float_is_written_in_its_shortest_ecmascript_form(value: float, text: str) -> None:
    assert jcs(value) == text.encode()


def test_integers_are_written_as_integers_up_to_the_safe_limit() -> None:
    assert jcs(0) == b"0"
    assert jcs(-7) == b"-7"
    assert jcs(2**53 - 1) == b"9007199254740991"
    assert jcs(-(2**53 - 1)) == b"-9007199254740991"


@pytest.mark.parametrize(
    ("value", "text"),
    [
        (2**53, "9007199254740992"),
        (-(2**53), "-9007199254740992"),
        (2**60, "1152921504606847000"),
        (10**22, "1e+22"),
    ],
)
def test_an_integer_a_double_holds_exactly_is_written_as_that_double(value: int, text: str) -> None:
    # Written in the shortest form that reads back as the same double, as 2.0**60 is.
    assert jcs(value) == text.encode() == jcs(float(value))


@pytest.mark.parametrize(
    "value",
    [
        pytest.param(2**53 + 1, id="2^53+1"),
        pytest.param(-(2**53 + 1), id="-(2^53+1)"),
        pytest.param(10**30, id="10^30"),
        pytest.param(10**400, id="10^400"),
        pytest.param(-(10**5000), id="-(10^5000)"),
    ],
)
def test_an_integer_no_double_holds_exactly_is_refused(value: int) -> None:
    with pytest.raises(ItemKeyError, match="integer"):
        jcs(value)


class _Loud(float):
    def __repr__(self) -> str:
        return "loud"


class _Count(enum.IntEnum):
    TWO = 2


class _Shout(str):
    def __str__(self) -> str:
        return "SHOUT"

    def __iter__(self):  # lies about its characters too
        return iter("SHOUT")


def test_a_subclass_is_written_as_the_plain_value_it_stands_for() -> None:
    assert jcs([_Loud(1.5), _Count.TWO, _Shout("a")]) == b'[1.5,2,"a"]'


class _Twin(str):
    # Hashes apart from the plain string, so a dict holds both as keys.
    def __hash__(self) -> int:
        return 1


def test_two_keys_that_are_the_same_string_are_refused() -> None:
    with pytest.raises(ItemKeyError, match="twice"):
        jcs({"a": 1, _Twin("a"): 2})


def _nested(levels: int) -> object:
    value: object = 0
    for _ in range(levels):
        value = [value]
    return value


def test_a_value_nested_deeper_than_the_limit_is_refused() -> None:
    assert jcs(_nested(100)) == b"[" * 100 + b"0" + b"]" * 100
    with pytest.raises(ItemKeyError, match="nested"):
        jcs(_nested(101))


def test_a_container_that_holds_itself_is_refused() -> None:
    loop: list = []
    loop.append(loop)
    with pytest.raises(ItemKeyError, match="nested"):
        jcs(loop)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_numbers_are_refused(value: float) -> None:
    with pytest.raises(ItemKeyError, match="finite"):
        jcs(value)


def test_literals() -> None:
    assert jcs(True) == b"true"
    assert jcs(False) == b"false"
    assert jcs(None) == b"null"


def test_keys_are_sorted_by_utf16_code_units_as_in_rfc_8785() -> None:
    # The RFC's own example: by code units the emoji (a surrogate pair starting
    # 0xD83D) sorts before U+FB33, the opposite of code point order.
    value = {
        "\u20ac": "Euro Sign",
        "\r": "Carriage Return",
        "\ufb33": "Hebrew Letter Dalet With Dagesh",
        "1": "One",
        "\U0001f600": "Emoji: Grinning Face",
        "\u0080": "Control",
        "\u00f6": "Latin Small Letter O With Diaeresis",
    }
    order = ["\r", "1", "\u0080", "\u00f6", "\u20ac", "\U0001f600", "\ufb33"]
    expected = "{" + ",".join(f'"{_escaped(k)}":"{value[k]}"' for k in order) + "}"
    assert jcs(value) == expected.encode()


def _escaped(key: str) -> str:
    return "\\r" if key == "\r" else key


def test_strings_escape_only_what_json_requires() -> None:
    text = 'a"b\\c\b\f\n\r\t\x00\x1f\u00e9\u20ac/'
    assert jcs(text) == '"a\\"b\\\\c\\b\\f\\n\\r\\t\\u0000\\u001f\u00e9\u20ac/"'.encode()


def test_a_lone_surrogate_is_refused() -> None:
    with pytest.raises(ItemKeyError, match="surrogate"):
        jcs("\ud800")


def test_containers_are_written_without_whitespace() -> None:
    assert jcs({"b": [1, 2.5, "x"], "a": {"z": None, "y": True}}) == (
        b'{"a":{"y":true,"z":null},"b":[1,2.5,"x"]}'
    )
    assert jcs((1, 2)) == b"[1,2]"
    assert jcs({}) == b"{}"
    assert jcs([]) == b"[]"


def test_a_non_string_key_is_refused() -> None:
    with pytest.raises(ItemKeyError, match="key"):
        jcs({1: "one"})


@pytest.mark.parametrize("value", [b"bytes", {1, 2}, object(), 1j])
def test_an_unsupported_type_is_refused(value: object) -> None:
    with pytest.raises(ItemKeyError, match="cannot"):
        jcs(value)


# --- typed params -----------------------------------------------------------


def test_params_are_written_with_their_declared_types() -> None:
    assert canonical_params({"b": 2, "a": 1.5}, {"a": "float", "b": "int"}) == (
        b'{"a":{"type":"float","value":1.5},"b":{"type":"int","value":2}}'
    )


def test_the_declared_type_is_part_of_the_bytes() -> None:
    # JSON writes 4 and 4.0 alike, so the declaration is what tells them apart.
    assert canonical_params({"n": 4}, {"n": "int"}) != canonical_params({"n": 4}, {"n": "float"})


def test_an_undeclared_parameter_is_refused() -> None:
    with pytest.raises(ItemKeyError, match="no declared type"):
        canonical_params({"a": 1.0, "b": 2.0}, {"a": "float"})


def test_a_declared_parameter_without_a_value_is_refused() -> None:
    with pytest.raises(ItemKeyError, match="no value"):
        canonical_params({"a": 1.0}, {"a": "float", "b": "float"})


def test_an_unknown_type_is_refused() -> None:
    with pytest.raises(ItemKeyError, match="type"):
        canonical_params({"a": 1}, {"a": "number"})


def test_an_integral_float_is_accepted_for_an_int() -> None:
    assert canonical_params({"n": 2.0}, {"n": "int"}) == canonical_params({"n": 2}, {"n": "int"})


def test_a_non_integral_float_is_refused_for_an_int() -> None:
    with pytest.raises(ItemKeyError, match="integer"):
        canonical_params({"n": 2.5}, {"n": "int"})


def test_an_int_is_accepted_for_a_float() -> None:
    assert canonical_params({"d": 2}, {"d": "float"}) == canonical_params(
        {"d": 2.0}, {"d": "float"}
    )


def test_a_recipe_receives_each_value_as_its_declared_type() -> None:
    typed = typed_params(
        {"d": 2, "n": 3.0, "s": "x", "f": False},
        {"d": "float", "n": "int", "s": "str", "f": "bool"},
    )
    assert typed == {"d": 2.0, "n": 3, "s": "x", "f": False}
    assert type(typed["d"]) is float
    assert type(typed["n"]) is int


@pytest.mark.parametrize("declared", ["int", "float"])
def test_a_bool_is_never_a_number(declared: str) -> None:
    with pytest.raises(ItemKeyError, match="bool"):
        canonical_params({"n": True}, {"n": declared})


def test_a_number_is_never_a_bool() -> None:
    with pytest.raises(ItemKeyError, match="bool"):
        canonical_params({"flag": 1}, {"flag": "bool"})


def test_a_non_string_is_refused_for_a_str() -> None:
    with pytest.raises(ItemKeyError, match="str"):
        canonical_params({"label": 3}, {"label": "str"})


def test_a_non_finite_float_is_refused() -> None:
    with pytest.raises(ItemKeyError, match="finite"):
        canonical_params({"d": float("nan")}, {"d": "float"})


def test_a_negative_zero_param_runs_as_the_zero_its_key_holds() -> None:
    # Canonical JSON writes -0.0 as 0, and atan2(-0.0, -1) is not atan2(0.0, -1).
    typed = typed_params({"d": -0.0}, {"d": "float"})
    assert math.copysign(1.0, typed["d"]) == 1.0


def test_a_param_given_as_a_subclass_runs_as_a_plain_value() -> None:
    typed = typed_params(
        {"d": _Loud(1.5), "n": _Count.TWO, "s": _Shout("a")},
        {"d": "float", "n": "int", "s": "str"},
    )
    assert typed == {"d": 1.5, "n": 2, "s": "a"}
    assert [type(value) for value in typed.values()] == [float, int, str]


@pytest.mark.parametrize(("params", "types"), [(None, {}), ({}, None), ([("a", 1)], {"a": "int"})])
def test_params_and_types_must_be_mappings(params: object, types: object) -> None:
    with pytest.raises(ItemKeyError, match="mapping"):
        typed_params(params, types)


def test_an_int_too_large_for_a_float_is_refused_where_a_float_is_declared() -> None:
    with pytest.raises(ItemKeyError, match="too large"):
        typed_params({"d": 10**400}, {"d": "float"})


def test_an_int_no_double_holds_is_refused_as_a_param() -> None:
    with pytest.raises(ItemKeyError, match="integer"):
        canonical_params({"n": 10**400}, {"n": "int"})


@pytest.mark.parametrize(
    ("params", "types"),
    [
        pytest.param({"n": 2**53 + 1}, {"n": "int"}, id="int-no-double-holds"),
        pytest.param({"s": "\ud800"}, {"s": "str"}, id="lone-surrogate"),
        pytest.param({1: 2.0}, {1: "float"}, id="name-not-a-string"),
    ],
)
def test_typed_params_refuses_what_could_not_be_keyed(params: dict, types: dict) -> None:
    with pytest.raises(ItemKeyError):
        typed_params(params, types)


def test_strings_are_not_normalised() -> None:
    # Precomposed and decomposed forms of the same letter stay two inputs.
    nfc = canonical_params({"s": "\u00e9"}, {"s": "str"})
    nfd = canonical_params({"s": "e\u0301"}, {"s": "str"})
    assert nfc != nfd


# --- canonical pose ---------------------------------------------------------


def test_the_identity_pose() -> None:
    assert canonical_pose((0, 0, 0, 0, 0, 0, 1)) == (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)


def test_q_and_minus_q_give_one_pose() -> None:
    q = (10.0, -5.0, 2.5, 0.0, 0.6, 0.0, 0.8)
    minus_q = (10.0, -5.0, 2.5, -0.0, -0.6, -0.0, -0.8)
    assert canonical_pose(q) == canonical_pose(minus_q) == (10.0, -5.0, 2.5, 0.0, 0.6, 0.0, 0.8)


def test_no_number_of_a_flipped_pose_is_negative_zero() -> None:
    pose = canonical_pose((0.0, 0.0, 0.0, 0.0, -0.6, 0.0, -0.8))
    assert all(math.copysign(1.0, number) == 1.0 for number in pose if number == 0)


def test_with_qw_zero_the_first_non_zero_component_is_positive() -> None:
    assert canonical_pose((0, 0, 0, -1, 0, 0, 0)) == canonical_pose((0, 0, 0, 1, 0, 0, 0))
    assert canonical_pose((0, 0, 0, -1, 0, 0, 0))[3] == 1.0


def test_with_qw_and_qx_zero_the_sign_follows_qy() -> None:
    assert canonical_pose((0, 0, 0, 0, -1, 0, 0)) == (0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0)


def test_a_canonical_pose_is_its_own_canonical_form() -> None:
    # This one moved in its last digit when normalised a second time.
    pose = (77.102949, -103.319525, 476.255106, -0.570518, -0.419718, 0.193257, 0.678967)
    assert canonical_pose(pose) == pose


def test_canonicalising_twice_changes_nothing() -> None:
    rng = random.Random(7)
    for _ in range(5000):
        q = [rng.uniform(-1.0, 1.0) for _ in range(4)]
        length = math.sqrt(math.fsum(v * v for v in q))
        once = canonical_pose(
            [rng.uniform(-500.0, 500.0) for _ in range(3)] + [v / length for v in q]
        )
        flipped = once[:3] + tuple(-v for v in once[3:])
        assert canonical_pose(once) == once
        assert canonical_pose(flipped) == once


def test_the_sign_rule_reads_the_rounded_quaternion() -> None:
    # qw rounds to zero, so the sign follows qx whichever way qw leaned.
    leaning_negative = canonical_pose((0, 0, 0, 0.6, 0.8, 0.0, -4e-7))
    leaning_positive = canonical_pose((0, 0, 0, -0.6, -0.8, 0.0, 4e-7))
    assert leaning_negative == leaning_positive == (0.0, 0.0, 0.0, 0.6, 0.8, 0.0, 0.0)


def test_a_nearly_unit_quaternion_is_normalised() -> None:
    assert canonical_pose((0, 0, 0, 0, 0, 0, 1.0000005)) == (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)


def test_a_quaternion_off_unit_length_is_refused() -> None:
    with pytest.raises(ItemKeyError, match="unit"):
        canonical_pose((0, 0, 0, 0, 0, 0, 1.00001))


def test_every_number_is_rounded_to_one_millionth() -> None:
    assert canonical_pose((1.23456789, -2.0000004, 3.0, 0, 0, 0, 1))[:3] == (1.234568, -2.0, 3.0)


def test_negative_zero_is_written_as_zero() -> None:
    pose = canonical_pose((-0.0, -1e-9, 0.0, 0, 0, 0, 1))
    assert pose[:2] == (0.0, 0.0)
    assert math.copysign(1.0, pose[0]) == 1.0
    assert math.copysign(1.0, pose[1]) == 1.0


@pytest.mark.parametrize(
    "pose", [(0, 0, 0, 0, 0, 1), (0, 0, 0, 0, 0, 0, 1, 0), 5, None, "1234567", b"1234567"]
)
def test_a_pose_that_is_not_seven_numbers_is_refused(pose: object) -> None:
    with pytest.raises(ItemKeyError, match="seven"):
        canonical_pose(pose)


@pytest.mark.parametrize(
    "pose",
    [
        (float("nan"), 0, 0, 0, 0, 0, 1),
        (0, 0, 0, 0, 0, 0, float("inf")),
        (True, 0, 0, 0, 0, 0, 1),
        (10**400, 0, 0, 0, 0, 0, 1),
    ],
)
def test_a_pose_holding_a_non_number_is_refused(pose: tuple) -> None:
    with pytest.raises(ItemKeyError, match="finite|too large|int or float"):
        canonical_pose(pose)


# --- canonical recipe -------------------------------------------------------

PLATE = (
    '"""A plate with a hole."""\n'
    "from build123d import *\n"
    "\n"
    'params = {"width": 40, "height": 20.5, "label": "A"}  # mm\n'
    "\n"
    "\n"
    "def hole(d):\n"
    '    """One hole."""\n'
    "    return Cylinder(d / 2, 3)\n"
    "\n"
    "\n"
    'part = Box(params["width"], params["height"], 3) - hole(6)\n'
)


def test_the_canonical_recipe_text_is_exact() -> None:
    assert canonical_recipe(PLATE) == (
        b"from build123d import *\n"
        b"params = {'width': ..., 'height': ..., 'label': ...}\n"
        b"\n"
        b"def hole(d):\n"
        b"    return Cylinder(d / 2, 3)\n"
        b"part = Box(params['width'], params['height'], 3) - hole(6)"
    )


def test_comments_layout_and_docstrings_do_not_change_the_recipe_text() -> None:
    rewritten = (
        "from build123d import *  # every name\n"
        "params = {'width': 40,\n"
        "          'height': 20.5, 'label': 'A'}\n"
        "def hole(d):\n"
        "    return Cylinder(d/2, 3)  # radius, height\n"
        "part = (Box(params['width'], params['height'], 3)\n"
        "        - hole(6))\n"
    )
    assert canonical_recipe(rewritten) == canonical_recipe(PLATE)


def test_params_values_do_not_change_the_recipe_text() -> None:
    other = PLATE.replace(
        '"width": 40, "height": 20.5, "label": "A"', '"width": 9, "height": 7, "label": "B"'
    )
    assert canonical_recipe(other) == canonical_recipe(PLATE)


def test_the_params_names_stay_in_the_recipe_text_in_order() -> None:
    # A recipe can loop over params, so the order of its names can change the shape.
    reordered = PLATE.replace('"width": 40, "height": 20.5', '"height": 20.5, "width": 40')
    assert canonical_recipe(reordered) != canonical_recipe(PLATE)


def test_the_params_literal_keeps_its_place() -> None:
    # A statement above the literal runs before params exists, so where the
    # literal stands can change what runs.
    above = "params = {'w': 1}\nx = 2\n"
    below = "x = 2\nparams = {'w': 1}\n"
    assert canonical_recipe(above) != canonical_recipe(below)


def test_a_change_to_params_after_the_literal_stays_in_the_text() -> None:
    plain = "params = {'w': 1}\n"
    assert canonical_recipe(plain + "params['w'] = 2\n") != canonical_recipe(plain)


def test_every_docstring_is_dropped_and_an_emptied_body_keeps_a_pass() -> None:
    source = (
        '"""Module."""\n'
        'params = {"w": 1}\n'
        "class Plate:\n"
        '    """Class."""\n'
        "def f():\n"
        '    """Function."""\n'
        "async def g():\n"
        '    """Coroutine."""\n'
        "    return 1\n"
    )
    assert canonical_recipe(source) == (
        b"params = {'w': ...}\n"
        b"\n"
        b"class Plate:\n"
        b"    pass\n"
        b"\n"
        b"def f():\n"
        b"    pass\n"
        b"\n"
        b"async def g():\n"
        b"    return 1"
    )


def test_a_string_that_is_not_a_docstring_is_kept() -> None:
    plain = "params = {'w': 1}\nx = 2\n"
    assert canonical_recipe(plain + "'a note'\n") != canonical_recipe(plain)


@pytest.mark.parametrize("body", ["...", "return 'x'"])
def test_a_first_statement_that_is_not_a_lone_string_is_kept(body: str) -> None:
    source = f"params = {{}}\ndef f():\n    {body}\n"
    assert canonical_recipe(source) == f"params = {{}}\n\ndef f():\n    {body}".encode()


def test_the_literals_value_types_are_the_ones_the_engine_overrides_with() -> None:
    # A copy, so the module stands alone; this keeps the copy in step.
    assert set(item_key_module._PARAM_VALUE_TYPES) == set(params_module._VALUE_TYPES)


def test_the_params_literal_is_the_one_the_engine_reads() -> None:
    source = f"{PARAMS_VARIABLE} = {{'w': 1}}\n"
    assert canonical_recipe(source) == f"{PARAMS_VARIABLE} = {{'w': ...}}".encode()


@pytest.mark.parametrize(
    "source",
    [
        pytest.param("", id="empty"),
        pytest.param("x = 1\n", id="none"),
        pytest.param("params = {'w': 1}\nparams = {'w': 2}\n", id="two"),
        pytest.param("if True:\n    params = {'w': 1}\n", id="inside-a-block"),
        pytest.param("params = {'w': 1}\nparams: int = 3\n", id="annotated-and-plain"),
        pytest.param("params = 5\n", id="not-a-dict"),
        pytest.param("params = dict(w=1)\n", id="not-a-dict-literal"),
        pytest.param("params = {'w': w0}\n", id="value-not-a-literal"),
        pytest.param("params = {'w': 1}\nparams = dict(params)\n", id="bound-again"),
        pytest.param("params, x = {'w': 1}, 2\n", id="unpacked"),
        pytest.param("*params, = {'w': 1}\n", id="starred"),
        pytest.param("params = q = {'w': 1}\n", id="chained"),
        pytest.param("params = {1: 2}\n", id="name-not-a-string"),
        pytest.param("params = {[1]: 2}\n", id="name-unhashable"),
        pytest.param("params = {'w': (1, 2)}\n", id="value-a-tuple"),
        pytest.param("params = {'w': None}\n", id="value-none"),
        pytest.param("params = {'w': 1, 'w': 2}\n", id="name-twice"),
        pytest.param("base = {}\nparams = {**base}\n", id="unpacks-a-mapping"),
        pytest.param("params = {'w': 1}\nparams |= {'w': 2}\n", id="merged-into"),
        pytest.param("params = {'w': 1}\nfor params in []:\n    pass\n", id="loop-target"),
        pytest.param("params = {'w': 1}\nif (params := {}):\n    pass\n", id="walrus"),
        pytest.param("params = {'w': 1}\ndel params\n", id="deleted"),
        pytest.param(
            "params = {'w': 1}\ndef f():\n    global params\n    params['w'] = 2\n", id="global"
        ),
        pytest.param("params = {'w': 1}\ndef params():\n    pass\n", id="def"),
        pytest.param("params = {'w': 1}\ndef f[params](x):\n    pass\n", id="type-parameter"),
        pytest.param("params = {'w': 1}\ndef f[*params]():\n    pass\n", id="type-tuple"),
        pytest.param("params = {'w': 1}\ndef f[**params]():\n    pass\n", id="param-spec"),
        pytest.param(
            "params = {'w': 1}\nmatch []:\n    case [*params]:\n        pass\n", id="match-star"
        ),
        pytest.param(
            "params = {'w': 1}\nmatch {}:\n    case {**params}:\n        pass\n", id="match-rest"
        ),
        pytest.param("params = {'w': 1}\ndef f(params):\n    return params\n", id="argument"),
        pytest.param("params = {'w': 1}\nimport math as params\n", id="import-as"),
        pytest.param("params = {'w': 1}\nclass params:\n    pass\n", id="class"),
        pytest.param(
            "params = {'w': 1}\ntry:\n    pass\nexcept ValueError as params:\n    pass\n",
            id="except-as",
        ),
        pytest.param(
            "params = {'w': 1}\nmatch 1:\n    case params:\n        pass\n", id="match-capture"
        ),
    ],
)
def test_a_recipe_without_exactly_one_plain_params_literal_is_refused(source: str) -> None:
    with pytest.raises(ItemKeyError, match="params"):
        canonical_recipe(source)


def test_an_annotated_params_is_refused_as_such() -> None:
    with pytest.raises(ItemKeyError, match="annotates"):
        canonical_recipe("params: dict = {'w': 1}\n")


@pytest.mark.parametrize(
    "source",
    [
        pytest.param("params = {'w': 1}\ndef (", id="syntax"),
        pytest.param("params = {'w': 1}\x00", id="null-byte"),
        pytest.param("params = {'w': '\ud800'}", id="lone-surrogate"),
        pytest.param("params = {}\nx = " + "+".join(["1"] * 2_000), id="nested-past-the-limit"),
        pytest.param("params = {}\nx = " + "+".join(["1"] * 100_000), id="too-deep-to-parse"),
        pytest.param("params = {}\nx = f'{y!r:\\x00>3}'\n", id="nul-written-back"),
        pytest.param("params = {}\nx = f'{y!r:\\ud800>3}'\n", id="surrogate-written-back"),
    ],
)
def test_a_recipe_python_cannot_parse_or_write_back_is_refused(source: str) -> None:
    with pytest.raises(ItemKeyError, match="recipe"):
        canonical_recipe(source)


def test_a_recipe_whose_text_reads_back_as_another_program_is_refused() -> None:
    # ast.unparse writes the format spec "}" as "}}", which reads back as an empty
    # spec followed by a literal brace: the spelling that means that is kept.
    with pytest.raises(ItemKeyError, match="read back"):
        canonical_recipe("params = {}\ntag = f'{v:\\x7d}'\n")
    assert canonical_recipe("params = {}\ntag = f'{v:}}}'\n") == b"params = {}\ntag = f'{v:}}}'"


def test_a_refusal_reads_the_same_on_every_call() -> None:
    messages = set()
    for _ in range(2):
        with pytest.raises(ItemKeyError) as refused:
            canonical_recipe("params = {'w': w0}\n")
        messages.add(str(refused.value))
    assert messages == {"params value w0 is not a literal"}


def test_a_recipe_gets_the_same_text_whatever_the_warning_filters() -> None:
    source = "params = {}\npattern = '\\d+'\n"  # an invalid escape: a SyntaxWarning
    plain = canonical_recipe(source)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert canonical_recipe(source) == plain


def _under_each_digit_limit(check: Callable[[], None]) -> None:
    # 640 is the lowest limit a process can set, 0 means none.
    default = sys.get_int_max_str_digits()
    for limit in (640, default, 0):
        sys.set_int_max_str_digits(limit)
        try:
            check()
        finally:
            sys.set_int_max_str_digits(default)


def test_an_integer_literal_past_640_digits_is_refused_whatever_the_limit() -> None:
    source = "params = {}\nx = 0x" + "f" * 600 + "\n"  # 723 digits, written in hex

    def refused() -> None:
        with pytest.raises(ItemKeyError, match="640"):
            canonical_recipe(source)

    _under_each_digit_limit(refused)


def test_an_integer_literal_of_640_digits_gets_one_text_whatever_the_limit() -> None:
    source = "params = {}\nx = " + "9" * 640 + "\n"
    texts = []
    _under_each_digit_limit(lambda: texts.append(canonical_recipe(source)))
    assert len(set(texts)) == 1


def _chain(terms: int) -> str:
    # An expression whose syntax tree nests terms + 2 levels below the module.
    return "params = {}\nx = " + "+".join(["1"] * terms) + "\n"


def test_how_deep_a_recipe_nests_is_refused_at_a_fixed_limit() -> None:
    with pytest.raises(ItemKeyError, match="deeper than 100"):
        canonical_recipe(_chain(99))


def _from_depth(frames: int, call: Callable[[], object]) -> object:
    return _from_depth(frames - 1, call) if frames else call()


def test_a_recipe_within_the_limit_gets_a_key_from_a_deep_caller() -> None:
    assert _from_depth(400, lambda: canonical_recipe(_chain(98))) == canonical_recipe(_chain(98))


# Calls left free under the interpreter's recursion limit, which an import can
# raise: too few for either piece of work below, whatever the limit is.
_HEADROOM = 60


def _frames_left() -> int:
    # How many more calls fit under the interpreter's limit as it stands.
    frame, depth = sys._getframe(), 0
    while frame is not None:
        frame, depth = frame.f_back, depth + 1
    return sys.getrecursionlimit() - depth


def test_a_caller_too_deep_to_write_the_recipe_back_is_refused() -> None:
    with pytest.raises(ItemKeyError, match="recipe"):
        _from_depth(_frames_left() - _HEADROOM, lambda: canonical_recipe(_chain(98)))


def test_a_caller_too_deep_to_write_a_value_is_refused() -> None:
    with pytest.raises(ItemKeyError, match="deep"):
        _from_depth(_frames_left() - _HEADROOM, lambda: jcs(_nested(100)))


def test_a_recipe_is_text() -> None:
    with pytest.raises(ItemKeyError, match="text"):
        canonical_recipe(b"params = {'w': 1}\n")


# --- helpers called ---------------------------------------------------------


@pytest.mark.parametrize(
    "source",
    [
        pytest.param("a, b = split_and_join(part, plane, axis, 0.2)\n", id="called"),
        pytest.param("join = split_and_join\n", id="named"),
        pytest.param("h = [split_and_join(p, plane, axis, 0.2) for p in parts]\n", id="nested"),
        pytest.param("def cut(p):\n    return split_and_join(p, plane, axis, 0.2)\n", id="in-def"),
    ],
)
def test_a_helper_is_found_wherever_the_recipe_loads_its_name(source: str) -> None:
    assert helpers_called(source) == frozenset({"split_and_join"})


def test_a_helper_the_recipe_binds_itself_still_counts() -> None:
    # Telling a recipe's own function from the engine's is not worth the risk of
    # leaving the helper's source out of the key, so a load always counts.
    source = "def split_and_join(*a):\n    return a\nsplit_and_join(1)\n"
    assert helpers_called(source) == frozenset({"split_and_join"})


def test_only_a_load_of_the_bare_name_counts() -> None:
    source = (
        "my_split_and_join = 1\n"
        "y = my_split_and_join\n"
        "x = obj.split_and_join\n"
        "note = 'split_and_join'\n"
        "split_and_join = 2\n"
    )
    assert helpers_called(source) == frozenset()


def test_helpers_called_refuses_a_source_python_cannot_parse() -> None:
    with pytest.raises(ItemKeyError, match="recipe"):
        helpers_called("def (")


def test_every_helper_a_script_is_handed_has_its_sources_listed() -> None:
    # Imported here rather than at the top, so the rest of this file runs without
    # the geometry kernel.
    from cadless.joinery import script_namespace

    assert set(HELPER_SOURCES) == set(script_namespace())


def test_every_listed_helper_source_is_a_file_beside_the_module() -> None:
    package = Path(item_key_module.__file__).parent
    for files in HELPER_SOURCES.values():
        for name in files:
            assert (package / name).is_file(), name


def test_a_helpers_listed_sources_hold_every_engine_module_they_import() -> None:
    # A helper's output can change through any engine module it imports, so each
    # listed file's engine imports must be listed too.
    package = Path(item_key_module.__file__).parent
    for helper, files in HELPER_SOURCES.items():
        listed = {name.removesuffix(".py") for name in files}
        for name in files:
            imported = _engine_imports(ast.parse((package / name).read_bytes()))
            assert imported <= listed, f"{helper}: {name} imports {sorted(imported - listed)}"


def _engine_imports(tree: ast.Module) -> set[str]:
    # The cadless modules a source imports, by their names within the package.
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found |= {a.name for a in node.names if a.name.startswith("cadless.")}
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level == 0 and module != "cadless" and not module.startswith("cadless."):
                continue
            if node.level == 0 and module.startswith("cadless."):
                found.add(module)
            else:  # from cadless import x, from . import x, from .x import y
                base = module.removeprefix("cadless").lstrip(".")
                found |= {base} if base else {a.name for a in node.names}
    return {name.removeprefix("cadless.") for name in found}


# --- toolchain identity -----------------------------------------------------


def _parts(toolchain: str) -> dict[str, str]:
    return dict(part.split("=", 1) for part in toolchain.split(";"))


@pytest.fixture
def engine_copy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    # A copy of the files the toolchain reads, so a test can change their bytes.
    package = Path(item_key_module.__file__).parent
    for name in {*RUN_AND_BAKE_FILES, *(f for files in HELPER_SOURCES.values() for f in files)}:
        shutil.copy(package / name, tmp_path / name)
    shutil.copytree(package / "fonts", tmp_path / "fonts")
    monkeypatch.setattr(item_key_module, "_PACKAGE_DIR", tmp_path)
    return tmp_path


def _change_one_byte(path: Path) -> None:
    # Same length, other bytes: a digest of anything short of the bytes misses it.
    data = bytearray(path.read_bytes())
    data[0] ^= 1
    path.write_bytes(bytes(data))


def test_the_toolchain_has_these_parts_and_no_engine_version() -> None:
    toolchain = toolchain_identity()
    parts = [part.split("=", 1)[0] for part in toolchain.split(";")]
    assert parts == ["build123d", "ocp", "python", "platform", "runtime", "helpers", "fonts"]
    assert cadless.__version__ not in toolchain


def test_the_toolchain_names_the_kernel_and_interpreter_it_runs_on() -> None:
    parts = _parts(toolchain_identity())
    (ocp,) = set(metadata.packages_distributions()["OCP"])
    assert parts["build123d"] == f"build123d=={metadata.version('build123d')}"
    assert parts["ocp"] == f"{ocp}=={metadata.version(ocp)}"
    assert parts["python"] == f"{sys.version_info.major}.{sys.version_info.minor}"
    assert parts["platform"] == f"{sys.platform}-{platform.machine()}"


@pytest.mark.parametrize(
    "name",
    [
        "script_runtime.py",
        "api_subset.py",
        "params.py",
        "child_launch.py",
        "_worker_child.py",
        "assembly_tree.py",
    ],
)
def test_a_run_and_bake_file_changes_the_runtime_part_alone(engine_copy: Path, name: str) -> None:
    before = _parts(toolchain_identity())
    _change_one_byte(engine_copy / name)
    after = _parts(toolchain_identity())
    assert after.pop("runtime") != before.pop("runtime")
    assert after == before


def _vector_leaf_keys() -> list[str]:
    # Every leaf vector this Python can key, keyed with this machine's toolchain
    # rather than the text the case names: the keys a store here files under.
    keys = []
    for case in VECTORS["leaf"]:
        if case.get("refused") or case.get("python", PYTHON) != PYTHON:
            continue
        try:
            toolchain = toolchain_identity(helpers_called(case["source"]))
            keys.append(leaf_key(case["source"], case["params"], case["types"], toolchain))
        except ItemKeyError:
            keys.append("refused")
    assert any(key != "refused" for key in keys)
    return keys


def test_a_release_changing_only_the_worker_keeps_every_vector_leaf_key(
    engine_copy: Path,
) -> None:
    """The worker runs no recipe: its clocks, caps, messages and transport changed
    in release after release, and each such change built every stored solid again."""
    package = Path(item_key_module.__file__).parent
    shutil.copy(package / "worker.py", engine_copy / "worker.py")
    before = _vector_leaf_keys()
    worker = engine_copy / "worker.py"
    worker.write_text(worker.read_text() + "\n_A_LATER_CAP = 1\n")
    assert _vector_leaf_keys() == before


def test_a_change_to_how_the_child_is_started_moves_every_vector_leaf_key(
    engine_copy: Path,
) -> None:
    """What the worker hands the child decides the solid: it is keyed, though the
    worker is not. The other hashed files are held by the runtime-part test above."""
    name = "child_launch.py"
    shutil.copy(Path(item_key_module.__file__).parent / name, engine_copy / name)
    before = _vector_leaf_keys()
    _change_one_byte(engine_copy / name)
    after = _vector_leaf_keys()
    assert all(a != b for a, b in zip(after, before, strict=True) if b != "refused")


def test_the_worker_starts_the_child_only_as_the_hashed_launch_says() -> None:
    """Policy lock, not coverage: the worker, left out of the key, makes nothing it
    hands the child itself. An interpreter setting, the child's module, a leaf's
    params written into its recipe, or an environment other than the launch's
    would reach every solid with no key moving; losing this lock lets a worker
    edit do that unnoticed. A source check sees only what is written plainly --
    not ``cwd``, ``stdin`` or ``preexec_fn``, the end of the argument list, the
    holder's own ``Popen``. The child's own refusals of another start, other
    interpreter settings and other engine files are the behaviour behind it."""
    package = Path(item_key_module.__file__).parent
    tree = ast.parse((package / "worker.py").read_bytes())
    texts = {
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }
    assert not {text for text in texts if text.startswith("PYTHON")}
    assert not {text for text in texts if "_worker_child" in text or "runpy" in text}
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    names |= {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    assert "apply_param_overrides" not in names
    assert {"child_environment", "child_command", "leaf_arguments", "leaf_script"} <= names
    # The child's environment is made by the launch, then handed on: a holder adds
    # only what it and a leaf's channel name, which the launch leaves out.
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", None) in {"run", "Popen"}:
            (env,) = [keyword.value for keyword in node.keywords if keyword.arg == "env"]
            assert isinstance(env, ast.Name) and env.id == "env", ast.unparse(env)
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "env" for target in node.targets
        ):
            made = node.value
            assert isinstance(made, ast.Call) and getattr(made.func, "id", None) in (
                "child_environment",
                "with_transport",
            ), ast.unparse(made)
        # Nor is anything set in it here, but through the launch's allow-list.
        if isinstance(node, (ast.Assign, ast.AugAssign)):
            for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                assert not (
                    isinstance(target, ast.Subscript) and getattr(target.value, "id", None) == "env"
                ), ast.unparse(node)
        if isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "update":
            assert getattr(node.func.value, "id", None) != "env", ast.unparse(node)


def test_an_engine_file_that_is_not_hashed_changes_nothing(engine_copy: Path) -> None:
    before = toolchain_identity({"split_and_join"})
    (engine_copy / "validation.py").write_text("x = 1\n")
    (engine_copy / "__init__.py").write_text('__version__ = "9.9.9"\n')
    assert toolchain_identity({"split_and_join"}) == before


@pytest.mark.parametrize("name", ["joinery.py", "joint_sizes.py", "printer_profile.py"])
def test_a_helpers_source_changes_only_the_leaves_that_call_it(
    engine_copy: Path, name: str
) -> None:
    calling, not_calling = toolchain_identity({"split_and_join"}), toolchain_identity()
    _change_one_byte(engine_copy / name)
    assert _parts(toolchain_identity({"split_and_join"}))["helpers"] != _parts(calling)["helpers"]
    assert toolchain_identity() == not_calling


def test_the_helpers_part_is_a_marker_until_a_helper_is_called() -> None:
    assert _parts(toolchain_identity())["helpers"] == "-"
    assert re.fullmatch("[0-9a-f]{64}", _parts(toolchain_identity({"split_and_join"}))["helpers"])


def test_the_fonts_part_is_the_digest_of_each_shipped_family_and_its_file() -> None:
    fonts = Path(item_key_module.__file__).parent / "fonts"
    digests = {
        family: hashlib.sha256((fonts / file).read_bytes()).hexdigest()
        for family, file in SHIPPED_FONTS.items()
    }
    assert _parts(toolchain_identity())["fonts"] == runtime_digest(digests)
    assert _parts(toolchain_identity({"split_and_join"}))["fonts"] == runtime_digest(digests)


def test_a_changed_byte_in_a_shipped_font_moves_the_fonts_part(engine_copy: Path) -> None:
    before = _parts(toolchain_identity())
    _change_one_byte(engine_copy / "fonts" / next(iter(SHIPPED_FONTS.values())))
    after = _parts(toolchain_identity())
    assert after["fonts"] != before["fonts"]
    assert {**after, "fonts": None} == {**before, "fonts": None}


def test_the_shipped_fonts_carry_the_licence_that_lets_them_be_redistributed() -> None:
    """Policy lock: the licence ships beside the fonts, and nothing else does.

    Decision held: the DejaVu fonts are redistributed only with the licence that
    permits it. Cost of losing it: a release carries the fonts in breach of their
    redistribution terms.
    """
    fonts = Path(item_key_module.__file__).parent / "fonts"
    licence = (fonts / "LICENSE").read_text(encoding="utf-8")
    assert "Permission is hereby granted, free of charge" in licence
    assert sorted(p.name for p in fonts.iterdir()) == sorted(["LICENSE", *SHIPPED_FONTS.values()])


def test_a_kernel_version_change_changes_the_toolchain(monkeypatch: pytest.MonkeyPatch) -> None:
    before = _parts(toolchain_identity())["build123d"]
    real = metadata.version
    monkeypatch.setattr(
        metadata, "version", lambda name: "0.0.0" if name == "build123d" else real(name)
    )
    assert _parts(toolchain_identity())["build123d"] == "build123d==0.0.0" != before


class _Declaring:
    # A stand-in installed distribution that declares top-level modules.
    def __init__(self, name: str, *modules: str) -> None:
        self.metadata = {"Name": name}
        self._top_level = "".join(f"{module}\n" for module in modules)

    def read_text(self, filename: str) -> str | None:
        return self._top_level if filename == "top_level.txt" else None


def _without_declared(module: str) -> list:
    # The installed distributions, less those that declare ``module``.
    return [
        dist
        for dist in metadata.distributions()
        if module not in (dist.read_text("top_level.txt") or "").split()
    ]


def test_a_kernel_module_no_distribution_provides_is_named(monkeypatch: pytest.MonkeyPatch) -> None:
    others = _without_declared("OCP")
    monkeypatch.setattr(metadata, "distributions", lambda: iter(others))
    monkeypatch.setattr(metadata, "packages_distributions", lambda: {})
    with pytest.raises(ItemKeyError, match="OCP"):
        toolchain_identity()


def test_a_kernel_module_two_distributions_provide_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    both = [*metadata.distributions(), _Declaring("cadquery-ocp", "OCP")]
    monkeypatch.setattr(metadata, "distributions", lambda: iter(both))
    with pytest.raises(ItemKeyError, match="OCP"):
        toolchain_identity()


def test_a_kernel_module_no_distribution_declares_is_found_by_its_files(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected = _parts(toolchain_identity())["ocp"]
    distribution = expected.split("==")[0]
    others = _without_declared("OCP")
    monkeypatch.setattr(metadata, "distributions", lambda: iter(others))
    monkeypatch.setattr(metadata, "packages_distributions", lambda: {"OCP": [distribution]})
    assert _parts(toolchain_identity())["ocp"] == expected


def test_an_unknown_helper_is_refused() -> None:
    with pytest.raises(ItemKeyError, match="helper"):
        toolchain_identity({"no_such_helper"})


@pytest.mark.parametrize("helpers", ["split_and_join", 5, [["split_and_join"]]])
def test_helpers_must_be_a_collection_of_names(helpers: object) -> None:
    with pytest.raises(ItemKeyError, match="collection"):
        toolchain_identity(helpers)


def test_a_hashed_file_that_cannot_be_read_is_refused(engine_copy: Path) -> None:
    (engine_copy / "assembly_tree.py").unlink()
    with pytest.raises(ItemKeyError, match="assembly_tree.py"):
        toolchain_identity()


# Asks for a toolchain that calls split_and_join while all of its source files are
# missing; argv[1] is the source tree, argv[2] a directory holding the other files.
_HELPERS_MISSING = """
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
from cadless import item_key

item_key._PACKAGE_DIR = Path(sys.argv[2])
try:
    item_key.toolchain_identity({"split_and_join"})
except item_key.ItemKeyError as refused:
    print(str(refused).split(" beside")[0])
"""


def test_an_unreadable_helper_source_is_named_the_same_under_any_hash_seed(
    tmp_path: Path,
) -> None:
    package = Path(item_key_module.__file__).parent
    for name in RUN_AND_BAKE_FILES:
        shutil.copy(package / name, tmp_path / name)
    named = set()
    for seed in range(8):  # set order differs between some of these seeds
        run = subprocess.run(
            [sys.executable, "-c", _HELPERS_MISSING, str(package.parent), str(tmp_path)],
            env={**os.environ, "PYTHONHASHSEED": str(seed)},
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert run.returncode == 0, run.stderr
        named.add(run.stdout.strip())
    assert named == {"cannot read joinery.py"}


# The engine modules a run-and-bake file imports that are not hashed with it, and
# why none of them can change a built solid.
_NOT_HASHED = {
    "validation": "the code gate: it refuses a recipe or lets it run, never shapes it",
    "joinery": "a helper, hashed into the leaves that call it",
    "assembly_measure": "measures the parts it is given",
    "_child_check": "asks that measurement of the parts a build already made, and reads the request for it; what it returns goes in the report, never in a solid",
    "assembly_check": "the record of those measurements",
    "config": "clocks, limits and addresses",
    "print_fit": "reads the sizes a build reports",
    "artifact_kinds": "names the files a build writes; a key names the solid",
    "item_key": "computes the keys, names what wrote a stored mesh, and names the shipped fonts, whose families and bytes the fonts part keys",
    "_held": "the holder; the launch takes only the names of what it sets, to leave them out",
    "mesh_files": "writes a mesh already cut, or reads one back; a key names the solid",
}


def test_every_engine_module_a_run_and_bake_file_imports_is_hashed_or_known() -> None:
    package = Path(item_key_module.__file__).parent
    hashed = {name.removesuffix(".py") for name in RUN_AND_BAKE_FILES}
    for name in RUN_AND_BAKE_FILES:
        imported = _engine_imports(ast.parse((package / name).read_bytes()))
        unknown = imported - hashed - set(_NOT_HASHED)
        assert not unknown, f"{name} imports {sorted(unknown)}: hash it, or say why not"


# Imports cadless.item_key through a symbolic link from a package directory whose
# run-and-bake files differ from the ones beside the link's target, then prints the
# toolchain's runtime part. argv[1] is that package's parent directory.
_THROUGH_A_LINK = """
import sys

sys.path.insert(0, sys.argv[1])
from cadless import item_key

assert item_key.__file__.startswith(sys.argv[1]), item_key.__file__
print(dict(p.split("=", 1) for p in item_key.toolchain_identity().split(";"))["runtime"])
"""


def test_the_files_hashed_are_the_ones_beside_the_module_as_imported(tmp_path: Path) -> None:
    package = Path(item_key_module.__file__).parent
    copy = tmp_path / "cadless"
    copy.mkdir()
    (copy / "__init__.py").write_text("")
    for name in RUN_AND_BAKE_FILES:
        shutil.copy(package / name, copy / name)
    _change_one_byte(copy / "params.py")
    shutil.copytree(package / "fonts", copy / "fonts")
    (copy / "item_key.py").symlink_to(package / "item_key.py")
    run = subprocess.run(
        [sys.executable, "-I", "-B", "-c", _THROUGH_A_LINK, str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert run.returncode == 0, run.stderr
    assert run.stdout.strip() != _parts(toolchain_identity())["runtime"]


@pytest.mark.parametrize("name", ["exporters.py", "solid_bytes.py"])
def test_a_change_to_what_decides_a_part_s_solid_moves_every_key(tmp_path: Path, name) -> None:
    """Which of a build's parts share a solid, and what each is at no location, is
    decided there: left out, a part's key named a different solid unchanged."""
    package = Path(item_key_module.__file__).parent
    copy = tmp_path / "cadless"
    copy.mkdir()
    (copy / "__init__.py").write_text("")
    for hashed in RUN_AND_BAKE_FILES:
        shutil.copy(package / hashed, copy / hashed)
    _change_one_byte(copy / name)
    shutil.copytree(package / "fonts", copy / "fonts")
    (copy / "item_key.py").symlink_to(package / "item_key.py")
    run = subprocess.run(
        [sys.executable, "-I", "-B", "-c", _THROUGH_A_LINK, str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert run.returncode == 0, run.stderr
    assert run.stdout.strip() != _parts(toolchain_identity())["runtime"]


# Puts a stand-in build123d package ahead of the installed one on the path, then
# asks for the toolchain. argv[1] is the source tree, argv[2] the stand-in's parent.
_SHADOWED_KERNEL = """
import sys

sys.path.insert(0, sys.argv[1])
sys.path.insert(0, sys.argv[2])
from cadless import item_key

try:
    item_key.toolchain_identity()
except item_key.ItemKeyError as refused:
    print(refused)
"""


def test_a_kernel_imported_from_files_its_distribution_did_not_install_is_refused(
    tmp_path: Path,
) -> None:
    (tmp_path / "build123d").mkdir()
    (tmp_path / "build123d" / "__init__.py").write_text("")
    root = Path(item_key_module.__file__).parents[1]
    run = subprocess.run(
        [sys.executable, "-I", "-B", "-c", _SHADOWED_KERNEL, str(root), str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert run.returncode == 0, run.stderr
    assert "did not install" in run.stdout


# Imports the module with build123d and OCP unable to run, as a caller without the
# geometry kernel would, and checks that it loaded nothing but the standard
# library beside itself; argv[1] is the source tree to import it from, argv[2] a
# toolchain to key a leaf with. Locating the kernel is allowed: running it is not.
_WITHOUT_KERNEL = """
import sys
from importlib.abc import Loader, MetaPathFinder
from importlib.machinery import PathFinder


class Refuse(Loader):
    def create_module(self, spec):
        raise ImportError("blocked: " + spec.name)

    def exec_module(self, module):
        raise ImportError("blocked: " + module.__name__)


class Blocked(MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.partition(".")[0] not in ("build123d", "OCP"):
            return None
        spec = PathFinder.find_spec(name, path)
        if spec is not None:
            spec.loader = Refuse()
        return spec


sys.meta_path.insert(0, Blocked())
sys.path.insert(0, sys.argv[1])
before = set(sys.modules)
from cadless import item_key

assert item_key.__file__.startswith(sys.argv[1]), item_key.__file__
print(item_key.toolchain_identity({"split_and_join"}))
print(item_key.leaf_key("params = {'w': 1.0}\\nx = params['w']\\n", {"w": 1}, {"w": "float"}, sys.argv[2]))
loaded = set(sys.modules) - before
outside = {name.partition(".")[0] for name in loaded} - set(sys.stdlib_module_names)
assert outside == {"cadless"}, sorted(outside)
engine = sorted(name for name in loaded if name.startswith("cadless."))
assert engine == ["cadless.item_key"], engine
"""


def test_the_module_works_without_importing_the_kernel() -> None:
    root = Path(item_key_module.__file__).parents[1]
    run = subprocess.run(
        [sys.executable, "-I", "-B", "-c", _WITHOUT_KERNEL, str(root), TOOLCHAIN],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert run.returncode == 0, run.stderr
    toolchain, key = run.stdout.splitlines()
    assert toolchain.startswith("build123d=build123d==")
    source = "params = {'w': 1.0}\nx = params['w']\n"
    assert key == leaf_key(source, {"w": 1}, {"w": "float"}, TOOLCHAIN)


# --- leaf and item keys -----------------------------------------------------

# A toolchain as toolchain_identity writes it, fixed but for the Python it names,
# which must be the one running: keys do not depend on the rest of the machine.
PYTHON = f"{sys.version_info.major}.{sys.version_info.minor}"
TOOLCHAIN = (
    f"build123d=build123d==0.11.1;ocp=cadquery-ocp-novtk==7.9.3.1.1;python={PYTHON};"
    "platform=linux-x86_64;runtime=" + "ab" * 32 + ";helpers=-;fonts=" + "ef" * 32
)
TOOLCHAIN_WITH_HELPER = TOOLCHAIN.replace("helpers=-", "helpers=" + "cd" * 32)
PLATE_TYPES = {"width": "float", "height": "float", "label": "str"}
PLATE_PARAMS = {"width": 40, "height": 20.5, "label": "A"}
JOINED = "params = {'x': 50.0}\na, b = split_and_join(part, plane, axis, params['x'])\n"


def test_a_leaf_key_is_the_sha256_of_recipe_params_and_toolchain() -> None:
    preimage = b"\x00".join(
        [
            canonical_recipe(PLATE),
            canonical_params(PLATE_PARAMS, PLATE_TYPES),
            TOOLCHAIN.encode("utf-8"),
        ]
    )
    key = leaf_key(PLATE, PLATE_PARAMS, PLATE_TYPES, TOOLCHAIN)
    assert key == hashlib.sha256(preimage).hexdigest()


def test_a_leaf_key_ignores_what_cannot_change_the_shape() -> None:
    rewritten = "# a comment\n" + PLATE.replace('"""One hole."""', '"""A hole."""')
    assert leaf_key(rewritten, PLATE_PARAMS, PLATE_TYPES, TOOLCHAIN) == leaf_key(
        PLATE, PLATE_PARAMS, PLATE_TYPES, TOOLCHAIN
    )


@pytest.mark.parametrize(
    "change",
    [
        pytest.param({"params": {**PLATE_PARAMS, "width": 41}}, id="a-param-value"),
        pytest.param({"source": PLATE.replace("hole(6)", "hole(7)")}, id="the-recipe"),
        pytest.param({"toolchain": TOOLCHAIN.replace("x86_64", "aarch64")}, id="the-toolchain"),
    ],
)
def test_a_leaf_key_changes_with_each_part(change: dict) -> None:
    base = {"source": PLATE, "params": PLATE_PARAMS, "types": PLATE_TYPES, "toolchain": TOOLCHAIN}
    assert leaf_key(**{**base, **change}) != leaf_key(**base)


def test_every_name_in_the_params_literal_must_be_declared() -> None:
    # An undeclared name would run with the literal's value, which no part of the key holds.
    types = {"width": "float", "height": "float"}
    with pytest.raises(ItemKeyError, match="label"):
        leaf_key(PLATE, {"width": 40, "height": 20.5}, types, TOOLCHAIN)


def test_every_declared_name_must_be_in_the_params_literal() -> None:
    with pytest.raises(ItemKeyError, match="depth"):
        leaf_key(PLATE, {**PLATE_PARAMS, "depth": 3}, {**PLATE_TYPES, "depth": "float"}, TOOLCHAIN)


def test_a_leaf_calling_a_helper_is_keyed_on_the_helpers_digest() -> None:
    other = TOOLCHAIN_WITH_HELPER.replace("cd" * 32, "ef" * 32)
    args = (JOINED, {"x": 50}, {"x": "float"})
    assert leaf_key(*args, TOOLCHAIN_WITH_HELPER) != leaf_key(*args, other)


@pytest.mark.parametrize(
    "body",
    [
        "result = extrude(Text('Hi', params['w']), 2)",
        "result = Compound.make_text('Hi', params['w'])",
        "line = DimensionLine([(0, 0), (params['w'], 0)])",
        "line = ExtensionLine([(0, 0), (params['w'], 0)], offset=5)",
        "page = TechnicalDrawing()",
        "draw = Text\nresult = draw('Hi', params['w'])",
        "from build123d import Text as T\nresult = extrude(T('Hi', params['w']), 2)",
        "import build123d\nresult = extrude(build123d.Text('Hi', params['w']), 2)",
        "import build123d as b\nresult = extrude(b.Text('Hi', params['w']), 2)",
        "result = Box(len(Compound.make_triad(params['w']).edges()), 1, 1)",
        "part = Box(params['w'], 1, 1)\nj = RigidJoint('j', to_part=part)\nlabel = j.symbol",
        "part = Box(params['w'], 1, 1)\nj = BallJoint('j', to_part=part)\nlabel = j.symbol",
    ],
)
def test_a_leaf_that_draws_text_gets_no_key(body: str) -> None:
    # Each draws in a font no part of the key names: one the machine finds, or
    # build123d's own, which an installed font of that family can override.
    source = f"from build123d import *\nparams = {{'w': 5.0}}\n{body}\n"
    with pytest.raises(ItemKeyError, match="draws text"):
        leaf_key(source, {"w": 5.0}, {"w": "float"}, TOOLCHAIN)


@pytest.mark.parametrize(
    "body",
    [
        "result = extrude(Text('Hi', params['w'], font='DejaVu Sans'), 2)",
        "result = extrude(Text('Hi', params['w'], 'DejaVu Sans Mono'), 2)",
        "import build123d\nresult = extrude(build123d.Text('Hi', 5, font='DejaVu Sans'), 2)",
        "result = extrude(Text('Hi', 5, font='DejaVu Sans', align=(Align.MIN, Align.MIN)), 2)",
    ],
)
def test_a_leaf_that_draws_text_in_a_shipped_font_is_keyed(body: str) -> None:
    source = f"from build123d import *\nparams = {{'w': 5.0}}\n{body}\n"
    assert re.fullmatch("[0-9a-f]{64}", leaf_key(source, {"w": 5.0}, {"w": "float"}, TOOLCHAIN))


def test_a_leaf_that_names_a_font_not_shipped_is_refused_naming_it() -> None:
    source = "from build123d import *\nparams = {'w': 5.0}\nt = Text('Hi', 5, font='Arial')\n"
    with pytest.raises(ItemKeyError) as refused:
        leaf_key(source, {"w": 5.0}, {"w": "float"}, TOOLCHAIN)
    said = str(refused.value)
    assert "'Arial'" in said
    assert all(repr(family) in said for family in SHIPPED_FONTS)


@pytest.mark.parametrize(
    ("body", "said"),
    [
        ("t = Text('Hi', 5)", "without naming its font"),
        ("t = Text('Hi', 5, font=params['f'])", "written as a literal"),
        ("t = Text('Hi', 5, font='DejaVu Sans', font_path='x.ttf')", "font_path"),
        ("t = Text('Hi', 5, font='DejaVu Sans', font_style=FontStyle.BOLD)", "font_style"),
        ("t = Text('Hi', 5, 'DejaVu Sans', 'x.ttf')", "font_path"),
        ("t = Text(*('Hi', 5, 'DejaVu Sans'))", "unpacked"),
        ("t = Text('Hi', 5, **{'font': 'DejaVu Sans'})", "unpacked"),
        ("draw = Text\nt = draw('Hi', 5, font='DejaVu Sans')", "called by name"),
        ("from build123d import Text as T\nt = T('Hi', 5, font='DejaVu Sans')", "called by name"),
    ],
)
def test_text_drawn_otherwise_than_by_a_call_naming_a_shipped_font_is_refused(
    body: str, said: str
) -> None:
    source = f"from build123d import *\nparams = {{'w': 5.0, 'f': 'DejaVu Sans'}}\n{body}\n"
    with pytest.raises(ItemKeyError, match="draws text") as refused:
        leaf_key(source, {"w": 5.0, "f": "DejaVu Sans"}, {"w": "float", "f": "str"}, TOOLCHAIN)
    assert said in str(refused.value)


@pytest.mark.parametrize(
    "call",
    [
        pytest.param(lambda: typed_params({"n": 10**5000}, {"n": "bool"}), id="typed-param"),
        pytest.param(lambda: canonical_pose((10**5000, 0, 0, 0, 0, 0, 1)), id="pose"),
        pytest.param(lambda: item_key([10**5000]), id="document"),
        pytest.param(lambda: toolchain_identity(10**5000), id="helpers"),
    ],
)
def test_a_refusal_shows_an_integer_too_long_to_print_without_failing(call) -> None:
    # repr() of an integer past the interpreter's digit limit raises ValueError.
    with pytest.raises(ItemKeyError, match="cannot be shown"):
        call()


class _Unshowable(float):
    def __repr__(self) -> str:
        raise RuntimeError("no")


def test_a_refusal_survives_a_value_whose_repr_raises() -> None:
    with pytest.raises(
        ItemKeyError, match="holds <a value of type _Unshowable that cannot be shown>"
    ):
        typed_params({"flag": _Unshowable(1.0)}, {"flag": "bool"})


class _UnshowableName(str):
    def __repr__(self) -> str:
        raise RuntimeError("no")


class _UnprintableType(str):
    def __str__(self) -> str:
        raise RuntimeError("no")


def test_a_refusal_survives_a_declared_type_that_cannot_be_printed() -> None:
    with pytest.raises(ItemKeyError, match="declared float but holds"):
        typed_params({"w": "text"}, {"w": _UnprintableType("float")})


class _EqualOnlyToFloat(str):
    def __eq__(self, other: object) -> bool:
        return other == "float"

    __hash__ = str.__hash__


def test_canonical_params_name_the_type_a_value_was_converted_to() -> None:
    # Typed as a float, so keyed as one, whatever the declared object's characters.
    declared = canonical_params({"n": 5}, {"n": _EqualOnlyToFloat("int")})
    assert declared == canonical_params({"n": 5}, {"n": "float"})


def test_a_refusal_of_declared_names_survives_a_name_whose_repr_raises() -> None:
    extra = _UnshowableName("extra")
    with pytest.raises(ItemKeyError, match="declared params"):
        leaf_key(
            PLATE,
            {**PLATE_PARAMS, extra: 1.0},
            {**PLATE_TYPES, extra: "float"},
            TOOLCHAIN,
        )


@pytest.mark.parametrize(
    ("call", "says"),
    [
        pytest.param(lambda: jcs("\ud800" + "x" * 100_000), "surrogate", id="string"),
        pytest.param(
            lambda: leaf_key(
                PLATE, PLATE_PARAMS, PLATE_TYPES, TOOLCHAIN.replace(PYTHON, "9" * 100_000)
            ),
            "Python",
            id="toolchain-python",
        ),
        pytest.param(
            lambda: leaf_key(
                PLATE,
                {**PLATE_PARAMS, **{f"n{i}": 1.0 for i in range(10_000)}},
                {**PLATE_TYPES, **{f"n{i}": "float" for i in range(10_000)}},
                TOOLCHAIN,
            ),
            "declared params",
            id="declared-names",
        ),
        pytest.param(
            lambda: leaf_key(
                "params = {" + ", ".join(f"'n{i}': 1.0" for i in range(10_000)) + "}\n",
                {},
                {},
                TOOLCHAIN,
            ),
            "declared params",
            id="undeclared-names",
        ),
    ],
)
def test_a_refusal_quotes_only_the_start_of_a_long_value(call, says: str) -> None:
    with pytest.raises(ItemKeyError, match=says) as refused:
        call()
    assert len(str(refused.value)) < 1_000


_LONG = ", ".join(["1"] * 50_000)


@pytest.mark.parametrize(
    "source",
    [
        pytest.param(f"params = {{'w': [{_LONG}]}}\n", id="value-not-a-number"),
        pytest.param(f"params = {{({_LONG}): 2}}\n", id="name-not-a-string"),
        pytest.param(f"params = {{'w': f({_LONG})}}\n", id="value-not-a-literal"),
    ],
)
def test_a_refusal_quotes_only_the_start_of_long_recipe_source(source: str) -> None:
    with pytest.raises(ItemKeyError, match="params") as refused:
        canonical_recipe(source)
    assert len(str(refused.value)) < 1_000


@pytest.mark.parametrize("read", [canonical_recipe, helpers_called], ids=["recipe", "helpers"])
def test_a_recipe_too_deeply_chained_for_the_parser_is_refused(read) -> None:
    # The parser runs out of its own stack on this and says so with MemoryError.
    with pytest.raises(ItemKeyError, match="cannot parse"):
        read("params = {}\ny = " + "lambda: " * 3000 + "1\n")


def _canonical_recipe_time(names: int) -> float:
    source = "params = {" + ", ".join(f"'p{i}': {i}" for i in range(names)) + "}\n"
    best = math.inf
    for _ in range(3):
        start = time.process_time()
        canonical_recipe(source)
        best = min(best, time.process_time() - start)
    return best


def test_a_recipe_with_many_params_is_read_in_time_linear_in_their_number() -> None:
    # A ratio of this process's CPU time, so neither a slower machine nor time spent
    # waiting for a core moves it. With eight times the names, a linear scan takes
    # about eight times as long and a quadratic one several times more; the bound
    # sits between the two.
    assert _canonical_recipe_time(40_000) < 17 * _canonical_recipe_time(5_000)


def test_every_public_function_is_refused_rather_than_left_too_deep() -> None:
    # Each is wrapped so that a RecursionError from a deep caller becomes a refusal.
    for name in item_key_module.__all__:
        value = getattr(item_key_module, name)
        if callable(value) and not isinstance(value, type):
            assert hasattr(value, "__wrapped__"), name


def test_a_leaf_naming_text_only_inside_a_string_gets_a_key() -> None:
    source = "from build123d import *\nparams = {'w': 5.0}\nlabel = 'Text'\n"
    assert re.fullmatch("[0-9a-f]{64}", leaf_key(source, {"w": 5.0}, {"w": "float"}, TOOLCHAIN))


def test_a_leaf_key_is_computed_on_the_python_its_toolchain_names() -> None:
    # The canonical recipe is ast.unparse of the running interpreter.
    with pytest.raises(ItemKeyError, match="Python"):
        leaf_key(PLATE, PLATE_PARAMS, PLATE_TYPES, TOOLCHAIN.replace(PYTHON, "2.7"))


def test_the_toolchain_must_hold_the_helpers_a_recipe_calls() -> None:
    with pytest.raises(ItemKeyError, match="helper"):
        leaf_key(JOINED, {"x": 50}, {"x": "float"}, TOOLCHAIN)


def test_the_toolchain_must_hold_no_helpers_a_recipe_does_not_call() -> None:
    # One leaf, one key: a toolchain computed for another recipe is refused.
    with pytest.raises(ItemKeyError, match="helper"):
        leaf_key(PLATE, PLATE_PARAMS, PLATE_TYPES, TOOLCHAIN_WITH_HELPER)


@pytest.mark.parametrize(
    "toolchain",
    [
        pytest.param(TOOLCHAIN.encode(), id="bytes"),
        pytest.param("build123d=build123d==0.11.1;fonts=" + "ef" * 32, id="no-helpers-part"),
        pytest.param(TOOLCHAIN + "\ud800", id="lone-surrogate"),
        pytest.param(TOOLCHAIN + "\x00", id="nul"),
    ],
)
def test_a_toolchain_that_is_not_toolchain_text_is_refused(toolchain: object) -> None:
    with pytest.raises(ItemKeyError, match="toolchain"):
        leaf_key(PLATE, PLATE_PARAMS, PLATE_TYPES, toolchain)


@pytest.mark.parametrize(
    "toolchain",
    [
        pytest.param("garbage;" + TOOLCHAIN, id="a-part-before"),
        pytest.param(TOOLCHAIN + ";zzz=1", id="a-part-after"),
        pytest.param(TOOLCHAIN.replace("python=", "python=3.1;python="), id="a-part-twice"),
        pytest.param(TOOLCHAIN.replace("0.11.1", "0.11.1\n"), id="a-control-character"),
        pytest.param(TOOLCHAIN.replace("ab" * 32, "ab" * 31), id="a-short-digest"),
    ],
)
def test_a_toolchain_not_in_the_form_toolchain_identity_writes_is_refused(toolchain: str) -> None:
    # Each names this Python and agrees with the recipe on helpers: only its form is wrong.
    with pytest.raises(ItemKeyError, match="form"):
        leaf_key(PLATE, PLATE_PARAMS, PLATE_TYPES, toolchain)


def test_the_form_a_toolchain_is_read_in_is_the_one_toolchain_identity_writes() -> None:
    assert is_toolchain(toolchain_identity())
    assert is_toolchain(toolchain_identity(helpers_called(JOINED)))


MEMBERS = {
    "members": [
        {"key": "1" * 64, "pose": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]},
        {"key": "2" * 64, "pose": [10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]},
    ]
}


def test_an_item_key_is_the_sha256_of_its_canonical_document() -> None:
    assert item_key(MEMBERS) == hashlib.sha256(jcs(MEMBERS)).hexdigest()


def test_an_item_key_leaves_out_the_documents_own_key() -> None:
    assert item_key({**MEMBERS, "key": "f" * 64}) == item_key(MEMBERS)


def test_an_item_key_changes_with_any_members_key() -> None:
    first, second = MEMBERS["members"]
    assert item_key({"members": [first, {**second, "key": "3" * 64}]}) != item_key(MEMBERS)


@pytest.mark.parametrize("document", [[1, 2], "members", None])
def test_a_document_that_is_not_a_mapping_is_refused(document: object) -> None:
    with pytest.raises(ItemKeyError, match="document"):
        item_key(document)


# --- part keys --------------------------------------------------------------

LEAF = "0123456789abcdef" * 4


class _LyingLeaf(str):
    def encode(self, *args, **kwargs):
        return b"another leaf"


class _LyingPlace(int):
    def __str__(self):
        return "7"

    def __ge__(self, other):
        return True

    def __le__(self, other):
        return True


class _PosingAsALeaf:
    __class__ = str  # type: ignore[assignment]


class _PosingAsAPlace:
    __class__ = int  # type: ignore[assignment]


def test_a_leaf_that_only_poses_as_a_str_is_refused() -> None:
    with pytest.raises(ItemKeyError, match="leaf key"):
        part_key(_PosingAsALeaf(), 0)


def test_a_place_that_only_poses_as_an_int_is_refused() -> None:
    with pytest.raises(ItemKeyError, match="solid"):
        part_key(LEAF, _PosingAsAPlace())


def test_a_part_key_reads_a_leaf_of_a_subclass_by_its_value() -> None:
    assert part_key(_LyingLeaf(LEAF), 1) == part_key(LEAF, 1)


def test_a_part_key_reads_a_place_of_a_subclass_by_its_value() -> None:
    assert part_key(LEAF, _LyingPlace(1)) == part_key(LEAF, 1)


def test_a_place_of_a_subclass_out_of_range_is_refused_whatever_it_compares_as() -> None:
    with pytest.raises(ItemKeyError):
        part_key(LEAF, _LyingPlace(2**60))


def test_a_part_key_is_the_sha256_of_its_leaf_key_and_its_solid() -> None:
    # Written out here rather than through the module, so a drift in either is seen.
    assert part_key(LEAF, 12) == hashlib.sha256(LEAF.encode() + b"\x00" + b"12").hexdigest()


@pytest.mark.parametrize("leaf", [LEAF.upper(), LEAF[:-1], LEAF + "0", b"0" * 64, None], ids=repr)
def test_a_part_of_what_is_not_a_leaf_key_is_refused(leaf: object) -> None:
    with pytest.raises(ItemKeyError, match="leaf key"):
        part_key(leaf, 0)


@pytest.mark.parametrize("solid", [-1, True, 1.0, "1", 2**53], ids=repr)
def test_a_part_whose_solid_is_no_place_in_a_kit_is_refused(solid: object) -> None:
    with pytest.raises(ItemKeyError, match="solid"):
        part_key(LEAF, solid)


# --- location poses ----------------------------------------------------------

_HALF = math.sqrt(0.5)


def _rows(move, turn):
    """A kit's twelve numbers for ``turn`` (x, y, z, w) and ``move``, as the worker writes them."""
    x, y, z, w = turn
    rows = (
        (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
        (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
        (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)),
    )
    return [value for row, at in zip(rows, move, strict=True) for value in (*row, at)]


@pytest.mark.parametrize(
    "turn",
    [
        (0, 0, _HALF, _HALF),
        (1, 0, 0, 0),
        (0, 1, 0, 0),
        (0, 0, 1, 0),
        (0.5, -0.5, 0.5, 0.5),
        (0.1, 0.7, -0.1, 0.7),
        (0.7, 0.1, 0.1, -0.1),
    ],
    ids=[
        "quarter about z",
        "half about x",
        "half about y",
        "half about z",
        "a third about a diagonal",
        "an odd turn",
        "most of a half about x",
    ],
)
def test_a_location_reads_back_as_the_pose_it_was_written_from(turn) -> None:
    length = math.sqrt(sum(v * v for v in turn))
    unit = tuple(v / length for v in turn)
    move = (12.5, -3.0, 1e-7)

    assert location_pose(_rows(move, unit)) == canonical_pose((*move, *unit))


@pytest.mark.parametrize(
    "location",
    [
        [1, 0, 0, math.inf, 0, 1, 0, 0, 0, 0, 1, 0],
        [True, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0],
        "1,0,0,0,0,1,0,0,0,0,1,0",
    ],
    ids=["no finite move", "a flag", "text"],
)
def test_a_location_no_vector_can_hold_is_refused(location) -> None:
    with pytest.raises(ItemKeyError, match="location"):
        location_pose(location)


def test_a_pose_whose_quaternion_is_too_large_to_square_and_sum_is_refused() -> None:
    # Each part squares to a double, and their sum to none.
    with pytest.raises(ItemKeyError, match="far from unit length"):
        canonical_pose([0, 0, 0, 1e154, 1e154, 0, 0])


# --- shared vectors ---------------------------------------------------------

VECTORS = json.loads(
    Path(item_key_module.__file__).with_name("item_key_vectors.json").read_text(encoding="utf-8")
)

# Each section, and the field that holds a case's expected outcome beside "refused".
_OUTCOME = {
    "jcs": "output",
    "params": "output",
    "pose": "output",
    "recipe": "output",
    "leaf": "key",
    "item": "key",
    "part": "key",
    "location": "output",
    "runtime": "runtime",
}


def _vectors(section: str) -> list:
    return [pytest.param(case, id=case["name"]) for case in VECTORS[section]]


def _expect(case: dict, field: str, compute: Callable[[], object]) -> None:
    if case.get("refused"):
        with pytest.raises(ItemKeyError):
            compute()
    else:
        assert compute() == case[field]


def test_the_vectors_are_for_these_definitions() -> None:
    assert VECTORS["definitions"] == DEFINITIONS_VERSION


def test_every_vector_names_one_outcome() -> None:
    assert set(VECTORS) == {"about", "definitions", "run_and_bake_files", *_OUTCOME}
    for section, field in _OUTCOME.items():
        names = [case["name"] for case in VECTORS[section]]
        assert len(names) == len(set(names)), section
        for case in VECTORS[section]:
            assert (field in case) != bool(case.get("refused")), case["name"]


@pytest.mark.parametrize("case", _vectors("jcs"))
def test_jcs_vectors(case: dict) -> None:
    value = _double(case["bits"]) if "bits" in case else case["input"]
    _expect(case, "output", lambda: jcs(value).decode("utf-8"))


@pytest.mark.parametrize("case", _vectors("params"))
def test_params_vectors(case: dict) -> None:
    _expect(case, "output", lambda: canonical_params(case["params"], case["types"]).decode())


@pytest.mark.parametrize("case", _vectors("pose"))
def test_pose_vectors(case: dict) -> None:
    _expect(case, "output", lambda: jcs(canonical_pose(case["pose"])).decode("utf-8"))


@pytest.mark.parametrize("case", _vectors("recipe"))
def test_recipe_vectors(case: dict) -> None:
    _expect(case, "output", lambda: canonical_recipe(case["source"]).decode("utf-8"))
    if "helpers" in case:
        assert sorted(helpers_called(case["source"])) == case["helpers"]


def test_the_leaf_vectors_cover_this_python() -> None:
    # A leaf case naming a Python applies on that Python only: a new interpreter
    # needs its own cases before its keys are pinned.
    assert any(case.get("python") == PYTHON for case in VECTORS["leaf"])


@pytest.mark.parametrize("case", _vectors("leaf"))
def test_leaf_vectors(case: dict) -> None:
    if case.get("python", PYTHON) != PYTHON:
        pytest.skip(f"a case for Python {case['python']}")
    args = (case["source"], case["params"], case["types"], case["toolchain"])
    _expect(case, "key", lambda: leaf_key(*args))


def _answer(asked: Callable[[], object]) -> object:
    """What ``asked`` returns, or the refusal it raises, as its sentence."""
    try:
        return asked()
    except ItemKeyError as refusal:
        return f"refused: {refusal}"


@pytest.mark.parametrize("case", _vectors("recipe") + _vectors("leaf"))
def test_a_recipe_read_once_answers_every_call_as_its_source_does(case: dict) -> None:
    """A ``Recipe`` stands for its source wherever one is taken: the same text,
    helpers, key or refusal, whichever is asked first and however often. The
    canonical text is written by changing the parsed tree in place, so what
    else is read from that tree must not come to depend on the order."""
    if case.get("python", PYTHON) != PYTHON:
        pytest.skip(f"a case for Python {case['python']}")
    source = case["source"]
    keyed = "toolchain" in case

    def asks(of: object) -> list[Callable[[], object]]:
        calls: list[Callable[[], object]] = [
            lambda: canonical_recipe(of),
            lambda: sorted(helpers_called(of)),
        ]
        if keyed:
            calls.append(lambda: leaf_key(of, case["params"], case["types"], case["toolchain"]))
        return calls

    wanted = [_answer(ask) for ask in asks(source)]
    if isinstance(source, str) and not str(wanted[1]).startswith("refused"):
        for order in itertools.permutations(range(len(wanted))):
            read = read_recipe(source)
            calls = asks(read)
            # Twice over, so an answer kept by the first asking is given again.
            assert {at: _answer(calls[at]) for at in (*order, *order)} == dict(enumerate(wanted))
    else:
        # Not text, or text no parse reads: refused as the source is, when read.
        assert _answer(lambda: read_recipe(source)) == wanted[1]


def test_a_recipe_is_read_by_read_recipe_and_made_no_other_way():
    """What a handle answers for is its source. Made from a source and a tree
    handed in beside it, it would key the tree, which need not be the code
    that runs."""
    import ast

    source = next(case for case in VECTORS["leaf"] if case.get("python", PYTHON) == PYTHON)[
        "source"
    ]

    with pytest.raises(TypeError, match="read_recipe"):
        item_key_module.Recipe(source, ast.parse("result = 1\n"))
    with pytest.raises(TypeError):
        item_key_module.Recipe(source)

    assert canonical_recipe(read_recipe(source)) == canonical_recipe(source)


def test_a_refusal_kept_on_a_recipe_does_not_keep_the_tree_it_was_raised_over(monkeypatch):
    """The refusal is kept so the recipe is not written back again to be
    refused again. Kept as raised, it held the frames it came through, and
    they the whole tree the recipe had just let go: 159 MiB for a script of
    1.25 MiB, for as long as the recipe was held."""
    trees = []

    def refused(tree):
        trees.append(weakref.ref(tree))
        raise item_key_module.ItemKeyError("does not read back as the same program")

    monkeypatch.setattr(item_key_module, "_canonical_of", refused)
    recipe = read_recipe("result = 1\n")

    for _ in range(2):
        with pytest.raises(item_key_module.ItemKeyError, match="does not read back") as raised:
            canonical_recipe(recipe)
        del raised
    gc.collect()

    assert len(trees) == 1 and trees[0]() is None


def test_a_recipe_refused_once_as_too_deep_is_read_again_the_next_time(monkeypatch):
    """How deep the interpreter may still call is the caller's stack at that
    moment, not the recipe: kept on the handle, one such refusal would be the
    handle's answer for good, where asking again of the source can work."""
    source = next(case for case in VECTORS["leaf"] if case.get("python", PYTHON) == PYTHON)[
        "source"
    ]
    real = item_key_module._canonical_of
    deep = [True]

    def too_deep_once(tree):
        if deep.pop() if deep else False:
            raise RecursionError("maximum recursion depth exceeded")
        return real(tree)

    monkeypatch.setattr(item_key_module, "_canonical_of", too_deep_once)
    read = read_recipe(source)

    with pytest.raises(ItemKeyError, match="too deep"):
        canonical_recipe(read)

    assert canonical_recipe(read) == canonical_recipe(source)
    assert helpers_called(read) == helpers_called(source)

    # And where the writing back is what went too deep, which is refused in
    # its own words.
    def unparse_too_deep_once(tree, deep=[True]):  # noqa: B006 - spent once
        if deep:
            deep.pop()
            raise RecursionError("maximum recursion depth exceeded")
        return real_unparse(tree)

    real_unparse = item_key_module.ast.unparse
    monkeypatch.setattr(item_key_module, "_canonical_of", real)
    monkeypatch.setattr(item_key_module.ast, "unparse", unparse_too_deep_once)
    read = read_recipe(source)

    with pytest.raises(ItemKeyError, match="cannot write the recipe back"):
        canonical_recipe(read)
    assert canonical_recipe(read) == canonical_recipe(source)


def test_a_leaf_key_parses_its_source_once_and_shares_that_with_the_helpers(monkeypatch) -> None:
    """Each parse of a kit's script is seconds in which the process doing it does
    nothing else. The key parsed its source three times, for the canonical
    text, the font rule and the helpers, and a caller that asks for the
    helpers first made a fourth: one parse now serves all four. The canonical
    text is read back once more, which is a parse of another text."""
    case = next(case for case in VECTORS["leaf"] if case.get("python", PYTHON) == PYTHON)
    args = (case["params"], case["types"], case["toolchain"])
    parsed: list[str] = []
    compiling = builtins.compile

    def counted(source, *rest, **named):
        parsed.append(source)
        return compiling(source, *rest, **named)

    monkeypatch.setattr(builtins, "compile", counted)

    key = leaf_key(case["source"], *args)
    alone = list(parsed)
    parsed.clear()
    read = read_recipe(case["source"])
    helpers_called(read)
    shared = leaf_key(read, *args)

    monkeypatch.setattr(builtins, "compile", compiling)
    assert key == shared == case["key"]
    assert alone.count(case["source"]) == 1 and len(alone) == 2
    assert parsed.count(case["source"]) == 1 and len(parsed) == 2


@pytest.mark.parametrize("case", _vectors("item"))
def test_item_vectors(case: dict) -> None:
    _expect(case, "key", lambda: item_key(case["document"]))


@pytest.mark.parametrize("case", _vectors("part"))
def test_part_vectors(case: dict) -> None:
    _expect(case, "key", lambda: part_key(case["leaf"], case["solid"]))


def test_the_vectors_name_the_files_the_runtime_part_covers() -> None:
    assert VECTORS["run_and_bake_files"] == list(RUN_AND_BAKE_FILES)


@pytest.mark.parametrize("case", _vectors("runtime"))
def test_runtime_vectors(case: dict) -> None:
    _expect(case, "runtime", lambda: runtime_digest(case["digests"]))


def test_the_runtime_part_is_the_runtime_digest_of_the_files_beside_the_module() -> None:
    package = Path(item_key_module.__file__).parent
    digests = {
        name: hashlib.sha256((package / name).read_bytes()).hexdigest()
        for name in VECTORS["run_and_bake_files"]
    }
    digests[REQUIREMENTS_ENTRY] = requirements_digest()
    assert _parts(toolchain_identity())["runtime"] == runtime_digest(digests)


@pytest.fixture
def requirements_read_again():
    """The requirements' digest read afresh, and again after: it is read once a process."""
    requirements_digest.cache_clear()
    yield
    requirements_digest.cache_clear()


def test_a_release_bumping_only_one_of_build123d_s_requirements_moves_the_toolchain(
    monkeypatch, requirements_read_again
) -> None:
    before = toolchain_identity()
    requirements_digest.cache_clear()
    installed = metadata.version

    def version(name: str) -> str:
        return "0.0.0+bumped" if name == "trianglesolver" else installed(name)

    monkeypatch.setattr(metadata, "version", version)

    assert _parts(toolchain_identity())["runtime"] != _parts(before)["runtime"]


def test_a_requirement_of_a_requirement_is_keyed(monkeypatch, requirements_read_again) -> None:
    from importlib.metadata import distribution

    # mpmath is asked for by sympy alone, not by build123d itself.
    assert not any(r.startswith("mpmath") for r in distribution("build123d").requires or [])
    before = requirements_digest()
    requirements_digest.cache_clear()
    installed = metadata.version
    monkeypatch.setattr(
        metadata, "version", lambda name: "0.0.0+bumped" if name == "mpmath" else installed(name)
    )

    assert requirements_digest() != before


def test_a_requirement_only_an_extra_asks_for_is_not_keyed(
    monkeypatch, requirements_read_again
) -> None:
    before = requirements_digest()
    requirements_digest.cache_clear()
    installed = metadata.version
    # pytest is asked for by build123d's development extra alone.
    monkeypatch.setattr(
        metadata, "version", lambda name: "0.0.0" if name == "pytest" else installed(name)
    )

    assert requirements_digest() == before


@pytest.mark.parametrize("case", _vectors("location"))
def test_location_vectors(case: dict) -> None:
    _expect(case, "output", lambda: jcs(location_pose(case["location"])).decode("utf-8"))
