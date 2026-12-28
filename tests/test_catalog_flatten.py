"""A schema-2 item flattened into one gated script: it builds what the closure builds."""

from __future__ import annotations

import json
import math

import pytest

from cadless.assembly_motion import motion_problems
from cadless.assembly_tree import bake, build_tree
from cadless.catalog import flatten as flatten_module
from cadless.catalog.flatten import FlattenRefused, flatten, flatten_closure
from cadless.catalog.item import item_from_document
from cadless.catalog.tree import closure_of
from cadless.closure import resolve
from cadless.item_key import canonical_pose, canonical_recipe
from cadless.node_tree import LeafNode, Member, MembersNode, to_closure
from cadless.params import apply_param_overrides, extract_params
from cadless.script_runtime import run_script
from cadless.validation import validate_code, validate_recipe
from tests.item_fixtures import IDENTITY, assembly, leaf, member
from tests.test_closure import _key_of

#: The plate a fixture stands on, a jaw and a screw: three recipes, one param each or two.
#: The jaw stands off its own origin, so a turn the wrong way places it elsewhere.
PLATE = "from build123d import *\n\nparams = {'w': 30.0}\n\nresult = Box(params['w'], 20, 4)\n"
JAW = (
    "from build123d import Box, Pos\n\nparams = {'w': 4.0}\n\n"
    "result = Pos(params['w'], 0, 0) * Box(params['w'], 2, 6)\n"
)
SCREW = (
    "import math\nfrom build123d import Cylinder\n\n"
    "params = {'r': 1.0, 'h': 8.0}\n\n"
    "result = Cylinder(params['r'], params['h'] * math.cos(0))\n"
)

#: A quarter turn about z, and one about y, as a canonical pose writes each.
_S, _C = math.sin(math.pi / 4), math.cos(math.pi / 4)
QUARTER = list(canonical_pose([0, 0, 0, 0, 0, _S, _C]))
QUARTER_Y = list(canonical_pose([0, 0, 0, 0, _S, 0, _C]))


def _pose(x: float, y: float, z: float, turn: list[float] = IDENTITY) -> list[float]:
    return list(canonical_pose([x, y, z, *turn[3:]]))


def _float_params(**values: float) -> dict:
    return {name: {"type": "float", "value": value} for name, value in values.items()}


def _fixture_plate() -> tuple[dict, str]:
    """A fixture plate, as three parts on two levels: a plate, and a clamp of a jaw and a
    screw placed on it turned a quarter. Its items by key, and its root's key."""
    plate = leaf("plate", recipe=PLATE, params=_float_params(w=30.0))
    jaw = leaf("jaw", recipe=JAW, params=_float_params(w=4.0))
    screw = leaf("screw", recipe=SCREW, params=_float_params(r=1.0, h=8.0))
    clamp = assembly("clamp", [member("jaw", jaw), member("screw", screw, at=_pose(3, 0, 0))])
    root = assembly(
        "fixture-plate",
        [member("plate", plate), member("clamp", clamp, at=_pose(5, 2, 4, QUARTER))],
    )
    return _items(plate, jaw, screw, clamp, root), root["key"]


def _three_levels() -> tuple[dict, str]:
    """Four parts on three levels: a jaw two groups deep, under two members each turned a
    quarter about another axis and each opened, coming off along x in its own frame; a
    screw beside it; and a pattern of two bolts at the root, which a step names."""
    jaw = leaf("jaw", recipe=JAW, params=_float_params(w=4.0))
    screw = leaf("screw", recipe=SCREW, params=_float_params(r=1.0, h=8.0))
    inner = assembly(
        "inner",
        [
            member("jaw", jaw, release=[1.0, 0.0, 0.0]),
            member("screw", screw, at=_pose(0, 6, 0), release=[0.0, 1.0, 0.0]),
        ],
    )
    outer = assembly("outer", [member("inner", inner, at=_pose(2, 0, 0, QUARTER_Y), use="opened")])
    root = assembly(
        "rig",
        [
            member("outer", outer, at=_pose(0, 0, 9, QUARTER), use="opened"),
            member("bolt", screw, pattern=[_pose(20, 0, 0), _pose(30, 0, 0)]),
        ],
        steps=[{"instruction": "Fit the bolts", "members": ["bolt"], "pose": {}}],
    )
    return _items(jaw, screw, inner, outer, root), root["key"]


def _items(*documents: dict) -> dict:
    return {document["key"]: item_from_document(document) for document in documents}


def _one(recipe: str, **params: float) -> tuple[dict, str]:
    """A root placing one leaf built by ``recipe``."""
    piece = leaf("piece", recipe=recipe, params=_float_params(**params))
    root = assembly("one", [member("piece", piece)])
    return _items(piece, root), root["key"]


def _built(code: str):
    return build_tree(run_script(code, "<flattened>")["result"])


def _width_alone(recipe: str, params: dict) -> float:
    result = run_script(apply_param_overrides(recipe, params), "<leaf>")["result"]
    return result.bounding_box().size.X


def _grouping(group_ids) -> list[tuple[int, ...]]:
    """Group ids renumbered by first appearance: which parts share a group, not its number."""
    seen: dict[int, int] = {}
    return [tuple(seen.setdefault(g, len(seen)) for g in ids) for ids in group_ids]


def _alone(recipe: str, params: dict, location: list[float]):
    """``recipe`` built on its own with ``params`` and moved by a closure part's location."""
    from build123d import Solid
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.gp import gp_Trsf

    result = run_script(apply_param_overrides(recipe, params), "<leaf>")["result"]
    (solid,) = result.solids()
    moved = gp_Trsf()
    moved.SetValues(*location)
    return Solid(BRepBuilderAPI_Transform(bake(solid, 1.0).wrapped, moved, True).Shape())


def _same_solid(built, expected) -> bool:
    a, b = built.bounding_box(), expected.bounding_box()
    return math.isclose(built.volume, expected.volume, rel_tol=1e-9) and all(
        math.isclose(x, y, abs_tol=1e-6)
        for x, y in zip((*a.min, *a.max), (*b.min, *b.max), strict=True)
    )


# --- it builds what its closure builds -----------------------------------------------


@pytest.mark.parametrize("tree", [_fixture_plate, _three_levels], ids=["two-levels", "three"])
def test_the_script_builds_the_closures_parts_named_grouped_and_placed_as_it_places_them(tree):
    items, root = tree()
    resolved = resolve(closure_of(items, root), root, _key_of)

    built = _built(flatten(items, root).code)

    assert [(p.name, list(p.path)) for p in built.parts] == [
        (p["name"], p["path"]) for p in resolved.parts
    ]
    assert _grouping(p.group_ids for p in built.parts) == _grouping(
        p["group_ids"] for p in resolved.parts
    )
    for part, closure_part in zip(built.parts, resolved.parts, strict=True):
        leaf_built = resolved.leaves[closure_part["solid"]]
        expected = _alone(leaf_built.recipe, leaf_built.params, closure_part["location"])
        assert _same_solid(part.solid, expected), part.name


def test_the_fixture_plate_reads_back_as_three_parts_on_two_levels():
    items, root = _fixture_plate()

    built = _built(flatten(items, root).code)

    assert [(p.name, list(p.path)) for p in built.parts] == [
        ("plate", []),
        ("jaw", ["clamp"]),
        ("screw", ["clamp"]),
    ]


def test_each_part_is_built_from_the_leaf_the_closure_keys_it_by():
    items, root = _fixture_plate()
    resolved = resolve(closure_of(items, root), root, _key_of)

    flat = flatten(items, root)

    literal = extract_params(flat.code)
    assert literal == flat.params
    keys = []
    for ordinal in range(len(flat.parts)):
        built = flat.leaves[flat.parts[ordinal]]
        params = {name: literal[at] for name, at in built.keys.items()}
        keys.append(_key_of(built.recipe, params, built.types)[0])
    assert keys == [resolved.leaves[p["solid"]].key for p in resolved.parts]


def test_the_flattened_script_passes_the_gate_a_generated_script_and_a_recipe_pass():
    items, root = _fixture_plate()

    code = flatten(items, root).code

    assert validate_code(code).reasons == []
    assert validate_recipe(code).reasons == []


def test_a_leaf_that_builds_two_solids_fails_the_build_saying_so():
    items, root = _one(
        "from build123d import *\nparams = {'w': 1.0}\n"
        "result = Box(params['w'], 1, 1) + Pos(5, 0, 0) * Box(1, 1, 1)\n",
        w=1.0,
    )

    code = flatten(items, root).code

    with pytest.raises(ValueError, match="exactly one solid"):
        run_script(code, "<flattened>")


# --- params: each leaf its own -----------------------------------------------------


def test_placements_differing_only_in_params_build_their_own_solids_and_copies_share_one():
    bar = leaf("bar", recipe=JAW, params=_float_params(w=4.0))
    other = leaf("other", recipe=PLATE, params=_float_params(w=4.0))
    root = assembly(
        "rack",
        [
            member("narrow", bar),
            member("wide", bar, params={"w": 9}, at=_pose(0, 10, 0)),
            member("plate", other, at=_pose(0, 40, 0)),
            member("bolt", bar, pattern=[_pose(20, 0, 0), _pose(30, 0, 0)]),
        ],
    )
    items = _items(bar, other, root)

    flat = flatten(items, root["key"])
    tree = _built(flat.code)

    assert [p.name for p in tree.parts] == ["narrow", "wide", "plate", "bolt[0]", "bolt[1]"]
    widths = [p.solid.bounding_box().size.X for p in tree.parts]
    assert widths == pytest.approx([4.0, 9.0, 4.0, 4.0, 4.0])
    # The narrow bar and both bolts are one leaf, built once; the wide bar another.
    assert flat.parts == (0, 1, 2, 0, 0)
    assert len(flat.leaves) == 3


def test_a_leaf_that_writes_into_its_params_changes_no_other_leaf():
    grows = (
        "from build123d import Box\n\nparams = {'w': 1.0}\n\n"
        "params['w'] = params['w'] * 2\nresult = Box(params['w'], 1, 1)\n"
    )
    piece = leaf("piece", recipe=grows, params=_float_params(w=1.0))
    root = assembly(
        "pair",
        [member("small", piece), member("large", piece, params={"w": 3.0}, at=_pose(10, 0, 0))],
    )

    tree = _built(flatten(_items(piece, root), root["key"]).code)

    assert [p.solid.bounding_box().size.X for p in tree.parts] == pytest.approx([2.0, 6.0])


def test_each_param_name_is_written_once_a_leaf_and_once_for_its_recipe():
    name = "a_long_parameter_name"
    recipe = f"from build123d import Box\nparams = {{'{name}': 1.0}}\nresult = Box(params['{name}'], 1, 1)\n"
    piece = leaf("piece", recipe=recipe, params={name: {"type": "float", "value": 1.0}})
    root = assembly(
        "row",
        [
            member(f"p{n}", piece, params={name: float(n + 1)}, at=_pose(10 * n, 0, 0))
            for n in range(3)
        ],
    )

    code = flatten(_items(piece, root), root["key"]).code

    assert code.count(name) == 3 + 1 + 1  # the literal, the recipe's names, its function


def test_a_tree_whose_params_would_pass_the_cap_is_refused_before_a_recipe_is_read(monkeypatch):
    monkeypatch.setattr(flatten_module, "MOST_SCRIPT_BYTES", 200)

    # Ungated, so reading it would refuse it for that instead; under the cap
    # itself, and past it by its declared value alone.
    def unreached(*args, **kwargs):
        raise AssertionError("resolved a tree already past the cap")

    monkeypatch.setattr(flatten_module, "resolve", unreached)
    recipe = "import os\nfrom build123d import Box\nparams = {'tag': 'p'}\nresult = Box(1, 1, 1)\n"
    piece = leaf("piece", recipe=recipe, params={"tag": {"type": "str", "value": "t" * 300}})
    root = assembly("one", [member("piece", piece)])

    with pytest.raises(FlattenRefused, match="more than 200 bytes"):
        flatten(_items(piece, root), root["key"])


def test_a_tree_whose_parts_would_pass_the_cap_is_refused(monkeypatch):
    # Above what is counted before writing, below what is written.
    monkeypatch.setattr(flatten_module, "MOST_SCRIPT_BYTES", 4500)
    bar = leaf("bar", recipe=JAW, params=_float_params(w=4.0))
    root = assembly("row", [member("bolt", bar, pattern=[_pose(10 * n, 0, 0) for n in range(40)])])

    with pytest.raises(FlattenRefused, match="more than 4500 bytes"):
        flatten(_items(bar, root), root["key"])


def test_the_prefix_on_every_line_is_counted_before_a_line_is_written(monkeypatch):
    # Past the cap only once the prefix each part and call line writes is counted.
    monkeypatch.setattr(flatten_module, "MOST_SCRIPT_BYTES", 4000)

    def unwritten(*args, **kwargs):
        raise AssertionError("wrote a script already past the cap")

    monkeypatch.setattr(flatten_module, "_Script", unwritten)
    bar = leaf("bar", recipe=JAW, params=_float_params(w=4.0))
    root = assembly("row", [member("bolt", bar, pattern=[_pose(0, 0, 0) for _ in range(40)])])

    with pytest.raises(FlattenRefused, match="more than 4000 bytes"):
        flatten(_items(bar, root), root["key"])


def _deep_chain() -> tuple[dict, str]:
    """Two leaves sixteen groups deep: a jaw and a pattern of eight screws."""
    jaw = leaf("jaw", recipe=JAW, params=_float_params(w=4.0))
    screw = leaf("screw", recipe=SCREW, params=_float_params(r=1.0, h=8.0))
    inner = assembly(
        "l0", [member("jaw", jaw), member("screw", screw, pattern=[_pose(0, 0, 0)] * 8)]
    )
    documents = [jaw, screw, inner]
    for depth in range(1, 16):
        inner = assembly(f"l{depth}", [member(f"m{depth}", inner)])
        documents.append(inner)
    return _items(*documents), inner["key"]


def test_a_tree_the_cap_holds_exactly_still_flattens(monkeypatch):
    # What is counted before writing is never more than what is written: here a
    # part line counted 129 bytes long, or a group indented one line more, would
    # count past it.
    items, root = _deep_chain()
    written = len(flatten(items, root).code.encode())
    monkeypatch.setattr(flatten_module, "MOST_SCRIPT_BYTES", written)

    assert len(flatten(items, root).code.encode()) == written


def test_what_a_deep_tree_brings_is_counted_in_full_before_a_line_is_written(monkeypatch):
    # A byte under what is counted for it whatever its recipes share: the larger of
    # its two recipes, its two calls, its nine parts and sixteen groups, each with
    # the prefix as often as it is written. Leaving out any of them, or the prefix
    # anywhere, counts it under the cap. The smaller recipe is not counted here:
    # what it holds could be written once with the larger one's.
    monkeypatch.setattr(flatten_module, "MOST_SCRIPT_BYTES", 8301 - len(JAW.encode()))

    def unwritten(*args, **kwargs):
        raise AssertionError("wrote a script already past the cap")

    monkeypatch.setattr(flatten_module, "_Script", unwritten)
    items, root = _deep_chain()

    with pytest.raises(FlattenRefused, match=f"more than {8301 - len(JAW.encode())} bytes"):
        flatten(items, root)


def test_a_recipe_naming_a_prefix_of_more_digits_than_any_count_still_flattens():
    # More digits than Python reads as one integer; no prefix the script picks is spelled so.
    name = "_flat" + "1" * 5000 + "_x"
    recipe = (
        f"from build123d import Box\nparams = {{'w': 1.0}}\n{name} = 1\n"
        f"result = Box(params['w'] * {name}, 1, 1)\n"
    )
    items, root = _one(recipe, w=1.0)

    assert "_flat_one(" in flatten(items, root).code


def test_a_recipes_long_names_do_not_lengthen_the_names_the_script_writes():
    long = "_flat_" + "_" * 2000
    recipe = (
        f"from build123d import Box\nparams = {{'w': 1.0}}\n{long} = 1\n"
        f"result = Box(params['w'] * {long}, 1, 1)\n"
    )
    piece = leaf("piece", recipe=recipe, params=_float_params(w=1.0))
    root = assembly(
        "row", [member("bolt", piece, pattern=[_pose(10 * n, 0, 0) for n in range(50)])]
    )

    code = flatten(_items(piece, root), root["key"]).code

    # The recipe once, and fifty part lines of their own size, whatever its names.
    assert len(code) < len(recipe) + 50 * 200


def test_a_tree_whose_literal_would_pass_the_cap_is_refused_before_a_line_is_written(
    monkeypatch,
):
    # Past the cap by the literal's entries alone: without them the script is half of it.
    monkeypatch.setattr(flatten_module, "MOST_SCRIPT_BYTES", 3000)

    def unwritten(*args, **kwargs):
        raise AssertionError("wrote a script already past the cap")

    monkeypatch.setattr(flatten_module, "_Script", unwritten)
    # Every leaf's params are keyed by its path, three long names deep.
    recipe = (
        "from build123d import Box\nparams = {'a': 1.0, 'b': 1.0, 'c': 1.0}\n"
        "result = Box(params['a'], params['b'], params['c'])\n"
    )
    piece = leaf("piece", recipe=recipe, params=_float_params(a=1.0, b=1.0, c=1.0))
    inner = assembly(
        "inner",
        [
            member(f"p{n}", piece, params={"a": float(n + 1)}, at=_pose(10 * n, 0, 0))
            for n in range(4)
        ],
    )
    middle = assembly("middle", [member("m" * 100, inner)])
    root = assembly("deep", [member("r" * 100, middle)])

    with pytest.raises(FlattenRefused, match="more than 3000 bytes"):
        flatten(_items(piece, inner, middle, root), root["key"])


@pytest.mark.parametrize(
    "binding",
    [
        "_flat_params = 3\n",
        "try:\n    raise ValueError\nexcept ValueError as _flat_params:\n    pass\n",
    ],
    ids=["assigned", "except-as"],
)
def test_a_recipe_naming_what_the_script_names_its_own_still_builds_as_alone(binding):
    recipe = (
        "from build123d import Box\n\nparams = {'w': 2.0}\n\n"
        + binding
        + "result = Box(params['w'] * 3, 1, 1)\n"
    )
    items, root = _one(recipe, w=2.0)

    tree = _built(flatten(items, root).code)

    assert tree.parts[0].solid.bounding_box().size.X == pytest.approx(6.0)


#: A recipe binding what the script would name its params, to a value of its own.
_CAPTURES = (
    "from build123d import Box\nparams = {'w': 2.0}\n_flat_params = {'w': 5.0}\n"
    "result = Box(params['w'], 1, 1)\n"
)


@pytest.mark.parametrize(
    "other",
    [
        "import math\nfrom build123d import Box\nparams = {'w': 2.0}\n"
        "result = Box(params['w'] * math.cos(0), 1, 1)\n",
        "# first\nfrom build123d import Box\nparams = {'w': 2.0}\nresult = Box(params['w'], 1, 1)\n",
    ],
    ids=["sorting-first", "sorting-last"],
)
def test_every_recipe_is_read_for_the_names_the_script_may_not_take(other):
    # The capturing recipe sorts before the other one, then after it.
    assert (_CAPTURES < other) == ("math" in other)
    captures = leaf("captures", recipe=_CAPTURES, params=_float_params(w=2.0))
    plain = leaf("plain", recipe=other, params=_float_params(w=2.0))
    root = assembly("pair", [member("a", captures), member("b", plain, at=_pose(10, 0, 0))])

    tree = _built(flatten(_items(captures, plain, root), root["key"]).code)

    assert [p.solid.bounding_box().size.X for p in tree.parts] == pytest.approx([2.0, 2.0])


def test_the_script_takes_the_least_prefix_no_recipe_name_starts_with():
    items, root = _one(
        "from build123d import Box\nparams = {'w': 2.0}\n_flat_x = 1\n"
        "_flat1_params = {'w': 5.0}\nresult = Box(params['w'] * _flat_x, 1, 1)\n",
        w=2.0,
    )

    tree = _built(flatten(items, root).code)

    assert tree.parts[0].solid.bounding_box().size.X == pytest.approx(2.0)


# --- one run for every leaf ---------------------------------------------------------


def test_a_star_import_binds_only_its_own_leafs_names():
    # The builtin pow of two ints is an int, which range takes; math's is a float.
    counts = (
        "from build123d import *\nparams = {'n': 3}\n"
        "result = Box(len(list(range(pow(params['n'], 1)))), 1, 1)\n"
    )
    trig = (
        "from math import *\nfrom build123d import Box\nparams = {'w': 2.0}\n"
        "result = Box(params['w'] * cos(0), 1, 1)\n"
    )
    a = leaf("a", recipe=counts, params={"n": {"type": "int", "value": 3}})
    b = leaf("b", recipe=trig, params=_float_params(w=2.0))
    root = assembly("two", [member("b", b), member("a", a, at=_pose(10, 0, 0))])

    tree = _built(flatten(_items(a, b, root), root["key"]).code)

    assert [p.solid.bounding_box().size.X for p in tree.parts] == pytest.approx(
        [_width_alone(trig, {"w": 2.0}), _width_alone(counts, {"n": 3})]
    )


@pytest.mark.parametrize(
    "line",
    [
        "UNITS_PER_METER[Unit.MM] = 2000",
        "UNITS_PER_METER.update({})",
        "table = UNITS_PER_METER",
        "Box.label = 'shared'",
        "UNITS_PER_METER |= {Unit.MM: 2000}",
        "del UNITS_PER_METER",
    ],
    ids=["entry", "method", "alias", "attribute", "augmented", "deleted"],
)
def test_a_leaf_that_could_change_what_another_leaf_imports_is_refused(line):
    items, root = _one(
        f"from build123d import *\nparams = {{'w': 1.0}}\n{line}\nresult = Box(params['w'], 1, 1)\n",
        w=1.0,
    )

    with pytest.raises(FlattenRefused, match="'(UNITS_PER_METER|Box)'"):
        flatten(items, root)


#: A recipe that keeps a build context open past its call: a generator suspended
#: inside ``with BuildPart()`` and ``with Locations(...)``, kept alive by a cycle
#: through its own frame. Alone it builds at x = 0; any leaf built after it in one
#: script would be built inside that context, at x = 100.
HOLDS = (
    "from build123d import Box, BuildPart, Locations\n"
    "params = {'w': 1.0}\nresult = Box(params['w'], 1, 1)\n"
    "def hold():\n    with BuildPart():\n        with Locations((100, 0, 0)):\n"
    "            me = yield 0\n            yield me\n"
    "held = hold()\nnext(held)\nheld.send(held)\n"
)
PLAIN = "from build123d import Box\nparams = {'w': 2.0}\nresult = Box(params['w'], 1, 1)\n"


def test_a_leaf_that_could_hold_a_build_open_for_the_leaves_after_it_is_refused():
    assert validate_recipe(HOLDS).ok and validate_recipe(PLAIN).ok
    a = leaf("a", recipe=HOLDS, params=_float_params(w=1.0))
    b = leaf("b", recipe=PLAIN, params=_float_params(w=2.0))
    root = assembly("pair", [member("a", a), member("b", b, at=_pose(0, 10, 0))])

    with pytest.raises(FlattenRefused, match="recipe of 'a' holds a yield"):
        flatten(_items(a, b, root), root["key"])


@pytest.mark.parametrize(
    "lines",
    [
        "import build123d\nt = build123d.UNITS_PER_METER\n",
        "import build123d\nview = build123d\ntable = view.UNITS_PER_METER\n"
        "table[view.Unit.MM] = 10.0\n",
        "import build123d as b3d\nview = b3d\n",
        "import build123d\nlabels = [build123d]\n",
    ],
    ids=["a-shared-attribute", "an-alias-writing-it", "an-alias-of-an-alias", "in-a-list"],
)
def test_a_leaf_using_a_module_other_than_to_read_an_attribute_of_it_is_refused(lines):
    items, root = _one(
        f"from build123d import Box\nparams = {{'w': 1.0}}\n{lines}result = Box(params['w'], 1, 1)\n",
        w=1.0,
    )

    with pytest.raises(FlattenRefused, match="'(build123d|b3d)"):
        flatten(items, root)


def test_a_leaf_rebinding_a_module_name_it_imports_is_not_taken_for_a_use_of_the_module():
    # Binding the name again hands the module to nothing: only a read of it can.
    items, root = _one(
        "from build123d import Box\nimport build123d\nparams = {'w': 1.0}\n"
        "build123d = None\nresult = Box(params['w'], 1, 1)\n",
        w=1.0,
    )

    assert flatten(items, root).parts == (0,)


def test_a_leaf_binding_a_runtime_name_it_never_uses_is_flattened():
    # Bound inside an if, so where it is bound cannot be told from the text; with
    # no use of it, there is nothing a use could find otherwise in a function.
    items, root = _one(
        "from build123d import Box\nparams = {'w': 1.0}\n"
        "if params['w'] > 0:\n    max = 1\nresult = Box(params['w'], 1, 1)\n",
        w=1.0,
    )

    assert flatten(items, root).parts == (0,)


def test_a_recipe_placed_with_many_params_is_read_once(monkeypatch):
    read = []

    def counted(recipe):
        read.append(recipe)
        return canonical_recipe(recipe)

    monkeypatch.setattr("cadless.catalog.flatten.canonical_recipe", counted)
    peg = leaf("peg", recipe=PLAIN, params=_float_params(w=1.0))
    placed = [
        member(f"p{i}", peg, params={"w": float(i + 1)}, at=_pose(10 * i, 0, 0)) for i in range(4)
    ]
    root = assembly("row", placed)

    flat = flatten(_items(peg, root), root["key"])

    assert (flat.parts, len(read)) == ((0, 1, 2, 3), 1)


def test_recipes_differing_only_in_a_comment_are_one_leaf_as_in_the_closure():
    a = leaf("a", recipe=PLAIN, params=_float_params(w=2.0))
    b = leaf("b", recipe=PLAIN + "# the same leaf\n", params=_float_params(w=2.0))
    root = assembly("pair", [member("a", a), member("b", b, at=_pose(10, 0, 0))])
    items = _items(a, b, root)

    flat = flatten(items, root["key"])
    resolved = resolve(closure_of(items, root["key"]), root["key"], _key_of)

    assert flat.parts == tuple(part["solid"] for part in resolved.parts) == (0, 0)
    assert len(flat.leaves) == 1


@pytest.mark.parametrize(
    "type_parameter",
    ["_flat_params", "**_flat_params", "*_flat_params"],
    ids=["type-var", "param-spec", "type-var-tuple"],
)
def test_a_type_parameter_named_as_the_script_names_its_own_still_builds_as_alone(type_parameter):
    recipe = (
        f"from build123d import Box\nparams = {{'w': 2.0}}\n"
        f"def g[{type_parameter}]():\n    return params['w']\nresult = Box(g(), 1, 1)\n"
    )
    assert validate_recipe(recipe).ok
    items, root = _one(recipe, w=2.0)

    tree = _built(flatten(items, root).code)

    assert tree.parts[0].solid.bounding_box().size.X == pytest.approx(
        _width_alone(recipe, {"w": 2.0})
    )


def test_a_star_import_is_written_out_as_the_names_its_recipe_uses_and_no_others():
    items, root = _one(PLATE, w=30.0)

    code = flatten(items, root).code

    assert "    from build123d import Box\n" in code


def test_a_turn_writes_no_negative_zero():
    # -0.0 and 0.0 place alike, so each is written as 0.0: one placement, one text.
    assert flatten_module._text((-0.0, 1, -2.5)) == "(0.0, 1.0, -2.5)"


def test_a_leaf_reading_an_entry_of_a_shared_value_builds_as_alone():
    reads = (
        "from build123d import *\nparams = {'w': 100.0}\n"
        "result = Box(UNITS_PER_METER[Unit.MM] / params['w'], 1, 1)\n"
    )
    items, root = _one(reads, w=100.0)

    tree = _built(flatten(items, root).code)

    assert tree.parts[0].solid.bounding_box().size.X == pytest.approx(
        _width_alone(reads, {"w": 100.0})
    )


@pytest.mark.parametrize(
    "recipe",
    [
        "from build123d import *\nparams = {'w': 2.0}\n"
        "row = [Pos(3 * i, 0, 0) * Box(params['w'], 1, 1) for i in range(2)]\n"
        "result = row[0]\nfor i in range(1, 2):\n    result = result + row[i]\n"
        "result = result.solids()[0]\n",
        "from build123d import *\nparams = {'w': 2.0}\n"
        "for Pos in [Pos(1, 0, 0)]:\n    result = Pos * Box(params['w'], 1, 1)\n",
        "params = {'w': 2.0}\nside = 2\nfrom build123d import *\n"
        "result = Box(params['w'], side, 1)\n",
        "from build123d import *\nparams = {'w': 2.0}\n"
        "def bar(x):\n    return Box(x, depth, 1)\ndepth = 1.0\nresult = bar(params['w'])\n",
        "from math import *\nfrom build123d import *\nparams = {'w': 2.0}\n"
        "result = Box(params['w'] * pow(1, 1), 1, 1)\n",
        "from math import pow\nfrom build123d import *\nparams = {'w': 2.0}\n"
        "result = Box(params['w'] * pow(1, 1), 1, 1)\n",
        "from build123d import *\nparams = {'w': 2.0}\n"
        "slice = Box(params['w'], 1, 1)\nresult = slice\n",
        "from build123d import *\nparams = {'w': 2.0}\n"
        "sum = 0\nfor h in [params['w']]:\n    sum += h\nresult = Box(sum, 1, 1)\n",
        "from build123d import *\nparams = {'w': 2.0}\n"
        "w = 0\nfor round in [params['w']]:\n    w = round\nresult = Box(w, 1, 1)\n",
        "from build123d import *\nparams = {'w': 2.0}\n"
        "xs = [len for len in [params['w']]]\nresult = Box(xs[0], 1, 1)\n",
        "from build123d import *\nparams = {'w': 2.0}\n"
        "def f(max):\n    return max\nresult = Box(f(params['w']), 1, 1)\n",
    ],
    ids=[
        "comprehension-target",
        "imported-name-rebound",
        "star-import-after-code",
        "helper-defined-before-what-it-reads",
        "builtin-imported-by-star-first",
        "builtin-imported-by-name-first",
        "builtin-assigned-first",
        "builtin-accumulated",
        "builtin-as-a-loop-variable",
        "builtin-as-a-comprehension-target",
        "builtin-as-an-argument",
    ],
)
def test_a_leaf_whose_names_resolve_alike_in_a_function_builds_as_alone(recipe):
    items, root = _one(recipe, w=2.0)

    tree = _built(flatten(items, root).code)

    assert tree.parts[0].solid.bounding_box().size.X == pytest.approx(
        _width_alone(recipe, {"w": 2.0})
    )


# --- a solid item --------------------------------------------------------------------


def test_a_solid_item_flattens_to_its_recipe_run_with_its_declared_values():
    plate = leaf("plate", recipe=PLATE, params=_float_params(w=12))

    flat = flatten(_items(plate), plate["key"])

    assert extract_params(flat.code) == {"w": 12.0}
    assert _built(flat.code).parts[0].solid.bounding_box().size.X == pytest.approx(12.0)
    assert flat.motion is None


def test_a_solid_item_whose_recipe_the_gate_refuses_is_refused():
    plate = leaf(
        "plate",
        recipe="import os\nfrom build123d import Box\nparams = {'w': 1.0}\nresult = Box(1, 1, 1)\n",
        params=_float_params(w=1.0),
    )

    with pytest.raises(FlattenRefused, match="gate"):
        flatten(_items(plate), plate["key"])


def test_a_solid_item_is_gated_as_its_declared_values_write_it():
    # The literal's own value passes; the declared one formats a repr, which a recipe may not.
    recipe = "from build123d import Box\nparams = {'tag': 'plain'}\nresult = Box(1, 1, 1)\n"
    plate = leaf("plate", recipe=recipe, params={"tag": {"type": "str", "value": "as %r"}})

    with pytest.raises(FlattenRefused, match="gate"):
        flatten(_items(plate), plate["key"])


# --- motion, version 1 over leaf ordinals -------------------------------------------


def test_a_member_put_on_whole_carries_its_parts_along_its_own_release():
    plate = leaf("plate", recipe=PLATE, params=_float_params(w=30.0))
    jaw = leaf("jaw", recipe=JAW, params=_float_params(w=4.0))
    screw = leaf("screw", recipe=SCREW, params=_float_params(r=1.0, h=8.0))
    clamp = assembly(
        "clamp",
        [member("jaw", jaw), member("screw", screw, at=_pose(3, 0, 0), release=[1.0, 0.0, 0.0])],
    )
    root = assembly(
        "fixture-plate",
        [
            member("plate", plate),
            member("clamp", clamp, at=_pose(5, 2, 4, QUARTER), release=[0.0, 0.0, 1.0]),
        ],
        steps=[{"instruction": "Fit the clamp", "members": ["clamp"], "pose": {}}],
    )

    flat = flatten(_items(plate, jaw, screw, clamp, root), root["key"])

    motion = flat.motion
    assert motion_problems(motion, range(3)) == []
    assert json.loads(flat.assembly_json()) == motion
    # The clamp's step first, its two leaves at once; the plate, named by no step, after.
    assert motion["order"] == [1, 2, 0]
    assert motion["steps"] == [[1, 2], [0]]
    assert motion["releases"][0] == []
    assert motion["releases"][1] == pytest.approx([0.0, 0.0, 1.0])
    assert motion["releases"][2] == pytest.approx([0.0, 0.0, 1.0])


def test_an_opened_members_parts_come_off_along_their_own_releases_turned_into_the_world():
    items, root = _three_levels()
    resolved = resolve(closure_of(items, root), root, _key_of)

    motion = flatten(items, root).motion

    # The jaw comes off along x in its frame and the screw along y: in the world, the first
    # and second columns of the turn the closure places each by.
    jaw, screw = (resolved.parts[n]["location"] for n in (0, 1))
    assert motion["releases"][0] == pytest.approx([jaw[0], jaw[4], jaw[8]], abs=1e-6)
    assert motion["releases"][1] == pytest.approx([screw[1], screw[5], screw[9]], abs=1e-6)
    assert motion_problems(motion, range(4)) == []


def test_where_every_placement_is_opened_a_part_comes_off_along_its_nearest_release():
    jaw = leaf("jaw", recipe=JAW, params=_float_params(w=4.0))
    inner = assembly("inner", [member("jaw", jaw, release=[1.0, 0.0, 0.0], use="opened")])
    root = assembly("outer", [member("inner", inner, release=[0.0, 0.0, 1.0], use="opened")])

    motion = flatten(_items(jaw, inner, root), root["key"]).motion

    assert motion["releases"] == [pytest.approx([1.0, 0.0, 0.0])]


def test_a_step_naming_a_pattern_puts_on_every_copy_of_it():
    items, root = _three_levels()

    motion = flatten(items, root).motion

    assert motion["steps"] == [[2, 3], [0, 1]]


def test_a_tree_stating_no_release_has_no_motion():
    items, root = _fixture_plate()

    flat = flatten(items, root)

    assert flat.motion is None
    assert flat.assembly_json() is None


def test_a_release_of_no_length_is_no_heading():
    jaw = leaf("jaw", recipe=JAW, params=_float_params(w=4.0))
    root = assembly(
        "pair",
        [member("a", jaw, release=[0.0, 0.0, 0.0]), member("b", jaw, at=_pose(10, 0, 0))],
        steps=[{"instruction": "Fit a", "members": ["a"], "pose": {}}],
    )

    assert flatten(_items(jaw, root), root["key"]).motion is None


# --- refused ---------------------------------------------------------------------------


def test_a_tree_past_the_cap_is_refused_before_it_is_resolved(monkeypatch):
    # Past it by one recipe alone, which nothing shared with another takes out.
    assert len(SCREW.encode()) > 100
    monkeypatch.setattr(flatten_module, "MOST_CODE_BYTES", 100)

    def unreached(*args, **kwargs):
        raise AssertionError("resolved a tree already past the cap")

    monkeypatch.setattr(flatten_module, "resolve", unreached)
    items, root = _fixture_plate()

    with pytest.raises(FlattenRefused, match="more than 100 bytes"):
        flatten(items, root)


def test_a_solid_item_is_held_to_the_cap_in_bytes_not_characters(monkeypatch):
    monkeypatch.setattr(flatten_module, "MOST_CODE_BYTES", 400)
    # Under 400 characters, over 400 bytes.
    recipe = PLATE + "# " + "\u20ac" * 150 + "\n"
    plate = leaf("plate", recipe=recipe, params=_float_params(w=30.0))

    with pytest.raises(FlattenRefused, match="more than 400 bytes"):
        flatten(_items(plate), plate["key"])


def test_a_solid_item_is_held_to_the_cap_as_its_declared_values_are_written(monkeypatch):
    monkeypatch.setattr(flatten_module, "MOST_CODE_BYTES", 400)
    # Two hundred characters, each written as four: under the cap as declared, past it
    # as written into the recipe.
    recipe = "from build123d import Box\nparams = {'tag': 'p'}\nresult = Box(1, 1, 1)\n"
    plate = leaf("plate", recipe=recipe, params={"tag": {"type": "str", "value": "\x01" * 200}})

    with pytest.raises(FlattenRefused, match="more than 400 bytes"):
        flatten(_items(plate), plate["key"])


def test_a_leaf_is_named_in_the_literal_by_the_first_part_it_builds():
    bar = leaf("bar", recipe=JAW, params=_float_params(w=4.0))
    root = assembly("pair", [member("first", bar), member("second", bar, at=_pose(10, 0, 0))])

    flat = flatten(_items(bar, root), root["key"])

    assert flat.params == {"first:w": 4.0}


def test_a_placed_value_the_gate_refuses_is_refused_with_the_script():
    # The recipe's own literal passes; the value it is placed with formats a repr.
    recipe = "from build123d import Box\nparams = {'tag': 'plain'}\nresult = Box(1, 1, 1)\n"
    tagged = leaf("tagged", recipe=recipe, params={"tag": {"type": "str", "value": "plain"}})
    root = assembly("one", [member("tagged", tagged, params={"tag": "as %r"})])

    with pytest.raises(FlattenRefused, match="the script written does not pass"):
        flatten(_items(tagged, root), root["key"])


def test_a_tree_the_closure_refuses_is_refused():
    jaw = leaf("jaw", recipe=JAW, params=_float_params(w=4.0))
    root = assembly("loose", [member("jaw", jaw)])

    with pytest.raises(FlattenRefused, match="not in the tree"):
        flatten(_items(root), root["key"])


@pytest.mark.parametrize(
    ("recipe", "refusal"),
    [
        (
            "from build123d import *\nparams = {'w': 1.0}\n"
            "width = abs(-params['w'])\nabs = 1\nresult = Box(width, abs, 1)\n",
            "binds 'abs'",
        ),
        (
            "from build123d import *\nparams = {'w': 1.0}\n"
            "for abs in [abs(-params['w'])]:\n    result = Box(abs, 1, 1)\n",
            "binds 'abs'",
        ),
        (
            "from build123d import *\nparams = {'w': 1.0}\n"
            "def make():\n    return Box(abs(-params['w']), 1, 1)\n"
            "result = make()\nabs = 1\n",
            "binds 'abs'",
        ),
        (
            "from build123d import *\nparams = {'w': 1.0}\n"
            "try:\n    w = max(params['w'], 1.0)\n    max = None\n"
            "except Exception:\n    w = 5.0\nresult = Box(w, 1, 1)\n",
            "binds 'max'",
        ),
        (
            "from build123d import *\nparams = {'w': 1.0}\n"
            "if params['w'] > 0:\n    w = max(params['w'], 1.0)\n    max = None\n"
            "result = Box(w, 1, 1)\n",
            "binds 'max'",
        ),
        (
            "from build123d import *\nparams = {'w': 1.0}\n"
            "w = max(params['w'], 1.0)\nk = (max := 3)\nresult = Box(w, 1, 1)\n",
            "binds 'max'",
        ),
        (
            "from build123d import *\nparams = {'w': 1.0}\n"
            "w = max(params['w'], 1.0)\nys = [(max := y) for y in [1]]\nresult = Box(w, 1, 1)\n",
            "binds 'max'",
        ),
        (
            "from build123d import *\nparams = {'w': 1.0}\n"
            "try:\n    k = 1\nexcept Exception as max:\n    k = 2\n"
            "result = Box(max(params['w'], 1.0), 1, 1)\n",
            "binds 'max'",
        ),
        (
            "from build123d import *\nparams = {'w': 1.0}\n"
            "w = round(params['w'])\nfrom math import floor as round\nresult = Box(w, 1, 1)\n",
            "binds 'round'",
        ),
        (
            "from build123d import *\nparams = {'w': 1.0}\n"
            "max: int\nresult = Box(max(params['w'], 1.0), 1, 1)\n",
            "binds 'max'",
        ),
        (
            "from build123d import *\nparams = {'w': 1.0}\n"
            "w = len([params['w'], 1])\ng = lambda a=(len := 3): a\nresult = Box(w, 1, 1)\n",
            "binds 'len'",
        ),
        (
            "from build123d import *\nparams = {'w': 1.0}\n"
            "max = 1\ndel max\nresult = Box(max(params['w'], 1.0), 1, 1)\n",
            "binds 'max'",
        ),
        (
            "from build123d import *\nparams = {'w': 1.0}\n"
            "helper = split_and_join\nsplit_and_join = None\nresult = Box(params['w'], 1, 1)\n",
            "binds 'split_and_join'",
        ),
        (
            "from build123d import *\nparams = {'w': 1.0}\n"
            "max = max(params['w'], 1.0)\nresult = Box(max, 1, 1)\n",
            "binds 'max'",
        ),
        (
            "from build123d import *\nparams = {'w': 1.0}\n"
            "for round in []:\n    pass\nresult = Box(round(params['w']), 1, 1)\n",
            "binds 'round'",
        ),
        (
            "from build123d import *\nparams = {'w': 1.0}\n"
            "d = {}\nd[max], max = 2, 1\nresult = Box(params['w'], 1, 1)\n",
            "binds 'max'",
        ),
        (
            "from build123d import *\nparams = {'w': 1.0}\nfrom math import floor as round\n"
            "w = round(params['w'])\ntry:\n    k = 1\nexcept Exception as round:\n    k = 2\n"
            "result = Box(w, 1, 1)\n",
            "binds 'round'",
        ),
        (
            "from build123d import *\nparams = {'w': 1.0}\n"
            "w = max(params['w'], 1.0)\ndef f(a=(max := 3)):\n    return a\nresult = Box(w, 1, 1)\n",
            "binds 'max'",
        ),
        (
            "params = {'w': 1.0}\nif params['w'] > 0:\n    from build123d import *\n"
            "result = Box(params['w'], 1, 1)\n",
            "imports \\* inside a block",
        ),
        (
            "from build123d import *\nparams = {'w': 1.0}\nresult = Box(params['w'], 1, 1)\n"
            "if result:\n    return\n",
            "return outside",
        ),
        (
            "from build123d import *\nparams = {'w': 1.0}\nresult = Box(params['w'], 1, 1)\n"
            "yield result\n",
            "holds a yield",
        ),
        (
            "from build123d import *\nparams = {'w': 1.0}\nresult = Box(params['w'], 1, 1)\n"
            "def later():\n    yield 0\n",
            "holds a yield",
        ),
        (
            "from build123d import *\nparams = {'w': 1.0}\nresult = Box(params['w'], 1, 1)\n"
            "def later():\n    yield from [0]\n",
            "holds a yield from",
        ),
        (
            "from build123d import *\nparams = {'w': 1.0}\nresult = Box(params['w'], 1, 1)\n"
            "later = lambda: (yield)\n",
            "holds a yield",
        ),
        (
            "from build123d import *\nparams = {'w': 1.0}\nresult = Box(params['w'], 1, 1)\n"
            "await result\n",
            "await outside",
        ),
        (
            "from build123d import *\nimport os\nparams = {'w': 1.0}\n"
            "result = Box(params['w'], 1, 1)\n",
            "'piece' does not pass the recipe gate",
        ),
        (
            "from build123d import *\nparams = {'w': 1.0}\nd = {}\n"
            "d[params['w'] > 100 and (len := 1)] = 2\n"
            "result = Box(len([params['w']]), 1, 1)\n",
            "binds 'len', which the runtime provides, where a use may come first",
        ),
        (
            "from build123d import *\nparams = {'w': 1.0}\nd = {}\n"
            "d[params['w'] < 100 or (len := 1)] = 2\n"
            "result = Box(len([params['w']]), 1, 1)\n",
            "binds 'len', which the runtime provides, where a use may come first",
        ),
        (
            "from build123d import *\nparams = {'w': 1.0}\nd = {}\n"
            "d[(len := 1) if params['w'] > 100 else 0] = 2\n"
            "result = Box(len([params['w']]), 1, 1)\n",
            "binds 'len', which the runtime provides, where a use may come first",
        ),
        (
            "from build123d import *\nparams = {'w': 1.0}\nd = {}\n"
            "d[2 < params['w'] < (len := 3)] = 2\n"
            "result = Box(len([params['w']]), 1, 1)\n",
            "binds 'len', which the runtime provides, where a use may come first",
        ),
        (
            "from build123d import *\nparams = {'w': 1.0}\nd = {}\n"
            "d[sum((len := 1) for _ in range(0))] = 2\n"
            "result = Box(len([params['w']]), 1, 1)\n",
            "binds 'len', which the runtime provides, where a use may come first",
        ),
    ],
    ids=[
        "read",
        "for",
        "in-a-function",
        "later-in-a-try",
        "later-in-an-if",
        "walrus",
        "walrus-in-a-comprehension",
        "except-as",
        "import-as",
        "annotation-alone",
        "walrus-in-a-lambda-default",
        "deleted-then-read",
        "runtime-helper",
        "assigned-from-itself",
        "loop-variable-read-after-its-loop",
        "read-in-its-own-targets",
        "except-as-after-an-import",
        "walrus-in-a-def-default",
        "star-in-a-block",
        "return",
        "yield",
        "yield-in-a-function",
        "yield-from-in-a-function",
        "yield-in-a-lambda",
        "await",
        "ungated",
        "walrus-in-a-subscript-target",
        "walrus-after-an-or",
        "walrus-in-a-conditional",
        "walrus-late-in-a-comparison",
        "walrus-in-a-generator",
    ],
)
def test_a_leaf_recipe_that_would_not_build_alike_inside_a_script_is_refused(recipe, refusal):
    items, root = _one(recipe, w=1.0)

    with pytest.raises(FlattenRefused, match=refusal):
        flatten(items, root)


@pytest.mark.parametrize(
    "recipe",
    [
        "from build123d import *\nparams = {'w': 1.0}\nd = {}\n"
        "d[(abs := 7.0)] = 1\nresult = Box(abs, params['w'], 1)\n",
        "from build123d import *\nparams = {'w': 1.0}\n"
        "(round := Box(2, params['w'], 1)).label = 'x'\nresult = round\n",
        "from build123d import *\nparams = {'w': 1.0}\nd = {2: [0] * 9}\n"
        "d[max(1, -(len := 3.0)) + 1][0:(min := 5)] = 1, 2\nresult = Box(len, min, params['w'])\n",
    ],
    ids=["in-an-index", "under-an-attribute", "in-a-call-and-a-slice"],
)
def test_a_runtime_name_a_walrus_always_binds_in_a_target_is_bound_for_what_follows(recipe):
    """A ``:=`` in a target runs whenever its statement does, unless it stands
    where an expression may stop short. The name is then the recipe's own from
    there on, in a function as alone."""
    items, root = _one(recipe, w=1.0)

    code = flatten(items, root).code

    (part,) = _built(code).parts
    assert part.solid.bounding_box().size.X == _width_alone(recipe, {"w": 1.0})


def test_a_recipe_binding_many_runtime_names_is_read_in_work_that_grows_with_its_size(monkeypatch):
    """Each name a recipe binds of the runtime's was looked for across the whole
    recipe again: for one recipe of 200 KB binding every such name, 24 seconds
    nothing could interrupt. The recipe is walked a fixed number of times."""
    import ast

    head = "from build123d import *\nparams = {'w': 1.0}\n"
    names = [
        name
        for name in sorted(flatten_module._runtime_names())
        if name.isidentifier()
        and not name.startswith("_")
        and validate_recipe(f"{head}{name} = 1\nresult = Box({name}, 1, 1)\n").ok
    ]
    assert len(names) >= 30
    recipe = (
        head
        + "".join(f"{name} = 1\n" for name in names)
        + f"use = [{', '.join(names)}]\n"
        + f"filler = [{', '.join(['0'] * 3000)}]\n"
        + "result = Box(params['w'], 1, 1)\n"
    )
    module = ast.parse(recipe)
    nodes = sum(1 for _ in ast.walk(module))
    used = flatten_module._uses(module)
    visits = [0]
    real = ast.iter_child_nodes

    def counted(node):
        visits[0] += 1
        return real(node)

    monkeypatch.setattr(ast, "iter_child_nodes", counted)
    refusal = flatten_module._shadows_the_runtime(module.body, used)

    assert refusal is None
    assert nodes <= visits[0] <= 8 * nodes


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (
            "from build123d import *\nparams = {'w': 1.0}\ntype = 5\nresult = Box(params['w'], 1, 1)\n",
            "from build123d import *\nparams = {'w': 1.0}\nresult = Box(type(params['w'])(1), 1, 1)\n",
        ),
        (
            "from build123d import *\nparams = {'w': 1.0}\nresult = Box(params['w'], 1, 1)\n",
            "from build123d import *\nparams = {'w': 1.0}\nshape = Box(params['w'], 1, 1)\n",
        ),
    ],
    ids=["a-name-another-binds", "no-result"],
)
def test_each_recipe_is_gated_alone_and_not_only_with_the_others(first, second):
    a = leaf("a", recipe=first, params=_float_params(w=1.0))
    b = leaf("b", recipe=second, params=_float_params(w=1.0))
    root = assembly("two", [member("a", a), member("b", b, at=_pose(10, 0, 0))])

    with pytest.raises(FlattenRefused, match="'b' does not pass the recipe gate"):
        flatten(_items(a, b, root), root["key"])


def test_a_member_colour_is_painted_on_its_part_and_a_tree_with_none_writes_no_paint():
    red = (1.0, 0.0, 0.0, 1.0)

    def tree(color):
        return MembersNode(
            None,
            (
                Member("plate", LeafNode(None, PLATE, {"w": 30.0}), color=color),
                Member("jaw", LeafNode(None, JAW, {"w": 4.0})),
            ),
        )

    painted, plain = to_closure(tree(red)), to_closure(tree(None))

    built = _built(flatten_closure(painted.items, painted.root).code)

    assert [(p.name, p.color) for p in built.parts] == [("plate", red), ("jaw", None)]
    assert "Color" not in flatten_closure(plain.items, plain.root).code


def test_a_tree_placing_one_solid_of_a_recipe_that_builds_several_is_refused_saying_why():
    tree = MembersNode(
        None,
        (
            Member("body", LeafNode(None, PLATE, {"w": 30.0})),
            Member("half", LeafNode("b" * 64, PLATE, {"w": 30.0}, part=1)),
        ),
    )
    sent = to_closure(tree)

    with pytest.raises(FlattenRefused, match="one solid of a recipe that builds several"):
        flatten_closure(sent.items, sent.root)


# --- a tree placing parts of a recipe that builds several ---------------------------

#: A model build of three parts: one box placed twice, the second turned, and a
#: cylinder; so two distinct solids, the box first placed at place 0.
KIT = (
    "from build123d import *\n\nparams = {'w': 6.0}\n\n"
    "box = Box(params['w'], 2, 3)\n"
    "result = Compound(children=[\n"
    "    Location((10, 0, 0)) * box,\n"
    "    Location((0, 20, 0), (0, 0, 90)) * box,\n"
    "    Pos(0, 0, 5) * Cylinder(1, 2),\n"
    "])\n"
)


def _kit_parts(params: dict | None = None, recipe: str = KIT):
    """The kit built as the worker keeps it: each distinct solid at its own origin,
    and the layout's solid and location of each part."""
    from cadless import exporters

    code = apply_param_overrides(recipe, params) if params else recipe
    tree = build_tree(run_script(code, "<kit>")["result"])
    prepared = exporters.prepare(tree, mesh=False)
    layout = [
        {"solid": prepared.owner[p], "location": exporters.location_numbers(prepared, p)}
        for p in range(len(tree.parts))
    ]
    return prepared, layout


def _kit_tree(
    layout: list[dict], *, with_place: bool = True, poses=None, recipe: str = KIT
) -> MembersNode:
    """The kit's tree as a kept build's: a member per part placing its distinct solid."""
    from cadless.item_key import location_pose

    first: dict[int, int] = {}
    for place, part in enumerate(layout):
        first.setdefault(part["solid"], place)
    members = []
    for place, part in enumerate(layout):
        n = part["solid"]
        at = (first[n], tuple(layout[first[n]]["location"])) if with_place else None
        node = LeafNode(f"{n:064x}", recipe, {"w": 6.0}, None, part=n, part_at=at)
        pose = poses[place] if poses else tuple(location_pose(part["location"]))
        members.append(Member(f"p{place}", node, pose))
    return MembersNode(None, tuple(members))


def _placed(definition, pose):
    """``definition``, a solid at its own origin, placed at ``pose`` as a member places it."""
    from build123d import Location, Solid

    x, y, z, qx, qy, qz, qw = pose
    from OCP.gp import gp_Quaternion, gp_Trsf, gp_Vec
    from OCP.TopLoc import TopLoc_Location

    trsf = gp_Trsf()
    trsf.SetRotation(gp_Quaternion(qx, qy, qz, qw))
    trsf.SetTranslationPart(gp_Vec(x, y, z))
    return Solid(definition).moved(Location(TopLoc_Location(trsf)))


def test_a_tree_of_a_recipes_parts_flattens_to_a_script_building_each_part_where_it_is_placed():
    from cadless.item_key import location_pose

    prepared, layout = _kit_parts()
    poses = [tuple(location_pose(part["location"])) for part in layout]
    # A node edit: the first box moved, the cylinder raised.
    poses[0] = (40.0, 5.0, 0.0, *poses[0][3:])
    poses[2] = (poses[2][0], poses[2][1], 30.0, *poses[2][3:])
    sent = to_closure(_kit_tree(layout, poses=poses))

    built = _built(flatten_closure(sent.items, sent.root, sent.parts).code)

    assert [p.name for p in built.parts] == ["p0", "p1", "p2"]
    for place, part in enumerate(built.parts):
        expected = _placed(prepared.definitions[prepared.owner[place]], poses[place])
        assert _same_solid(part.solid, expected), place


def test_an_unedited_tree_of_a_recipes_parts_builds_the_recipes_own_parts():
    sent = to_closure(_kit_tree(_kit_parts()[1]))
    original = _built(KIT)

    built = _built(flatten_closure(sent.items, sent.root, sent.parts).code)

    assert len(built.parts) == len(original.parts)
    for part, own in zip(built.parts, original.parts, strict=True):
        assert _same_solid(part.solid, own.solid)


def test_parts_of_one_recipe_with_one_set_of_params_build_the_recipe_once():
    sent = to_closure(_kit_tree(_kit_parts()[1]))

    flat = flatten_closure(sent.items, sent.root, sent.parts)

    assert flat.code.count("_flat_recipe_0(") == 2  # its def, and the one call
    assert flat.params == {"p0:w": 6.0}


def test_a_part_whose_place_the_store_never_recorded_is_still_refused():
    sent = to_closure(_kit_tree(_kit_parts()[1], with_place=False))

    with pytest.raises(FlattenRefused, match="one solid of a recipe that builds several"):
        flatten_closure(sent.items, sent.root, sent.parts)


# --- chapters: each distinct sub-assembly once, then its parent --------------------


def _car() -> tuple[dict, str]:
    """A body and four of one wheel, each a rim and a tyre that comes off it along z;
    the wheels go on whole, each along x."""
    body = leaf("body", recipe=PLATE, params=_float_params(w=30.0))
    rim = leaf("rim", recipe=SCREW, params=_float_params(r=1.0, h=8.0))
    tyre = leaf("tyre", recipe=JAW, params=_float_params(w=4.0))
    wheel = assembly(
        "wheel",
        [member("rim", rim), member("tyre", tyre, release=[0.0, 0.0, 1.0])],
        steps=[{"instruction": "Seat the tyre", "members": ["tyre"], "pose": {}}],
    )
    root = assembly(
        "car",
        [
            member("body", body),
            member(
                "wheel",
                wheel,
                pattern=[_pose(x, y, 0) for x in (-10, 10) for y in (-8, 8)],
                release=[1.0, 0.0, 0.0],
            ),
        ],
        steps=[{"instruction": "Fit the wheels", "members": ["wheel"], "pose": {}}],
    )
    return _items(body, rim, tyre, wheel, root), root["key"]


def test_a_car_with_four_of_one_wheel_plays_the_wheel_once_then_the_car():
    from cadless.assembly_motion import chapter_problems

    items, root = _car()
    wheel = next(key for key, item in items.items() if item.name == "wheel")

    motion = flatten(items, root).motion

    assert motion["motion"] == 2
    assert chapter_problems(motion, range(9)) == []
    first, whole = motion["chapters"]
    assert (first["item"], first["name"], first["count"]) == (wheel, "wheel", 4)
    assert (whole["item"], whole["name"], whole["count"]) == (root, "car", 1)
    # One copy of the wheel, its rim and its tyre, the tyre seated first.
    assert first["parts"] == [1, 2]
    assert first["motion"]["order"] == [1, 0]
    assert first["motion"]["releases"][1] == pytest.approx([0.0, 0.0, 1.0])
    assert whole["parts"] == list(range(9))


def test_each_wheel_rides_off_the_car_whole_in_the_car_s_chapter():
    items, root = _car()

    whole = flatten(items, root).motion["chapters"][-1]["motion"]

    # Every leaf of a wheel goes out along the wheel's heading, as far as the others.
    for copy in range(4):
        rim, tyre = 1 + 2 * copy, 2 + 2 * copy
        assert whole["releases"][rim] == whole["releases"][tyre] == pytest.approx([1, 0, 0])
        assert whole["stretch"][rim] == whole["stretch"][tyre]
    assert whole["releases"][0] == []


def test_a_chaptered_motion_still_plays_flat_from_its_version_1_keys():
    items, root = _car()

    motion = flatten(items, root).motion

    assert motion_problems(motion, range(9)) == []
    assert motion["steps"] == [list(range(1, 9)), [0]]


def test_each_distinct_assembly_item_carries_its_own_record_by_slot():
    items, root = _car()
    wheel = next(key for key, item in items.items() if item.name == "wheel")

    records = flatten(items, root).motion["items"]

    assert set(records) == {root, wheel}
    car = records[root]
    assert car["use"] == ["unit"] * 5
    assert car["steps"] == [[1, 2, 3, 4], [0]]
    assert car["releases"][1] == [1.0, 0.0, 0.0] and car["releases"][0] == []
    assert car["text"] == ["Fit the wheels"]
    assert records[wheel]["order"] == [1, 0]


def test_a_tree_placing_no_sub_assembly_whole_is_played_flat_alone():
    items, root = _three_levels()

    motion = flatten(items, root).motion

    assert "chapters" not in motion and "motion" not in motion


def test_a_sub_assembly_of_one_part_placed_whole_has_no_chapter_and_still_flattens():
    # A wheel that is one tyre, twice: nothing to take apart inside it.
    body = leaf("body", recipe=PLATE, params=_float_params(w=30.0))
    tyre = leaf("tyre", recipe=JAW, params=_float_params(w=4.0))
    wheel = assembly("wheel", [member("tyre", tyre, release=[0.0, 0.0, 1.0])])
    root = assembly(
        "cart",
        [
            member("body", body),
            member("wheel", wheel, pattern=[_pose(-10, 0, 0), _pose(10, 0, 0)], release=[1, 0, 0]),
        ],
    )

    motion = flatten(_items(body, tyre, wheel, root), root["key"]).motion

    assert motion_problems(motion, range(3)) == []
    assert "chapters" not in motion


def test_a_deeper_sub_assembly_plays_before_the_one_holding_it():
    # rig > outer (plate, inner) > inner (x, y): inner, then outer, then the rig.
    plate = leaf("plate", recipe=PLATE, params=_float_params(w=30.0))
    x = leaf("x", recipe=JAW, params=_float_params(w=4.0))
    y = leaf("y", recipe=SCREW, params=_float_params(r=1.0, h=8.0))
    inner = assembly(
        "inner", [member("x", x), member("y", y, at=_pose(0, 6, 0), release=[0.0, 1.0, 0.0])]
    )
    outer = assembly(
        "outer",
        [member("plate", plate), member("inner", inner, at=_pose(0, 0, 9), release=[0, 0, 1])],
    )
    root = assembly(
        "rig",
        [member("base", plate), member("outer", outer, at=_pose(50, 0, 0), release=[1, 0, 0])],
    )

    motion = flatten(_items(plate, x, y, inner, outer, root), root["key"]).motion

    assert [chapter["name"] for chapter in motion["chapters"]] == ["inner", "outer", "rig"]


def test_a_chapter_is_named_by_its_member_where_its_item_s_name_shows_nothing():
    from cadless.assembly_motion import chapter_problems

    items, root = _car()
    wheel = next(key for key, item in items.items() if item.name == "wheel")
    items[wheel] = items[wheel].model_copy(update={"name": "​" * 3})

    motion = flatten(items, root).motion

    assert motion["chapters"][0]["name"] == "wheel"
    assert chapter_problems(motion, range(9)) == []


def test_many_parts_of_one_build_count_its_params_once_towards_the_cap():
    # The script writes a build's params once, however many of its parts are
    # placed; counted for each part, 250 parts of a recipe with 50 params were
    # refused as past the cap by a script a fifth of it.
    names = [f"dimension_{n:02d}_of_the_kit" for n in range(50)]
    recipe = (
        "from build123d import *\n\n"
        f"params = {{{', '.join(f'{name!r}: 1.0' for name in names)}}}\n\n"
        "result = Box(params['dimension_00_of_the_kit'], 2, 3)\n"
    )
    params = dict.fromkeys(names, 1.0)
    at = (0, (1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0))
    node = LeafNode(f"{1:064x}", recipe, params, None, part=0, part_at=at)
    tree = MembersNode(
        None, tuple(Member(f"p{n}", node, (n * 10.0, 0, 0, 0, 0, 0, 1)) for n in range(250))
    )
    sent = to_closure(tree)

    flat = flatten_closure(sent.items, sent.root, sent.parts)

    assert len(flat.code.encode()) < flatten_module.MOST_CODE_BYTES


def test_a_part_placed_by_a_number_past_a_float_is_refused_not_raised():
    at = (0, (10**400, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0))
    node = LeafNode(f"{1:064x}", KIT, {"w": 6.0}, None, part=0, part_at=at)
    sent = to_closure(MembersNode(None, (Member("p0", node, (0, 0, 0, 0, 0, 0, 1)),)))

    with pytest.raises(FlattenRefused, match="cannot be read"):
        flatten_closure(sent.items, sent.root, sent.parts)


#: The kit with its box first placed turned on two axes, so a script reading the
#: turn of that first placement the wrong way round places every part off.
TURNED_KIT = (
    "from build123d import *\n\nparams = {'w': 6.0}\n\n"
    "box = Box(params['w'], 2, 3)\n"
    "result = Compound(children=[\n"
    "    Pos(10, 0, 0) * Rot(0, 30, 90) * box,\n"
    "    Pos(0, 20, 0) * Rot(0, 0, 45) * box,\n"
    "    Pos(0, 0, 5) * Cylinder(1, 2),\n"
    "])\n"
)


def test_a_part_first_placed_turned_is_placed_where_the_recipe_places_it():
    from cadless import exporters

    prepared, layout = _kit_parts(recipe=TURNED_KIT)
    sent = to_closure(_kit_tree(layout, recipe=TURNED_KIT))

    code = flatten_closure(sent.items, sent.root, sent.parts).code
    flat = exporters.prepare(build_tree(run_script(code, "<flat>")["result"]), mesh=False)

    for place in range(len(layout)):
        assert exporters.location_numbers(flat, place) == pytest.approx(
            exporters.location_numbers(prepared, place), abs=1e-6
        ), place
