"""A kit whose recipes repeat their helpers, flattened with each helper written once.

What the script builds is what it built with every recipe holding its own, and
what the engine reads, holds and runs stays within the caps it had.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import sys
import time

import pytest
from fastapi.testclient import TestClient

from backend.app import create_app
from cadless.catalog import flatten as flatten_module
from cadless.catalog.flatten import FlattenRefused, flatten, flatten_closure
from cadless.catalog.item import item_from_document
from cadless.catalog.pack import pack_closure
from cadless.catalog.rebuild import MOST_PACKAGE_CODE_BYTES, MOST_SCRIPT_BYTES
from cadless.catalog.tree import closure_of
from cadless.closure import resolve
from cadless.config import settings
from cadless.node_tree import to_closure
from cadless.params import apply_param_overrides
from cadless.script_runtime import run_script
from cadless.store import Store
from cadless.validation import validate_code, validate_recipe
from tests.cls_fixtures import rebuild_without_a_worker
from tests.item_fixtures import assembly, leaf, member
from tests.kit_fixtures import kit_documents, kit_recipe
from tests.test_catalog_flatten import _built, _float_params, _kit_parts, _kit_tree

META = {"content_version": "1.0.0", "license": "MIT", "title": "Kit"}

#: The pieces of the large kit: more distinct recipes than the larger pilot kit
#: that was refused held.
PIECES = 165


def _items(documents: list[dict]) -> dict:
    return {document["key"]: item_from_document(document) for document in documents}


def _both_ways(items: dict, root: str, monkeypatch) -> tuple:
    """``root`` flattened as it fits, and again held to a byte under that: with what
    its recipes repeat written once."""
    whole = flatten(items, root)
    with monkeypatch.context() as held:
        held.setattr(flatten_module, "WHOLE_WITHIN_BYTES", len(whole.code.encode()) - 1)
        shared = flatten(items, root)
    return whole, shared


def _shared_text(items: dict, root: str) -> str:
    """The script of ``root`` with what its recipes repeat written once, whatever it
    takes: what a definition is shared as, and whether it is, apart from any cap."""
    resolved = resolve(closure_of(items, root), root, flatten_module._identity())
    leaves, _ = flatten_module._leaves(resolved.leaves, resolved.parts)
    prefix = flatten_module._prefix({found.recipe for found in leaves})
    return flatten_module._Script(leaves, prefix, share=True).write(resolved.parts)


def _measured(code: str) -> list[tuple]:
    """Each part the script builds: its name, where it sits in the tree, and its
    solid's volume, box and centre, as the kernel reports them."""
    found = []
    for part in _built(code).parts:
        box = part.solid.bounding_box()
        found.append(
            (
                part.name,
                tuple(part.path),
                part.solid.volume,
                tuple(box.min),
                tuple(box.max),
                tuple(part.solid.center()),
            )
        )
    return found


def _widths(code: str) -> list[float]:
    return [part.solid.bounding_box().size.X for part in _built(code).parts]


def _alone(recipe: str, **params: float) -> float:
    built = run_script(apply_param_overrides(recipe, params), "<leaf>")["result"]
    return built.bounding_box().size.X


def _pair(first: str, second: str, **params: float) -> tuple[dict, str]:
    """A root placing one leaf of each of two recipes, side by side."""
    documents = [
        leaf(f"piece-{n}", recipe=recipe, params=_float_params(**params))
        for n, recipe in enumerate((first, second))
    ]
    root = assembly("pair", [member(f"p{n}", piece) for n, piece in enumerate(documents)])
    return _items([root, *documents]), root["key"]


# --- the kit that was refused --------------------------------------------------------


@pytest.fixture(scope="module")
def kit() -> tuple[list[dict], dict, str]:
    documents = kit_documents(PIECES)
    return documents, _items(documents), documents[0]["key"]


@pytest.fixture(scope="module")
def kit_script(kit) -> str:
    _, items, root = kit
    return flatten(items, root).code


def test_a_kit_of_many_recipes_repeating_their_helpers_opens_as_one_script(kit, kit_script):
    """A kit of this shape was refused: its recipes, each with helpers of its
    own, are more than one step's code holds."""
    documents, _, _ = kit
    recipes = {kit_recipe(number) for number in range(PIECES)}
    assert len(recipes) == PIECES
    # Each recipe as its function would hold it is past the cap many times over.
    assert sum(len(recipe.encode()) for recipe in recipes) > 390 * 1024

    assert len(kit_script.encode()) <= MOST_SCRIPT_BYTES
    assert validate_code(kit_script).reasons == []
    assert validate_recipe(kit_script).reasons == []
    # Each of the nine helpers is written once, and no recipe holds one of its own.
    assert kit_script.count("\ndef _flat_shared_") == 9
    for helper in ("spaced", "around", "tube", "slab", "drilled", "ribbed", "flanged", "lugged"):
        assert kit_script.count(f"def {helper}(") == 1, helper
    assert kit_script.count("\ndef _flat_recipe_") == PIECES


@pytest.fixture
def imports(monkeypatch, tmp_path):
    """An app over a store of its own, its imports rebuilt by a stand-in for the
    worker: the client, the store, and what was handed to the worker."""
    rebuilt = rebuild_without_a_worker(monkeypatch)
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    (tmp_path / "data").mkdir()
    monkeypatch.setattr(settings, "catalog_root", tmp_path / "catalog")
    store = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "artifacts")
    with TestClient(create_app(store=store)) as client:
        yield client, store, rebuilt


#: How long the kit's import may take to settle: it reads every recipe of the kit,
#: on a machine that may be running the rest of the suite beside it.
_KIT_SETTLES_WITHIN_SECS = 600.0


def test_the_kit_imports_through_the_route_as_its_one_shared_script(kit, kit_script, imports):
    """Through the app, under the caps the route holds every package to: its
    one version's code is the script, and that is what the worker is handed."""
    documents, _, root = kit
    client, store, rebuilt = imports
    payload = pack_closure(documents, root, meta=META)

    started = client.post(
        "/packages/import", content=payload, headers={"Content-Type": "application/octet-stream"}
    )
    assert started.status_code == 202, started.text
    give_up = time.monotonic() + _KIT_SETTLES_WITHIN_SECS
    while (job := client.get(f"/packages/import/{started.json()['id']}").json())["state"] not in (
        "done",
        "refused",
    ):
        assert time.monotonic() < give_up, "the kit's import never settled"
        time.sleep(0.05)

    assert job["state"] == "done", job
    (version,) = asyncio.run(store.list_versions(job["result"]["project_id"]))
    assert version.code == kit_script
    assert rebuilt.codes == [kit_script]


# --- it builds what it built ---------------------------------------------------------


def test_a_script_with_its_helpers_shared_builds_the_parts_it_built_with_each_its_own(
    monkeypatch,
):
    documents = kit_documents(10, group=4)
    items, root = _items(documents), documents[0]["key"]

    whole, shared = _both_ways(items, root, monkeypatch)

    assert "_flat_shared_" in shared.code and "_flat_shared_" not in whole.code
    assert len(shared.code) < len(whole.code)
    assert _measured(shared.code) == _measured(whole.code)
    # Everything but the text is what it was: the leaves, their params, the parts.
    assert (shared.params, shared.leaves, shared.parts, shared.motion) == (
        whole.params,
        whole.leaves,
        whole.parts,
        whole.motion,
    )


def test_a_kit_that_fits_keeps_each_recipe_s_helpers_in_its_own_function():
    """Sharing is for a script that would not fit: one that does is the bytes it
    was, so a version's code and whatever is stored under it stay as they are."""
    documents = kit_documents(10, group=4)

    code = flatten(_items(documents), documents[0]["key"]).code

    assert "_flat_shared_" not in code
    assert code.count("def tube(") == 10


# --- what is shared, and what stays where it stands -------------------------------------

_HEAD = "from build123d import *\n\nparams = {'w': 2.0}\n\n"


def _helper(name: str, arguments: str, value: str) -> str:
    """A function returning ``value``, long enough that writing it once for two
    recipes saves more than it takes."""
    return (
        f"def {name}({arguments}):\n"
        "    total = 0.0\n"
        "    for step in range(4):\n"
        "        if step >= 0:\n"
        f"            total = total + ({value}) / 4\n"
        "    return total\n\n"
    )


def _recipes(shared: str, *own: str) -> list[str]:
    return [_HEAD + shared + "\n" + lines for lines in own]


def test_a_helper_reading_a_name_bound_again_after_it_stays_in_its_recipe():
    """Inside its recipe a function reads the name as it is when called. Written
    once it is handed the name as it was when defined, so it is shared only
    where the two are one."""
    grow = "SCALE = 2\n\n\n" + _helper("grow", "x", "x * SCALE")
    first, second = _recipes(
        grow,
        "SCALE = 3\nresult = Box(grow(params['w']), 1, 1)\n",
        "SCALE = 5\nresult = Box(grow(params['w']), 1, 2)\n",
    )
    items, root = _pair(first, second, w=2.0)

    code = _shared_text(items, root)

    assert "_flat_shared_" not in code
    assert _widths(code) == [_alone(first, w=2.0), _alone(second, w=2.0)] == [6.0, 10.0]


def test_a_helper_reading_a_name_a_block_may_not_bind_stays_in_its_recipe():
    """Its recipe defines it whether or not the name is bound, and calls it only
    where it is; handed the name where it is defined, it would fail a build
    that never called it."""
    grow = "if params['w'] > 100:\n    SCALE = 9\n\n\n" + _helper("grow", "x", "x * SCALE")
    first, second = _recipes(
        grow,
        "result = Box(params['w'] if params['w'] <= 100 else grow(1), 1, 1)\n",
        "result = Box(params['w'] if params['w'] <= 100 else grow(1), 1, 2)\n",
    )
    items, root = _pair(first, second, w=2.0)

    code = _shared_text(items, root)

    assert "_flat_shared_" not in code
    assert _widths(code) == [_alone(first, w=2.0), _alone(second, w=2.0)] == [2.0, 2.0]


@pytest.mark.parametrize(
    "may_bind",
    [
        "def later(y=(params['w'] > 100 and (K := 3))):\n    return y\n\n\n",
        "def keep(f):\n    return f\n\n\n"
        "@(keep if params['w'] < 100 else (K := keep))\ndef later(y):\n    return y\n\n\n",
        "d = {}\nd[params['w'] > 100 and (K := 3)] = 1\n\n\n",
    ],
    ids=["in-a-default", "in-a-decorator", "in-a-subscript-target"],
)
def test_a_helper_reading_a_name_only_a_walrus_that_may_not_run_binds_stays(may_bind):
    """The one statement binding the name is a definition or an assignment, and
    binds it only where a walrus inside it runs: handed the name where it is
    defined, the helper would fail a build that never called it."""
    first, second = _recipes(
        may_bind + _helper("grow", "x", "x * K"),
        "result = Box(params['w'], 1, 1)\n",
        "result = Box(params['w'] + 1, 1, 1)\n",
    )
    items, root = _pair(first, second, w=2.0)

    code = _shared_text(items, root)

    assert "_flat_shared_" not in code
    assert _widths(code) == [_alone(first, w=2.0), _alone(second, w=2.0)] == [2.0, 3.0]


@pytest.mark.parametrize(
    "taking",
    ["x, k=(K := 3.0)", "x, *, k=[(K := 3.0)][0]"],
    ids=["a-default", "a-keyword-default"],
)
def test_a_helper_binding_a_name_of_its_recipe_s_where_it_is_defined_stays(taking):
    """A ``:=`` in its defaults binds the name in the recipe, which
    reads it after: written elsewhere it would bind it there, and the recipe not
    find it."""
    first, second = _recipes(
        _helper("grow", taking, "x * 1.0"),
        "result = Box(grow(params['w']) + (K is not None) + 0, 1, 1)\n",
        "result = Box(grow(params['w']) + (K is not None) + 1, 1, 1)\n",
    )
    items, root = _pair(first, second, w=2.0)

    code = _shared_text(items, root)

    assert "_flat_shared_" not in code
    assert _widths(code) == [_alone(first, w=2.0), _alone(second, w=2.0)] == [3.0, 4.0]


def test_a_name_bound_among_many_by_one_statement_is_looked_up_in_it_once():
    """Many helpers reading one of many names a single statement binds: walking
    that statement's targets again for each helper took a minute for one recipe
    of a size an import accepts. Each statement is read for what it binds once."""
    names, helpers = 60, 60
    recipe = (
        _HEAD
        + ", ".join(f"n{at}" for at in range(names))
        + f" = [1.0] * {names}\n\n\n"
        + "".join(_helper(f"grow{at}", "x", f"x * n{names - 1}") for at in range(helpers))
        + "result = Box(grow0(params['w']), 1, 1)\n"
    )
    body = flatten_module._body(recipe, "_flat_params", "piece")
    asked = []
    real = flatten_module._always_bound

    def counted(statement):
        asked.append(statement)
        return real(statement)

    with pytest.MonkeyPatch.context() as held:
        held.setattr(flatten_module, "_always_bound", counted)
        found = flatten_module._sharable(body, "_flat_params", flatten_module._Clock())

    assert len(found) == helpers
    assert len(asked) == 1


def test_a_helper_of_too_many_scopes_and_names_stays_in_its_recipe_unread(monkeypatch):
    """Python's symbol table looks every name of a function up in every scope
    under it: 17 seconds nothing could interrupt, for one definition a recipe's
    cap lets through. Past a bound on the two together it is not read, and
    stays where it stands; a helper beside it is shared as ever."""
    scopes, names = 600, 500
    assert scopes * names > flatten_module.MOST_SCOPE_WORK
    heavy = (
        "def heavy():\n"
        f"    kept = [{', '.join(['lambda: 0'] * scopes)}]\n"
        f"    return [{', '.join(f'n{at}' for at in range(names))}]\n\n\n"
    )
    first, second = _recipes(
        heavy + _helper("grow", "x", "x * 2"),
        "result = Box(grow(params['w']), 1, 1)\n",
        "result = Box(grow(params['w']), 1, 2)\n",
    )
    items, root = _pair(first, second, w=2.0)
    read = []
    real = flatten_module._reads_from_outside

    def counted(text):
        read.append(text)
        return real(text)

    monkeypatch.setattr(flatten_module, "_reads_from_outside", counted)
    code = _shared_text(items, root)

    assert [text.split("(")[0] for text in read] == ["def grow", "def grow"]
    assert code.count("def heavy(") == 2
    assert code.count("def grow(") == 1
    assert _widths(code) == [_alone(first, w=2.0), _alone(second, w=2.0)] == [4.0, 4.0]


def test_a_helper_reading_a_name_bound_only_after_it_stays_in_its_recipe():
    grow = _helper("grow", "x", "x * SCALE") + "\nSCALE = 2\n"
    first, second = _recipes(
        grow, "result = Box(grow(params['w']), 1, 1)\n", "result = Box(grow(params['w']), 1, 2)\n"
    )
    items, root = _pair(first, second, w=2.0)

    code = _shared_text(items, root)

    assert "_flat_shared_" not in code
    assert _widths(code) == [4.0, 4.0]


def test_a_shared_helper_is_handed_each_recipe_s_own_values():
    """Alike in text, and each reads its own recipe's constant and params."""
    grow = _helper("grow", "", "params['w'] * SCALE")
    first = _HEAD + "SCALE = 2\n\n\n" + grow + "\nresult = Box(grow(), 1, 1)\n"
    second = _HEAD + "SCALE = 5\n\n\n" + grow + "\nresult = Box(grow(), 1, 2)\n"
    piece_a = leaf("a", recipe=first, params=_float_params(w=2.0))
    piece_b = leaf("b", recipe=second, params=_float_params(w=3.0))
    root = assembly("pair", [member("a", piece_a), member("b", piece_b)])
    items = _items([root, piece_a, piece_b])

    code = _shared_text(items, root["key"])

    assert code.count("def grow(") == 1
    assert _widths(code) == [_alone(first, w=2.0), _alone(second, w=3.0)] == [4.0, 15.0]


def test_helpers_alike_in_text_that_read_other_names_of_their_recipes_are_not_one():
    """One recipe's ``round`` is the floor it imports under that name, the other's
    the builtin: the same text, and another function."""
    grow = _helper("grow", "x", "1.0 * round(x)")
    imported = "from math import floor as round\n" + _HEAD + grow
    builtin = _HEAD + grow
    recipes = [
        imported + "\nresult = Box(grow(params['w']), 1, 1)\n",
        imported + "\nresult = Box(grow(params['w']), 1, 2)\n",
        builtin + "\nresult = Box(grow(params['w']), 1, 3)\n",
        builtin + "\nresult = Box(grow(params['w']), 1, 4)\n",
    ]
    documents = [
        leaf(f"piece-{n}", recipe=recipe, params=_float_params(w=2.7))
        for n, recipe in enumerate(recipes)
    ]
    root = assembly("four", [member(f"p{n}", piece) for n, piece in enumerate(documents)])

    code = _shared_text(_items([root, *documents]), root["key"])

    assert code.count("def grow(") == 2
    assert _widths(code) == [_alone(recipe, w=2.7) for recipe in recipes] == [2.0, 2.0, 3.0, 3.0]


def test_a_helper_whose_name_its_recipe_binds_again_stays_in_its_recipe():
    """It finds itself by its name, as that name is when it is called: here the
    second function of the name, which calls the first back."""
    twice = (
        "def depth(n):\n"
        "    if n <= 0:\n"
        "        return 0.0\n"
        "    below = depth(n - 1)\n"
        "    total = 1.0 + below\n"
        "    return total\n\n\n"
        "inner = depth\n\n\n"
        "def depth(n):\n"
        "    return 10 * inner(n)\n\n"
    )
    first, second = _recipes(
        twice,
        "result = Box(depth(params['w']), 1, 1)\n",
        "result = Box(depth(params['w']), 1, 2)\n",
    )
    items, root = _pair(first, second, w=2.0)

    code = _shared_text(items, root)

    assert _widths(code) == [_alone(first, w=2.0), _alone(second, w=2.0)] == [110.0, 110.0]


def test_two_definitions_of_one_name_are_each_shared_among_the_recipes_holding_it():
    thin = _helper("wide", "x", "x * 1.0")
    thick = _helper("wide", "x", "x * 2.0")
    own = "def wide(x):\n    return x * 3.0\n\n"
    recipes = [
        _HEAD + thin + "\nresult = Box(wide(params['w']), 1, 1)\n",
        _HEAD + thick + "\nresult = Box(wide(params['w']), 1, 2)\n",
        _HEAD + thin + "\nresult = Box(wide(params['w']), 1, 3)\n",
        _HEAD + thick + "\nresult = Box(wide(params['w']), 1, 4)\n",
        _HEAD + own + "\nresult = Box(wide(params['w']), 1, 5)\n",
    ]
    documents = [
        leaf(f"piece-{n}", recipe=recipe, params=_float_params(w=2.0))
        for n, recipe in enumerate(recipes)
    ]
    root = assembly("five", [member(f"p{n}", piece) for n, piece in enumerate(documents)])

    code = _shared_text(_items([root, *documents]), root["key"])

    assert code.count("def wide(") == 3
    assert code.count("\ndef _flat_shared_") == 2
    assert _widths(code) == [2.0, 4.0, 2.0, 4.0, 6.0]


def test_only_the_text_is_shared_and_each_leaf_gets_a_helper_of_its_own():
    """A helper is made anew for each leaf, as its own definition made it, so
    what one leaf leaves in it -- a default that fills, here -- never reaches the
    next. Handed one object, the third leaf here would build a part wider than
    it builds alone."""
    count = (
        "def count(seen=[]):\n"
        "    seen.append(1.0)\n"
        "    total = 0.0\n"
        "    for one in seen:\n"
        "        if one > 0:\n"
        "            total = total + one\n"
        "    return total\n\n"
    )
    first, second = _recipes(
        count,
        "result = Box(count() + params['w'], 1, 1)\n",
        "result = Box(count() + params['w'], 1, 2)\n",
    )
    documents = [
        leaf("a", recipe=first, params=_float_params(w=2.0)),
        leaf("b", recipe=second, params=_float_params(w=2.0)),
    ]
    root = assembly(
        "row",
        [
            member("a", documents[0]),
            member("b", documents[1]),
            member("c", documents[0], params={"w": 5.0}),
        ],
    )

    code = _shared_text(_items([root, *documents]), root["key"])

    assert code.count("def count(") == 1
    assert _widths(code) == [3.0, 3.0, 6.0]


def test_a_definition_whose_sharing_would_write_more_than_it_saves_stays():
    tiny = "def k():\n    return 2.0\n\n"
    first, second = _recipes(
        tiny, "result = Box(k() * params['w'], 1, 1)\n", "result = Box(k() * params['w'], 1, 2)\n"
    )
    items, root = _pair(first, second, w=2.0)

    assert "_flat_shared_" not in _shared_text(items, root)


# --- the bounds ---------------------------------------------------------------------


def test_the_script_is_held_to_its_ceiling_with_its_helpers_shared(monkeypatch):
    """What is gated, stored and run is one script within the script's ceiling:
    a byte under what sharing brings it to, and it is refused."""
    documents = kit_documents(10, group=4)
    items, root = _items(documents), documents[0]["key"]
    whole, shared = _both_ways(items, root, monkeypatch)
    assert len(shared.code) < len(whole.code)

    monkeypatch.setattr(flatten_module, "WHOLE_WITHIN_BYTES", len(shared.code.encode()) - 1)
    monkeypatch.setattr(flatten_module, "MOST_SCRIPT_BYTES", len(shared.code.encode()) - 1)

    with pytest.raises(FlattenRefused, match="the script would hold more than"):
        flatten(items, root)


def test_recipes_past_what_a_package_may_carry_are_refused_before_one_is_read(monkeypatch):
    """Sharing reads more than it writes, so what it reads has a cap of its own."""
    documents = kit_documents(10, group=4)
    items, root = _items(documents), documents[0]["key"]
    read = sum(len(kit_recipe(number).encode()) for number in range(10))
    monkeypatch.setattr(flatten_module, "MOST_RECIPE_BYTES", read - 1)

    def unreached(*args, **kwargs):
        raise AssertionError("resolved a tree whose recipes are past what is read")

    monkeypatch.setattr(flatten_module, "resolve", unreached)

    with pytest.raises(FlattenRefused, match=f"recipes hold more than {read - 1} bytes together"):
        flatten(items, root)


def test_what_is_read_to_share_is_what_an_import_already_reads_from_a_package():
    """Policy lock: the cap on what a flatten reads is the cap on a package's code,
    so sharing lets no tree bring more code than an import held before it. Raising
    one without the other would let a caller that is not an import -- a node
    edit -- have more parsed than any package could."""
    assert flatten_module.MOST_RECIPE_BYTES == MOST_PACKAGE_CODE_BYTES


def test_a_flatten_past_its_clock_is_refused(monkeypatch):
    """Reading recipes is the cost of a flatten, and an import holds its place
    while one runs: past the clock it is refused, wherever it has got to."""
    documents = kit_documents(10, group=4)
    items, root = _items(documents), documents[0]["key"]
    monkeypatch.setattr(flatten_module, "MOST_FLATTEN_SECONDS", 0.0)

    with pytest.raises(FlattenRefused, match="took more than 0 seconds") as refused:
        flatten(items, root)
    assert "fewer or smaller recipes" in str(refused.value)


def test_gating_the_script_written_is_time_on_the_flatten_s_clock_too(monkeypatch):
    """The last thing a flatten does is gate the whole script, and the clock is
    read once more after it: a flatten that went past it there is refused."""
    documents = kit_documents(10, group=4)
    items, root = _items(documents), documents[0]["key"]
    reading = [0.0]
    real = flatten_module._gated

    def gated(code, what):
        real(code, what)
        if what == "the script written":
            reading[0] = flatten_module.MOST_FLATTEN_SECONDS

    monkeypatch.setattr(flatten_module, "_gated", gated)
    monkeypatch.setattr(flatten_module.time, "thread_time", lambda: reading[0])

    clock = f"took more than {flatten_module.MOST_FLATTEN_SECONDS:g} seconds"
    with pytest.raises(FlattenRefused, match=clock):
        flatten(items, root)


def test_a_version_s_tree_past_the_clock_is_refused_as_an_item_s_is(monkeypatch):
    prepared, layout = _kit_parts()
    sent = to_closure(_kit_tree(layout))
    monkeypatch.setattr(flatten_module, "MOST_FLATTEN_SECONDS", 0.0)

    with pytest.raises(FlattenRefused, match="took more than 0 seconds"):
        flatten_closure(sent.items, sent.root, sent.parts)


def test_each_recipe_is_gated_once_where_the_script_is_written_both_ways(monkeypatch):
    """Counted as fitting and written past the cap, a script is written again
    shared: from the recipes as read and gated the first time, not read again."""
    documents = kit_documents(10, group=4)
    items, root = _items(documents), documents[0]["key"]
    written = len(flatten(items, root).code.encode())
    gated = []
    real = flatten_module.validate_recipe
    monkeypatch.setattr(
        flatten_module, "validate_recipe", lambda code: gated.append(code) or real(code)
    )
    monkeypatch.setattr(flatten_module, "WHOLE_WITHIN_BYTES", written - 1)

    shared = flatten(items, root)

    assert "_flat_shared_" in shared.code
    assert sorted(gated[:-1]) == sorted(kit_recipe(number) for number in range(10))
    assert gated[-1] == shared.code


#: The shared script of the ten-piece kit and of the large one, as sha256. A
#: catalog item opened from a closure keeps its tree only while flattening that
#: closure again gives its stored script byte for byte (``catalog.loader``), so
#: what is shared, and how it is written, is a stored format: a change that
#: moves either hash orphans the tree of every kit opened shared before it. Move
#: one only on purpose, saying so in the pull request. ``ast.unparse`` writes
#: the text, so the hashes are held for each Python by its minor version: one
#: with none recorded fails in CI, so a new Python cannot change what is stored
#: unseen.
SHARED_SCRIPTS = {
    (3, 12): {
        10: "b751318a6947512abcfb9943a2aa2cd4bd884545d16407578cb8cdf161c91574",
        PIECES: "d3a948eed6a19e731fb0c96a4f4080cf1943cfdf58601868726a671440f39e06",
    },
}


def _stored_scripts(version: tuple[int, int], in_ci: bool) -> dict[int, str]:
    """The hashes held for Python ``version``. With none: a failure in CI, where a
    Python the hashes were never taken on must not pass, and a skip elsewhere."""
    stored = SHARED_SCRIPTS.get(version)
    if stored is None:
        said = f"no shared script is pinned as Python {version[0]}.{version[1]} writes it"
        if in_ci:
            pytest.fail(f"{said}: record its hashes in SHARED_SCRIPTS, or stored trees can move")
        pytest.skip(said)
    return stored


def test_a_python_no_script_is_pinned_for_fails_in_ci_and_is_skipped_elsewhere():
    def ended(in_ci: bool) -> type | None:
        # Caught here by name: a skip let through would skip this test too.
        try:
            _stored_scripts((3, 99), in_ci=in_ci)
        except (pytest.fail.Exception, pytest.skip.Exception) as raised:
            return type(raised)
        return None

    assert _stored_scripts((3, 12), in_ci=True) is SHARED_SCRIPTS[3, 12]
    assert ended(in_ci=True) is pytest.fail.Exception
    assert ended(in_ci=False) is pytest.skip.Exception


def test_a_shared_script_is_written_as_it_was_stored(kit_script, monkeypatch):
    """Policy lock: the sharing rules are a stored format (see ``SHARED_SCRIPTS``).
    Losing it lets a rule change pass with every opened kit's tree silently
    dropped at its next load."""
    stored = _stored_scripts(sys.version_info[:2], in_ci=bool(os.environ.get("CI")))
    documents = kit_documents(10, group=4)
    _, shared = _both_ways(_items(documents), documents[0]["key"], monkeypatch)

    assert {
        10: hashlib.sha256(shared.code.encode()).hexdigest(),
        PIECES: hashlib.sha256(kit_script.encode()).hexdigest(),
    } == stored
