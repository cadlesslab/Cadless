"""The engine files a leaf key covers, pinned, and what is kept out of them.

A leaf key covers the whole bytes of a few engine files, so a commit that changes
one moves every key: each stored solid is a miss from then on, and a catalog is
built again from nothing. The pin here makes that a decision rather than a side
effect.
"""

from __future__ import annotations

import ast
import hashlib
import shutil
from pathlib import Path

import pytest

import cadless.item_key as item_key_module
from cadless import _worker_child, api_subset
from cadless.item_key import (
    HELPER_SOURCES,
    RUN_AND_BAKE_FILES,
    fonts_digest,
    helpers_called,
    leaf_key,
    runtime_digest,
    toolchain_identity,
)
from cadless.param_types import literal_types
from cadless.params import extract_params

PACKAGE = Path(item_key_module.__file__).parent
ITEM_KEYS_DOC = Path(__file__).parent.parent / "docs" / "extending" / "item-keys.md"

# The sha256 of each file a leaf key covers. Moving one of these moves every
# leaf key of every catalog: do it only for a change to what a recipe builds,
# and with it add a row to "What moves the keyed files, and their pin" in
# docs/extending/item-keys.md and say in the pull request that the keys move.
PINNED_RUN_AND_BAKE = {
    "script_runtime.py": "35ce53dd386275c9f33588304e0e652bb14878ef02b83ae55816cfa9c50ae30f",
    "api_subset.py": "594ed096cf03c4239c829ee92f4da23a52ef4254c90ce10a0c5f26003386931e",
    "params.py": "dc8b9232dac9814f627d9b85252eda6f3923d4d97c0eb401d9333a8060820cc0",
    "child_launch.py": "44b85ab03d13efaaf662fa36337fd57380ec62c234b3aa3f899b1444a32194b0",
    "_worker_child.py": "8d53e8e96daca177a86ca0b3230c0cab85456b7cd504e0ef2bde2f0c4e086dd4",
    "assembly_tree.py": "03c296d09a398cc4926b650a2c2f5f2ba5a6bd56924ac5f6db60526c7e42486d",
    "exporters.py": "4f5939f3468f2ff3671d4c871ea2d7ca9da39dc580fd0420ccff2ebd9d1d0ea5",
    "solid_bytes.py": "5acb0a071b50de79c20e6bff0b010caa3ecdf80a2256457c48f9c5b26630a5b6",
}

# The same for the files a helper's key covers: these move the key of every
# leaf that calls the helper.
PINNED_HELPER_SOURCES = {
    "joinery.py": "15af5925ddd38e9776d11a055296c584e5f1478666aca5b27c2382c52285e32a",
    "joint_sizes.py": "b0c6cf54e9f7e20a8619803c317af1d0f5cc65fb3b427b7f212f35342450a35f",
    "printer_profile.py": "bf446fd937e7a321acd3d733ba2221989e3d6493efad150a3b1daf7f25c3cede",
}

PINNED_FONTS = "fbdcc5a7c8a91226b5e07fb81b00e9aee7e92040955f6f9d9584f93a7bebc7e4"

# ``runtime_digest`` of the run-and-bake pins: the line the docs carry.
PINNED_RUN_AND_BAKE_DIGEST = "da6506561d7a26bda2298bf439c7203e6fa64b2c83ecc4f15bf4288fb018974c"

_MOVED = (
    "{files} changed, and a leaf key covers every byte of it: this commit moves every "
    "leaf key, so every stored solid is built again. If the change is to what a recipe "
    "builds, move the pin in tests/test_keyed_files.py, add a row to the pin table in "
    "docs/extending/item-keys.md and say in the pull request that the keys move. If it "
    "is not, make it in a file no key covers."
)


def _sha256(name: str) -> str:
    return hashlib.sha256((PACKAGE / name).read_bytes()).hexdigest()


def test_no_commit_moves_the_leaf_keys_without_saying_so() -> None:
    """Policy lock: a leaf key covers these files whole, so a commit that changes
    one moves every key, and the pin makes that a decision. Losing it, a release
    that changes no build again costs every catalog a rebuild of every solid."""
    pinned = {**PINNED_RUN_AND_BAKE, **PINNED_HELPER_SOURCES}
    keyed = {*RUN_AND_BAKE_FILES, *(name for files in HELPER_SOURCES.values() for name in files)}
    assert set(pinned) == keyed, "a file joined or left the keyed files: pin it, and say so"
    moved = sorted(name for name in pinned if _sha256(name) != pinned[name])
    assert not moved, _MOVED.format(files=", ".join(moved))
    assert fonts_digest() == PINNED_FONTS, _MOVED.format(files="a shipped font")


def test_the_pin_the_docs_carry_is_the_one_held_here() -> None:
    """The row is what says why the keys moved; a pin moved without one fails."""
    assert list(PINNED_RUN_AND_BAKE) == list(RUN_AND_BAKE_FILES)
    assert runtime_digest(PINNED_RUN_AND_BAKE) == PINNED_RUN_AND_BAKE_DIGEST
    assert f"`{PINNED_RUN_AND_BAKE_DIGEST}`" in ITEM_KEYS_DOC.read_text(encoding="utf-8")


_RECIPES = (
    'from build123d import *\nparams = {"w": 4.0}\nresult = Box(params["w"], 2, 1)\n',
    'from build123d import *\nparams = {"depth": 5.0}\n'
    'a, b = split_and_join(Box(20, 20, 20), Plane.XY, "dovetail", depth=params["depth"])\n'
    "result = a\n",
)


def _leaf_keys() -> list[str]:
    # With this machine's toolchain, as a store here files a solid; one recipe
    # calls a helper, so the helpers part is in a key too.
    keys = []
    for recipe in _RECIPES:
        params = extract_params(recipe)
        toolchain = toolchain_identity(helpers_called(recipe))
        keys.append(leaf_key(recipe, params, literal_types(params), toolchain))
    return keys


@pytest.fixture
def engine_copy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    # A copy of the package's modules and fonts, so a test can change their bytes.
    for source in PACKAGE.glob("*.py"):
        shutil.copy(source, tmp_path / source.name)
    shutil.copytree(PACKAGE / "fonts", tmp_path / "fonts")
    monkeypatch.setattr(item_key_module, "_PACKAGE_DIR", tmp_path)
    return tmp_path


@pytest.mark.parametrize("name", ["api_subset_doc.py", "_child_check.py"])
def test_rewording_the_prompt_or_the_asking_of_the_check_keeps_every_leaf_key(
    engine_copy: Path, name: str
) -> None:
    """A release moved every key for a reworded prompt and for handing one more
    field of a request to the check, neither of which changed a build."""
    before = _leaf_keys()
    changed = engine_copy / name
    changed.write_text(changed.read_text(encoding="utf-8") + "\n_LATER = 1\n", encoding="utf-8")
    assert _leaf_keys() == before


@pytest.mark.parametrize("name", ["api_subset.py", "_worker_child.py"])
def test_a_change_to_how_a_recipe_runs_or_bakes_still_moves_every_leaf_key(
    engine_copy: Path, name: str
) -> None:
    before = _leaf_keys()
    changed = engine_copy / name
    changed.write_text(changed.read_text(encoding="utf-8") + "\n_LATER = 1\n", encoding="utf-8")
    assert all(now != then for now, then in zip(_leaf_keys(), before, strict=True))


def test_the_keyed_policy_file_holds_no_words_for_the_model() -> None:
    """Prompt wording in the keyed file moved every key each time it was edited."""
    tree = ast.parse((PACKAGE / "api_subset.py").read_text(encoding="utf-8"))
    imported = [
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.Import, ast.ImportFrom))
        and getattr(node, "module", None) != "__future__"
    ]
    assert not imported, "the keyed policy file imports nothing"
    for name in ("API_SUBSET_DOC", "RESULT_SHAPE", "ALLOWED_EXAMPLE", "REJECTED_EXAMPLE"):
        assert not hasattr(api_subset, name), f"{name} is prompt text: it lives in api_subset_doc"
    # Nothing here is put together as prose: the policy is names, not sentences.
    assert not [node for node in ast.walk(tree) if isinstance(node, ast.JoinedStr)]


def test_the_keyed_child_asks_nothing_of_the_check_itself() -> None:
    """What is asked of the check changes with the check, release after release:
    in the keyed child, each such change moved every key."""
    tree = ast.parse(Path(_worker_child.__file__).read_text(encoding="utf-8"))
    read = sorted(
        {
            node.attr
            for node in ast.walk(tree)
            if isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "request"
        }
    )
    assert not read, f"the child reads {read} of a check request: _child_check reads it"
    named = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)} | {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }
    assert not named & {"measure_assembly", "read_check_request"}
