"""Where a recipe that declares no param types has them typed."""

from __future__ import annotations

from pathlib import Path

from cadless import item_key, param_types


def test_typing_undeclared_params_is_in_no_file_a_toolchain_hashes():
    # Hashed, every change to how an undeclared param is typed would change
    # every key, those of recipes that declare their types included.
    hashed = set(item_key.RUN_AND_BAKE_FILES).union(*item_key.HELPER_SOURCES.values())

    assert Path(param_types.__file__).name not in hashed
