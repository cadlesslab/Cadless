"""Invariants for the API-subset policy data."""

import ast

from cadless import api_subset as a
from cadless import api_subset_doc as d


def test_allowed_and_banned_modules_are_disjoint():
    assert a.ALLOWED_IMPORT_MODULES.isdisjoint(a.BANNED_IMPORT_MODULES)


def test_is_module_allowed_takes_the_exact_name_only():
    assert a.is_module_allowed("build123d")
    # A submodule is a module of its own, holding whatever it imported.
    assert not a.is_module_allowed("build123d.objects")
    assert not a.is_module_allowed("os")
    assert not a.is_module_allowed("os.path")


def test_examples_are_syntactically_valid_python():
    # Both examples must parse; only their *policy* validity differs.
    ast.parse(d.ALLOWED_EXAMPLE)
    ast.parse(d.REJECTED_EXAMPLE)


def test_allowed_example_only_imports_allowed_modules():
    tree = ast.parse(d.ALLOWED_EXAMPLE)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert a.is_module_allowed(node.module)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert a.is_module_allowed(alias.name)


def test_rejected_example_trips_the_policy():
    tree = ast.parse(d.REJECTED_EXAMPLE)
    banned_hits = [
        n.names[0].name
        for n in ast.walk(tree)
        if isinstance(n, ast.Import) and not a.is_module_allowed(n.names[0].name)
    ]
    assert "os" in banned_hits


def test_describe_policy_snapshot():
    policy = a.describe_policy()
    assert policy["result_variable"] == "result"
    assert "build123d" in policy["allowed_import_modules"]
    assert "subprocess" in policy["banned_import_modules"]
    assert "export_stl" in policy["build123d_withheld"]


def test_the_brief_asks_for_clearance_only_where_a_joint_moves():
    # Told to leave clearance at every joint, a table was built with its top
    # hovering over legs a clearance short of the length asked.
    said = " ".join(d.API_SUBSET_DOC.split())
    assert "clearance at every joint" not in said
    assert "rests on or is fastened to another meets it face to face" in said
    assert "Leave clearance only at a joint that moves or is printed in place" in said
    # and what the engine measures is still named, so a fixed joint is not fused
    assert "no two parts share any volume" in said
