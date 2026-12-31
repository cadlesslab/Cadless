"""One part written at a scale: its files are the build's own with every length multiplied.

A build in other units than millimetres writes its files in millimetres. For a
build of one part that is the result itself, scaled about the world origin, and
a result is not only a solid: it may hold named shapes, each placed under the
one that holds it, and a writer reads those rather than the result's own
geometry. Every kind of result is held here to one rule, in every kind of file:
what is written at a scale is what is written at none, times the scale.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import pytest

from cadless import _worker_child, exporters
from cadless.config import Settings
from cadless.scene_mesh import drawn_mesh
from cadless.worker import run_code
from tests.glb_bounds import glb_parts, glb_world_bounds
from tests.measuring import measures
from tests.mesh_figures import signed_volume, stl_mesh

_KID = 'kid = Pos(5, 0, 0) * Box(1, 2, 3)\nkid.label = "kid"\nkid.color = Color(0.2, 0.4, 0.9, 1)\n'
_HELD = _KID + 'held = Compound(label="asm", children=[kid])\n'
_INNER = (
    _KID
    + 'inner = Compound(label="inner", children=[kid]).moved(Location((0, 10, 0), (0, 0, 90)))\n'
)
_TWICE = (
    "base = Box(1, 1, 1)\n"
    "near = base.moved(Location((2, 0, 0)))\n"
    'near.label = "near"\n'
    "near.color = Color(0.1, 0.7, 0.3, 1)\n"
    "far = base.moved(Location((6, 0, 0), (0, 0, 45)))\n"
    'far.label = "far"\n'
)

#: Every kind of result, by name: the script that builds it.
RESULTS = {
    "a bare solid": "result = (Pos(1, 2, 3) * Box(1, 2, 3)).solid()\n",
    "a shape that holds nothing": (
        "result = Pos(1, 2, 3) * Rot(0, 0, 30) * Box(1, 2, 3)\n"
        'result.label = "brick"\n'
        "result.color = Color(0.9, 0.5, 0.1, 1)\n"
    ),
    "a plain compound": "result = Compound([Pos(5, 0, 0) * Box(1, 2, 3)])\n",
    "a holder where it was made": _HELD + "result = held\n",
    "a holder moved": _HELD + "result = held.moved(Location((0, 10, 0)))\n",
    "a holder turned": _HELD + "result = held.moved(Location((0, 0, 0), (0, 0, 90)))\n",
    "a holder moved and turned": _HELD + "result = held.moved(Location((0, 10, 0), (0, 0, 90)))\n",
    "a holder of a holder": (
        _INNER
        + 'result = Compound(label="top", children=[inner]).moved(Location((3, 0, 0), (90, 0, 0)))\n'
    ),
    "a holder of a holder of a holder": (
        _INNER
        + 'mid = Compound(label="mid", children=[inner]).moved(Location((3, 0, 0), (90, 0, 0)))\n'
        + 'result = Compound(label="top", children=[mid]).moved(Location((0, 0, 7), (0, 45, 0)))\n'
    ),
    "a held shape turned and moved": (
        "kid = Rot(0, 0, 30) * Pos(5, 1, 0) * Box(1, 2, 3)\n"
        'kid.label = "kid"\n'
        'result = Compound(label="asm", children=[kid])\n'
    ),
    "one shape held twice": (
        _TWICE
        + 'result = Compound(label="top", children=[near, far]).moved(Location((0, 10, 0)))\n'
    ),
    "one holder held twice": (
        _TWICE
        + 'sub = Compound(label="sub", children=[near, far]).moved(Location((0, 10, 0)))\n'
        + "again = sub.moved(Location((0, 0, 5)))\n"
        + 'again.label = "again"\n'
        + 'result = Compound(label="top", children=[sub, again])\n'
    ),
}

#: The results that are one part: what is written at a scale as it stands.
ONE_PART = [name for name in RESULTS if "twice" not in name]

_METRES, _INCHES = 1000.0, 25.4


def _result_of(name: str):
    """The result of a script here, built in this process."""
    namespace: dict = {}
    exec("from build123d import *\n" + RESULTS[name], namespace)  # noqa: S102 - this file's own
    return namespace["result"]


def _figures(directory: Path) -> dict:
    """What each STEP, STL and GLB file in ``directory`` holds, by file name.

    Bounds as ``[x0, y0, z0, x1, y1, z1]`` and a volume for each; for a STEP,
    read back by the kernel, also its solids, and from its text its products'
    names, its colours, how many placements it holds and how many bodies.
    """
    from build123d import import_step  # noqa: PLC0415 - the kernel, only to read back

    found: dict = {}
    for path in sorted(directory.iterdir()):
        if path.suffix == ".step":
            shape, text = import_step(str(path)), path.read_bytes()
            box = shape.bounding_box()
            found[path.name] = {
                "bounds": [*box.min, *box.max],
                "volume": sum(solid.volume for solid in shape.solids()),
                "solids": len(shape.solids()),
                "names": sorted(re.findall(rb"PRODUCT\('([^']*)'", text)),
                "colours": sorted(re.findall(rb"COLOUR_RGB\('',([^)]*)\)", text)),
                "placements": text.count(b"NEXT_ASSEMBLY_USAGE_OCCURRENCE("),
                "bodies": text.count(b"MANIFOLD_SOLID_BREP("),
            }
        elif path.suffix == ".stl":
            points, triangles = stl_mesh(path)
            corners = np.array(points)
            found[path.name] = {
                "bounds": [*corners.min(axis=0), *corners.max(axis=0)],
                "volume": signed_volume((points, triangles)),
                "triangles": len(triangles),
            }
        elif path.suffix == ".glb":
            low, high = glb_world_bounds(path)
            points, triangles = drawn_mesh(path.read_bytes(), most_uses=10_000, most_points=10**7)
            found[path.name] = {
                "bounds": [*low, *high],
                # Held in metres by the file, read here in the build's frame.
                "volume": signed_volume((points.tolist(), triangles.tolist())),
                "names": [(part["name"], part["above"]) for part in glb_parts(path)],
                "colours": [part["colours"] for part in glb_parts(path)],
            }
    return found


def _same_at(scale: float, plain: dict, scaled: dict) -> None:
    """Hold the files ``scaled`` describes to those of ``plain``, every length times ``scale``."""
    assert sorted(scaled) == sorted(plain)
    for name, at_none in plain.items():
        at_scale = scaled[name]
        reach = max(map(abs, at_none["bounds"])) * scale
        # A mesh holds float32 corners; a STEP is exact.
        slack = reach * (1e-9 if name.endswith(".step") else 1e-5)
        assert at_scale["bounds"] == pytest.approx(
            [side * scale for side in at_none["bounds"]], abs=slack
        ), name
        assert at_scale["volume"] == pytest.approx(at_none["volume"] * scale**3, rel=1e-5), name
        for said in set(at_none) - {"bounds", "volume"}:
            assert at_scale[said] == at_none[said], (name, said)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """Each result built as any build is, once per result and scale: its directory."""
    made: dict = {}

    def build(name: str, scale: float) -> Path:
        if (name, scale) not in made:
            out = tmp_path_factory.mktemp("build")
            ran = run_code(
                "from build123d import *\n" + RESULTS[name],
                export_dir=str(out),
                export_scale=scale,
                kinds=("step", "stl", "glb"),
                config=Settings(worker_url="", exec_timeout_secs=120),
            )
            assert ran.ok, ran.error
            made[name, scale] = out
        return made[name, scale]

    return build


@pytest.mark.parametrize("name", list(RESULTS))
def test_a_build_in_metres_writes_the_files_of_the_build_in_millimetres_a_thousand_times_over(
    built, name
):
    plain = _figures(built(name, 1.0))

    # At no scale the files are where the result is, so the rule below holds
    # the scaled ones to the model and not to each other.
    box = _result_of(name).bounding_box()
    whole = "model" if name in ONE_PART else "assembly"
    for kind in ("step", "glb", "stl") if name in ONE_PART else ("step", "glb"):
        assert plain[f"{whole}.{kind}"]["bounds"] == pytest.approx(
            [*box.min, *box.max], abs=1e-4
        ), kind

    _same_at(_METRES, plain, _figures(built(name, _METRES)))


def test_a_holder_moved_is_written_where_it_was_moved_to_in_metres(built):
    # The case found: a moved holder's shape was written at the scale and at
    # the holder's place before it was moved, in every kind of file.
    written = _figures(built("a holder moved", _METRES))

    for file in ("model.step", "model.stl", "model.glb"):
        assert written[file]["bounds"] == pytest.approx(
            [4500.0, 9000.0, -1500.0, 5500.0, 11000.0, 1500.0], abs=0.05
        ), file


def _written(shape, directory: Path) -> dict:
    for export in (exporters.export_step, exporters.export_stl, exporters.export_glb):
        export(shape, str(directory))
    return _figures(directory)


@pytest.mark.parametrize("scale", [_INCHES, _METRES])
@pytest.mark.parametrize("name", list(RESULTS))
def test_a_result_scaled_is_written_as_itself_with_every_length_multiplied(tmp_path, name, scale):
    # Every kind of result, the ones of several parts too, which a build writes
    # part by part: the scaling is held to the rule whatever it is handed. At a
    # scale that is no power of ten, so no digit of a length survives by chance.
    result = _result_of(name)
    for directory in ("plain", "scaled"):
        (tmp_path / directory).mkdir()
    plain = _written(result, tmp_path / "plain")

    scaled = _worker_child._scaled(result, scale)

    _same_at(scale, plain, _written(scaled, tmp_path / "scaled"))


def _shapes(shape) -> list:
    return [shape, *(below for child in shape.children for below in _shapes(child))]


@pytest.mark.parametrize("name", list(RESULTS))
def test_scaling_a_result_leaves_the_result_as_it_was(name):
    # The solid a build keeps is read from the result after its files are written.
    result = _result_of(name)
    before = [(id(shape), id(shape.wrapped), shape.location) for shape in _shapes(result)]
    boxes = [tuple(shape.bounding_box().min) for shape in _shapes(result)]

    scaled = _worker_child._scaled(result, _INCHES)

    after = [(id(shape), id(shape.wrapped), shape.location) for shape in _shapes(result)]
    assert [(a, b) for a, b, _ in after] == [(a, b) for a, b, _ in before]
    assert [tuple(shape.bounding_box().min) for shape in _shapes(result)] == boxes
    assert not {id(shape) for shape in _shapes(scaled)} & {a for a, _, _ in before}


@pytest.mark.parametrize("name", ONE_PART)
def test_one_part_at_no_scale_is_the_result_itself(name):
    # Policy lock: a build in millimetres writes the shape it was handed, not a
    # copy of it, so its files are the ones it has always written. Losing it
    # changes every file of every build in millimetres.
    from cadless.assembly_tree import build_tree  # noqa: PLC0415 - the kernel, only for these

    result = _result_of(name)

    assert _worker_child._parts_to_export(result, build_tree(result, 1.0), 1.0) == [result]
    assert _worker_child._parts_to_export(result, build_tree(result, 1.0), 1.0)[0] is result


def test_a_geometry_placed_twice_once_inside_out_is_scaled_once_and_each_keeps_its_way_round():
    from build123d import Box, Compound, Location  # noqa: PLC0415 - the kernel, only for these

    first = Box(1, 2, 3)
    second = first.moved(Location((5, 0, 0)))
    second.wrapped = second.wrapped.Reversed()
    result = Compound(children=[first, second])
    ways = [child.wrapped.Orientation() for child in result.children]
    assert ways[0] != ways[1]

    near, far = _worker_child._scaled(result, _INCHES).children

    assert [near.wrapped.Orientation(), far.wrapped.Orientation()] == ways
    assert near.wrapped.IsPartner(far.wrapped)
    assert tuple(far.location.position) == pytest.approx((5 * _INCHES, 0.0, 0.0))


def _nested(deep: int):
    from build123d import Box, Compound  # noqa: PLC0415 - the kernel, only for these

    shape = Box(1, 1, 1)
    for _ in range(deep):
        shape = Compound(children=[shape])
    return shape


def test_a_result_nested_as_deep_as_allowed_is_scaled_and_one_deeper_is_refused():
    deepest = _worker_child.MOST_HELD_DEEP

    box = _worker_child._scaled(_nested(deepest), 2.0).bounding_box()
    assert [*box.min, *box.max] == pytest.approx([-1.0] * 3 + [1.0] * 3)

    with pytest.raises(ValueError, match=f"more than {deepest} deep"):
        _worker_child._scaled(_nested(deepest + 1), 2.0)


def test_a_result_that_reaches_one_shape_twice_is_refused_rather_than_walked():
    from build123d import Box, Compound  # noqa: PLC0415 - the kernel, only for these

    class HoldsItself(Compound):
        """A shape whose children are itself: a walk of it never ends."""

        children = property(lambda self: (self,), lambda self, held: None)

    with pytest.raises(ValueError, match="in two places"):
        _worker_child._scaled(HoldsItself([Box(1, 1, 1)]), 2.0)


@measures
def test_a_build_too_deep_to_scale_says_so_and_builds_in_millimetres(tmp_path):
    deep = _worker_child.MOST_HELD_DEEP + 1
    code = (
        "from build123d import *\nresult = Box(1, 1, 1)\n"
        f"for _ in range({deep}):\n    result = Compound(children=[result])\n"
    )
    cfg = Settings(worker_url="", exec_timeout_secs=120)

    in_metres = run_code(code, export_dir=str(tmp_path / "m"), export_scale=_METRES, config=cfg)
    in_millimetres = run_code(code, export_dir=str(tmp_path / "mm"), export_scale=1.0, config=cfg)

    assert not in_metres.ok
    assert f"more than {deep - 1} deep" in in_metres.error
    assert in_millimetres.ok, in_millimetres.error
    assert math.isclose(in_millimetres.volume, 1.0, rel_tol=1e-9)
