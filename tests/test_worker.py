"""Execution-worker tests. Marked build123d: spawns subprocesses that
import the OCCT kernel."""

import hashlib
import json
import logging
import marshal
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

from cadless import _worker_child, child_launch, worker
from cadless._worker_child import RUN_BYTES, SENTINEL, PastTheCap, _Budget
from cadless.config import Settings
from cadless.item_key import HELPER_SOURCES, RUN_AND_BAKE_FILES, SHIPPED_FONTS, runtime_digest
from cadless.staging import StagingRefused, take_run
from cadless.worker import run_code
from tests.busy_child import busy_on_every_processor
from tests.detached import DETACH, running
from tests.measuring import measures

pytestmark = [pytest.mark.build123d, pytest.mark.usefixtures("a_generous_build_clock")]


def test_executes_valid_code_and_reports_geometry():
    res = run_code("from build123d import *\nresult = Box(10, 20, 30)")
    assert res.ok, res.error
    assert res.volume == pytest.approx(10 * 20 * 30, rel=1e-3)
    assert res.bbox == pytest.approx((10, 20, 30), rel=1e-3)
    # Deterministic assertion metrics: a single closed box.
    assert res.part_count == 1
    assert res.manifold is True


def test_a_build_of_a_solid_with_a_face_missing_reports_it_not_sound():
    # A measurement refuses such a solid, so a step that builds it is refused at import.
    res = run_code("from build123d import *\nresult = Solid(Shell(Box(2, 2, 2).faces()[:5]))\n")

    assert res.ok, res.error
    assert res.valid is False


def test_a_build_with_one_solid_that_is_not_sound_reports_it_not_sound():
    res = run_code(
        "from build123d import *\n"
        "result = Compound([Box(2, 2, 2), Pos(10, 0, 0) * Solid(Shell(Box(2, 2, 2).faces()[:5]))])\n"
    )

    assert res.ok, res.error
    assert res.valid is False


def test_a_build_whose_every_solid_is_sound_reports_them_sound():
    res = run_code(
        "from build123d import *\nresult = Box(10, 10, 10) + Pos(30, 0, 0) * Box(5, 5, 5)\n"
    )

    assert res.ok, res.error
    assert res.valid is True


def test_reports_part_count_for_multiple_solids():
    res = run_code(
        "from build123d import *\nresult = Box(10, 10, 10) + Pos(30, 0, 0) * Box(5, 5, 5)\n"
    )
    assert res.ok, res.error
    assert res.part_count == 2


def test_runtime_exception_is_captured():
    res = run_code("from build123d import *\nresult = Box(1, 1, 1) - Box(1, 1, 1)\nresult.volume")
    # subtracting equal boxes -> empty/degenerate solid is rejected
    assert not res.ok
    assert res.error


def test_missing_result_is_error():
    res = run_code("from build123d import *\nx = Box(1, 1, 1)")
    assert not res.ok
    assert "result" in res.error


def test_syntax_or_runtime_error_text():
    res = run_code("from build123d import *\nresult = 1 / 0")
    assert not res.ok
    assert "ZeroDivisionError" in res.error


def test_runtime_error_yields_structured_repair_context():
    # A pure-Python error (no OCCT needed) on a known line of the generated script.
    code = "x = 1\ny = 2\nresult = x / 0\n"
    res = run_code(code)
    assert not res.ok
    ctx = res.repair_context
    assert ctx is not None
    assert ctx.error_type == "ZeroDivisionError"
    assert "division by zero" in ctx.message
    # The offending line is mapped back from the traceback to the generated script.
    assert ctx.offending_line == "result = x / 0"
    # Full traceback captured (not just the message).
    assert "Traceback (most recent call last)" in ctx.last_traceback
    assert "ZeroDivisionError" in ctx.last_traceback


def test_wall_clock_timeout():
    cfg = Settings(exec_timeout_secs=2.0)
    res = run_code("while True:\n    pass\nresult = 1", config=cfg)
    assert not res.ok
    assert res.timed_out


def test_a_build_on_an_assembly_turn_runs_on_the_assembly_clock():
    cfg = Settings(exec_timeout_secs=1.0, assembly_exec_timeout_secs=2.0)
    res = run_code(
        "while True:\n    pass\nresult = 1", check_assembly=True, assembly_turn=True, config=cfg
    )
    assert res.timed_out
    assert "exceeded 2s" in res.error


def test_a_measured_build_on_any_other_turn_keeps_the_plain_clock():
    # Every pipeline build is measured, so the measurement cannot be what earns
    # the longer clock: only a turn that asked for an assembly does.
    cfg = Settings(exec_timeout_secs=1.0, assembly_exec_timeout_secs=2.0)
    res = run_code("while True:\n    pass\nresult = 1", check_assembly=True, config=cfg)
    assert res.timed_out
    assert "exceeded 1s" in res.error


def test_export_writes_artifacts(tmp_path):
    res = run_code(
        "from build123d import *\nresult = Box(8, 8, 8)",
        export_dir=str(tmp_path),
    )
    assert res.ok, res.error
    assert res.step_path and res.glb_path
    import os

    assert os.path.getsize(res.step_path) > 0
    assert os.path.getsize(res.glb_path) > 0


def test_export_writes_one_file_per_part(tmp_path):
    """Two disjoint solids become two files of each kind, numbered from zero.

    The count was already reported before this; the geometry was not. Both solids
    went into one file per kind, so the second part had nowhere to be addressed
    from and nothing downstream could tell it had been lost.
    """
    res = run_code(
        "from build123d import *\nresult = Box(10, 10, 10) + Pos(30, 0, 0) * Box(5, 5, 5)\n",
        export_dir=str(tmp_path),
        # With no GLB asked, nothing is kept in solids, and each part has files of its own.
        kinds=["step", "stl"],
    )
    assert res.ok, res.error
    assert res.part_count == 2
    for kind in ("step", "stl"):
        assert sorted(p.name for p in tmp_path.glob(f"model_p*.{kind}")) == [
            f"model_p0.{kind}",
            f"model_p1.{kind}",
        ]
        # Not beside them: one shape per directory, or a reader finds both.
        assert not (tmp_path / f"model.{kind}").exists()


def test_each_part_of_a_split_build_is_drawn_where_it_is(tmp_path):
    """Every part's files span the box the part occupies in the built model.

    Both boxes sit where the ``Locations`` put them, and each part's GLB agrees
    with the OBJ written beside it: a GLB that disagrees draws that part away
    from its neighbours.
    """
    from cadless import exporters
    from cadless.catalog.thumbnail import load_mesh
    from tests.glb_bounds import PLACEMENT_TOLERANCE_MM, glb_world_bounds

    code = (
        "from build123d import *\n"
        "with BuildPart() as built:\n"
        "    with Locations((100, 0, 0), (0, 70, 50)):\n"
        "        Box(10, 20, 30)\n"
        "result = built.part\n"
    )
    kept = run_code(code, export_dir=str(tmp_path / "kept"))
    # Asked for no glb, a build writes its parts' files in the world frame.
    world = run_code(code, export_dir=str(tmp_path / "world"), kinds=["obj"])
    assert kept.ok and world.ok, (kept.error, world.error)
    derived = exporters.derive_each(
        "obj",
        exporters.solid_files(tmp_path / "kept", "solid_glb"),
        kept.parts,
        str(tmp_path / "derived"),
        most_triangles=100_000,
    )
    expected = {0: [-5, 60, 35, 5, 80, 65], 1: [95, -10, -15, 105, 10, 15]}
    for index in (0, 1):
        for obj in (tmp_path / "world" / f"model_p{index}.obj", derived[index]):
            vertices = load_mesh(Path(obj)).reshape(-1, 3)
            obj_box = [*vertices.min(axis=0), *vertices.max(axis=0)]
            assert obj_box == pytest.approx(expected[index], abs=PLACEMENT_TOLERANCE_MM), obj
    low, high = glb_world_bounds(tmp_path / "kept" / "assembly.glb")
    whole = [min(expected[0][i], expected[1][i]) for i in range(3)]
    whole += [max(expected[0][i], expected[1][i]) for i in range(3, 6)]
    assert [*low, *high] == pytest.approx(whole, abs=PLACEMENT_TOLERANCE_MM)


_CAR = (
    "from build123d import *\n"
    "chassis = Box(30, 40, 4)\n"
    "chassis.label = 'chassis'\n"
    "axle = Box(20, 1, 1)\n"
    "axle.label = 'axle_f'\n"
    "wheel_fl = Pos(-10, 0, 0) * Cylinder(3, 2)\n"
    "wheel_fl.label = 'wheel_fl'\n"
    "wheel_fr = Pos(10, 0, 0) * Cylinder(3, 2)\n"
    "wheel_fr.label = 'wheel_fr'\n"
    "front = Compound(children=[axle, wheel_fl, wheel_fr], label='front_axle')\n"
    "front.location = Pos(0, 25, 0)\n"
    "result = Compound(children=[chassis, front], label='car')\n"
)


def test_a_labelled_assembly_reports_its_parts_by_name_in_solids_order(tmp_path):
    """The names the code gave its parts come back with the build."""
    res = run_code(_CAR, export_dir=str(tmp_path))

    assert res.ok, res.error
    assert res.part_count == 4
    assert [(p["index"], p["name"], p["path"]) for p in res.parts] == [
        (0, "chassis", ["car"]),
        (1, "axle_f", ["car", "front_axle"]),
        (2, "wheel_fl", ["car", "front_axle"]),
        (3, "wheel_fr", ["car", "front_axle"]),
    ]
    # Kept in its solids: each part names the solid it places, numbered as the
    # parts first place them, and no part has a file of its own.
    assert [p["solid"] for p in res.parts] == [0, 1, 2, 3]
    assert list(tmp_path.glob("model_p*")) == []


def test_a_one_solid_build_reports_one_unnamed_part():
    res = run_code("from build123d import *\nresult = Box(8, 8, 8)")

    assert res.ok, res.error
    assert res.parts == [{"index": 0, "name": "part0", "path": [], "color": None}]


def test_a_one_solid_build_exports_the_shape_it_was_given(tmp_path):
    """A one-part build's files are byte for byte what exporting the shape itself writes.

    The part read out of the tree is the same geometry with its placement baked
    in, and its GLB would be written differently: the shape the code built is
    what a one-part build has always exported.
    """
    from build123d import Box, Pos, Rot

    from cadless import exporters

    code = "from build123d import *\nresult = Pos(5, 0, 0) * Rot(0, 0, 30) * Box(4, 6, 8)\n"
    res = run_code(code, export_dir=str(tmp_path / "built"))
    assert res.ok, res.error

    shape = Pos(5, 0, 0) * Rot(0, 0, 30) * Box(4, 6, 8)
    for kind in ("glb", "stl", "obj"):
        direct = exporters.EXPORTERS[kind](shape, str(tmp_path / "direct"), "model")
        built = tmp_path / "built" / f"model.{kind}"
        assert built.read_bytes() == Path(direct).read_bytes(), kind


def _built_boxes(code: str, scale: float) -> list[list[float]]:
    """Each solid's box in the built model, in millimetres at ``scale``."""
    namespace: dict = {}
    exec(code, namespace)  # noqa: S102 - the test's own fixed code
    boxes = []
    for solid in namespace["result"].solids():
        bb = solid.bounding_box()
        boxes.append([scale * v for v in (*bb.min, *bb.max)])
    return boxes


def _obj_box(path) -> list[float]:
    from cadless.catalog.thumbnail import load_mesh

    vertices = load_mesh(path).reshape(-1, 3)
    return [*vertices.min(axis=0), *vertices.max(axis=0)]


def test_a_placed_assembly_is_scaled_into_millimetres_part_by_part(tmp_path):
    """The export scale converts a part's position as well as its size.

    The car here is placed 100 units out, and every part, derived from the solid
    it places, lands at 2x its place in the model, each under the number its name
    was reported with.
    """
    from cadless import exporters

    code = _CAR + "result.location = Pos(100, 0, 0)\n"

    res = run_code(code, export_dir=str(tmp_path / "out"), export_scale=2.0)

    assert res.ok, res.error
    assert [p["name"] for p in res.parts] == ["chassis", "axle_f", "wheel_fl", "wheel_fr"]
    solids = exporters.solid_files(tmp_path / "out", "solid_glb")
    derived = exporters.derive_each(
        "obj", solids, res.parts, str(tmp_path / "derived"), most_triangles=100_000
    )
    for index, expected in enumerate(_built_boxes(code, 2.0)):
        # A cylinder's mesh falls short of its exact box by its tessellation.
        assert _obj_box(derived[index]) == pytest.approx(expected, abs=0.01)


def test_a_placed_single_solid_is_scaled_about_the_origin(tmp_path):
    """A one-part build is exported as the shape it was, converted the same way as parts."""
    code = "from build123d import *\nresult = Pos(5, 0, 0) * Rot(0, 0, 30) * Box(4, 6, 8)\n"

    res = run_code(code, export_dir=str(tmp_path), export_scale=1000.0)

    assert res.ok, res.error
    (expected,) = _built_boxes(code, 1000.0)
    assert _obj_box(tmp_path / "model.obj") == pytest.approx(expected, abs=1e-2)


def test_a_single_solid_still_exports_under_the_plain_name(tmp_path):
    """The upgrade path. An installation that never asks for an assembly sees
    exactly the tree it has always had, which is what lets the re-run path go on
    looking for ``model.{kind}`` by name."""
    res = run_code("from build123d import *\nresult = Box(8, 8, 8)", export_dir=str(tmp_path))
    assert res.ok, res.error
    assert (tmp_path / "model.step").exists()
    assert list(tmp_path.glob("model_p*.step")) == []


def test_a_rebuild_leaves_none_of_the_previous_shape_behind(tmp_path):
    """Callers reuse an export directory, so a build lands on top of the last
    one's files. Without clearing, a two-part build followed by a one-solid one
    leaves both namings side by side and whoever scans the directory has to guess
    which is current -- and the stale one wins whenever it is found first.
    """
    run_code(
        "from build123d import *\nresult = Box(10, 10, 10) + Pos(30, 0, 0) * Box(5, 5, 5)\n",
        export_dir=str(tmp_path),
    )
    assert list(tmp_path.glob("solid_*.glb"))

    run_code("from build123d import *\nresult = Box(8, 8, 8)", export_dir=str(tmp_path))

    assert (tmp_path / "model.stl").exists()
    assert list(tmp_path.glob("model_p*")) == []
    assert [p for p in tmp_path.glob("solid_*") if p.suffix in (".glb", ".step")] == []


def test_an_assembly_is_also_written_whole(tmp_path):
    """A build of several parts gets one GLB and one STEP of the whole, beside its parts."""
    res = run_code(_CAR, export_dir=str(tmp_path))

    assert res.ok, res.error
    assert res.assembly_glb_path == str(tmp_path / "assembly.glb")
    assert res.assembly_step_path == str(tmp_path / "assembly.step")
    assert (tmp_path / "assembly.glb").stat().st_size > 0
    assert (tmp_path / "assembly.step").stat().st_size > 0


def test_a_one_part_rebuild_leaves_no_whole_assembly_behind(tmp_path):
    """The whole-assembly files go with the build that wrote them, and the motion
    file beside them -- the pipeline's, not the worker's -- is left alone."""
    run_code(_CAR, export_dir=str(tmp_path))
    assert (tmp_path / "assembly.glb").exists()
    (tmp_path / "assembly.json").write_text("{}")

    res = run_code("from build123d import *\nresult = Box(8, 8, 8)", export_dir=str(tmp_path))

    assert res.ok, res.error
    assert res.assembly_glb_path is None
    assert not (tmp_path / "assembly.glb").exists()
    assert not (tmp_path / "assembly.step").exists()
    assert (tmp_path / "assembly.json").read_text() == "{}"


def test_export_scale_scales_artifacts_not_geometry(tmp_path):
    """Metre-authored domains export at 1000x so mm-assuming consumers read
    correct real-world size (issue #18); the geometry summary stays unscaled."""
    res = run_code(
        "from build123d import *\nresult = Box(2, 2, 2)",
        export_dir=str(tmp_path),
        export_scale=1000.0,
    )
    assert res.ok, res.error
    assert res.volume == pytest.approx(8.0, rel=1e-3)  # authoring units
    assert res.bbox == pytest.approx((2, 2, 2), rel=1e-3)

    # The thumbnail renderer reads meshes on the reading side; the metrics
    # reader this used to call left with the authoring stack.
    from cadless.catalog.thumbnail import load_mesh

    for path in (res.stl_path, res.obj_path):
        tris = load_mesh(path).reshape(-1, 3)
        span = tris.max(axis=0) - tris.min(axis=0)
        assert span == pytest.approx((2000.0, 2000.0, 2000.0), rel=1e-3)


# --- the assembly measurement, through the real child ---------------------


def test_a_multi_part_build_reports_assembly_measurements_when_asked():
    res = run_code(
        "from build123d import *\nresult = Box(20, 20, 10) + Pos(20.2, 0, 0) * Box(20, 20, 10)\n",
        check_assembly=True,
    )
    assert res.ok, res.error
    assert res.part_count == 2
    assert res.assembly is not None
    assert len(res.assembly.part_bboxes) == 2
    assert res.assembly.order is not None


def test_asking_for_the_check_changes_no_byte_of_what_a_build_keeps(tmp_path):
    """What asks the measurement is no part of a leaf's key, so it must leave a
    build's kept solids as they are: the files the store keeps are the same
    bytes whether or not a check was asked of the build."""
    code = "from build123d import *\nresult = Box(20, 20, 10) + Pos(20.2, 0, 0) * Box(20, 20, 10)\n"
    from cadless.assembly_check import CheckRequest

    plain, asked = tmp_path / "plain", tmp_path / "asked"

    first = run_code(code, export_dir=str(plain), kinds=["stl", "step"])
    second = run_code(
        code, export_dir=str(asked), kinds=["stl", "step"], check=CheckRequest(order=[0, 1])
    )

    assert first.ok and second.ok, (first.error, second.error)
    assert second.assembly is not None and first.assembly is None
    kept = sorted(path.name for path in plain.iterdir())
    assert kept == sorted(path.name for path in asked.iterdir())
    assert any(name.startswith("solid_") for name in kept)

    def held(path):
        # A STEP file's header says when it was written, and nothing else here does.
        written_at = rb"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d"
        return (
            re.sub(written_at, b"", path.read_bytes())
            if path.suffix == ".step"
            else path.read_bytes()
        )

    for name in kept:
        assert held(plain / name) == held(asked / name), name


def test_a_build_that_did_not_ask_carries_no_assembly_measurements():
    res = run_code(
        "from build123d import *\nresult = Box(20, 20, 10) + Pos(20.2, 0, 0) * Box(20, 20, 10)\n"
    )
    assert res.ok, res.error
    assert res.part_count == 2
    assert res.assembly is None


def test_a_single_part_build_carries_no_assembly_measurements_even_when_asked():
    res = run_code("from build123d import *\nresult = Box(10, 20, 30)", check_assembly=True)
    assert res.ok, res.error
    assert res.assembly is None


def test_the_order_search_reports_the_axis_each_part_comes_out_along():
    # A tongue inside a through-channel: the only way either part comes free is
    # along the channel. The channel deliberately runs in Z rather than X, because
    # X is the first direction the search tries -- a search that recorded the
    # candidate it started with instead of the one that worked would pass a
    # channel in X and has to go red here.
    res = run_code(
        "from build123d import *\n"
        "result = (Box(20, 20, 40) - Box(10.4, 10.4, 41)) + Box(10, 10, 39.6)\n",
        check_assembly=True,
    )
    assert res.ok, res.error
    assert res.part_count == 2
    assert res.assembly is not None
    assert res.assembly.order is not None
    assert len(res.assembly.releases) == 2
    # One entry per part, and the part left standing carries none: nothing is
    # left to block it, so any heading would pass and none would be measured.
    recorded = [release for release in res.assembly.releases if release]
    assert len(recorded) == 1
    for release in recorded:
        assert abs(release[2]) == pytest.approx(1.0, abs=1e-6)
        assert release[0] == pytest.approx(0.0, abs=1e-6)
        assert release[1] == pytest.approx(0.0, abs=1e-6)


def test_the_headings_are_filed_by_part_and_not_by_the_order_they_were_freed_in():
    # Everything downstream indexes releases by part, and filing them by the
    # order parts came out instead would still give one entry each, one of them
    # empty, every heading a real one -- with each part drawn moving the way a
    # different part moves.
    #
    # A stack cannot show that: the search frees the lowest free index first, so
    # on anything unobstructed the two orders coincide and the mistake is
    # invisible. Here a peg sits in a blind hole under a lid and cannot move at
    # all until the block housing it drops away, so the block comes out first and
    # the orders disagree. The peg then slides out sideways, which is a different
    # heading from the block's -- filed the other way round, the two swap.
    res = run_code(
        "from build123d import *\n"
        "peg = Pos(0, 0, 5.0) * Box(10, 10, 9.6)\n"
        "block = Box(40, 40, 20) - Pos(0, 0, 5.5) * Box(10.4, 10.4, 11)\n"
        "lid = Pos(0, 0, 13.2) * Box(40, 40, 6)\n"
        "result = peg + block + lid\n",
        check_assembly=True,
    )
    assert res.ok, res.error
    assert res.assembly is not None
    order = res.assembly.order
    assert order is not None
    boxes = res.assembly.part_bboxes
    releases = res.assembly.releases
    assert len(releases) == 3

    # The premise, asserted rather than assumed: this catches the mistake only
    # while the two orders disagree, and which index each solid lands on is the
    # kernel's to decide. Left unstated, a kernel that returned them in another
    # order would line the two up and the test would go quietly green while
    # guarding nothing -- which is what the first version of this fixture did.
    removal = list(reversed(order))
    assert removal[:-1] != list(range(len(removal) - 1)), (
        f"fixture no longer discriminates: removal order {removal} follows part order"
    )

    # Identified by shape rather than by a fixed index, so the test reads the
    # same whatever order the solids come back in.
    peg = min(range(3), key=lambda i: boxes[i][0] * boxes[i][1])
    block = max(range(3), key=lambda i: boxes[i][2])
    assert peg != block

    assert releases[block][2] == pytest.approx(-1.0, abs=1e-6)  # drops away downward
    assert abs(releases[peg][0]) == pytest.approx(1.0, abs=1e-6)  # slides out sideways
    assert releases[order[0]] == []  # the part left standing carries no heading


def test_the_parts_are_measured_after_the_export_scale_is_applied():
    # The summary stays in authoring units while the export is millimetres. The
    # build volume the checks run against is millimetres, so measuring the
    # unscaled solids would compare the two and never refuse a metres-authored
    # model. The bbox below is 1 unit; scaled by 1000 the part boxes must read
    # 1000 mm while the summary bbox still reads 1.
    res = run_code(
        "from build123d import *\nresult = Box(1, 1, 1) + Pos(2, 0, 0) * Box(1, 1, 1)\n",
        export_scale=1000.0,
        check_assembly=True,
    )
    assert res.ok, res.error
    assert res.bbox == pytest.approx((3.0, 1.0, 1.0), rel=1e-3)
    assert res.assembly is not None
    for box in res.assembly.part_bboxes:
        assert box == pytest.approx([1000.0, 1000.0, 1000.0], rel=1e-3)


def test_where_parts_overlap_comes_back_in_the_units_the_script_wrote():
    # Measured in millimetres, a script written in metres is still told where its
    # parts meet in the coordinates it placed them at.
    res = run_code(
        "from build123d import *\n"
        "result = Compound(children=[Box(1, 1, 1), Pos(0.5, 0, 0) * Box(1, 1, 1)])\n",
        export_scale=1000.0,
        check_assembly=True,
    )
    assert res.ok, res.error
    assert res.assembly is not None
    _first, _second, *box = res.assembly.overlap_boxes[0]
    assert box == pytest.approx([0.0, -0.5, -0.5, 0.5, 0.5, 0.5], abs=1e-6)


def test_labels_that_are_not_text_still_name_the_whole_assembly(tmp_path):
    code = (
        "from build123d import *\n"
        "a = Box(4, 4, 4)\n"
        "b = Pos(10, 0, 0) * Box(4, 4, 4)\n"
        "result = Compound(children=[a, b])\n"
        "a.label = 1\n"
        "b.label = 2\n"
    )

    res = run_code(code, export_dir=str(tmp_path))

    assert res.ok, res.error
    assert [p["name"] for p in res.parts] == ["1", "2"]
    assert (tmp_path / "assembly.glb").stat().st_size > 0


def test_a_dangling_link_where_a_whole_file_goes_is_cleared(tmp_path):
    """``exists`` follows a link, so a dangling one would be written through."""
    target = tmp_path / "elsewhere.step"
    (tmp_path / "assembly.step").symlink_to(target)

    res = run_code(_CAR, export_dir=str(tmp_path))

    assert res.ok, res.error
    assert not (tmp_path / "assembly.step").is_symlink()
    assert not target.exists()


def test_a_dangling_link_where_a_part_file_goes_is_cleared(tmp_path):
    target = tmp_path / "elsewhere.stl"
    (tmp_path / "model_p0.stl").symlink_to(target)

    res = run_code(_CAR, export_dir=str(tmp_path))

    assert res.ok, res.error
    assert not (tmp_path / "model_p0.stl").is_symlink()
    assert not target.exists()


def test_the_measurement_takes_a_share_of_the_time_left():
    """A build that already ran long is not pushed past its own timeout."""
    from cadless import assembly_measure
    from cadless._child_check import measurement_budget

    share = assembly_measure.MEASUREMENT_TIME_SHARE
    assert measurement_budget(30.0, 0.0) == pytest.approx(30.0 * share)
    assert measurement_budget(30.0, 27.0) == pytest.approx(3.0 * share)
    assert measurement_budget(30.0, 40.0) == 0.0


def test_a_worker_with_no_clock_measures_on_the_fixed_budget():
    from cadless import assembly_measure
    from cadless._child_check import measurement_budget

    assert measurement_budget(0.0, 5.0) == assembly_measure.MEASUREMENT_TIME_BUDGET_SECONDS


def test_the_child_measures_on_a_share_of_the_time_left(tmp_path, monkeypatch, capsys):
    """Wired through the child itself, not only the helper beside it."""
    import time

    from cadless import _worker_child, assembly_measure
    from cadless.assembly_check import AssemblyMeasurements

    seen = {}

    def fake_measure(parts, time_budget, names=None, scale=1.0):
        seen["budget"] = time_budget
        return AssemblyMeasurements(part_bboxes=[], gaps=[], order=None)

    monkeypatch.setattr(assembly_measure, "measure_assembly", fake_measure)
    monkeypatch.setattr(_worker_child, "_STARTED", time.monotonic() - 12.0)
    code_file = tmp_path / "m.py"
    code_file.write_text(
        "from build123d import *\nresult = Compound([Box(1, 1, 1), Pos(5, 0, 0) * Box(1, 1, 1)])\n"
    )

    _worker_child.main(["prog", str(code_file), "", "1", "1", "30"])
    capsys.readouterr()

    assert 0.0 < seen["budget"] <= (30.0 - 12.0) * assembly_measure.MEASUREMENT_TIME_SHARE


def test_the_child_hands_the_tree_s_names_to_the_measurement(tmp_path, monkeypatch, capsys):
    from cadless import _worker_child, assembly_measure
    from cadless.assembly_check import AssemblyMeasurements

    seen = {}

    def fake_measure(parts, time_budget, names=None, scale=1.0):
        seen["names"] = names
        return AssemblyMeasurements(part_bboxes=[], gaps=[], order=None)

    monkeypatch.setattr(assembly_measure, "measure_assembly", fake_measure)
    code_file = tmp_path / "m.py"
    code_file.write_text(
        "from build123d import *\n"
        "a = Box(1, 1, 1)\n"
        "a.label = 'base'\n"
        "b = Pos(5, 0, 0) * Box(1, 1, 1)\n"
        "b.label = 'lid'\n"
        "result = Compound(children=[a, b])\n"
    )

    _worker_child.main(["prog", str(code_file), "", "1", "1", "30"])
    capsys.readouterr()

    assert seen["names"] == ["base", "lid"]


# --- what the parent reads back from the child -------------------------------
#
# A worker on another engine build, or a child that went wrong, can send a line
# of any shape: nothing in it can be trusted to have the shape this child would
# have given it.


def _forged(monkeypatch, payload, returncode: int = 0) -> None:
    """Have the next child run print ``payload`` as its result line and exit with ``returncode``."""
    line = f"{SENTINEL} {payload if isinstance(payload, str) else json.dumps(payload)}"

    def run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, returncode, stdout=line + "\n", stderr="")

    stand_in = types.SimpleNamespace(run=run, TimeoutExpired=subprocess.TimeoutExpired)
    monkeypatch.setattr(worker, "subprocess", stand_in)


def _child_of(cmd: list[str]) -> list[str]:
    """The child's own command line, past its holder's where it runs held."""
    return cmd[4:] if cmd[1:3] == ["-m", "cadless._held"] else cmd


@pytest.mark.parametrize(
    "line",
    ["[1, 2]", "[" * 100_000 + "]" * 100_000, '{"ok": true, "volume": ' + "1" * 5_000 + "}"],
    ids=["a list", "nesting past the parser", "an integer past the parser"],
)
def test_a_result_that_is_not_an_object_is_a_failed_build(monkeypatch, line):
    # The last two raised out of the parser, and so out of run_code.
    _forged(monkeypatch, line)
    res = run_code("result = 1\n")
    assert res.ok is False
    assert res.error


@pytest.mark.parametrize(
    ("returncode", "timed_out"),
    [(1, False), (-24, True), (-11, False)],
    ids=["an error", "the CPU limit's signal", "a crash"],
)
def test_a_success_from_a_child_that_did_not_exit_cleanly_is_a_failed_build(
    monkeypatch, returncode, timed_out
):
    # A child that reported success exits 0. One that did not finish cleanly
    # after its line is no success, whatever the line says; one a signal ended
    # is reported as the no-line case reports it.
    _forged(monkeypatch, {"ok": True, "volume": 1.0, "bbox": [1.0, 1.0, 1.0]}, returncode)

    res = run_code("result = 1\n")

    assert (res.ok, res.timed_out) == (False, timed_out)


def test_a_build_whose_holder_ran_out_its_clock_ran_out_of_time(monkeypatch):
    monkeypatch.setattr(worker, "_HOLDS", True)
    _forged(monkeypatch, {"ok": True, "volume": 1.0, "bbox": [1.0, 1.0, 1.0]}, 124)

    res = run_code("result = 1\n", config=Settings(worker_url="", exec_timeout_secs=7))

    assert (res.ok, res.timed_out) == (False, True)
    assert res.error == "execution exceeded 7s wall-clock limit"


def test_a_build_whose_holder_could_hold_nothing_is_unavailable_not_repaired(monkeypatch):
    # Nothing was started, and no script could change that.
    monkeypatch.setattr(worker, "_HOLDS", True)
    _forged(monkeypatch, {"ok": True, "volume": 1.0, "bbox": [1.0, 1.0, 1.0]}, 126)

    res = run_code("result = 1\n")

    assert (res.ok, res.unavailable) == (False, True)


def test_a_build_whose_holder_could_not_stop_all_it_started_fails(monkeypatch):
    monkeypatch.setattr(worker, "_HOLDS", True)
    _forged(monkeypatch, {"ok": True, "volume": 1.0, "bbox": [1.0, 1.0, 1.0]}, 125)

    res = run_code("result = 1\n")

    assert (res.ok, res.timed_out) == (False, False)
    assert res.error == "what the build started could not all be held to it and stopped"


def _clocked(monkeypatch) -> list:
    """Have each child run's whole command line, and the clock it is run on, recorded."""
    runs = []

    def run(cmd, **kwargs):
        runs.append((cmd, kwargs["timeout"]))
        line = f"{SENTINEL} " + json.dumps({"ok": True, "volume": 1.0, "bbox": [1.0, 1.0, 1.0]})
        return subprocess.CompletedProcess(cmd, 0, stdout=line + "\n", stderr="")

    stand_in = types.SimpleNamespace(run=run, TimeoutExpired=subprocess.TimeoutExpired)
    monkeypatch.setattr(worker, "subprocess", stand_in)
    return runs


def test_a_build_s_child_runs_under_a_holder_keeping_the_build_s_clock(monkeypatch):
    from cadless import reaper

    monkeypatch.setattr(worker, "_HOLDS", True)
    runs = _clocked(monkeypatch)

    run_code("result = 1\n", config=Settings(worker_url="", exec_timeout_secs=7))

    ((cmd, timeout),) = runs
    assert cmd[:3] == [sys.executable, "-m", "cadless._held"]
    assert float(cmd[3]) == 7
    assert _child_of(cmd)[1:3] == ["-m", "cadless._worker_child"]
    # Past the holder's clock and the stop after it, so this one ends only a
    # holder that cannot end.
    assert timeout >= 7 + reaper.GRACE


def test_a_build_s_child_runs_on_its_own_clock_where_nothing_holds_it(monkeypatch):
    monkeypatch.setattr(worker, "_HOLDS", False)
    runs = _clocked(monkeypatch)

    run_code("result = 1\n", config=Settings(worker_url="", exec_timeout_secs=7))

    ((cmd, timeout),) = runs
    assert cmd[1:3] == ["-m", "cadless._worker_child"]
    assert timeout == 7


#: Stands in for the interpreter: run as a build's child, it first leaves a
#: sleeper in a session of its own, as a daemon does, named in a file.
_LEAVING = """#!/bin/sh
if [ "$2" = "cadless._worker_child" ]; then
    "{python}" -c '{detach}' "{named}" || exit 99
    {then}
fi
exec "{python}" "$@"
"""


@pytest.fixture
def leaving(tmp_path, monkeypatch):
    """Have each build's child leave a sleeper, then do ``then``; the sleeper's pid file.

    The sleeper is killed after, wherever it is left running.
    """
    named = tmp_path / "sleeper"

    def leave(then: str = "") -> Path:
        wrapper = tmp_path / "python"
        wrapper.write_text(
            _LEAVING.format(python=sys.executable, detach=DETACH, named=named, then=then)
        )
        wrapper.chmod(0o755)
        monkeypatch.setattr(sys, "executable", str(wrapper))
        return named

    yield leave
    if named.exists() and running(pid := int(named.read_text())):
        os.kill(pid, signal.SIGKILL)


@pytest.mark.skipif(sys.platform != "linux", reason="a build is held on Linux alone")
def test_nothing_a_local_build_started_is_running_once_run_code_returns(leaving):
    named = leaving()

    run_code("result = 1\n", config=Settings(worker_url=""))

    assert not running(int(named.read_text()))


@pytest.mark.skipif(sys.platform != "linux", reason="a build is held on Linux alone")
def test_a_local_build_past_its_clock_is_ended_by_its_holder_with_all_it_started(leaving):
    named = leaving(then="exec sleep 300")
    began = time.monotonic()

    res = run_code("result = 1\n", config=Settings(worker_url="", exec_timeout_secs=5))

    assert res.timed_out is True
    # Its holder's clock ended it, not the one over the holder.
    assert time.monotonic() - began < worker._HELD_SLACK_SECS
    assert not running(int(named.read_text()))


def _dying(monkeypatch, returncode: int | None, *, writes=(), line: str = "", at: int = 4) -> None:
    """Have the next child write ``writes`` into its export directory, then end with ``returncode``.

    ``None`` has the clock end it instead. ``at`` is where the command line
    names that directory: a build's after the interpreter's three words and the
    script, a measurement's after its mode and kit as well.
    """

    def run(cmd, **kwargs):
        for name in writes:
            (Path(_child_of(cmd)[at]) / name).write_bytes(b"half written")
        if returncode is None:
            raise subprocess.TimeoutExpired(cmd, kwargs.get("timeout"))
        return subprocess.CompletedProcess(cmd, returncode, stdout=line, stderr="")

    stand_in = types.SimpleNamespace(run=run, TimeoutExpired=subprocess.TimeoutExpired)
    monkeypatch.setattr(worker, "subprocess", stand_in)


@pytest.mark.skipif(sys.platform != "linux", reason="the CPU limit's signals are Linux's")
def test_a_child_past_its_cpu_time_ends_on_the_cpu_limit_s_own_signal():
    # Not on SIGKILL, which a container's memory limit ends a process with too.
    done = subprocess.run(
        [sys.executable, "-c", "while True:\n    pass"],
        preexec_fn=worker._limit_resources(1),  # noqa: PLW1509 - the limit under test
        timeout=60,
    )

    assert done.returncode == -signal.SIGXCPU


@pytest.mark.skipif(sys.platform != "linux", reason="the CPU limit's signals are Linux's")
def test_a_child_past_its_cpu_time_ends_on_it_whatever_its_starter_ignored():
    ignored = signal.signal(signal.SIGXCPU, signal.SIG_IGN)
    try:
        done = subprocess.run(
            [sys.executable, "-c", "while True:\n    pass"],
            preexec_fn=worker._limit_resources(1),  # noqa: PLW1509 - the limit under test
            timeout=60,
        )
    finally:
        signal.signal(signal.SIGXCPU, ignored)

    assert done.returncode == -signal.SIGXCPU


@pytest.mark.skipif(sys.platform != "linux", reason="the CPU limit's signals are Linux's")
def test_a_child_past_its_cpu_time_ends_on_it_whatever_its_starter_blocked():
    blocked = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGXCPU})
    try:
        done = subprocess.run(
            [sys.executable, "-c", "while True:\n    pass"],
            preexec_fn=worker._limit_resources(1),  # noqa: PLW1509 - the limit under test
            timeout=60,
        )
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, blocked)

    assert done.returncode == -signal.SIGXCPU


@pytest.mark.skipif(os.name != "posix", reason="the limits are POSIX's")
def test_a_child_past_its_file_size_ends_on_it_whatever_its_starter_blocked(tmp_path):
    # A native program, as the slicer is: one that inherited the signal blocked
    # would see the write fail instead, and exit as if it had refused the model.
    blocked = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGXFSZ})
    try:
        with open(tmp_path / "out", "wb") as sink:
            done = subprocess.run(
                ["head", "-c", "1000", "/dev/zero"],
                stdout=sink,
                preexec_fn=worker._limit_resources(5, file_bytes=100),  # noqa: PLW1509
                timeout=60,
            )
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, blocked)

    assert done.returncode == -signal.SIGXFSZ


@pytest.mark.skipif(os.name != "posix", reason="the limits are POSIX's")
def test_a_child_past_its_file_size_ends_on_it_whatever_its_starter_ignored(tmp_path):
    # This process ignores SIGXFSZ, as Python does, and an ignored signal stays
    # ignored across exec unless the child resets it. `restore_signals` would
    # reset it first, so it is turned off to leave the reset to the limits.
    with open(tmp_path / "out", "wb") as sink:
        done = subprocess.run(
            ["head", "-c", "1000", "/dev/zero"],
            stdout=sink,
            preexec_fn=worker._limit_resources(5, file_bytes=100),  # noqa: PLW1509
            restore_signals=False,
            timeout=60,
        )

    assert done.returncode == -signal.SIGXFSZ


#: Stands in for the interpreter: run as a build's child, it is the busy child;
#: run as anything else, the holder among them, it is the interpreter.
_BUSY_AS_THE_CHILD = """#!/bin/sh
if [ "$2" = "cadless._worker_child" ]; then
    exec "{child}" "$@"
fi
exec "{python}" "$@"
"""


@pytest.mark.skipif(sys.platform != "linux", reason="the CPU limit's signals are Linux's")
@pytest.mark.parametrize("holds", [True, False], ids=["held", "unheld"])
def test_a_child_busy_on_every_processor_it_is_given_ends_on_the_clock(
    tmp_path, monkeypatch, holds
):
    # The clock is what a build is held to, and the CPU limit the backstop
    # behind it. A child's CPU time counts all of its threads: held to the clock
    # and a second, as if it ran one thread, a child on every processor ended on
    # the CPU limit long before its clock. Only the child is the busy one: a
    # holder standing in its place would keep no clock at all.
    child = busy_on_every_processor(tmp_path / "child")
    interpreter = tmp_path / "python"
    interpreter.write_text(_BUSY_AS_THE_CHILD.format(child=child, python=sys.executable))
    interpreter.chmod(0o755)
    stand_in = types.SimpleNamespace(executable=str(interpreter))
    monkeypatch.setattr(worker, "sys", stand_in)  # the holder
    monkeypatch.setattr(child_launch, "sys", stand_in)  # the child
    monkeypatch.setattr(worker, "_HOLDS", holds)

    res = worker._run_child([], wall=3.0, check=None, kinds=None, tmp=str(tmp_path))

    assert res.timed_out
    assert "exceeded 3s" in res.error


@pytest.mark.skipif(os.name != "posix", reason="the limits are POSIX's")
def test_a_child_under_the_limits_writes_no_core():
    # Its environment holds what the process that started it was given.
    done = subprocess.run(
        [sys.executable, "-c", "import resource; print(resource.getrlimit(resource.RLIMIT_CORE))"],
        preexec_fn=worker._limit_resources(5),  # noqa: PLW1509 - the limit under test
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert done.stdout.strip() == "(0, 0)"


@pytest.mark.parametrize(
    ("returncode", "said", "timed_out"),
    [
        (-9, "killed, past its memory limit or from outside", False),
        (-24, "ran out of CPU time", True),
        (-11, "crashed (SIGSEGV)", False),
        (-6, "crashed (SIGABRT)", False),
    ],
    ids=["SIGKILL", "SIGXCPU", "SIGSEGV", "SIGABRT"],
)
def test_a_build_that_died_on_a_signal_is_read_by_the_signal(
    monkeypatch, returncode, said, timed_out
):
    # Only the CPU limit's signal is running out of time. A kill, which is how a
    # container's memory limit ends a process, is not, nor is a crash: read as
    # one, either is refused as a step too large to rebuild.
    _dying(monkeypatch, returncode)

    res = run_code("result = 1\n")

    assert (res.ok, res.error, res.timed_out) == (False, said, timed_out)


def test_a_measurement_that_died_on_a_crash_s_signal_says_it_may_be_its_memory_limit(
    monkeypatch, tmp_path
):
    # Past its memory limit a measurement's kernel ends on SIGSEGV, as it does
    # on bytes it cannot read: which of the two it was cannot be told apart.
    _dying(monkeypatch, -11, at=5)

    res = worker.measure_locally(
        {"name": "", "solids": [], "parts": []},
        export_dir=str(tmp_path),
        scale=1.0,
        check=None,
        kinds=None,
        config=Settings(worker_url=""),
    )

    assert (res.ok, res.timed_out) == (False, False)
    assert "SIGSEGV" in res.error and "memory limit" in res.error


_FAILED = f"{SENTINEL} " + json.dumps({"ok": False, "error": "post-process: the disk is full"})


@pytest.mark.parametrize(
    ("returncode", "line"),
    [(1, _FAILED), (-11, ""), (None, "")],
    ids=["a failure", "a crash", "the clock"],
)
def test_a_build_that_failed_leaves_none_of_the_files_it_wrote(
    monkeypatch, tmp_path, returncode, line
):
    # A file the build wrote before it failed is no file of a build: one that
    # lists the directory would take a truncated step as the build's. What an
    # earlier build left that this one did not touch is not this one's to clear.
    (tmp_path / "model.stl").write_bytes(b"an earlier build's")
    (tmp_path / "model.glb").write_bytes(b"an earlier build's")
    _dying(monkeypatch, returncode, writes=["model.step", "model.glb"], line=line)

    res = run_code("result = 1\n", export_dir=str(tmp_path))

    assert not res.ok
    assert sorted(p.name for p in tmp_path.iterdir()) == ["model.stl"]
    assert (tmp_path / "model.stl").read_bytes() == b"an earlier build's"


def test_a_measurement_that_failed_leaves_none_of_the_files_it_wrote(monkeypatch, tmp_path):
    _dying(monkeypatch, -11, writes=["model.glb", "assembly.step"], at=5)

    res = worker.measure_locally(
        {"name": "", "solids": [], "parts": []},
        export_dir=str(tmp_path),
        scale=1.0,
        check=None,
        kinds=None,
        config=Settings(worker_url=""),
    )

    assert not res.ok and list(tmp_path.iterdir()) == []


_BOX = "from build123d import *\nresult = Box(10, 20, 30)\n"


def test_a_build_whose_files_pass_the_run_s_cap_fails_and_leaves_none(tmp_path):
    cfg = Settings(worker_url="", worker_run_max_bytes=2048)

    res = run_code(_BOX, export_dir=str(tmp_path), config=cfg, kinds=["step", "stl"])

    assert not res.ok and "2048" in res.error
    assert list(tmp_path.iterdir()) == []


def test_a_file_past_the_cap_on_one_file_fails_the_build_and_is_left_nowhere(tmp_path):
    cfg = Settings(worker_url="", worker_file_max_bytes=2048)

    res = run_code(_BOX, export_dir=str(tmp_path), config=cfg, kinds=["step"])

    assert not res.ok and "cap of 2048 bytes on one file" in res.error
    assert list(tmp_path.iterdir()) == []


def test_a_glb_cut_at_the_cap_names_the_cap_and_leaves_nothing(tmp_path):
    # The glTF writer writes its data beside the file first, so that is the
    # file a cap cuts: it is counted, and removed, as one of the build's own.
    cfg = Settings(worker_url="", worker_file_max_bytes=256)

    res = run_code(_BOX, export_dir=str(tmp_path), config=cfg, kinds=["glb"])

    assert not res.ok and "model.glb passed the cap of 256 bytes on one file" in res.error
    assert list(tmp_path.iterdir()) == []


def test_a_child_held_to_the_caps_leaves_no_bytecode_cut_short(monkeypatch, tmp_path):
    # The limit holds every file the child writes. Python writes its bytecode
    # cache in one write it does not check, and keeps what was cut as the
    # module, so every later import of it fails.
    monkeypatch.setenv("PYTHONPYCACHEPREFIX", str(tmp_path / "cache"))
    monkeypatch.delenv("PYTHONDONTWRITEBYTECODE", raising=False)
    cfg = Settings(worker_url="", worker_file_max_bytes=2048)

    res = run_code(_BOX, export_dir=str(tmp_path / "out"), config=cfg, kinds=["step"])

    assert "cap of 2048 bytes on one file" in res.error
    for cached in (tmp_path / "cache").rglob("*.pyc"):
        marshal.loads(cached.read_bytes()[16:])


def test_an_export_directory_that_is_a_file_fails_the_build(tmp_path):
    taken = tmp_path / "a file"
    taken.write_bytes(b"not a directory")

    res = run_code(_BOX, export_dir=str(taken), kinds=["step"])

    assert not res.ok and taken.read_bytes() == b"not a directory"


@pytest.mark.skipif(os.geteuid() == 0, reason="root lists a directory whatever its mode")
def test_an_export_directory_that_cannot_be_listed_fails_before_the_build_runs(tmp_path):
    # What a build wrote there could not be told from what it did not, so
    # none of it could be removed were the build to fail.
    shut = tmp_path / "out"
    shut.mkdir()
    shut.chmod(0o300)
    try:
        res = run_code(_BOX, export_dir=str(shut), kinds=["step"])
    finally:
        shut.chmod(0o700)

    assert not res.ok and "cannot be listed" in res.error
    assert list(shut.iterdir()) == []


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes into a directory whatever its mode")
@pytest.mark.parametrize("kind", ["step", "glb"])
def test_a_build_that_cannot_write_its_files_names_them_but_not_where_they_are_kept(
    tmp_path, caplog, kind
):
    # What a failed build says reaches the person who asked for it; where the
    # server keeps a build's files is the server's own.
    # A space in the server's own directory, as a path is cut only as far as its
    # first space where nothing marks where it ends.
    shut = tmp_path / "server only" / "out"
    shut.mkdir(parents=True)
    shut.chmod(0o500)
    try:
        with caplog.at_level(logging.WARNING, logger="cadless.worker"):
            res = run_code(_BOX, export_dir=str(shut), kinds=[kind])
    finally:
        shut.chmod(0o700)

    assert not res.ok and f"model.{kind}" in res.error
    assert "server only" not in res.error and "only/out" not in res.error, res.error
    assert str(shut / f"model.{kind}") in caplog.text


def test_a_child_that_ends_before_it_reports_names_no_server_directory(tmp_path, caplog):
    # What a child that ends before it can report wrote last is its traceback,
    # through the server's install and the build's staging. The person is told
    # which file; the server's log, where.
    gone = tmp_path / "server-only" / "model.py"
    with caplog.at_level(logging.WARNING, logger="cadless.worker"):
        res = worker._run_child(
            [str(gone), "", "1", ""], wall=60, check=None, kinds=None, tmp=str(tmp_path)
        )

    assert not res.ok and "model.py" in res.error
    assert "/" not in res.error, res.error
    assert str(gone) in caplog.text


@pytest.mark.parametrize(
    "written",
    [
        '  File "/srv/' + "d" * 600 + '/child.py", line 3\nOSError: gone',
        "x" * 5000 + '\n  File "/srv/' + "d" * 4100 + '/child.py", line 3\nOSError: gone',
    ],
    ids=["shorter-than-what-is-read", "longer-than-what-is-read"],
)
def test_a_child_s_last_words_open_on_no_part_of_a_path(written):
    """Shortened before it is cut, the end of what a child wrote can open part-way
    through a path, which is then no path to cut."""
    told = worker._last_words(written)

    assert "/" not in told, told
    assert told.endswith("gone")


def test_a_child_s_last_line_longer_than_what_is_read_is_not_told():
    assert worker._last_words("x" * 100 + "\nOSError: /srv/" + "d" * 5000 + "/c gone") == ""


@pytest.mark.parametrize(
    "said",
    [" /a" * 2_000_000, "'/" + "a" * 24_000_000],
    ids=["many-paths", "a-quote-never-closed"],
)
def test_a_failure_of_any_length_is_told_at_the_cost_of_a_short_one(said, caplog):
    """What a build raises is as long as it chose, and the cut costs in proportion."""
    spent = time.thread_time()
    with caplog.at_level(logging.WARNING, logger="cadless.worker"):
        res = worker.ExecResult(ok=False, error=said)

    assert time.thread_time() - spent < 0.1
    assert len(res.error) <= 4000 and res.error.endswith(" …")
    assert worker.ExecResult(ok=False, error=res.error).error == res.error


def test_a_result_is_cut_where_it_is_made_and_the_paths_cut_are_logged(caplog):
    with caplog.at_level(logging.WARNING, logger="cadless.worker"):
        res = worker.ExecResult(ok=False, error="could not write '/srv/stage/1/model.step'")

    assert res.error == "could not write 'model.step'"
    assert "/srv/stage/1/model.step" in caplog.text


def test_what_a_build_says_is_logged_no_longer_than_the_paths_it_names(caplog):
    """The words are the build's to choose and as long as it likes; what the
    operator needs of them is where the server's files are."""
    said = "/srv/" + "x" * 1000 + " " + " ".join(f"/srv/{n}" for n in range(50))
    with caplog.at_level(logging.WARNING, logger="cadless.worker"):
        worker.ExecResult(ok=False, error=said)

    (logged,) = [r.args[1] for r in caplog.records if r.name == "cadless.worker"]
    assert logged[0] == "/srv/" + "x" * 195
    assert logged[1:] == [f"/srv/{n}" for n in range(9)]


def test_a_leaf_s_failure_is_cut_as_the_build_s_is():
    res = worker.ExecResult(
        ok=False,
        solids=[
            {"key": "a", "error": "built, but not stored: '/srv/solids/a/leaf_0.step'"},
            {"key": "b", "error": None},
            {"key": "c", "error": ["/srv/solids/c/leaf_1.step"]},
        ],
    )

    assert res.solids == [
        {"key": "a", "error": "built, but not stored: 'leaf_0.step'"},
        {"key": "b", "error": None},
        {"key": "c", "error": "['leaf_1.step']"},
    ]


def test_a_failure_a_worker_reports_names_no_server_directory():
    # A worker on another host, or on an earlier release, says what it says.
    said = {
        "ok": False,
        "error": "post-process: RuntimeError: did not write /srv/stage/1/model.step",
    }

    res = worker._read_result(said, None)

    assert res.error == "post-process: RuntimeError: did not write model.step"


def test_a_budget_with_no_size_limit_to_lower_still_counts_the_run_s_cap(monkeypatch, tmp_path):
    # Off POSIX there is no limit to read or lower; the run's cap still holds
    # once each block is written.
    monkeypatch.setitem(sys.modules, "resource", None)
    monkeypatch.setenv(RUN_BYTES, "100")
    budget = _Budget()
    first, second = tmp_path / "model.stl", tmp_path / "model.obj"
    with budget.writing(first):
        first.write_bytes(b"x" * 60)

    with pytest.raises(PastTheCap, match="run's cap of 100 bytes"), budget.writing(second):
        second.write_bytes(b"x" * 60)


def test_files_each_within_the_cap_on_one_file_fit_it_together(monkeypatch):
    # A build's part solids are written as a set: each is held to the cap on
    # one file, and only the run's cap to what they come to in all.
    monkeypatch.setitem(sys.modules, "resource", None)
    monkeypatch.delenv(RUN_BYTES, raising=False)
    budget = _Budget()
    budget.file = 100

    assert budget.all_fit([60, 60])
    assert not budget.all_fit([60, 101])


def test_a_file_exactly_the_cap_on_one_file_is_written(tmp_path):
    # The limit sits a byte past the cap, so a file that fits it exactly is
    # told from one cut there; staging takes a file of the cap, so must the child.
    whole = tmp_path / "whole"
    assert run_code(_BOX, export_dir=str(whole), kinds=["step"]).ok
    step = (whole / "model.step").stat().st_size
    exact = tmp_path / "exact"
    cfg = Settings(worker_url="", worker_file_max_bytes=step)

    res = run_code(_BOX, export_dir=str(exact), config=cfg, kinds=["step"])

    assert res.ok and (exact / "model.step").stat().st_size == step


def test_a_child_s_write_stops_a_byte_past_what_the_run_s_cap_leaves(tmp_path):
    # Checked once written, a file past the cap is already on the disk: the
    # limit holds the write itself, so no more than a byte past it is written.
    probe = (
        "import sys\n"
        "from cadless._worker_child import PastTheCap, _Budget\n"
        "budget = _Budget()\n"
        "try:\n"
        "    with budget.writing(sys.argv[1]), open(sys.argv[1], 'wb') as out:\n"
        "        out.write(b'x' * 1_000_000)\n"
        "except PastTheCap as cut:\n"
        "    print(cut)\n"
    )
    out = tmp_path / "model.step"

    ran = subprocess.run(
        [sys.executable, "-c", probe, str(out)],
        env={**os.environ, RUN_BYTES: "100"},
        capture_output=True,
        text=True,
        check=True,
    )

    assert "cap of 100 bytes" in ran.stdout
    assert out.stat().st_size == 101


def test_a_solid_past_what_the_run_s_cap_leaves_is_not_written_and_the_build_stands(tmp_path):
    whole = tmp_path / "whole"
    assert run_code(_BOX, export_dir=str(whole), kinds=["step"]).ok
    files = sum(p.stat().st_size for p in whole.iterdir() if p.name != "solid.brep")
    solid = (whole / "solid.brep").stat().st_size
    cut = tmp_path / "cut"
    cfg = Settings(worker_url="", worker_run_max_bytes=files + solid - 1)

    res = run_code(_BOX, export_dir=str(cut), config=cfg, kinds=["step"])

    # As staging takes it: the solid is for the store alone, and a build that
    # fits without it is not failed for it.
    assert res.ok and (cut / "model.step").exists()
    assert not (cut / "solid.brep").exists()


@pytest.mark.parametrize(
    ("field", "sent"),
    [
        ("part_count", "3"),
        ("part_count", True),
        ("part_count", -1),
        ("manifold", "no"),
        ("valid", "yes"),
        ("min_wall_thickness", math.inf),
        ("min_wall_thickness", -1.0),
        ("step_path", 5),
    ],
    ids=[
        "text for a count",
        "a flag for a count",
        "a count below zero",
        "text for a flag",
        "text for the solids' soundness",
        "a thickness that is no number",
        "a thickness below zero",
        "a number for a path",
    ],
)
def test_a_value_that_is_no_reading_comes_back_as_none(monkeypatch, field, sent):
    # Each was handed on as it came, and every reader downstream took it for a
    # count, a flag, a measurement or a path.
    _forged(monkeypatch, {"ok": True, "volume": 1.0, "bbox": [1.0, 1.0, 1.0], field: sent})
    res = run_code("result = 1\n")
    assert res.ok is True
    assert getattr(res, field) is None


@pytest.mark.parametrize(
    "result",
    [
        {"volume": 1.0, "bbox": 5},
        {"volume": 1.0, "bbox": "abc"},
        {"volume": 1.0, "bbox": [math.nan, 1.0, 1.0]},
        {"volume": 1.0},
        {"volume": math.nan, "bbox": [1.0, 1.0, 1.0]},
        {"volume": -1.0, "bbox": [1.0, 1.0, 1.0]},
        {"bbox": [1.0, 1.0, 1.0]},
    ],
    ids=[
        "a number for the box",
        "text for the box",
        "a box that is no size",
        "no box",
        "a volume that is no number",
        "a volume below zero",
        "no volume",
    ],
)
def test_a_success_with_no_volume_or_box_it_can_read_is_a_failed_build(monkeypatch, result):
    # Every success the child reports carries both. Handed on, the first raised
    # out of the reader, the second read a letter to a side, and the rest passed
    # as successes with a reading nobody took, or with none at all.
    _forged(monkeypatch, {"ok": True, **result})
    res = run_code("result = 1\n")
    assert res.ok is False


def test_a_lone_part_whose_box_cannot_be_read_is_refused_on_a_turn_held_to_the_bed(monkeypatch):
    # Read as a box not measured, a lone part would be handed over without being
    # held to the bed, so a success whose box cannot be read is no success.
    from cadless.pipeline import rebuild
    from cadless.printer_profile import AssemblySpec, BuildVolume

    spec = AssemblySpec(volume=BuildVolume(210.0, 200.0, 195.0), clearance_mm=0.2)
    sent = {"ok": True, "volume": 1.0, "bbox": [math.nan, 1.0, 1.0], "part_count": 1}
    _forged(monkeypatch, sent)
    assert rebuild("result = 1\n", assembly=spec).ok is False


@pytest.mark.parametrize(
    "parts",
    [
        7,
        [7],
        [{"name": "lid"}],
        [{"index": 0}],
        [{"index": 0, "name": "lid", "path": "car"}],
        [{"index": 0, "name": "lid", "path": [1]}],
        [{"index": 0, "name": "lid", "path": [], "color": "red"}],
        [{"index": 0, "name": "lid", "path": [], "color": ["r", 0.0, 0.0, 1.0]}],
    ],
    ids=[
        "a number for the list",
        "a number for a part",
        "a part with no index",
        "a part with no name",
        "text for a path",
        "a number in a path",
        "text for a colour",
        "text in a colour",
    ],
)
def test_parts_the_store_would_not_keep_come_back_as_none(monkeypatch, parts):
    # Read by the rule the store files them by, so what a run hands the turn is
    # the list its version will be filed with.
    _forged(monkeypatch, {"ok": True, "volume": 1.0, "bbox": [1.0, 1.0, 1.0], "parts": parts})
    res = run_code("result = 1\n")
    assert res.parts is None


def test_a_traceback_that_is_not_text_is_left_out_of_the_repair_context(monkeypatch):
    # The repair prompt strips it as text, and anything else raised there.
    _forged(
        monkeypatch, {"ok": False, "error": "boom", "error_type": "ValueError", "traceback": [1]}
    )
    res = run_code("result = 1\n")
    assert res.repair_context.error_type == "ValueError"
    assert res.repair_context.last_traceback is None


def test_an_error_type_that_is_not_text_is_no_repair_context(monkeypatch):
    _forged(monkeypatch, {"ok": False, "error": "boom", "error_type": 5})
    res = run_code("result = 1\n")
    assert res.repair_context is None


# --- what the child refuses to report as a build -----------------------------


def _child(tmp_path, capsys, code: str, *args: str) -> dict:
    """The payload the child prints for ``code``, run in this process."""
    from cadless import _worker_child

    code_file = tmp_path / "m.py"
    code_file.write_text(code)
    _worker_child.main(["prog", str(code_file), *args])
    line = [x for x in capsys.readouterr().out.splitlines() if x.startswith(SENTINEL)][-1]
    return json.loads(line[len(SENTINEL) :])


def test_a_build_of_several_parts_makes_no_scaled_copy_of_its_whole(tmp_path, capsys, monkeypatch):
    # Each part is scaled as it is read; a scaled whole would be read by nothing.
    from build123d import Shape

    scaled = []
    original = Shape.scale

    def recording(self, factor, *args, **kwargs):
        scaled.append(len(self.solids()))
        return original(self, factor, *args, **kwargs)

    monkeypatch.setattr(Shape, "scale", recording)
    code = (
        "from build123d import *\n"
        "result = Compound(children=[Box(1, 2, 3), Pos(3, 0, 0) * Box(1, 2, 3)])\n"
    )

    payload = _child(tmp_path, capsys, code, str(tmp_path), "10", "", "", "", '["stl"]')

    assert payload["ok"], payload.get("error")
    assert [n for n in scaled if n > 1] == [], "the whole was scaled"
    from cadless.catalog.thumbnail import load_mesh

    points = load_mesh(tmp_path / "model_p0.stl").reshape(-1, 3)
    assert points.max(axis=0) - points.min(axis=0) == pytest.approx([10, 20, 30], abs=1e-3)


def test_a_build_of_one_part_leaves_its_solid_unscaled_and_in_place(tmp_path, capsys):
    from cadless.solid_bytes import decode

    out = tmp_path / "out"
    out.mkdir()
    code = "from build123d import *\nresult = Pos(5, 0, 0) * Box(10, 20, 30)\n"

    assert _child(tmp_path, capsys, code, str(out), "2.0")["ok"] is True

    solid = decode((out / "solid.brep").read_bytes())
    # The build's own shape: neither scaled for its exports nor left placed.
    assert solid.volume == pytest.approx(6000.0)
    assert tuple(solid.bounding_box().min) == pytest.approx((0.0, -10.0, -15.0))
    assert solid.wrapped.Location().IsIdentity()


def test_a_build_of_several_parts_leaves_no_solid_and_clears_an_earlier_one(tmp_path, capsys):
    out = tmp_path / "out"
    out.mkdir()
    (out / "solid.brep").write_bytes(b"an earlier build's")
    code = (
        "from build123d import *\nresult = Compound([Box(1, 1, 1), Pos(3, 0, 0) * Box(1, 1, 1)])\n"
    )

    assert _child(tmp_path, capsys, code, str(out))["ok"] is True

    assert not (out / "solid.brep").exists()


def _kit(out) -> list[dict]:
    """The layout a build of several parts left in ``out``."""
    return json.loads((out / "kit.json").read_text())["parts"]


_AXLED = (
    "from build123d import *\n"
    "wheel = Cylinder(2, 1)\n"
    "wheel.label = 'wheel'\n"
    "axle = Compound(children=[Pos(0, 5, 0) * wheel, Pos(0, -5, 0) * wheel], label='axle')\n"
    "body = Box(4, 8, 2)\n"
    "body.label = 'body'\n"
    "result = Compound(children=[body, axle], label='car')\n"
)


def test_a_build_of_several_parts_leaves_each_of_its_solids_once(tmp_path, capsys):
    from cadless.solid_bytes import decode

    out = tmp_path / "out"
    out.mkdir()

    assert _child(tmp_path, capsys, _AXLED, str(out))["ok"] is True

    assert sorted(p.name for p in out.glob("solid*.brep")) == ["solid_0.brep", "solid_1.brep"]
    assert [part["solid"] for part in _kit(out)] == [0, 1, 1]
    assert decode((out / "solid_1.brep").read_bytes()).volume == pytest.approx(4 * math.pi)


def test_a_build_of_several_parts_says_where_each_part_places_its_solid(tmp_path, capsys):
    out = tmp_path / "out"
    out.mkdir()

    assert _child(tmp_path, capsys, _AXLED, str(out))["ok"] is True

    kit = _kit(out)
    assert [part["name"] for part in kit] == ["body", "wheel", "wheel"]
    assert [part["path"] for part in kit] == [["car"], ["car", "axle"], ["car", "axle"]]
    assert kit[1]["group_ids"] == kit[2]["group_ids"] != kit[0]["group_ids"]
    assert [part["location"][7] for part in kit[1:]] == pytest.approx([5, -5])


def _placed_centre(out, part: dict) -> list[float]:
    """Where the centre of the solid ``part`` places lands, its kept STEP read back
    and moved by the part's location."""
    from build123d import import_step

    centre = import_step(out / f"solid_{part['solid']}.step").bounding_box().center()
    rows = [part["location"][at : at + 4] for at in (0, 4, 8)]
    return [row[0] * centre.X + row[1] * centre.Y + row[2] * centre.Z + row[3] for row in rows]


_RACK = (
    "from build123d import *\n"
    "bolt = Cylinder(1, 6)\n"
    "bolt.label = 'bolt'\n"
    "result = Compound(children=[Pos(4 * i, 0, 0) * Rot(0, 0, 30 * i) * bolt"
    " for i in range(12)], label='rack')\n"
)


def test_a_solid_placed_twelve_times_is_kept_once_with_twelve_placements(tmp_path, capsys):
    out = tmp_path / "out"
    out.mkdir()

    payload = _child(tmp_path, capsys, _RACK, str(out))

    assert payload["ok"] is True
    assert sorted(p.name for p in out.glob("solid_*.*") if p.suffix != ".brep") == [
        "solid_0.glb",
        "solid_0.step",
    ]
    assert [part["solid"] for part in payload["parts"]] == [0] * 12
    for i, part in enumerate(payload["parts"]):
        assert _placed_centre(out, part) == pytest.approx([4 * i, 0, 0], abs=1e-6)


def test_a_build_kept_in_its_solids_writes_no_part_file_in_the_world_frame(tmp_path, capsys):
    out = tmp_path / "out"
    out.mkdir()

    payload = _child(tmp_path, capsys, _RACK, str(out))

    assert payload["ok"] is True
    assert list(out.glob("model*")) == []
    assert sorted(p.name for p in out.iterdir() if not p.name.endswith(".brep")) == [
        "assembly.glb",
        "assembly.step",
        "kit.json",
        "solid_0.glb",
        "solid_0.step",
    ]
    assert all(payload.get(f"{kind}_path") is None for kind in ("step", "glb", "stl", "obj"))
    assert payload["assembly_glb_path"].endswith("assembly.glb")
    assert len(payload["parts"]) == 12


def test_a_build_kept_in_its_solids_clears_an_earlier_build_s_part_files(tmp_path, capsys):
    out = tmp_path / "out"
    out.mkdir()
    for name in ("model_p0.stl", "model_p1.glb", "model.obj"):
        (out / name).write_bytes(b"an earlier build's")

    _child(tmp_path, capsys, _RACK, str(out))

    assert list(out.glob("model*")) == []


def test_kept_solids_past_the_run_s_cap_fail_a_build_kept_in_them(tmp_path):
    whole = tmp_path / "whole"
    assert run_code(_AXLED, export_dir=str(whole)).ok
    kept = sum(p.stat().st_size for p in whole.glob("solid_*") if p.suffix != ".brep")
    store = sum(p.stat().st_size for p in [*whole.glob("solid_*.brep"), whole / "kit.json"])
    files = sum(p.stat().st_size for p in whole.iterdir()) - kept - store
    cfg = Settings(worker_url="", worker_run_max_bytes=files + kept - 1)

    res = run_code(_AXLED, export_dir=str(tmp_path / "cut"), config=cfg)

    assert not res.ok
    assert "cap" in (res.error or "")


def test_the_child_stops_writing_kept_solids_at_the_first_past_the_run_s_cap(
    tmp_path, capsys, monkeypatch
):
    # Held by the child itself, a solid at a time: no file is written once the
    # run's cap is passed, so it is passed by one file at most, not by every
    # file a block of them writes.
    monkeypatch.setitem(sys.modules, "resource", None)
    whole = tmp_path / "whole"
    whole.mkdir()
    monkeypatch.delenv(RUN_BYTES, raising=False)
    assert _child(tmp_path, capsys, _AXLED, str(whole))["ok"] is True
    before = sum(p.stat().st_size for p in whole.glob("assembly.*"))
    kept = sorted(p.name for p in whole.glob("solid_*") if p.suffix in (".glb", ".step"))
    assert len(kept) == 4
    cut = tmp_path / "cut"
    cut.mkdir()
    monkeypatch.setenv(RUN_BYTES, str(before + 1))

    payload = _child(tmp_path, capsys, _AXLED, str(cut))

    assert payload["ok"] is False and "cap" in payload["error"]
    assert [p.name for p in cut.glob("solid_*") if p.suffix in (".glb", ".step")] == [kept[0]]


def test_files_kept_if_they_fit_stop_at_the_first_past_the_cap(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "resource", None)
    monkeypatch.setenv(RUN_BYTES, "100")
    budget = _Budget()
    paths = [tmp_path / f"solid_{n}.step" for n in range(3)]
    written = []

    def each(path):
        return lambda: written.append(path) or path.write_bytes(b"x" * 60)

    assert not budget.kept_if_it_fits([(path, each(path)) for path in paths])

    assert written == paths[:2] and budget.left == 100
    assert not any(path.exists() for path in paths)


def test_a_kept_solid_is_at_its_own_origin_and_not_where_a_part_places_it(tmp_path, capsys):
    from build123d import import_step

    out = tmp_path / "out"
    out.mkdir()

    _child(tmp_path, capsys, _RACK, str(out))

    kept = import_step(out / "solid_0.step").bounding_box()
    assert kept.size.X == pytest.approx(2) and kept.size.Z == pytest.approx(6)
    assert max(abs(kept.center().X), abs(kept.center().Y)) < 1


def test_a_build_of_one_part_keeps_no_solid_of_its_own_and_places_none(tmp_path, capsys):
    # Its model files are already its one solid: keeping it again would mesh it
    # a second time on every such build.
    out = tmp_path / "out"
    out.mkdir()
    code = "from build123d import *\nresult = Pos(5, 0, 0) * Box(10, 20, 30)\n"

    payload = _child(tmp_path, capsys, code, str(out), "2.0")

    assert payload["ok"] is True
    assert [p.name for p in out.glob("solid_*") if p.suffix in (".glb", ".step")] == []
    assert not any("solid" in part or "location" in part for part in payload["parts"])


def test_a_build_of_several_parts_places_its_kept_solids_in_millimetres(tmp_path, capsys):
    out = tmp_path / "out"
    out.mkdir()

    payload = _child(tmp_path, capsys, _AXLED, str(out), "2.0")

    # As the part files are: the build's scale is in the placement.
    assert [_placed_centre(out, part)[1] for part in payload["parts"][1:]] == pytest.approx(
        [10, -10], abs=1e-6
    )


def test_solids_beside_other_geometry_are_not_kept_and_no_part_says_it_is_placed(tmp_path, capsys):
    out = tmp_path / "out"
    out.mkdir()
    code = (
        "from build123d import *\n"
        "result = Compound([Box(1, 1, 1), Pos(3, 0, 0) * Box(1, 1, 1), Pos(0, 0, 5) * Rectangle(4, 4)])\n"
    )

    payload = _child(tmp_path, capsys, code, str(out))

    assert payload["ok"] is True and len(payload["parts"]) == 2
    assert [p.name for p in out.glob("solid_*") if p.suffix in (".glb", ".step")] == []
    assert not any("solid" in part or "location" in part for part in payload["parts"])


def test_a_build_clears_an_earlier_build_s_kept_solids(tmp_path, capsys):
    out = tmp_path / "out"
    out.mkdir()
    for name in ("solid_0.glb", "solid_3.step", "solid_07.glb"):
        (out / name).write_bytes(b"an earlier build's")

    assert _child(tmp_path, capsys, _AXLED, str(out))["ok"] is True

    kept = sorted(p.name for p in out.glob("solid_*") if p.suffix in (".glb", ".step"))
    assert kept == ["solid_0.glb", "solid_0.step", "solid_1.glb", "solid_1.step"]
    assert (out / "solid_0.glb").read_bytes() != b"an earlier build's"


def test_a_build_asked_for_no_glb_or_step_keeps_no_solid_and_places_none(tmp_path):
    res = run_code(_AXLED, export_dir=str(tmp_path), kinds=["stl", "step"])

    assert res.ok
    assert [p for p in tmp_path.glob("solid_*") if p.suffix in (".glb", ".step")] == []
    assert not any("solid" in part for part in res.parts)


def test_kept_solids_past_what_the_run_s_cap_leaves_are_none_kept_and_the_build_stands(
    tmp_path,
):
    whole = tmp_path / "whole"
    assert run_code(_AXLED, export_dir=str(whole), kinds=["step"]).ok
    kept = sum(p.stat().st_size for p in whole.glob("solid_*.step"))
    store = sum(p.stat().st_size for p in [*whole.glob("solid_*.brep"), whole / "kit.json"])
    files = sum(p.stat().st_size for p in whole.iterdir()) - kept - store
    cut = tmp_path / "cut"
    cfg = Settings(worker_url="", worker_run_max_bytes=files + kept - 1)

    res = run_code(_AXLED, export_dir=str(cut), config=cfg, kinds=["step"])

    assert res.ok and (cut / "assembly.step").exists()
    assert list(cut.glob("solid_*.step")) == []
    assert [part["name"] for part in res.parts] == ["body", "wheel", "wheel"]
    assert not any("solid" in part for part in res.parts)


def test_near_the_run_s_cap_the_store_s_solids_are_kept_before_the_solids_kept_to_draw(
    tmp_path,
):
    whole = tmp_path / "whole"
    assert run_code(_AXLED, export_dir=str(whole), kinds=["step"]).ok
    kept = sum(p.stat().st_size for p in whole.glob("solid_*.step"))
    cut = tmp_path / "cut"
    everything = sum(p.stat().st_size for p in whole.iterdir())
    cfg = Settings(worker_url="", worker_run_max_bytes=everything - 1)

    res = run_code(_AXLED, export_dir=str(cut), config=cfg, kinds=["step"])

    assert res.ok and kept > 0
    assert sorted(p.name for p in cut.glob("solid_*.brep")) == ["solid_0.brep", "solid_1.brep"]
    assert (cut / "kit.json").exists()
    assert list(cut.glob("solid_*.step")) == []
    assert not any("solid" in part for part in res.parts)


def test_files_kept_if_they_fit_give_back_what_they_took_where_they_do_not(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "resource", None)
    monkeypatch.setenv(RUN_BYTES, "100")
    budget = _Budget()
    small, large = tmp_path / "solid_0.glb", tmp_path / "solid_1.glb"

    assert not budget.kept_if_it_fits(
        [
            (small, lambda: small.write_bytes(b"x" * 30)),
            (large, lambda: large.write_bytes(b"x" * 90)),
        ]
    )

    assert budget.left == 100
    assert not small.exists() and not large.exists()


def test_a_build_of_several_parts_leaves_its_solids_and_their_places_unscaled(tmp_path, capsys):
    from cadless.solid_bytes import decode

    out = tmp_path / "out"
    out.mkdir()

    assert _child(tmp_path, capsys, _AXLED, str(out), "2.0")["ok"] is True

    kit = _kit(out)
    # As a build of one part leaves its solid: nothing in a key says what scale
    # its exports were written at.
    assert decode((out / "solid_0.brep").read_bytes()).volume == pytest.approx(64.0)
    assert [part["location"][7] for part in kit[1:]] == pytest.approx([5, -5])


def test_a_build_of_several_parts_clears_an_earlier_build_s_part_solids(tmp_path, capsys):
    out = tmp_path / "out"
    out.mkdir()
    for name in ("solid_0.brep", "solid_2.brep", "solid_07.brep", "kit.json"):
        (out / name).write_bytes(b"an earlier build's")

    assert _child(tmp_path, capsys, _BOX, str(out))["ok"] is True

    assert sorted(p.name for p in out.glob("solid*.brep")) == ["solid.brep"]
    assert not (out / "kit.json").exists()


def test_several_solids_beside_other_geometry_leave_no_part_solid(tmp_path, capsys):
    out = tmp_path / "out"
    out.mkdir()
    code = (
        "from build123d import *\n"
        "result = Compound([Box(1, 1, 1), Pos(3, 0, 0) * Box(1, 1, 1), Pos(0, 0, 5) * Rectangle(4, 4)])\n"
    )

    payload = _child(tmp_path, capsys, code, str(out))

    assert payload["ok"] is True and len(payload["parts"]) == 2
    assert list(out.glob("solid*.brep")) == []
    assert not (out / "kit.json").exists()


def test_part_solids_past_what_the_run_s_cap_leaves_are_none_written_and_the_build_stands(
    tmp_path,
):
    whole = tmp_path / "whole"
    assert run_code(_AXLED, export_dir=str(whole), kinds=["step"]).ok
    solids = sum(p.stat().st_size for p in [*whole.glob("solid_*.brep"), whole / "kit.json"])
    # The solids kept to draw come after the store's: left out of what fits.
    kept = sum(p.stat().st_size for p in whole.glob("solid_*.step"))
    files = sum(p.stat().st_size for p in whole.iterdir()) - solids - kept
    cut = tmp_path / "cut"
    cfg = Settings(worker_url="", worker_run_max_bytes=files + solids - 1)

    res = run_code(_AXLED, export_dir=str(cut), config=cfg, kinds=["step"])

    assert res.ok and (cut / "assembly.step").exists()
    assert list(cut.glob("solid_*.brep")) == []
    assert not (cut / "kit.json").exists()


def test_a_build_of_more_parts_than_a_layout_may_hold_leaves_none_and_stands(tmp_path):
    from cadless.assembly_tree import MAX_PARTS

    code = (
        "from build123d import *\nbox = Box(2, 2, 1)\n"
        "result = Compound(children=[Pos((i % 50) * 3, (i // 50) * 3, 0) * box"
        f" for i in range({MAX_PARTS + 1})])\n"
    )
    # Its parts are written one by one, which takes most of the usual clock.
    cfg = Settings(worker_url="", exec_timeout_secs=120.0)

    res = run_code(code, export_dir=str(tmp_path), kinds=["stl", "step"], config=cfg)

    assert res.ok
    assert list(tmp_path.glob("solid_*.brep")) == []
    assert not (tmp_path / "kit.json").exists()


def test_a_build_of_several_parts_reaches_its_run_with_its_layout(tmp_path):
    res = run_code(_AXLED, export_dir=str(tmp_path), kinds=["step"])

    assert res.ok
    assert [part["solid"] for part in _kit(tmp_path)] == [0, 1, 1]
    assert sorted(p.name for p in tmp_path.glob("solid_*.brep")) == ["solid_0.brep", "solid_1.brep"]


def test_a_build_of_one_solid_beside_other_geometry_leaves_no_solid(tmp_path, capsys):
    # Its one part is the solid, but the build is more than it: kept, the solid
    # would stand for a build whose box it does not fill.
    out = tmp_path / "out"
    out.mkdir()
    (out / "solid.brep").write_bytes(b"an earlier build's")
    code = "from build123d import *\nresult = Compound([Box(1, 1, 1), Pos(0, 0, 5) * Rectangle(4, 4)])\n"

    payload = _child(tmp_path, capsys, code, str(out))

    assert payload["ok"] is True and len(payload["parts"]) == 1
    assert not (out / "solid.brep").exists()


def test_a_compound_of_one_solid_and_nothing_else_leaves_it(tmp_path, capsys):
    from cadless.solid_bytes import decode

    out = tmp_path / "out"
    out.mkdir()
    code = "from build123d import *\nresult = Compound([Compound([Box(1, 2, 3)])])\n"

    assert _child(tmp_path, capsys, code, str(out))["ok"] is True

    assert decode((out / "solid.brep").read_bytes()).volume == pytest.approx(6.0)


def test_a_build_s_solid_is_the_same_whichever_kinds_it_exports(tmp_path, capsys):
    code = "from build123d import *\nresult = fillet(Box(10, 10, 10).edges(), radius=1)\n"
    left = []
    for asked in ('["step"]', '["stl", "glb"]'):
        here = tmp_path / asked.strip('[]"').replace('", "', "-")
        here.mkdir()
        payload, files = _written(here, capsys, code, asked)
        assert payload["ok"] is True and "solid.brep" in files
        left.append((here / "out" / "solid.brep").read_bytes())

    assert left[0] == left[1]


@measures
def test_a_measurement_leaves_no_solid(tmp_path):
    import base64

    from build123d import Box, Solid
    from OCP.TopLoc import TopLoc_Location

    from cadless.solid_bytes import encode
    from cadless.solid_store import kit_of

    out = tmp_path / "out"
    out.mkdir()
    box = Solid(Box(1, 2, 3).solids()[0].wrapped.Located(TopLoc_Location()))
    kit = kit_of(encode(box))
    kit["solids"] = [base64.b64encode(data).decode("ascii") for data in kit["solids"]]

    measured = worker.measure_locally(
        kit, export_dir=str(out), scale=1.0, check=None, kinds=["stl", "step"], config=Settings()
    )

    assert measured.ok, measured.error
    assert (out / "model.stl").is_file()
    assert not (out / "solid.brep").exists()


def test_a_script_calls_split_and_join_without_importing_it(tmp_path, capsys):
    code = (
        "from build123d import *\n"
        "a, b = split_and_join(Box(300, 100, 10), Plane.YZ, Axis.Z, 0.2)\n"
        "result = Compound(children=[a, b])\n"
    )

    payload = _child(tmp_path, capsys, code)

    assert (payload["ok"], payload["part_count"]) == (True, 2)


@pytest.mark.parametrize("scale", ["nan", "inf", "0", "-1"])
def test_the_child_refuses_a_scale_that_is_no_length(tmp_path, capsys, scale):
    # A negative scale exported a mirrored model as a success, NaN held the
    # kernel inside the export or passed where nothing was exported, and zero
    # and infinity failed in the kernel, as if the model were at fault.
    payload = _child(
        tmp_path, capsys, "from build123d import *\nresult = Box(10, 10, 10)\n", "", scale
    )
    assert payload["ok"] is False
    assert "export scale" in payload["error"]


@pytest.mark.parametrize("volume", [math.nan, math.inf], ids=["nan", "inf"])
def test_the_child_refuses_a_volume_that_is_no_number(tmp_path, capsys, monkeypatch, volume):
    from OCP.GProp import GProp_GProps

    monkeypatch.setattr(GProp_GProps, "Mass", lambda self: volume)
    payload = _child(tmp_path, capsys, "from build123d import *\nresult = Box(10, 10, 10)\n")
    assert payload["ok"] is False
    assert payload["error"].startswith("degenerate solid")


def test_the_child_refuses_a_part_placed_where_no_coordinate_is_a_number(tmp_path, capsys):
    # The part has no volume and the whole keeps its neighbour's, so the volume
    # check passed the build -- with a box no reader downstream could use, and
    # parts the measurement could not finish with inside its budget.
    code = (
        "from build123d import *\n"
        "result = Compound([Pos(float('nan'), 0, 0) * Box(10, 10, 10), Box(10, 10, 10)])\n"
    )
    payload = _child(tmp_path, capsys, code)
    assert payload["ok"] is False
    assert payload["error"].startswith("degenerate solid")


# --- what the child lets a script reach ----------------------------------------
#
# A caller need not have run the gate before it asks for a run, so the child
# holds a script to the policy itself.


def test_the_child_gates_code_its_caller_did_not():
    res = run_code("g = (x for x in [1])\nresult = g.gi_frame\n")

    assert (res.ok, res.repair_context.error_type) == (False, "ValidationError")
    assert res.error.startswith("validation: interpreter-internals attribute access")
    assert res.repair_context.message.startswith("interpreter-internals attribute access")


def test_a_script_that_does_not_parse_fails_on_its_line_as_before():
    res = run_code("result = Box(1, 1,\n")

    assert res.repair_context.error_type == "SyntaxError"
    assert res.repair_context.offending_line == "result = Box(1, 1,"


def test_the_child_hands_a_script_views_not_modules():
    res = run_code("import build123d\nm = build123d.os\nresult = build123d.Box(1, 1, 1)\n")

    assert res.ok is False
    assert "has no attribute 'os'" in res.error


def test_a_result_that_is_no_shape_is_no_build(tmp_path, capsys, monkeypatch):
    # Read by duck typing, an object that only looked like a shape reported
    # whatever it carried: here a volume and a box for a build that made no
    # geometry. Handed to the child directly, past the gate that keeps a script
    # from building one, so this holds the child's own check.
    from types import SimpleNamespace

    from cadless import script_runtime

    def no_solids():
        raise ValueError("no geometry")

    box = SimpleNamespace(size=SimpleNamespace(X=10.0, Y=10.0, Z=10.0))
    made = SimpleNamespace(
        volume=1000.0, bounding_box=lambda: box, solids=no_solids, is_manifold=True
    )
    monkeypatch.setattr(script_runtime, "run_script", lambda code, filename: {"result": made})

    payload = _child(tmp_path, capsys, "result = 1\n")

    assert payload["ok"] is False
    assert "not a shape" in payload["error"]


def test_a_builder_handed_over_as_the_result_is_named_with_what_it_built(tmp_path, capsys):
    code = "from build123d import *\nwith BuildPart() as part:\n    Box(1, 1, 1)\nresult = part\n"

    payload = _child(tmp_path, capsys, code)

    assert (payload["ok"], payload["error_type"]) == (False, "TypeError")
    assert "assign its .part to `result`" in payload["error"]


def test_a_forged_result_line_and_an_exit_never_pass_for_a_build():
    # Held by several layers at once -- the gate, the namespace, print on
    # stderr, the child's own line last -- each pinned by its own test; this one
    # stands for them together and goes red only when they all give way.
    line = f"{SENTINEL} " + json.dumps({"ok": True, "volume": 1.0, "bbox": [1.0, 1.0, 1.0]})

    res = run_code(f"print({line!r})\nraise SystemExit(0)\nresult = 1\n")

    assert res.ok is False


def test_a_kernel_message_never_reaches_the_result_line(tmp_path):
    # The kernel writes its messages to the process's stdout itself, and an
    # unknown font's name comes back in one: run as run_code runs the child.
    # A dimension line's draft, since the Text a script is handed refuses a
    # font not shipped before the kernel looks for it.
    code_file = tmp_path / "model.py"
    code_file.write_text(
        "from build123d import *\n"
        "line = DimensionLine([(0, 0, 0), (40, 0, 0)], draft=Draft(font='MARK-no-such-font'))\n"
        "result = extrude(line, 1)\n"
    )

    proc = subprocess.run(
        child_launch.child_command([str(code_file)]),
        capture_output=True,
        text=True,
        timeout=120,
        env=child_launch.child_environment(),
    )

    assert "MARK-no-such-font" in proc.stderr
    assert [line.split(" ", 1)[0] for line in proc.stdout.splitlines()] == [SENTINEL]


@pytest.mark.parametrize("stage", ["build", "post-process"])
def test_the_child_reports_what_ends_a_build_early(tmp_path, capsys, monkeypatch, stage):
    from cadless import _worker_child, script_runtime

    def leave(*args, **kwargs):
        raise SystemExit(0)

    if stage == "build":
        monkeypatch.setattr(script_runtime, "run_script", leave)
    else:
        monkeypatch.setattr(_worker_child, "_summarise", leave)

    payload = _child(tmp_path, capsys, "from build123d import *\nresult = Box(1, 1, 1)\n")

    assert (payload["ok"], payload["error_type"]) == (False, "SystemExit")


# The first side a loop over a set of strings meets follows the string hash seed;
# its length sets the box's size, so the volume shows which side came first.
_SIZED_BY_SET_ORDER = (
    "from build123d import *\n"
    "for side in {'left', 'right', 'front', 'back', 'top', 'bottom'}:\n"
    "    break\n"
    "result = Box(10 + len(side), 10, 10)\n"
)


def test_a_build_does_not_depend_on_the_hash_seed_it_was_started_under(monkeypatch):
    volumes = set()
    for seed in ("1", "2", "3", "4", "5", "random"):
        monkeypatch.setenv("PYTHONHASHSEED", seed)
        res = run_code(_SIZED_BY_SET_ORDER)
        assert res.ok, res.error
        volumes.add(round(res.volume, 6))
    assert len(volumes) == 1, volumes


def test_a_build_keeps_its_asserts_whatever_the_environment_asks(monkeypatch):
    monkeypatch.setenv("PYTHONOPTIMIZE", "1")
    res = run_code("from build123d import *\nassert False, 'kept'\nresult = Box(1, 1, 1)\n")
    assert not res.ok
    assert "AssertionError" in res.error


def test_a_build_does_not_depend_on_the_digit_limit_it_was_started_under(monkeypatch):
    # str() of a 5,001-digit integer raises under the default limit, not under 0.
    code = (
        "from build123d import *\n"
        "try:\n"
        "    n = len(str(10 ** 5000))\n"
        "except ValueError:\n"
        "    n = 1\n"
        "result = Box(10 + n / 1000, 10, 10)\n"
    )
    volumes = set()
    for limit in (None, "0"):
        if limit is None:
            monkeypatch.delenv("PYTHONINTMAXSTRDIGITS", raising=False)
        else:
            monkeypatch.setenv("PYTHONINTMAXSTRDIGITS", limit)
        res = run_code(code)
        assert res.ok, res.error
        volumes.add(round(res.volume, 6))
    assert len(volumes) == 1, volumes


def test_a_build_does_not_fail_on_warnings_the_environment_turns_into_errors(monkeypatch):
    monkeypatch.setenv("PYTHONWARNINGS", "error")
    res = run_code("from build123d import *\nlabel = '\\d'\nresult = Box(1, 1, 1)\n")
    assert res.ok, res.error


def _locale_installed(name: str) -> bool:
    probe = f"import locale; locale.setlocale(locale.LC_ALL, {name!r})"
    return subprocess.run([sys.executable, "-c", probe], capture_output=True).returncode == 0


_needs_latin1 = pytest.mark.skipif(
    not _locale_installed("en_US.ISO8859-1"), reason="needs the en_US.ISO8859-1 locale"
)


@_needs_latin1
def test_a_build_reads_its_script_as_written_whatever_the_locale(monkeypatch):
    # Under a Latin-1 locale the child would read the two UTF-8 bytes of the accented
    # letter as two characters, and the string would have five.
    monkeypatch.setenv("LC_ALL", "en_US.ISO8859-1")
    monkeypatch.setenv("LANG", "en_US.ISO8859-1")
    monkeypatch.delenv("PYTHONUTF8", raising=False)
    res = run_code('from build123d import *\nresult = Box(len("caf\u00e9"), 1, 1)\n')
    assert res.ok, res.error
    assert res.volume == pytest.approx(4.0)


@pytest.mark.skipif(sys.flags.utf8_mode, reason="UTF-8 mode ignores the locale")
@_needs_latin1
def test_a_build_writes_its_script_as_utf8_whatever_this_process_locale():
    import locale

    saved = locale.setlocale(locale.LC_CTYPE)
    locale.setlocale(locale.LC_CTYPE, "en_US.ISO8859-1")
    try:
        res = run_code('from build123d import *\nresult = Box(len("caf\u00e9"), 1, 1)\n')
    finally:
        locale.setlocale(locale.LC_CTYPE, saved)
    assert res.ok, res.error
    assert res.volume == pytest.approx(4.0)


def test_a_script_that_is_not_utf8_text_is_refused_rather_than_raised():
    res = run_code("from build123d import *\nlabel = '\ud800'\nresult = Box(1, 1, 1)\n")
    assert not res.ok
    assert "UTF-8" in res.error


@pytest.mark.parametrize(
    "name",
    [
        "PYTHONPATH",
        "PYTHONHOME",
        "PYTHONUSERBASE",
        "PYTHONNOUSERSITE",
        "PYTHONPYCACHEPREFIX",
        "PYTHONSAFEPATH",
    ],
)
def test_the_child_keeps_where_python_and_its_packages_live(monkeypatch, name):
    monkeypatch.setenv(name, "/kept")
    assert child_launch.child_environment()[name] == "/kept"


def test_the_child_gets_no_other_python_setting_and_fixed_ones_in_their_place(monkeypatch):
    monkeypatch.setenv("PYTHONINSPECT", "1")
    monkeypatch.setenv("PYTHONHASHSEED", "7")
    monkeypatch.setenv("PYTHONUTF8", "0")
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "")
    env = child_launch.child_environment()
    assert "PYTHONINSPECT" not in env
    assert (env["PYTHONHASHSEED"], env["PYTHONUTF8"]) == ("0", "1")
    assert env["PYTHONDONTWRITEBYTECODE"] == "1"


@pytest.mark.parametrize(
    ("setting", "option", "told"),
    [
        ({"PYTHONHASHSEED": "7"}, None, "a string hash seed other than 0"),
        ({"PYTHONOPTIMIZE": "1"}, None, "optimisation on"),
        ({"PYTHONUTF8": "0"}, None, "UTF-8 mode off"),
        ({"PYTHONINTMAXSTRDIGITS": "0"}, None, "another integer digit limit"),
        ({"PYTHONWARNINGS": "error"}, None, "warning filters"),
        ({"PYTHONDEVMODE": "1"}, None, "warning filters, development mode"),
        ({}, "-bb", "warning filters, byte warnings"),
    ],
    ids=["hash seed", "optimisation", "utf-8", "digit limit", "warnings", "dev mode", "bytes"],
)
def test_the_child_refuses_to_build_under_another_interpreter_setting(
    tmp_path, setting, option, told
):
    # The worker is not keyed, so the child holds itself to the settings it is
    # started with: under any other, a script under the same key can build
    # another solid (the digit limit decides whether str() of 10**5000 raises).
    code_file = child_launch.write_script(str(tmp_path), "result = 1\n")
    cmd = child_launch.child_command([code_file])
    if option:
        cmd.insert(1, option)

    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=120,
        env={**child_launch.child_environment(), **setting},
    )

    payload = json.loads(proc.stdout.split(SENTINEL, 1)[1])
    assert payload == {"ok": False, "error": f"the build was started with {told}"}
    assert proc.returncode == 1


def test_the_child_refuses_to_build_from_other_engine_files_than_the_parent_keys_with(tmp_path):
    # A child that imported another copy of the engine (from its working
    # directory, or another path) would build under the parent's key with it.
    code_file = child_launch.write_script(str(tmp_path), "result = 1\n")
    env = {**child_launch.child_environment(), _worker_child.RUNTIME: "0" * 64}

    proc = subprocess.run(
        child_launch.child_command([code_file]),
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )

    payload = json.loads(proc.stdout.split(SENTINEL, 1)[1])
    assert payload == {
        "ok": False,
        "error": "the build was started from other engine files than its own",
    }


def test_the_child_checks_every_file_a_key_can_hold():
    # The run-and-bake files, every helper's sources and the shipped fonts: a
    # copy differing in a helper alone builds a different solid under a key that
    # calls it, and one differing in a font draws other text.
    package = Path(worker.__file__).parent
    keyed = {
        *RUN_AND_BAKE_FILES,
        *(name for files in HELPER_SOURCES.values() for name in files),
        *(f"fonts/{file}" for file in SHIPPED_FONTS.values()),
    }
    digests = {name: hashlib.sha256((package / name).read_bytes()).hexdigest() for name in keyed}

    assert child_launch.child_environment()[_worker_child.RUNTIME] == runtime_digest(digests)


def _runtime_of_copy(root: Path) -> str:
    # What a child importing the engine copy under ``root`` holds its parent's word to.
    told = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "import sys; sys.path.insert(0, sys.argv[1]); "
            "from cadless._worker_child import runtime_here; print(runtime_here())",
            str(root),
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    return told.stdout.strip()


def test_a_child_importing_an_engine_copy_with_other_font_bytes_is_refused(tmp_path):
    # A text leaf draws in the shipped fonts, so a copy differing in a font
    # alone draws another solid under the parent's key.
    package = Path(worker.__file__).parent
    same, other = tmp_path / "same", tmp_path / "other"
    for root in (same, other):
        shutil.copytree(package, root / "cadless", ignore=shutil.ignore_patterns("__pycache__"))
    font = other / "cadless" / "fonts" / "DejaVuSans.ttf"
    data = bytearray(font.read_bytes())
    data[-1] ^= 1
    font.write_bytes(bytes(data))
    parent = child_launch.child_environment()[_worker_child.RUNTIME]

    assert _runtime_of_copy(same) == parent
    assert _runtime_of_copy(other) != parent


def test_a_child_started_without_naming_its_engine_files_says_so(tmp_path):
    code_file = child_launch.write_script(str(tmp_path), "result = 1\n")
    env = child_launch.child_environment()
    del env[_worker_child.RUNTIME]

    proc = subprocess.run(
        child_launch.child_command([code_file]),
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )

    payload = json.loads(proc.stdout.split(SENTINEL, 1)[1])
    assert payload == {
        "ok": False,
        "error": "the build was started without naming its engine files",
    }


@pytest.mark.skipif(sys.platform != "linux", reason="a leaf's socket is Linux's")
def test_a_held_leaf_refused_at_its_start_says_why_on_its_socket(tmp_path):
    """A held leaf's parent reads its result from its socket alone, so a refusal
    made before the build is sent there too, not only on stdout."""
    import socket  # noqa: PLC0415 - only this test needs it

    ours, theirs = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    code_file = child_launch.write_script(str(tmp_path), "result = 1\n")
    env = child_launch.child_environment()
    del env[_worker_child.RUNTIME]
    env[_worker_child.LEAF_SOLID] = str(theirs.fileno())
    with ours, theirs:
        subprocess.run(
            child_launch.child_command(child_launch.leaf_arguments(code_file, str(tmp_path))),
            capture_output=True,
            timeout=120,
            env=env,
            pass_fds=(theirs.fileno(),),
        )
        ours.settimeout(5)
        sent = ours.recv(1 << 16)

    assert json.loads(sent.removeprefix(b"result ")) == {
        "ok": False,
        "error": "the build was started without naming its engine files",
    }


def test_a_child_started_otherwise_than_its_launch_builds_nothing(tmp_path):
    """Code run before the child's module could change what a script builds, and
    the child's own file is what the key holds, not what started it."""
    code_file = child_launch.write_script(str(tmp_path), "result = 1\n")
    first = (
        "import math\nmath.radians = lambda x: x\nimport runpy\n"
        "runpy.run_module('cadless._worker_child', run_name='__main__', alter_sys=True)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", first, code_file],
        capture_output=True,
        text=True,
        timeout=120,
        env=child_launch.child_environment(),
    )

    payload = json.loads(proc.stdout.split(SENTINEL, 1)[1])
    assert payload == {
        "ok": False,
        "error": "the build was started otherwise than its launch starts it",
    }


def test_a_child_is_handed_only_transport_beside_its_launch_s_environment():
    env = child_launch.child_environment()

    assert (
        child_launch.with_transport(env, {_worker_child.LEAF_SOLID: "5"})[_worker_child.LEAF_SOLID]
        == "5"
    )
    with pytest.raises(ValueError, match="PYTHONHASHSEED"):
        child_launch.with_transport(env, {"PYTHONHASHSEED": "1"})
    with pytest.raises(ValueError, match=_worker_child.RUNTIME):
        child_launch.with_transport(env, {_worker_child.RUNTIME: "0" * 64})


def test_a_child_importing_a_copy_differing_in_a_helper_builds_nothing(tmp_path):
    # From its working directory, say: the parent keys with its own files.
    package = Path(worker.__file__).parent
    copy = tmp_path / "engine" / "cadless"
    shutil.copytree(package, copy, ignore=shutil.ignore_patterns("__pycache__"))
    (copy / "joinery.py").write_text((copy / "joinery.py").read_text() + "\n_OTHER = 1\n")
    code_file = child_launch.write_script(str(tmp_path), "result = 1\n")
    proc = subprocess.run(
        child_launch.child_command([code_file]),
        capture_output=True,
        text=True,
        timeout=120,
        env=child_launch.child_environment(),
        cwd=tmp_path / "engine",  # first on the path of a child run with -m
    )

    payload = json.loads(proc.stdout.split(SENTINEL, 1)[1])
    assert payload == {
        "ok": False,
        "error": "the build was started from other engine files than its own",
    }


def test_an_engine_release_that_cannot_be_read_names_none(tmp_path, monkeypatch):
    # An editor's lock file beside a module is a link to nowhere: builds stand,
    # and nothing is stored.
    package = tmp_path / "cadless"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / ".#worker.py").symlink_to(tmp_path / "nowhere")
    monkeypatch.setattr(
        worker,
        "cadless",
        types.SimpleNamespace(__file__=str(package / "__init__.py"), __version__="9.9.9"),
    )

    assert worker._read_release() is None
    monkeypatch.setattr(worker, "_RELEASE", None)
    assert worker.release_refused(None) == "this API cannot name its own engine release"


def test_two_engines_differing_only_in_a_module_left_out_of_every_key_are_two_releases(
    tmp_path, monkeypatch
):
    # The digest is what refuses a worker of the same version but other code:
    # code no key holds, such as how the API stages a build's files.
    def release_of(staging: str) -> str | None:
        package = tmp_path / staging / "cadless"
        package.mkdir(parents=True)
        (package / "__init__.py").write_text("")
        (package / "staging.py").write_text(staging)
        monkeypatch.setattr(
            worker,
            "cadless",
            types.SimpleNamespace(__file__=str(package / "__init__.py"), __version__="9.9.9"),
        )
        return worker._read_release()

    one, other = release_of("A = 1\n"), release_of("A = 2\n")

    assert None not in (one, other) and one != other


def test_the_engine_release_is_the_one_read_at_import_not_read_again(monkeypatch):
    # It names the code this process loaded, not files replaced on the disk since.
    loaded = worker.engine_release()
    monkeypatch.setattr(worker, "_read_release", pytest.fail)

    assert loaded is not None and worker.engine_release() == loaded


# --- what a caller asks of the assembly check ---------------------------------

# A base, two keys in pockets tilted thirty degrees off Z, and a bridge over the
# keys: the search finds no order for it, and the order that works is base, the
# keys, the bridge.
_TILTED_KEYS = (
    "from build123d import *\n"
    "def placed(x, shape):\n"
    "    return Pos(x, 0, 12) * Rot(0, 30, 0) * shape\n"
    "pocket = Pos(0, 0, 12.4) * Box(10.4, 10.4, 55.2)\n"
    "base = Box(60, 40, 30) - placed(-12, pocket) - placed(14, pocket)\n"
    "bridge = (Pos(0, 0, 33) * Box(60, 36, 6) + Pos(0, 15, 22.6) * Box(60, 6, 14.8)\n"
    "          + Pos(0, -15, 22.6) * Box(60, 6, 14.8))\n"
    "keys = [placed(-12, Box(10, 10, 30)), placed(14, Box(10, 10, 30))]\n"
    "result = Compound(children=[base, *keys, bridge])\n"
)
_ALONG_A_KEY = [0.5, 0.0, math.sqrt(0.75)]
_UP = [0.0, 0.0, 1.0]
_KEYS_THEN_BRIDGE = {"order": [0, 1, 2, 3], "releases": [[], _ALONG_A_KEY, _ALONG_A_KEY, _UP]}
_BRIDGE_THEN_KEYS = {"order": [0, 3, 1, 2], "releases": [[], _ALONG_A_KEY, _ALONG_A_KEY, _UP]}


def test_a_budget_the_caller_asks_for_is_kept_where_it_is_the_smaller():
    from cadless import assembly_measure
    from cadless._child_check import measurement_budget

    share = assembly_measure.MEASUREMENT_TIME_SHARE
    assert measurement_budget(30.0, 0.0, 4.0) == 4.0
    assert measurement_budget(30.0, 0.0, 400.0) == pytest.approx(30.0 * share)
    assert measurement_budget(30.0, 40.0, 4.0) == 0.0


def test_a_worker_with_no_clock_measures_on_the_budget_it_is_asked_for():
    from cadless._child_check import measurement_budget

    assert measurement_budget(0.0, 5.0, 77.0) == 77.0


def _asked_of_the_measurement(tmp_path, monkeypatch, capsys, request, flag: str) -> dict:
    """What the child hands the measurement of a two-part build asked with ``request``.

    Run with no clock, so the budget handed on is the one asked for however
    long this process has been running.
    """
    from cadless import _worker_child, assembly_measure
    from cadless.assembly_check import AssemblyMeasurements

    seen = {}

    def fake_measure(parts, time_budget, names=None, scale=1.0, **asked):
        seen.update(asked, time_budget=time_budget)
        return AssemblyMeasurements(part_bboxes=[], gaps=[], order=None)

    monkeypatch.setattr(assembly_measure, "measure_assembly", fake_measure)
    code_file, check_file = tmp_path / "m.py", tmp_path / "check.json"
    code_file.write_text(
        "from build123d import *\nresult = Compound([Box(1, 1, 1), Pos(5, 0, 0) * Box(1, 1, 1)])\n"
    )
    check_file.write_text(json.dumps(request))
    _worker_child.main(["prog", str(code_file), "", "1", flag, "", str(check_file)])
    capsys.readouterr()
    return seen


def test_the_child_hands_what_was_asked_to_the_measurement(tmp_path, monkeypatch, capsys):
    request = {
        "order": [1, 0],
        "releases": [[], [0, 0, 2]],
        "binds": False,
        "time_budget": 0.5,
        "probe_budget": 9,
    }

    # the measurement flag is left off: a request asks for the measurement itself
    seen = _asked_of_the_measurement(tmp_path, monkeypatch, capsys, request, "")

    assert seen == {
        "order": [1, 0],
        "releases": [[], [0.0, 0.0, 1.0]],
        "binds": False,
        "probe_budget": 9,
        "time_budget": 0.5,
    }


def test_a_request_for_budgets_alone_declares_no_order_to_the_measurement(
    tmp_path, monkeypatch, capsys
):
    seen = _asked_of_the_measurement(tmp_path, monkeypatch, capsys, {"time_budget": 0.25}, "1")

    assert seen == {"time_budget": 0.25}


@pytest.mark.parametrize(
    "written",
    ['{"order": [0, 0]}', "{", "[" * 100_000],
    ids=["a part twice", "no JSON", "nesting past the parser"],
)
def test_the_child_refuses_a_request_it_cannot_use_before_the_script_runs(
    tmp_path, capsys, written
):
    # The script fails on its own first line, so an error that is the request's
    # is one that came before it ran.
    check_file = tmp_path / "check.json"
    check_file.write_text(written)

    payload = _child(
        tmp_path, capsys, "raise SystemExit('ran')\n", "", "1", "1", "30", str(check_file)
    )

    assert payload["ok"] is False
    assert payload["error"].startswith("the assembly check's request cannot be used: ")


def test_the_child_says_why_it_could_not_use_a_request(tmp_path, capsys):
    check_file = tmp_path / "check.json"
    check_file.write_text('{"order": [0, 0]}')

    payload = _child(tmp_path, capsys, "result = 1\n", "", "1", "1", "30", str(check_file))

    assert payload["error"].endswith("the order does not name each of the 2 parts once")


def test_a_one_part_build_is_measured_when_an_order_is_declared_for_it(tmp_path, capsys):
    # Never measured otherwise; with an order declared it has to be said that
    # the order is not this build's.
    check_file = tmp_path / "check.json"
    check_file.write_text(json.dumps({"order": [0, 1]}))
    code = "from build123d import *\nresult = Box(1, 1, 1)\n"

    payload = _child(tmp_path, capsys, code, "", "1", "1", "30", str(check_file))

    assert payload["ok"] is True
    assert payload["assembly"]["declared"] == {"binds": True, "outcome": "mismatch"}
    assert payload["assembly"]["order"] is None
    assert "assembly" not in _child(tmp_path, capsys, code, "", "1", "1", "30")


def test_run_code_confirms_an_order_the_search_does_not_find():
    from cadless.assembly_check import CheckRequest

    searched = run_code(_TILTED_KEYS, check_assembly=True)
    assert searched.ok, searched.error
    assert searched.assembly.order is None
    assert searched.assembly.declared is None

    # no measurement flag: the request asks for it
    res = run_code(_TILTED_KEYS, check=CheckRequest(**_KEYS_THEN_BRIDGE))

    assert res.ok, res.error
    assert res.assembly.declared == {"binds": True, "outcome": "confirmed"}
    assert res.assembly.order == [0, 1, 2, 3]
    assert res.assembly.releases[1] == pytest.approx(_ALONG_A_KEY)


def test_a_rebuild_confirms_the_order_its_stored_motion_holds_without_a_search(tmp_path):
    # The first build searches and writes the motion it found; a rebuild handed
    # that motion confirms the same order, a ruling a part, and the record says so.
    from cadless.assembly_motion import MOTION_FILE
    from cadless.pipeline import rebuild

    code = (
        "from build123d import *\n"
        "result = Compound(children=[Box(20, 20, 10), Pos(20.2, 0, 0) * Box(20, 20, 10)])\n"
    )
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()

    searched = rebuild(code, export_dir=str(first), describe=False)
    assert searched.ok, searched.error
    assert searched.result.assembly.declared is None

    stored = (first / MOTION_FILE).read_bytes()
    confirmed = rebuild(code, export_dir=str(second), describe=False, motion=stored)

    assert confirmed.ok, confirmed.error
    assert confirmed.result.assembly.declared == {"binds": False, "outcome": "confirmed"}
    assert confirmed.result.assembly.order == json.loads(stored)["order"]


_PEG_UNDER_A_GATE = (
    "from build123d import *\n"
    "base = Box(40, 40, 10)\n"
    "gate = Pos(0, 0, 30) * Box(10, 10, 10)\n"
    "peg = Pos(0, 0, 10) * Box(10, 10, 10)\n"
    "result = Compound(children=[base, gate, peg])\n"
)


def test_run_code_rules_a_part_at_the_pose_declared_for_its_step():
    from cadless.assembly_check import CheckRequest

    going_up = [[], [0, 0, 1], [0, 0, 1]]
    as_built = run_code(_PEG_UNDER_A_GATE, check=CheckRequest(order=[0, 1, 2], releases=going_up))
    assert as_built.assembly.declared["outcome"] == "blocked"

    aside = [1, 1.0, 0.0, 0.0, 30.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    posed = run_code(
        _PEG_UNDER_A_GATE,
        check=CheckRequest(order=[0, 1, 2], releases=going_up, poses=[[], [], [aside]]),
    )
    assert posed.ok
    assert posed.assembly.declared == {"binds": True, "outcome": "confirmed", "posed": True}
    assert posed.assembly.order == [0, 1, 2]
    assert len(posed.assembly.placed_boxes) == 3


def test_run_code_says_where_a_declared_order_stops():
    from cadless.assembly_check import CheckRequest

    res = run_code(_TILTED_KEYS, check=CheckRequest(**_BRIDGE_THEN_KEYS))

    assert res.ok, res.error
    assert res.assembly.order is None
    assert res.assembly.trapped == []
    assert res.assembly.declared == {
        "binds": True,
        "outcome": "blocked",
        "part": 1,
        "heading": pytest.approx(_ALONG_A_KEY),
        "blockers": [3],
    }


def _spawning(monkeypatch) -> list:
    """Have a child's run recorded rather than made: each command, with what its request file held."""
    runs = []

    def run(cmd, **kwargs):
        cmd = _child_of(cmd)
        # Its place is there and empty where kinds follow a run that made no request.
        asked = json.loads(Path(cmd[8]).read_text()) if len(cmd) > 8 and cmd[8] else None
        runs.append((cmd, asked))
        line = f"{SENTINEL} " + json.dumps({"ok": True, "volume": 1.0, "bbox": [1.0, 1.0, 1.0]})
        return subprocess.CompletedProcess(cmd, 0, stdout=line + "\n", stderr="")

    stand_in = types.SimpleNamespace(run=run, TimeoutExpired=subprocess.TimeoutExpired)
    monkeypatch.setattr(worker, "subprocess", stand_in)
    return runs


def test_a_request_reaches_the_child_as_a_file_named_last(monkeypatch):
    from cadless.assembly_check import CheckRequest

    runs = _spawning(monkeypatch)

    run_code("result = 1\n", check=CheckRequest(order=[1, 0], releases=[[], [0, 0, 2]]))

    (cmd, asked) = runs[0]
    assert len(cmd) == 9
    assert cmd[6] == "1"  # the request asks for the measurement
    assert asked == {
        "order": [1, 0],
        "releases": [[], [0.0, 0.0, 1.0]],
        "binds": True,
        "poses": None,
        "time_budget": None,
        "probe_budget": None,
    }


def test_with_no_request_the_child_is_run_as_it_was(monkeypatch):
    runs = _spawning(monkeypatch)

    run_code("result = 1\n", check_assembly=True)

    (cmd, asked) = runs[0]
    assert cmd[1:3] == ["-m", "cadless._worker_child"]
    assert len(cmd) == 8
    assert asked is None


@pytest.mark.parametrize(
    "check",
    # the last is a whole number above nought, and one no file or body could carry
    [{"order": [0, 0]}, [0, 1], "order", {"probe_budget": 10**5000}],
    ids=["a part twice", "a list", "text", "a budget too large to send"],
)
def test_a_request_that_cannot_be_used_fails_the_run_with_nothing_spawned(monkeypatch, check):
    runs = _spawning(monkeypatch)

    res = run_code("result = 1\n", check=check)

    assert res.ok is False
    assert "request" in res.error
    assert runs == []


def test_a_request_object_holding_what_is_no_list_is_refused_as_any_other_is(monkeypatch):
    # Copied before it was read, such a request raised out of the call instead.
    from cadless.assembly_check import CheckRequest

    runs = _spawning(monkeypatch)

    res = run_code("result = 1\n", check=CheckRequest(order=(part for part in (0, 1))))

    assert res.ok is False
    assert "request" in res.error
    assert runs == []


_NO_RECORD = {
    "ok": True,
    "volume": 1.0,
    "bbox": [1.0, 1.0, 1.0],
    "assembly": {
        "part_bboxes": [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]],
        "gaps": [[0, 1, 0.2]],
        "order": [1, 0],
        "releases": [[1.0, 0.0, 0.0], []],
    },
}


def test_an_order_that_binds_is_not_established_by_a_result_that_says_nothing_of_it(monkeypatch):
    # A worker of an earlier release takes no request: it searches, and what it
    # finds is an order nobody declared.
    from cadless.assembly_check import CheckRequest, evaluate_assembly
    from cadless.printer_profile import AssemblySpec, BuildVolume

    _forged(monkeypatch, _NO_RECORD)

    res = run_code("result = 1\n", check=CheckRequest(order=[0, 1]))

    assert res.ok
    assert res.assembly.order is None
    assert res.assembly.releases == []
    assert res.assembly.unchecked == [
        "assembly order: the declared order was not checked: the worker that ran the build "
        "takes no request"
    ]
    spec = AssemblySpec(volume=BuildVolume(210.0, 200.0, 195.0), clearance_mm=0.2)
    assert not evaluate_assembly(res.assembly, spec).ok


_HALF_TURN = [-1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]


def _blocked_as_built(**more):
    declared = {
        "binds": True,
        "outcome": "blocked",
        "part": 1,
        "heading": [1.0, 0.0, 0.0],
        "blockers": [0],
        **more,
    }
    return {
        **_NO_RECORD,
        "assembly": {**_NO_RECORD["assembly"], "order": None, "declared": declared},
    }


def test_a_part_blocked_as_built_is_not_the_answer_for_a_step_with_a_pose(monkeypatch):
    # A worker of a release that takes no poses rules the step with every part
    # as built, and says blocked of a part the declared pose may free.
    from cadless.assembly_check import CheckRequest, evaluate_assembly
    from cadless.printer_profile import AssemblySpec, BuildVolume

    _forged(monkeypatch, _blocked_as_built())
    check = CheckRequest(order=[0, 1], poses=[[], [[0, *_HALF_TURN]]])

    res = run_code("result = 1\n", check=check)

    assert res.assembly.declared is None
    assert res.assembly.unchecked == [
        "assembly order: the declared order was not checked at the pose declared for part 2: "
        "the worker that ran the build takes no poses"
    ]
    spec = AssemblySpec(volume=BuildVolume(210.0, 200.0, 195.0), clearance_mm=0.2)
    report = evaluate_assembly(res.assembly, spec)
    assert report.failures == [] and len(report.unchecked) == 1


def _confirmed(**more):
    declared = {"binds": True, "outcome": "confirmed", **more}
    return {**_NO_RECORD, "assembly": {**_NO_RECORD["assembly"], "declared": declared}}


def test_an_order_confirmed_as_built_is_not_the_answer_where_poses_were_sent(monkeypatch):
    # A worker of a release that takes no poses confirms the order with every
    # part as built, which says nothing of a step blocked at its declared pose.
    from cadless.assembly_check import CheckRequest, evaluate_assembly
    from cadless.printer_profile import AssemblySpec, BuildVolume

    _forged(monkeypatch, _confirmed())
    check = CheckRequest(order=[1, 0], poses=[[[1, *_HALF_TURN]], []])

    res = run_code("result = 1\n", check=check)

    assert res.assembly.order is None
    assert res.assembly.declared is None
    assert res.assembly.unchecked == [
        "assembly order: the declared order was not checked at the poses declared for it: "
        "the worker that ran the build takes no poses"
    ]
    spec = AssemblySpec(volume=BuildVolume(210.0, 200.0, 195.0), clearance_mm=0.2)
    assert not evaluate_assembly(res.assembly, spec).ok


def test_an_order_confirmed_at_its_poses_or_sent_with_none_stands(monkeypatch):
    from cadless.assembly_check import CheckRequest

    _forged(monkeypatch, _confirmed(posed=True))
    posed = run_code(
        "result = 1\n", check=CheckRequest(order=[1, 0], poses=[[[1, *_HALF_TURN]], []])
    )
    assert posed.assembly.order == [1, 0]

    for none in (None, [[], []]):
        _forged(monkeypatch, _confirmed())
        plain = run_code("result = 1\n", check=CheckRequest(order=[1, 0], poses=none))
        assert plain.assembly.order == [1, 0]


def test_a_part_blocked_at_its_pose_or_at_a_step_with_none_stands(monkeypatch):
    from cadless.assembly_check import CheckRequest

    _forged(monkeypatch, _blocked_as_built(posed=True))
    posed = run_code(
        "result = 1\n", check=CheckRequest(order=[0, 1], poses=[[], [[0, *_HALF_TURN]]])
    )
    assert posed.assembly.declared["outcome"] == "blocked"

    # Blocked at a step that declares no pose: ruled as built, as it was asked.
    _forged(monkeypatch, _blocked_as_built())
    elsewhere = run_code(
        "result = 1\n", check=CheckRequest(order=[1, 0], poses=[[[1, *_HALF_TURN]], []])
    )
    assert elsewhere.assembly.declared["outcome"] == "blocked"


def test_a_search_that_trapped_parts_is_not_the_answer_to_an_order_that_binds(monkeypatch):
    from cadless.assembly_check import CheckRequest

    trapped = {**_NO_RECORD["assembly"], "order": None, "trapped": [0, 1], "releases": []}
    _forged(monkeypatch, {**_NO_RECORD, "assembly": trapped})

    res = run_code("result = 1\n", check=CheckRequest(order=[0, 1]))

    assert res.assembly.trapped == []
    assert len(res.assembly.unchecked) == 1


def test_an_order_that_binds_is_not_established_by_a_result_with_no_measurement(monkeypatch):
    from cadless.assembly_check import CheckRequest

    _forged(monkeypatch, {"ok": True, "volume": 1.0, "bbox": [1.0, 1.0, 1.0]})

    res = run_code("result = 1\n", check=CheckRequest(order=[0, 1]))

    assert res.assembly is not None
    assert any("was not checked" in reason for reason in res.assembly.unchecked)


def test_a_record_that_says_the_order_did_not_bind_does_not_answer_for_one_that_does(monkeypatch):
    from cadless.assembly_check import CheckRequest

    hinted = {**_NO_RECORD["assembly"], "declared": {"binds": False, "outcome": "confirmed"}}
    _forged(monkeypatch, {**_NO_RECORD, "assembly": hinted})

    res = run_code("result = 1\n", check=CheckRequest(order=[1, 0]))

    assert res.assembly.order is None
    assert any("was not checked" in reason for reason in res.assembly.unchecked)


@pytest.mark.parametrize(
    "check",
    [{"order": [0, 1], "binds": False}, {"time_budget": 5.0}],
    ids=["a hint", "budgets alone"],
)
def test_a_result_that_says_nothing_of_an_order_stands_where_none_was_bound(monkeypatch, check):
    _forged(monkeypatch, _NO_RECORD)

    res = run_code("result = 1\n", check=check)

    assert res.assembly.order == [1, 0]
    assert res.assembly.unchecked == []


def test_a_result_that_answers_for_the_order_is_left_as_it_came(monkeypatch):
    from cadless.assembly_check import CheckRequest

    confirmed = {**_NO_RECORD["assembly"], "declared": {"binds": True, "outcome": "confirmed"}}
    _forged(monkeypatch, {**_NO_RECORD, "assembly": confirmed})

    res = run_code("result = 1\n", check=CheckRequest(order=[1, 0]))

    assert res.assembly.order == [1, 0]
    assert res.assembly.unchecked == []


# --- the kinds a caller asks a run for --------------------------------------

_ONE_BOX = "from build123d import *\nresult = Box(8, 8, 8)\n"
_REFUSED_KINDS = "the run's export kinds cannot be used: "


#: What a build of the four-part car leaves for the store whatever is asked:
#: each of its four solids, and its layout.
_CAR_KEPT = ["kit.json", *(f"solid_{n}.brep" for n in range(4))]


def _written(tmp_path, capsys, code: str, kinds: str | None) -> tuple[dict, list[str]]:
    """The child's result for ``code`` asked for ``kinds``, and the files then in its folder.

    A folder of its own: the child's script is written beside it, not into it.
    """
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    asked = () if kinds is None else ("", kinds)
    payload = _child(tmp_path, capsys, code, str(out), "1", "", "30", *asked)
    return payload, sorted(path.name for path in out.iterdir())


def test_a_build_of_several_parts_writes_the_kinds_asked_and_their_whole_files(tmp_path, capsys):
    payload, files = _written(tmp_path, capsys, _CAR, '["glb", "step"]')

    assert payload["ok"] is True
    assert files == sorted(
        [f"solid_{n}.{kind}" for n in range(4) for kind in ("glb", "step")]
        + ["assembly.glb", "assembly.step", *_CAR_KEPT]
    )
    assert "glb_path" not in payload
    assert "stl_path" not in payload
    assert "obj_path" not in payload


def test_no_whole_file_is_written_where_neither_of_its_kinds_is_asked(tmp_path, capsys):
    payload, files = _written(tmp_path, capsys, _CAR, '["stl"]')

    assert files == sorted([f"model_p{part}.stl" for part in range(4)] + _CAR_KEPT)
    assert "assembly_glb_path" not in payload
    assert "assembly_step_path" not in payload


def test_a_kind_not_asked_for_leaves_nothing_of_an_earlier_build_behind(tmp_path, capsys):
    _written(tmp_path, capsys, _CAR, None)
    motion = tmp_path / "out" / "assembly.json"
    motion.write_text("{}")

    payload, files = _written(tmp_path, capsys, _CAR, '["glb"]')

    assert files == sorted(
        [f"solid_{n}.glb" for n in range(4)] + ["assembly.glb", "assembly.json", *_CAR_KEPT]
    )
    assert payload["assembly_glb_path"].endswith("assembly.glb")
    assert "assembly_step_path" not in payload
    assert motion.read_text() == "{}"


def test_a_one_part_build_asked_for_one_kind_clears_a_build_of_several_parts(tmp_path, capsys):
    _written(tmp_path, capsys, _CAR, None)

    payload, files = _written(tmp_path, capsys, _ONE_BOX, '["step"]')

    assert payload["ok"] is True
    # The solid is no export kind: a build of one part leaves it whatever is asked.
    assert files == ["model.step", "solid.brep"]


def test_the_child_walks_the_registry_as_it_stands_for_what_it_writes_and_clears(
    tmp_path, capsys, monkeypatch
):
    from cadless import exporters

    def writes(kind):
        def export(shape, out_dir, name="model"):
            path = Path(out_dir) / f"{name}.{kind}"
            path.write_text(kind)
            return str(path)

        return export

    monkeypatch.setattr(exporters, "EXPORTERS", {"mesh": writes("mesh"), "brep": writes("brep")})
    out = tmp_path / "out"
    out.mkdir()
    (out / "model.brep").write_text("an earlier build's")

    payload, files = _written(tmp_path, capsys, _ONE_BOX, '["mesh"]')

    assert payload["ok"] is True
    assert files == ["model.mesh", "solid.brep"]
    assert payload["mesh_path"].endswith("model.mesh")
    assert "brep_path" not in payload


@pytest.mark.parametrize(
    ("argument", "fault"),
    [
        ("[]", "the list names no kind"),
        ('["dxf"]', "dxf is not an export kind (step, glb, stl, obj)"),
        ('"stl"', "the kinds are the text 'stl' rather than a list of names"),
        ('["glb", ["stl"]]', "entry 1 is not text"),
    ],
    ids=["an empty list", "an unknown name", "a bare name", "an entry that is a list"],
)
def test_the_child_refuses_kinds_it_cannot_use_before_the_script_runs(
    tmp_path, capsys, argument, fault
):
    # The script fails on its own first line, so an error that is the request's
    # is one that came before it ran.
    payload, _ = _written(tmp_path, capsys, "raise SystemExit('ran')\n", argument)

    assert payload["ok"] is False
    assert payload["error"] == _REFUSED_KINDS + fault


@pytest.mark.parametrize(
    "argument", ["{", "[" * 100_000], ids=["no JSON", "nesting past the parser"]
)
def test_the_child_refuses_kinds_it_cannot_read_before_the_script_runs(tmp_path, capsys, argument):
    payload, _ = _written(tmp_path, capsys, "raise SystemExit('ran')\n", argument)

    assert payload["ok"] is False
    assert payload["error"].startswith(_REFUSED_KINDS)


def test_kinds_reach_the_child_as_text_after_an_empty_place_for_the_request_file(monkeypatch):
    runs = _spawning(monkeypatch)

    run_code("result = 1\n", kinds=["glb", "step", "glb"])

    (cmd, _) = runs[0]
    assert cmd[8:] == ["", '["step", "glb"]']
    assert cmd[6] == ""  # kinds ask for no measurement


def test_kinds_follow_the_request_file_where_both_are_asked(monkeypatch):
    from cadless.assembly_check import CheckRequest

    runs = _spawning(monkeypatch)

    run_code("result = 1\n", check=CheckRequest(order=[1, 0]), kinds=("obj",))

    (cmd, asked) = runs[0]
    assert len(cmd) == 10
    assert asked["order"] == [1, 0]
    assert cmd[9] == '["obj"]'


@pytest.mark.parametrize(
    ("kinds", "fault"),
    [
        ([], "the list names no kind"),
        ("stl", "the kinds are the text 'stl' rather than a list of names"),
        (["glb", "dxf"], "dxf is not an export kind (step, glb, stl, obj)"),
        (["assembly_glb"], "assembly_glb is a whole-assembly file, written with its kind glb"),
    ],
    ids=["an empty list", "a bare name", "an unknown name", "a whole file"],
)
def test_kinds_that_cannot_be_used_fail_the_run_with_nothing_spawned(monkeypatch, kinds, fault):
    runs = _spawning(monkeypatch)

    res = run_code("result = 1\n", kinds=kinds)

    assert (res.ok, res.error) == (False, _REFUSED_KINDS + fault)
    assert runs == []


_TWO_BLOCKS = (
    "from build123d import *\n"
    "result = Compound([Box(10, 10, 10), Pos(30, 0, 0) * Box(10, 10, 10)])\n"
)


def test_run_code_writes_the_kind_asked_for_a_build_whose_order_it_confirms(tmp_path):
    from cadless.assembly_check import CheckRequest

    res = run_code(
        _TWO_BLOCKS,
        export_dir=str(tmp_path),
        check=CheckRequest(order=[1, 0], releases=[[], [-3, 0, 0]]),
        kinds=["glb"],
    )

    assert res.ok, res.error
    assert res.assembly.declared == {"binds": True, "outcome": "confirmed"}
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "assembly.glb",
        "kit.json",
        "solid_0.brep",
        "solid_0.glb",
        "solid_1.brep",
        "solid_1.glb",
    ]
    assert res.glb_path is None
    assert res.assembly_glb_path == str(tmp_path / "assembly.glb")
    assert (res.step_path, res.stl_path, res.obj_path, res.assembly_step_path) == (None,) * 4


def _less_its_time(path: Path) -> bytes:
    """A STEP file's bytes less the header line that carries when it was written."""
    lines = path.read_bytes().split(b"\n")
    return b"\n".join(line for line in lines if not line.startswith(b"FILE_NAME("))


def test_a_kind_asked_for_is_written_as_a_run_asked_for_nothing_writes_it(tmp_path):
    every, some = tmp_path / "every", tmp_path / "some"

    assert run_code(_CAR, export_dir=str(every)).ok
    assert run_code(_CAR, export_dir=str(some), kinds=["glb", "step"]).ok

    for name in ("solid_0.glb", "solid_3.glb", "assembly.glb"):
        assert (some / name).read_bytes() == (every / name).read_bytes(), name
    for name in ("solid_0.step", "assembly.step"):
        assert _less_its_time(some / name) == _less_its_time(every / name), name


def test_a_kind_the_api_knows_and_its_child_does_not_fails_the_run_once(tmp_path, monkeypatch):
    # The child is another process, with a registry of its own.
    from cadless import exporters

    monkeypatch.setattr(exporters, "EXPORTERS", {**exporters.EXPORTERS, "brep": None})
    (tmp_path / "model.stl").write_text("an earlier build's")

    res = run_code(_ONE_BOX, export_dir=str(tmp_path), kinds=["brep"])

    assert res.ok is False
    assert res.error == _REFUSED_KINDS + "brep is not an export kind (step, glb, stl, obj)"
    assert (tmp_path / "model.stl").read_text() == "an earlier build's"


# --- a build that places one solid several times ---------------------------


def _rack_of(pegs: int) -> str:
    """A board with ``pegs`` placements of one peg standing clear above it: two
    distinct solids, however many parts."""
    return (
        "from build123d import *\n"
        "board = Box(108, 84, 6)\n"
        "board.label = 'board'\n"
        "peg = Cylinder(5, 20) + Pos(0, 0, 12) * Sphere(8) - Cylinder(2, 60)\n"
        "pegs = []\n"
        f"for number in range({pegs}):\n"
        "    placed = Pos(24 * (number % 4) - 36, 24 * (number // 4) - 24, 14) * peg\n"
        "    placed.label = f'peg {number + 1}'\n"
        "    pegs.append(placed)\n"
        "result = Compound(children=[board, *pegs], label='rack')\n"
    )


def _run_into(
    folder: Path, tmp_path, capsys, code: str, kinds: str | None, measure: bool, scale: str = "1"
) -> dict:
    """The child's result for ``code`` written into ``folder`` at ``scale``, asked for
    ``kinds``."""
    folder.mkdir()
    asked = () if kinds is None else ("", kinds)
    return _child(tmp_path, capsys, code, str(folder), scale, "1" if measure else "", "30", *asked)


@pytest.fixture
def meshers(monkeypatch):
    """Every start of the kernel's mesher, as whose name for it was called: ``the
    kernel's`` for the kernel module the engine calls it through, and otherwise the
    name of the module that holds it."""
    from tests.mesh_figures import kernel_mesher_module, mesher_holders

    kernel = kernel_mesher_module()
    started: list[str] = []

    def counting(module) -> None:
        mesher = module.BRepMesh_IncrementalMesh
        by = "the kernel's" if module is kernel else module.__name__

        def counted(*args):
            started.append(by)
            return mesher(*args)

        monkeypatch.setattr(module, "BRepMesh_IncrementalMesh", counted)

    for module in mesher_holders():
        counting(module)
    return started


@pytest.mark.parametrize("scale", ["1", "1000"])
@pytest.mark.parametrize(
    ("kinds", "cut"),
    [(None, 2), ('["glb"]', 2), ('["stl"]', 2), ('["obj"]', 2), ('["step"]', 0)],
    ids=["every kind", "glb", "stl", "obj", "step"],
)
def test_a_run_cuts_one_mesh_for_each_distinct_solid_whatever_it_writes(
    tmp_path, capsys, meshers, kinds, cut, scale
):
    """Thirteen parts of two solids, measured first: the measurement cuts no mesh and
    is handed none, every file that reads a mesh is written from the two, and a
    run that writes no such file cuts nothing. At a thousand times the size too,
    where a writer left to judge a mesh it is handed cuts it again."""
    out = tmp_path / "out"
    payload = _run_into(out, tmp_path, capsys, _rack_of(12), kinds, measure=True, scale=scale)

    assert payload["ok"] is True, payload.get("error")
    assert payload["assembly"] is not None
    assert meshers == ["the kernel's"] * cut


#: One solid at the identity and turned about three axes: a writer left to judge a
#: mesh it is handed cuts the turned one again, and the file written after it is
#: then another file.
_KEYS = (
    "from build123d import *\n"
    "key = Box(20, 8, 4) + Pos(-8, 0, 7) * Box(4, 8, 10) - Pos(5, 1, 0) * Cylinder(1.5, 10)\n"
    "home = Pos(0, 0, 0) * key\n"
    "home.label = 'key home'\n"
    "turned = Pos(40, 0, 0) * Rot(20, 35, 50) * key\n"
    "turned.label = 'key turned'\n"
    "result = Compound(children=[home, turned], label='keys')\n"
)


def test_a_part_s_mesh_files_are_the_same_whatever_else_the_run_writes(tmp_path, capsys):
    every = tmp_path / "every"
    assert _run_into(every, tmp_path, capsys, _KEYS, None, measure=False)["ok"]
    # Asked for no glb, a build writes a file of each part: the same whatever else.
    world = tmp_path / "world"
    assert _run_into(world, tmp_path, capsys, _KEYS, '["stl", "obj"]', measure=False)["ok"]

    for kind in ("stl", "obj"):
        alone = tmp_path / kind
        assert _run_into(alone, tmp_path, capsys, _KEYS, f'["{kind}"]', measure=False)["ok"]
        for name in (f"model_p0.{kind}", f"model_p1.{kind}"):
            assert (alone / name).read_bytes() == (world / name).read_bytes(), name
    glb = tmp_path / "glb"
    assert _run_into(glb, tmp_path, capsys, _KEYS, '["glb"]', measure=False)["ok"]
    for name in ("solid_0.glb", "assembly.glb"):
        assert (glb / name).read_bytes() == (every / name).read_bytes(), name


def test_a_kind_added_to_the_registry_is_handed_parts_with_no_mesh_on_them(
    tmp_path, capsys, monkeypatch
):
    """Written after the kinds that read a mesh, it still gets the parts as the tree
    made them: what it is handed does not turn on what was written before it."""
    from cadless import exporters
    from tests.mesh_figures import face_meshes

    handed: list[set] = []

    def probe(shape, out_dir, name="model"):
        handed.append(set(face_meshes(shape.wrapped)))
        path = Path(out_dir) / f"{name}.probe"
        path.write_text("probe")
        return str(path)

    monkeypatch.setattr(exporters, "EXPORTERS", {**exporters.EXPORTERS, "probe": probe})

    # Asked for no glb, so its parts are written a file apiece, a meshed kind first.
    asked = '["stl", "obj", "probe"]'
    payload = _run_into(tmp_path / "out", tmp_path, capsys, _rack_of(2), asked, measure=False)

    assert payload["ok"] is True, payload.get("error")
    assert handed == [{None}] * 3


def test_a_part_s_step_is_written_from_the_part_as_the_tree_baked_it(tmp_path, capsys, monkeypatch):
    """In a run that cuts meshes too: the parts that were measured are the ones a step
    is written from, and never the copies made to carry a mesh."""
    from cadless import assembly_tree, exporters

    read, write = assembly_tree.build_tree, exporters.EXPORTERS["step"]
    trees: list = []
    handed: list = []

    def kept(*args, **kwargs):
        trees.append(read(*args, **kwargs))
        return trees[-1]

    def recorded(shape, out_dir, name="model"):
        handed.append(shape)
        return write(shape, out_dir, name)

    monkeypatch.setattr(assembly_tree, "build_tree", kept)
    monkeypatch.setattr(exporters, "EXPORTERS", {**exporters.EXPORTERS, "step": recorded})

    # Asked for no glb, so each part's STEP is written beside its meshes.
    asked = '["step", "stl"]'
    payload = _run_into(tmp_path / "out", tmp_path, capsys, _KEYS, asked, measure=False)

    assert payload["ok"] is True, payload.get("error")
    (tree,) = trees
    assert len(handed) == len(tree.parts) == 2
    assert all(shape is part.solid for shape, part in zip(handed, tree.parts, strict=True))


@pytest.mark.parametrize("kinds", [None, '["glb"]'], ids=["every kind", "glb"])
def test_a_face_the_mesher_leaves_bare_fails_the_run_naming_the_part(
    tmp_path, capsys, monkeypatch, kinds
):
    """Whatever the run writes, and before it writes any of it: a glb is not written
    with the face missing where the obj beside it would have failed the build, and
    no file of a kind written earlier is left behind as this build's."""
    from tests.mesh_figures import kernel_mesher_module

    monkeypatch.setattr(kernel_mesher_module(), "BRepMesh_IncrementalMesh", lambda *args: None)

    payload = _run_into(tmp_path / "out", tmp_path, capsys, _rack_of(2), kinds, measure=False)

    assert payload["ok"] is False
    assert payload["error"].startswith("post-process: ")
    assert "board: the mesher left a face of it without a mesh" in payload["error"]
    assert list((tmp_path / "out").iterdir()) == []


def _plant(directory: Path, make: str, secret: Path) -> None:
    made = directory / "model.stl"
    if make == "pipe":
        os.mkfifo(made)
    else:
        made.symlink_to(secret)


@pytest.mark.parametrize("make", ["link", "pipe"])
def test_a_local_build_leaving_what_staging_refuses_is_refused_as_a_worker_s_is(
    tmp_path, monkeypatch, make, not_waited_on
):
    # Run here, a build writes straight into the directory its files are filed
    # from, with no staging between.
    secret = tmp_path / "secret.txt"
    secret.write_text("not the build's")
    export = tmp_path / "export"
    export.mkdir()

    def child(argv, **kwargs):
        _plant(Path(argv[1]), make, secret)
        return worker.ExecResult(ok=True, volume=1.0, bbox=(1.0, 1.0, 1.0))

    monkeypatch.setattr(worker, "_run_child", child)
    cfg = Settings(worker_url="")
    with not_waited_on():
        res = run_code("result = 1", export_dir=str(export), config=cfg)
    staged = tmp_path / "run"
    staged.mkdir()
    _plant(staged, make, secret)
    with pytest.raises(StagingRefused) as as_a_worker_s:
        take_run(
            staged,
            tmp_path / "taken",
            cap=cfg.worker_file_max_bytes,
            max_files=worker._MOST_FILES,
            max_bytes=cfg.worker_run_max_bytes,
            solid_cap=cfg.worker_measure_max_bytes,
        )

    assert (res.ok, res.error) == (False, f"the build's files were refused: {as_a_worker_s.value}")
    assert not os.path.lexists(export / "model.stl")


def test_a_local_build_into_a_directory_named_through_a_link_is_kept(tmp_path, monkeypatch):
    # A caller may name its export directory through a link: that is not a link
    # the build left.
    real = tmp_path / "real"
    real.mkdir()
    named = tmp_path / "named"
    named.symlink_to(real)

    def child(argv, **kwargs):
        (Path(argv[1]) / "model.stl").write_bytes(b"solid")
        return worker.ExecResult(ok=True, volume=1.0, bbox=(1.0, 1.0, 1.0))

    monkeypatch.setattr(worker, "_run_child", child)
    res = run_code("result = 1", export_dir=str(named), config=Settings(worker_url=""))

    assert (res.ok, res.error) == (True, None)
    assert (real / "model.stl").read_bytes() == b"solid"


def _reporting(monkeypatch, written, **reported) -> None:
    """Have the next local build write ``written`` into its directory and report ``reported``."""

    def child(argv, **kwargs):
        for name in written:
            (Path(argv[1]) / name).write_bytes(b"solid")
        return worker.ExecResult(ok=True, volume=1.0, bbox=(1.0, 1.0, 1.0), **reported)

    monkeypatch.setattr(worker, "_run_child", child)


@pytest.mark.parametrize(
    "where",
    ["outside", "up and out", "never written", "below"],
)
def test_a_path_a_local_build_reports_is_dropped_unless_it_names_a_file_it_left_there(
    tmp_path, monkeypatch, where
):
    # Three name a file the build left by its name, in another directory, and
    # one names its directory with a name it left nothing under: neither half
    # alone keeps a path.
    export = tmp_path / "export"
    (export / "below").mkdir(parents=True)
    (export / "below" / "model.glb").write_bytes(b"glTF")
    (tmp_path / "model.glb").write_bytes(b"glTF")
    reported = {
        "outside": tmp_path / "model.glb",
        "up and out": export / ".." / "model.glb",
        "never written": export / "model.obj",
        "below": export / "below" / "model.glb",
    }[where]
    _reporting(
        monkeypatch,
        ["model.stl", "model.glb"],
        stl_path=str(export / "model.stl"),
        glb_path=str(reported),
    )

    res = run_code("result = 1", export_dir=str(export), config=Settings(worker_url=""))

    assert res.ok is True
    assert (res.stl_path, res.glb_path) == (str(export / "model.stl"), None)


def test_a_path_reported_under_the_resolved_directory_is_kept_under_the_directory_as_named(
    tmp_path, monkeypatch
):
    real = tmp_path / "real"
    real.mkdir()
    named = tmp_path / "named"
    named.symlink_to(real)
    _reporting(
        monkeypatch,
        ["model.stl", "model.glb"],
        stl_path=str(named / "model.stl"),
        glb_path=str(real / "model.glb"),
    )

    res = run_code("result = 1", export_dir=str(named), config=Settings(worker_url=""))

    assert (res.stl_path, res.glb_path) == (str(named / "model.stl"), str(named / "model.glb"))


def test_a_local_build_with_no_export_directory_keeps_no_path(tmp_path, monkeypatch):
    (tmp_path / "model.stl").write_bytes(b"solid")
    _reporting(monkeypatch, [], stl_path=str(tmp_path / "model.stl"))

    res = run_code("result = 1", config=Settings(worker_url=""))

    assert (res.ok, res.stl_path) == (True, None)


def test_a_local_build_past_the_run_s_byte_cap_is_refused_at_that_cap(tmp_path, monkeypatch):
    # Each file within its own cap, the two past the run's: held to the run's cap,
    # not the file's.
    export = tmp_path / "export"
    export.mkdir()

    def child(argv, **kwargs):
        for name in ("model.stl", "model.glb"):
            (Path(argv[1]) / name).write_bytes(b"x" * 3000)
        return worker.ExecResult(ok=True, volume=1.0, bbox=(1.0, 1.0, 1.0))

    monkeypatch.setattr(worker, "_run_child", child)
    cfg = Settings(worker_url="", worker_file_max_bytes=4096, worker_run_max_bytes=5000)
    res = run_code("result = 1", export_dir=str(export), config=cfg)

    assert (res.ok, res.error) == (
        False,
        "the build's files were refused: the build left 6000 bytes, past the cap of 5000",
    )
