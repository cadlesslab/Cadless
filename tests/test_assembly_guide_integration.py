"""A guide drawn from a build that really happened.

Everything here is real but the model: the worker executes build123d, exports one
STL per solid, measures the parts, and the pipeline checks them and draws the
guide from what it measured. Only the generator is scripted, because what a model
would contribute is the wording and this is about the rest.

It is the one place the drawing half runs end to end. The unit tests around it
hand meshes to a function; here the meshes are the files a build actually wrote,
and a guide that cannot find them produces no frames rather than failing loudly.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from cadless import pipeline
from cadless.assembly_guide import STEP_FRAME_MIN_PARTS
from cadless.config import Settings
from cadless.pipeline import Pipeline
from cadless.printer_profile import AssemblySpec, BuildVolume

pytestmark = pytest.mark.build123d

SPEC = AssemblySpec(volume=BuildVolume(210.0, 200.0, 195.0), clearance_mm=0.2)


def _stack(count: int) -> str:
    """A tower of boxes, each sitting one clearance above the last.

    Not interlocked: what this exercises is the path from a real build to a real
    picture, and a dovetail would only make the geometry slower to execute.
    """
    boxes = " + ".join(f"Pos(0, 0, {i * 10.2}) * Box(20, 20, 10)" for i in range(count))
    return f"from build123d import *\nresult = {boxes}\n"


class ScriptedGen:
    def __init__(self, code: str):
        self._code = code

    def generate(self, intent, grounding=None, **kw):
        return self._code

    def refine(self, intent, prior_code, **kw):
        return self._code

    def repair(self, intent, code, error, context=None, **kw):
        return self._code


def _build(count: int, export_dir: Path):
    pipeline = Pipeline(generator=ScriptedGen(_stack(count)), config=Settings())
    return pipeline.run("a tall bracket", export_dir=str(export_dir), assembly=SPEC)


def test_a_real_two_part_build_comes_back_with_a_guide_and_one_exploded_drawing(tmp_path):
    result = _build(2, tmp_path)

    assert result.ok, result.error
    assert result.assembly is not None and result.assembly["ok"] is True
    assert result.guide is not None
    # The order is the one the search established, and the steps follow it.
    assert result.guide["steps"][0].startswith("Start with ")
    assert len(result.guide["steps"]) == 2
    assert result.guide["frames"] == 1

    drawn = sorted(tmp_path.glob("guide_f*.png"))
    assert [p.name for p in drawn] == ["guide_f0.png"]
    assert drawn[0].read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_a_real_two_part_build_writes_the_motion_the_viewport_plays(tmp_path):
    import json

    result = _build(2, tmp_path)

    assert result.ok, result.error
    motion = json.loads((tmp_path / "assembly.json").read_text())
    # Every part once, and a heading slot for each of them.
    assert sorted(motion["order"]) == [0, 1]
    assert len(motion["releases"]) == 2
    # Each part's travel, measured from the files the build exported: the part
    # that moves goes at least the spacing, and the one left standing nowhere.
    moving = [part for part in range(2) if motion["releases"][part]]
    assert len(motion["travel"]) == 2
    assert all(motion["travel"][part] >= motion["explode_fraction"] - 1e-9 for part in moving)
    assert all(motion["travel"][part] == 0 for part in range(2) if part not in moving)


def test_a_real_four_part_build_is_drawn_a_step_at_a_time(tmp_path):
    assert STEP_FRAME_MIN_PARTS == 4, "this fixture is sized to sit on the threshold"
    result = _build(4, tmp_path)

    assert result.ok, result.error
    assert result.guide is not None
    assert len(result.guide["steps"]) == 4
    assert result.guide["frames"] == 4

    drawn = sorted(tmp_path.glob("guide_f*.png"))
    assert [p.name for p in drawn] == [f"guide_f{i}.png" for i in range(4)]
    for path in drawn:
        assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_the_steps_name_every_part_and_the_joint_each_one_is_made_at(tmp_path):
    result = _build(3, tmp_path)

    assert result.ok, result.error
    assert result.guide is not None
    parts = result.guide["parts"]
    assert len(parts) == 3
    # Every part is named somewhere in the steps, and every step after the first
    # says what the part it adds is joined to.
    text = " ".join(result.guide["steps"])
    for name in parts:
        assert name in text
    for step in result.guide["steps"][1:]:
        assert " to " in step


def test_frames_that_cannot_be_written_cost_the_pictures_and_not_the_steps(tmp_path, monkeypatch):
    # Writing is the half a full disk fails in, and it fails part-way: some
    # frames land and the rest do not. Left to escape, it takes the sentences
    # with it and leaves frames behind that no guide refers to -- filed against
    # the version anyway, because what the directory holds is what is taken up.
    first = _build(4, tmp_path)
    assert first.guide is not None
    order, releases = first.assembly["order"], first.assembly["releases"]
    for frame in tmp_path.glob("guide_f*.png"):
        frame.unlink()

    real, calls = pipeline.write_file, {"n": 0}

    def flaky(held, name, data):
        calls["n"] += 1
        if calls["n"] > 1:
            raise OSError("no space left on device")
        return real(held, name, data)

    monkeypatch.setattr(pipeline, "write_file", flaky)

    assert Pipeline._draw_guide(str(tmp_path), order, releases, first.parts) == 0
    assert calls["n"] == 2  # one written, the next refused
    monkeypatch.undo()
    assert list(tmp_path.glob("guide_f*.png")) == []


def test_frames_are_not_written_through_a_link_left_in_their_place(tmp_path):
    export = tmp_path / "export"
    first = _build(2, export)
    assert first.guide is not None
    order, releases = first.assembly["order"], first.assembly["releases"]
    target = tmp_path / "not-the-build-s.png"
    target.write_bytes(b"untouched")
    for frame in export.glob("guide_f*.png"):
        frame.unlink()
    (export / "guide_f0.png").symlink_to(target)

    Pipeline._draw_guide(str(export), order, releases, first.parts)

    assert target.read_bytes() == b"untouched"


def test_a_single_part_build_writes_no_guide_and_no_drawings(tmp_path):
    pipeline = Pipeline(
        generator=ScriptedGen("from build123d import *\nresult = Box(20, 20, 10)\n"),
        config=Settings(),
    )
    result = pipeline.run("a plate", export_dir=str(tmp_path), assembly=SPEC)

    assert result.ok, result.error
    assert result.guide is None
    assert list(tmp_path.glob("guide_f*.png")) == []


def test_a_later_build_that_draws_nothing_still_clears_the_last_one_s_frames(tmp_path):
    # Callers reuse one export directory across the builds of a turn, so a second
    # build lands in the first one's. Where the second draws no guide -- an edit,
    # or a result that came back in one piece -- a sweep that only runs while
    # drawing never runs, and the first build's frames are taken up as the second
    # one's.
    _build(4, tmp_path)
    assert len(list(tmp_path.glob("guide_f*.png"))) == 4

    pipeline = Pipeline(
        generator=ScriptedGen("from build123d import *\nresult = Box(20, 20, 10)\n"),
        config=Settings(),
    )
    result = pipeline.run("just a plate", export_dir=str(tmp_path), assembly=SPEC)

    assert result.ok, result.error
    assert result.guide is None
    assert list(tmp_path.glob("guide_f*.png")) == []


def test_a_rebuild_into_the_same_directory_leaves_no_frame_from_the_last_one(tmp_path):
    # The frames are registered from whatever is in the directory when the build
    # finishes, so a leftover would be filed against this version as if it
    # belonged to it.
    _build(4, tmp_path)
    assert len(list(tmp_path.glob("guide_f*.png"))) == 4

    result = _build(2, tmp_path)
    assert result.ok, result.error
    assert [p.name for p in sorted(tmp_path.glob("guide_f*.png"))] == ["guide_f0.png"]
