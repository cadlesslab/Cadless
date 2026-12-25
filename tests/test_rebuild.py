"""A rebuild of edited code judged as the pipeline judges a build's last attempt.

The geometry is scripted rather than built: what is under test is what a rebuild
asks of the worker and what it does with the verdict.
"""

import json
import struct
from dataclasses import replace
from pathlib import Path

from cadless import pipeline
from cadless.assembly_check import AssemblyMeasurements
from cadless.assembly_guide import MOTION_FILE
from cadless.catalog import thumbnail
from cadless.config import Settings
from cadless.pipeline import rebuild
from cadless.printer_profile import AssemblySpec, BuildVolume
from cadless.worker import ExecResult

SPEC = AssemblySpec(volume=BuildVolume(210.0, 200.0, 195.0), clearance_mm=0.2)


def _sound() -> AssemblyMeasurements:
    return AssemblyMeasurements(
        part_bboxes=[[100.0, 100.0, 50.0], [100.0, 100.0, 50.0]],
        overlaps=[],
        gaps=[[0, 1, 0.2]],
        order=[0, 1],
        releases=[[0.0, 0.0, 1.0], []],
    )


def _overlapping() -> AssemblyMeasurements:
    return AssemblyMeasurements(
        part_bboxes=[[100.0, 100.0, 50.0], [100.0, 100.0, 50.0]],
        overlaps=[[0, 1, 40.0]],
        gaps=[[0, 1, 0.0]],
        order=[0, 1],
    )


def _stub_run_code(monkeypatch, result: ExecResult, captured: dict | None = None):
    def fake(
        code,
        *,
        export_dir=None,
        export_scale=1.0,
        check_assembly=False,
        assembly_turn=False,
        config=None,
    ):
        if captured is not None:
            captured.update(
                code=code,
                export_dir=export_dir,
                check_assembly=check_assembly,
                assembly_turn=assembly_turn,
            )
        return result

    monkeypatch.setattr("cadless.pipeline.run_code", fake)


def _built(measurements=None, parts=None) -> ExecResult:
    return ExecResult(
        ok=True,
        volume=2000.0,
        bbox=(20.0, 10.0, 10.0),
        part_count=2 if measurements is not None else 1,
        assembly=measurements,
        parts=parts,
    )


def test_a_rebuild_asks_the_worker_to_measure_and_to_export_where_it_is_told(monkeypatch, tmp_path):
    captured: dict = {}
    _stub_run_code(monkeypatch, _built(), captured)

    rebuild("code", export_dir=str(tmp_path))

    assert captured == {
        "code": "code",
        "export_dir": str(tmp_path),
        "check_assembly": True,
        "assembly_turn": False,
    }


def test_a_rebuild_runs_on_the_clock_and_at_the_scale_its_caller_gives(monkeypatch, tmp_path):
    """A caller rebuilding code it received, a package import, sets its own clock
    and the units the code was authored in; dropped, a house would be written a
    thousand times too small and a long step cut off at the chat clock."""
    seen: dict = {}

    def fake(code, *, export_scale=1.0, config=None, **_kwargs):
        seen.update(export_scale=export_scale, config=config)
        return _built()

    monkeypatch.setattr("cadless.pipeline.run_code", fake)
    clock = Settings(exec_timeout_secs=300.0)

    rebuild("code", export_dir=str(tmp_path), config=clock, export_scale=1000.0)

    assert seen == {"export_scale": 1000.0, "config": clock}


def test_a_rebuild_of_an_assembly_runs_on_the_assembly_clock(monkeypatch):
    captured: dict = {}
    _stub_run_code(monkeypatch, _built(_sound()), captured)

    rebuild("code", assembly=SPEC)

    assert captured["assembly_turn"] is True


def test_an_unasked_rebuild_whose_parts_share_volume_is_kept_with_its_verdict(monkeypatch):
    _stub_run_code(monkeypatch, _built(_overlapping()))

    rb = rebuild("code")

    assert rb.ok is True
    assert rb.assembly["ok"] is False
    assert rb.assembly["checks"] == ["contact", "overlap"]
    assert any("share" in line for line in rb.assembly["failures"]), rb.assembly["failures"]


def test_a_rebuild_of_an_assembly_whose_parts_share_volume_is_refused(monkeypatch):
    _stub_run_code(monkeypatch, _built(_overlapping()))

    rb = rebuild("code", assembly=SPEC)

    assert rb.ok is False
    assert rb.error.startswith("assembly: ")
    assert rb.assembly["ok"] is False
    assert rb.assembly["checks"] == ["fit", "mating", "order", "overlap"]


def test_a_rebuild_of_one_part_carries_no_verdict(monkeypatch):
    _stub_run_code(monkeypatch, _built(None))

    rb = rebuild("code")

    assert (rb.ok, rb.assembly, rb.guide) == (True, None, None)


def test_a_rebuild_of_an_assembly_that_measured_nothing_says_so(monkeypatch):
    _stub_run_code(monkeypatch, _built(None))

    rb = rebuild("code", assembly=SPEC)

    assert rb.ok is True
    assert rb.assembly["ok"] is None
    assert rb.assembly["measured"] is False


def test_a_rebuild_of_an_assembly_into_one_part_too_big_for_the_bed_is_refused(monkeypatch):
    # A parameter edit that grows a model built as an assembly past the bed, in
    # one piece: the lone part is held to the bed as any part is.
    _stub_run_code(
        monkeypatch,
        ExecResult(ok=True, volume=2000.0, bbox=(300.0, 250.0, 18.0), part_count=1, assembly=None),
    )

    rb = rebuild("code", assembly=SPEC)

    assert rb.ok is False
    assert "one part" in rb.assembly["failures"][0]


def test_a_rebuild_in_metres_is_held_to_the_bed_in_millimetres(monkeypatch):
    # Measured in the script's metres, 0.3 by 0.25 by 0.018 is 300 mm across: past
    # the bed once read at the scale the rebuild was made at.
    _stub_run_code(
        monkeypatch,
        ExecResult(ok=True, volume=0.002, bbox=(0.3, 0.25, 0.018), part_count=1, assembly=None),
    )

    rb = rebuild("code", assembly=SPEC, export_scale=1000.0)

    assert rb.ok is False
    assert "one part" in rb.assembly["failures"][0]


def test_a_build_that_failed_is_reported_as_it_failed(monkeypatch):
    _stub_run_code(monkeypatch, ExecResult(ok=False, error="NameError: x"))

    rb = rebuild("code", assembly=SPEC)

    assert (rb.ok, rb.error, rb.assembly, rb.guide) == (False, "NameError: x", None, None)


def test_an_accepted_rebuild_writes_its_motion_and_its_guide(monkeypatch, tmp_path):
    parts = [
        {"index": 0, "name": "base", "path": [], "color": None},
        {"index": 1, "name": "lid", "path": [], "color": None},
    ]
    _stub_run_code(monkeypatch, _built(_sound(), parts))

    rb = rebuild("code", export_dir=str(tmp_path))

    assert rb.ok is True
    assert json.loads((tmp_path / MOTION_FILE).read_text())["order"] == [0, 1]
    assert rb.guide["parts"] == ["base", "lid"]
    assert rb.guide["steps"]


def test_a_rebuild_told_not_to_describe_writes_its_motion_alone(monkeypatch, tmp_path):
    _stub_run_code(monkeypatch, _built(_sound()))

    rb = rebuild("code", export_dir=str(tmp_path), describe=False)

    assert rb.ok is True
    assert (tmp_path / MOTION_FILE).exists()
    assert rb.guide is None
    assert not list(tmp_path.glob("guide_f*.png"))


def _export_two_parts(directory) -> int:
    """Write two one-triangle binary STLs where a build of two parts leaves them,
    and return how many bytes they hold together."""
    triangle = struct.pack("<12fH", 0, 0, 1, 0, 0, 0, 10, 0, 0, 0, 10, 0, 0)
    blob = b"\0" * 80 + struct.pack("<I", 1) + triangle
    for index in range(2):
        (directory / f"model_p{index}.stl").write_bytes(blob)
    return 2 * len(blob)


def _read_with(monkeypatch, tmp_path, most_bytes, *, describe=False):
    """Rebuild two exported parts, held to ``most_bytes(held)`` bytes of mesh.
    Returns the rebuild and each mesh read, with the most bytes it was read to."""
    _stub_run_code(monkeypatch, _built(_sound()))
    held = _export_two_parts(tmp_path)
    monkeypatch.setattr(pipeline, "MESHES_MOST_BYTES", most_bytes(held))
    read: list = []
    real = thumbnail.load_mesh

    def reading(path, **bound):
        read.append((Path(path).name, bound.get("most_bytes")))
        return real(path, **bound)

    monkeypatch.setattr(thumbnail, "load_mesh", reading)

    rb = rebuild("code", export_dir=str(tmp_path), describe=describe)

    return rb, read


def _motion(tmp_path) -> dict:
    return json.loads((tmp_path / MOTION_FILE).read_text())


def test_a_build_past_the_bound_on_its_parts_meshes_reads_none_and_writes_no_travel(
    monkeypatch, tmp_path
):
    """The meshes are read in the process serving everyone, and the code that
    built them is whoever's, so they are weighed before any is read."""
    _, read = _read_with(monkeypatch, tmp_path, lambda held: held - 1)

    assert read == []
    assert _motion(tmp_path)["order"] == [0, 1]
    assert "travel" not in _motion(tmp_path)


def test_a_build_within_the_bound_on_its_parts_meshes_measures_their_travel(monkeypatch, tmp_path):
    # As many part files as the bound allows, and as many bytes.
    monkeypatch.setattr(pipeline, "MESHES_MOST_PARTS", 2)
    _, read = _read_with(monkeypatch, tmp_path, lambda held: held)

    assert len(read) == 2
    assert "travel" in _motion(tmp_path)


def test_each_mesh_is_read_to_no_more_than_it_lists(monkeypatch, tmp_path):
    """Weighed by what each file lists, then held to it as each is read: a file
    can hold more than it lists, and the bound weighed is then the bound read."""
    _, read = _read_with(monkeypatch, tmp_path, lambda held: held)

    assert read == [
        ("model_p0.stl", (tmp_path / "model_p0.stl").stat().st_size),
        ("model_p1.stl", (tmp_path / "model_p1.stl").stat().st_size),
    ]


def test_a_build_of_more_parts_than_any_measured_order_writes_no_motion(monkeypatch, tmp_path):
    """An order longer than the assembly check measures did not come from it."""
    monkeypatch.setattr(pipeline, "MOTION_MOST_PARTS", 1)
    _stub_run_code(monkeypatch, _built(_sound()))
    _export_two_parts(tmp_path)

    rebuild("code", export_dir=str(tmp_path), describe=False)

    assert not (tmp_path / MOTION_FILE).exists()


def _kit(count: int) -> AssemblyMeasurements:
    """``count`` parts stacked in a column, each going on from above, the first
    standing: a kit flat in one file, as a catalog item of hundreds of parts is."""
    return AssemblyMeasurements(
        part_bboxes=[[10.0, 10.0, 10.0]] * count,
        overlaps=[],
        gaps=[[index, index + 1, 0.0] for index in range(count - 1)],
        order=list(range(count)),
        releases=[[]] + [[0.0, 0.0, 1.0]] * (count - 1),
    )


def test_an_order_of_501_parts_writes_no_motion(monkeypatch, tmp_path):
    """The assembly check measures no more than 500 parts, so an order of more
    did not come from it, and spacing it is work nobody's measurement asked for."""
    _stub_run_code(monkeypatch, _built(_kit(501)))

    rebuild("code", export_dir=str(tmp_path), describe=False)

    assert not (tmp_path / MOTION_FILE).exists()


def test_an_order_of_500_parts_writes_its_motion(monkeypatch, tmp_path):
    _stub_run_code(monkeypatch, _built(_kit(500)))

    rebuild("code", export_dir=str(tmp_path), describe=False)

    assert len(_motion(tmp_path)["order"]) == 500


def test_a_kit_of_183_parts_writes_a_motion_the_viewport_plays(monkeypatch, tmp_path):
    """Past the 64 part files the meshes are read to, the motion is written with
    the spacing alone, as for parts that cannot be read: refused, a kit of
    hundreds of parts had no player at all."""
    from cadless.assembly_motion import read_motion

    _stub_run_code(monkeypatch, _built(_kit(183)))
    triangle = struct.pack("<12fH", 0, 0, 1, 0, 0, 0, 10, 0, 0, 0, 10, 0, 0)
    for index in range(183):
        (tmp_path / f"model_p{index}.stl").write_bytes(b"\0" * 80 + struct.pack("<I", 1) + triangle)

    rb = rebuild("code", export_dir=str(tmp_path), describe=False)

    assert rb.ok is True
    motion = read_motion((tmp_path / MOTION_FILE).read_bytes(), range(183))
    assert motion["order"] == list(range(183))
    assert motion["stretch"][-1] == 182
    assert "travel" not in motion


def test_a_build_reads_no_mesh_past_the_most_part_files_the_bound_allows(monkeypatch, tmp_path):
    """A build can leave more part files than the parts its order names."""
    monkeypatch.setattr(pipeline, "MESHES_MOST_PARTS", 2)
    _export_two_parts(tmp_path)
    (tmp_path / "model_p2.stl").write_bytes((tmp_path / "model_p0.stl").read_bytes())

    _, read = _read_with(monkeypatch, tmp_path, lambda held: 10_000)

    assert read == []
    assert "travel" not in _motion(tmp_path)


def test_a_build_s_guide_draws_no_mesh_past_the_bound_and_keeps_its_steps(monkeypatch, tmp_path):
    rb, read = _read_with(monkeypatch, tmp_path, lambda held: held - 1, describe=True)

    assert read == []
    assert rb.guide["steps"]
    assert not list(tmp_path.glob("guide_f*.png"))


def test_a_build_s_guide_past_the_drawing_bound_draws_no_frame_and_keeps_its_steps(
    monkeypatch, tmp_path, caplog
):
    """Read within the bound on bytes, and drawn past the one on triangles."""
    monkeypatch.setattr(thumbnail, "DRAWN_MOST_TRIANGLES", 1)
    drawn: list = []
    import cadless.assembly_guide as guide

    monkeypatch.setattr(guide, "render_bytes", lambda *a, **k: drawn.append(a) or b"")

    with caplog.at_level("WARNING", logger="cadless.pipeline"):
        rb, _ = _read_with(monkeypatch, tmp_path, lambda held: held, describe=True)

    assert drawn == []
    assert rb.guide["steps"]
    assert not list(tmp_path.glob("guide_f*.png"))
    (line,) = [r for r in caplog.records if "assembly guide" in r.getMessage()]
    assert "past 1" in line.getMessage() and line.exc_info is None


def test_a_build_s_guide_past_the_time_a_drawing_is_held_to_keeps_its_steps(
    monkeypatch, tmp_path, caplog
):
    monkeypatch.setattr(thumbnail, "DRAWN_MOST_SECONDS", -1.0)

    with caplog.at_level("WARNING", logger="cadless.pipeline"):
        rb, _ = _read_with(monkeypatch, tmp_path, lambda held: held, describe=True)

    assert rb.guide["steps"]
    assert not list(tmp_path.glob("guide_f*.png"))
    (line,) = [r for r in caplog.records if "assembly guide" in r.getMessage()]
    assert "past its time" in line.getMessage() and line.exc_info is None


def test_a_refused_rebuild_leaves_no_motion_from_an_earlier_build(monkeypatch, tmp_path):
    (tmp_path / MOTION_FILE).write_text('{"order": [1, 0]}', encoding="utf-8")
    _stub_run_code(monkeypatch, _built(_overlapping()))

    rb = rebuild("code", export_dir=str(tmp_path), assembly=SPEC)

    assert rb.ok is False
    assert not (tmp_path / MOTION_FILE).exists()
    assert rb.guide is None


def test_a_build_s_guide_whose_step_frames_fail_otherwise_than_on_a_bound_keeps_its_steps(
    monkeypatch, tmp_path, caplog
):
    """Only a bound held draws the exploded view in their place; a renderer that
    breaks is a failure, logged as one, and costs the drawings alone."""
    import cadless.assembly_guide as guide

    _stub_run_code(monkeypatch, _built(_kit(4)))
    triangle = struct.pack("<12fH", 0, 0, 1, 0, 0, 0, 10, 0, 0, 0, 10, 0, 0)
    for index in range(4):
        (tmp_path / f"model_p{index}.stl").write_bytes(b"\0" * 80 + struct.pack("<I", 1) + triangle)

    def broken(*_args, **_kwargs):
        raise RuntimeError("the renderer broke")

    monkeypatch.setattr(guide, "render_bytes", broken)

    with caplog.at_level("WARNING"):
        rb = rebuild("code", export_dir=str(tmp_path))

    assert rb.guide["steps"]
    assert rb.guide["frames"] == 0
    assert not list(tmp_path.glob("guide_f*.png"))
    (line,) = [r for r in caplog.records if "drawing failed" in r.getMessage()]
    assert line.exc_info is not None
    assert not [r for r in caplog.records if "exploded view alone" in r.getMessage()]


# --- the stored motion handed on as a hint ----------------------------------


def _asking(monkeypatch, result: ExecResult) -> list:
    """What each run was asked to check, ``None`` for a run asked nothing."""
    asked: list = []

    def fake(code, **kwargs):
        asked.append(kwargs.get("check"))
        return result

    monkeypatch.setattr("cadless.pipeline.run_code", fake)
    return asked


def _stored(**fields) -> bytes:
    return json.dumps(
        {"order": [1, 0], "releases": [[0, 0, 1], []], "stretch": [1, 1], **fields}
    ).encode()


def test_a_rebuild_hands_a_stored_motion_s_order_on_as_a_hint(monkeypatch):
    # Not binding: the motion was proved of the code before the edit, so the
    # edited build is held to an order only where one is proved of it.
    asked = _asking(monkeypatch, _built(_sound()))

    rebuild("code", motion=_stored())

    assert [(c.order, c.releases, c.binds) for c in asked] == [
        ([1, 0], [[0.0, 0.0, 1.0], []], False)
    ]


def test_a_rebuild_with_no_motion_asks_the_worker_nothing_more(monkeypatch):
    asked = _asking(monkeypatch, _built(_sound()))

    rebuild("code")

    assert asked == [None]


def test_a_motion_that_holds_no_order_is_no_hint(monkeypatch):
    # Each would refuse the run before it began if it were handed on as asked.
    unreadable = [
        b"not json",
        b"[]",
        json.dumps({"releases": []}).encode(),
        _stored(order=[0, 0]),
        _stored(releases=[[0, 0, 0], []]),
    ]
    asked = _asking(monkeypatch, _built(_sound()))

    for raw in unreadable:
        assert rebuild("code", motion=raw).ok is True

    assert asked == [None] * len(unreadable)


def test_a_motion_of_more_parts_than_the_check_measures_is_no_hint(monkeypatch):
    # 500 is handed on: a motion of a kit that large is still a hint the check
    # can confirm. 501 is not: the check measures no build of that many parts.
    asked = _asking(monkeypatch, _built(_sound()))

    rebuild("code", motion=json.dumps({"order": list(range(500))}).encode())
    rebuild("code", motion=json.dumps({"order": list(range(501))}).encode())

    assert [None if c is None else len(c.order) for c in asked] == [500, None]


def test_a_hinted_rebuild_that_comes_back_in_one_part_is_judged_as_one_part(monkeypatch):
    # The worker measures a lone part only because an order was declared for it;
    # judged as an assembly of one, it would skip the bed a lone part is held to.
    lone = AssemblyMeasurements(part_bboxes=[[300.0, 250.0, 18.0]], order=[0], releases=[])
    result = ExecResult(ok=True, volume=2000.0, bbox=(300.0, 250.0, 18.0), part_count=1)
    _asking(monkeypatch, replace(result, assembly=lone))

    rb = rebuild("code", assembly=SPEC, motion=_stored())

    assert rb.ok is False
    assert "one part" in rb.assembly["failures"][0]
