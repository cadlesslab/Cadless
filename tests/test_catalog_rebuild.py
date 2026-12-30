"""Rebuilding a received package's steps: the caps, the refusals, the files kept and the keys."""

from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path

import pytest

from cadless.catalog import rebuild as rebuilding
from cadless.catalog.rebuild import RebuildRefused, RebuildUnavailable, rebuild_steps
from cadless.config import Settings
from cadless.item_key import helpers_called, leaf_key, toolchain_identity
from cadless.pipeline import Rebuild
from cadless.worker import ExecResult, ended_on_signal

BOX = 'params = {"w": 10.0, "n": 2}\nresult = Box(params["w"], 1, 1)\n'


def _settings(**changes) -> Settings:
    return Settings(worker_url="http://worker:9000", **changes)


#: The toolchain this process builds BOX on, which a worker of its tree names.
OWN = toolchain_identity(helpers_called(BOX))
# A toolchain a worker could report other than this process's own: another runtime,
# as a worker built from another tree, or one that lies, would name. Not another
# Python, which the key library refuses to key on this one.
WORKER = re.sub(r"runtime=[0-9a-f]+", "runtime=" + "1" * 64, OWN)


class _Builder:
    """A rebuild that writes the files a build would, and records how it was asked."""

    def __init__(self, *, writes=("model.stl", "model.glb", "assembly.json"), results=None):
        self.writes = writes
        self.results = list(results or [])
        self.calls: list[dict] = []

    def __call__(self, code, *, export_dir, describe, config, export_scale):
        self.calls.append(
            {
                "code": code,
                "dir": Path(export_dir),
                "config": config,
                "scale": export_scale,
            }
        )
        for name in self.writes:
            (Path(export_dir) / name).write_bytes(name.encode())
        res = (
            self.results.pop(0)
            if self.results
            else ExecResult(ok=True, volume=2.0, bbox=(1.0, 2.0, 3.0), toolchain=OWN)
        )
        return Rebuild(res, res.ok, res.error, None, None)


def test_a_package_past_the_step_cap_is_refused_before_anything_is_built(tmp_path):
    builder = _Builder()

    with pytest.raises(RebuildRefused) as refused:
        rebuild_steps([BOX] * 33, tmp_path, scale=1.0, settings=_settings(), rebuild=builder)

    assert refused.value.too_large
    assert builder.calls == []


def test_a_step_whose_code_is_past_the_cap_is_refused_before_it_is_built(tmp_path):
    """Every step may name one file, and its code is held here while it builds."""
    builder = _Builder()

    with pytest.raises(RebuildRefused, match="step 2's code") as refused:
        rebuild_steps(
            [BOX, BOX + "#" * (rebuilding.MOST_CODE_BYTES - len(BOX.encode()) + 1)],
            tmp_path,
            scale=1.0,
            settings=_settings(),
            rebuild=builder,
        )

    assert refused.value.too_large
    assert [call["code"] for call in builder.calls] == [BOX]


def test_a_step_whose_code_is_at_the_cap_is_built(tmp_path):
    at_the_cap = BOX + "#" * (rebuilding.MOST_CODE_BYTES - len(BOX.encode()))

    steps = rebuild_steps(
        [at_the_cap], tmp_path, scale=1.0, settings=_settings(), rebuild=_Builder()
    )

    assert len(steps) == 1


def _parts(count: int, kinds=("stl",)) -> tuple[str, ...]:
    return tuple(f"model_p{part}.{kind}" for part in range(count) for kind in kinds)


def test_a_step_that_builds_more_parts_than_an_import_keeps_is_refused(tmp_path):
    """A few lines of code can build hundreds of parts, each a file of every kind."""
    builder = _Builder(writes=_parts(65))

    with pytest.raises(RebuildRefused, match="step 1 built 65 parts") as refused:
        rebuild_steps([BOX], tmp_path, scale=1.0, settings=_settings(), rebuild=builder)

    assert refused.value.too_large


def test_a_step_of_as_many_parts_as_an_import_keeps_is_kept(tmp_path):
    (step,) = rebuild_steps(
        [BOX], tmp_path, scale=1.0, settings=_settings(), rebuild=_Builder(writes=_parts(64))
    )

    assert len(step.files) == 64


def test_an_import_past_the_files_it_keeps_is_refused_at_the_step_that_crossed(tmp_path):
    """Counted over the whole import, after each step: 256 files a step is 2,048 by the eighth."""
    builder = _Builder(writes=_parts(64, kinds=("step", "glb", "stl", "obj")))

    with pytest.raises(RebuildRefused, match="by step 8") as refused:
        rebuild_steps([BOX] * 8, tmp_path, scale=1.0, settings=_settings(), rebuild=builder)

    assert refused.value.too_large


def test_an_import_past_the_bytes_it_keeps_is_refused_at_the_step_that_crossed(tmp_path):
    """Two steps of 70 MiB each: the second takes the import past 128 MiB."""
    builder = _Builder(writes=("model.stl",))

    def large(code, **kwargs):
        result = builder(code, **kwargs)
        # Sparse: the size is what is counted, and the disk need not hold it.
        with (Path(kwargs["export_dir"]) / "model.stl").open("r+b") as mesh:
            mesh.truncate(70 * 1024 * 1024)
        return result

    with pytest.raises(RebuildRefused, match="by step 2") as refused:
        rebuild_steps([BOX, BOX], tmp_path, scale=1.0, settings=_settings(), rebuild=large)

    assert refused.value.too_large


def test_identical_code_is_keyed_once(tmp_path, monkeypatch):
    """Keying parses the code, and every step of a package may be the same code."""
    parsed = []
    real = rebuilding.extract_params
    monkeypatch.setattr(
        rebuilding, "extract_params", lambda code: parsed.append(code) or real(code)
    )

    rebuild_steps([BOX, BOX, BOX], tmp_path, scale=1.0, settings=_settings(), rebuild=_Builder())

    assert parsed == [BOX]


def test_with_no_worker_nothing_is_built_and_it_is_unavailable(tmp_path):
    with pytest.raises(RebuildUnavailable):
        rebuild_steps([BOX], tmp_path, scale=1.0, settings=Settings(worker_url=""))

    assert list(tmp_path.iterdir()) == []


def test_each_step_runs_on_the_bake_clock_at_the_scale_given(tmp_path):
    builder = _Builder()

    rebuild_steps([BOX, BOX], tmp_path, scale=25.4, settings=_settings(), rebuild=builder)

    assert [call["scale"] for call in builder.calls] == [25.4, 25.4]
    assert [call["config"].exec_timeout_secs for call in builder.calls] == [300.0, 300.0]


def test_a_step_that_no_longer_builds_is_named(tmp_path):
    builder = _Builder(results=[ExecResult(ok=True), ExecResult(ok=False, error="NameError: x")])

    with pytest.raises(RebuildRefused, match="step 2 no longer builds: NameError: x") as refused:
        rebuild_steps([BOX, BOX, BOX], tmp_path, scale=1.0, settings=_settings(), rebuild=builder)

    assert not refused.value.too_large
    assert len(builder.calls) == 2


def test_a_step_whose_solid_is_not_sound_is_refused(tmp_path):
    built = ExecResult(ok=True, volume=2.0, bbox=(1.0, 2.0, 3.0), valid=True)
    builder = _Builder(results=[built, replace(built, valid=False)])

    with pytest.raises(RebuildRefused, match="step 2 builds a solid that is not") as refused:
        rebuild_steps([BOX, BOX, BOX], tmp_path, scale=1.0, settings=_settings(), rebuild=builder)

    assert not refused.value.too_large
    assert len(builder.calls) == 2


def test_a_step_whose_solid_was_not_read_for_soundness_is_kept(tmp_path):
    # A worker of an earlier release reports nothing of it: read as not
    # measured, every import it rebuilt would otherwise be refused.
    builder = _Builder(results=[ExecResult(ok=True, volume=2.0, bbox=(1.0, 2.0, 3.0))])

    rebuild_steps([BOX], tmp_path, scale=1.0, settings=_settings(), rebuild=builder)

    assert len(builder.calls) == 1


def test_a_step_a_kill_ended_is_refused_as_past_its_memory_not_its_time(tmp_path):
    # The kill a container's memory limit ends a process with, on a clock the
    # budget cut short, where running out of time is the import being too large.
    said, ran_out = ended_on_signal(-9)
    now = iter([0.0, 700.0])
    builder = _Builder(results=[ExecResult(ok=False, timed_out=ran_out, error=said)])

    with pytest.raises(RebuildRefused) as refused:
        rebuild_steps(
            [BOX],
            tmp_path,
            scale=1.0,
            settings=_settings(),
            rebuild=builder,
            clock=lambda: next(now),
        )

    assert "past its memory limit" in str(refused.value)
    assert "within" not in str(refused.value)
    assert not refused.value.too_large


def test_a_step_past_its_clock_is_refused(tmp_path):
    builder = _Builder(results=[ExecResult(ok=False, timed_out=True, error="timed out")])

    with pytest.raises(RebuildRefused, match="step 1 did not rebuild within 300 s"):
        rebuild_steps([BOX], tmp_path, scale=1.0, settings=_settings(), rebuild=builder)


def test_a_step_past_its_own_full_clock_is_not_refused_as_too_large(tmp_path):
    builder = _Builder(results=[ExecResult(ok=False, timed_out=True, error="timed out")])

    with pytest.raises(RebuildRefused) as refused:
        rebuild_steps([BOX], tmp_path, scale=1.0, settings=_settings(), rebuild=builder)

    assert not refused.value.too_large


def test_a_step_past_a_clock_the_budget_cut_short_is_refused_as_too_large(tmp_path):
    """What ran out is the import's time, not the step's."""
    now = iter([0.0, 700.0])
    builder = _Builder(results=[ExecResult(ok=False, timed_out=True, error="timed out")])

    with pytest.raises(RebuildRefused, match="within 200 s") as refused:
        rebuild_steps(
            [BOX],
            tmp_path,
            scale=1.0,
            settings=_settings(),
            rebuild=builder,
            clock=lambda: next(now),
        )

    assert refused.value.too_large


def test_a_step_s_build_error_is_passed_on_without_where_this_machine_keeps_its_files(
    tmp_path,
):
    """The build's error is the sender's to fix their code by, and goes to them."""
    data = tmp_path / "srv-data"
    staged = data / "worker-staging" / "run-1" / "model.stl"
    error = f"OSError: [Errno 28] No space left on device: '{staged}'"
    builder = _Builder(results=[ExecResult(ok=False, error=error)])

    with pytest.raises(RebuildRefused) as refused:
        rebuild_steps(
            [BOX], tmp_path, scale=1.0, settings=_settings(data_dir=data), rebuild=builder
        )

    assert str(refused.value) == (
        "step 1 no longer builds: OSError: [Errno 28] No space left on device: 'model.stl'"
    )


def test_a_worker_that_cannot_take_the_build_is_unavailable_not_a_refusal(tmp_path):
    builder = _Builder(results=[ExecResult(ok=False, unavailable=True, error="busy")])

    with pytest.raises(RebuildUnavailable):
        rebuild_steps([BOX], tmp_path, scale=1.0, settings=_settings(), rebuild=builder)


def test_the_worker_s_reason_for_not_taking_a_build_is_not_passed_on(tmp_path):
    """It is how this machine runs its builds, and the refusal goes to whoever
    sent the package."""
    reason = "the queue on build-host-7 is full"
    builder = _Builder(results=[ExecResult(ok=False, unavailable=True, error=reason)])

    with pytest.raises(RebuildUnavailable) as refused:
        rebuild_steps([BOX], tmp_path, scale=1.0, settings=_settings(), rebuild=builder)

    assert "build-host-7" not in str(refused.value)


def test_the_budget_shortens_the_last_clock_and_stops_the_next_step(tmp_path):
    now = [0.0]
    builder = _Builder()

    def build(code, **kwargs):
        result = builder(code, **kwargs)
        now[0] += 850.0
        return result

    with pytest.raises(RebuildRefused, match="before step 3") as refused:
        rebuild_steps(
            [BOX, BOX, BOX],
            tmp_path,
            scale=1.0,
            settings=_settings(),
            rebuild=build,
            clock=lambda: now[0],
        )

    assert refused.value.too_large
    assert [call["config"].exec_timeout_secs for call in builder.calls] == [300.0, 50.0]


def test_only_files_under_a_manifest_s_names_are_kept_each_under_its_key(tmp_path):
    builder = _Builder(
        writes=("model_p0.stl", "model_p1.stl", "assembly.glb", "assembly.json", "guide_0.png")
    )

    (step,) = rebuild_steps([BOX], tmp_path, scale=1.0, settings=_settings(), rebuild=builder)

    assert {key: path.name for key, path in step.files.items()} == {
        "stl": "model_p0.stl",
        "stl:1": "model_p1.stl",
        "assembly_glb": "assembly.glb",
        "assembly": "assembly.json",
    }
    assert not (tmp_path / "step-1" / "guide_0.png").exists()


_AT = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]
_KEPT = ("solid_0.glb", "solid_1.glb", "solid_0.step", "solid_1.step", "assembly.glb")


def _placed_parts(*solids: int) -> list[dict]:
    return [
        {"index": n, "name": f"p{n}", "solid": solid, "location": [*_AT[:3], 5.0 * n, *_AT[4:]]}
        for n, solid in enumerate(solids)
    ]


def test_a_step_kept_in_solids_keeps_each_solid_s_files_and_where_its_parts_place_them(
    tmp_path,
):
    measured = ExecResult(ok=True, volume=1.0, bbox=(1.0, 1.0, 1.0), parts=_placed_parts(0, 1, 1))

    (step,) = rebuild_steps(
        [BOX],
        tmp_path,
        scale=1.0,
        settings=_settings(),
        rebuild=_Builder(writes=_KEPT, results=[measured]),
    )

    assert {key: path.name for key, path in step.files.items()} == {
        "solid_glb": "solid_0.glb",
        "solid_glb:1": "solid_1.glb",
        "solid_step": "solid_0.step",
        "solid_step:1": "solid_1.step",
        "assembly_glb": "assembly.glb",
    }
    assert [placing["solid"] for placing in step.placements] == [0, 1, 1]
    assert step.placements[2]["location"][3] == 10.0


def _kept_in_solids(parts: int) -> _Builder:
    """A rebuild that keeps one solid, placed ``parts`` times: a nested kit's files
    are one set per distinct solid, however many times the tree places it."""
    measured = ExecResult(
        ok=True, volume=1.0, bbox=(1.0, 1.0, 1.0), parts=_placed_parts(*[0] * parts)
    )
    return _Builder(writes=("solid_0.glb", "solid_0.step", "assembly.glb"), results=[measured])


@pytest.mark.parametrize("parts", [65, 2000])
def test_a_step_kept_in_solids_keeps_parts_past_the_part_file_cap(tmp_path, parts):
    """A format-2 kit opens as one step whose parts are its tree's placements."""
    (step,) = rebuild_steps(
        [BOX], tmp_path, scale=1.0, settings=_settings(), rebuild=_kept_in_solids(parts)
    )

    assert len(step.placements) == parts
    assert len(step.files) == 3


def test_a_step_kept_in_solids_past_the_placements_a_manifest_reads_is_refused(tmp_path):
    parts = 2001

    with pytest.raises(RebuildRefused, match="step 1 built 2001 parts") as refused:
        rebuild_steps(
            [BOX], tmp_path, scale=1.0, settings=_settings(), rebuild=_kept_in_solids(parts)
        )

    assert refused.value.too_large


def test_a_step_kept_in_solids_that_also_wrote_part_files_keeps_the_part_file_cap(tmp_path):
    """Part files are what the part-file cap bounds, whatever else the step keeps."""
    builder = _kept_in_solids(65)
    builder.writes = (*builder.writes, *_parts(65))

    with pytest.raises(RebuildRefused, match="step 1 built 65 parts"):
        rebuild_steps([BOX], tmp_path, scale=1.0, settings=_settings(), rebuild=builder)


def test_a_step_that_names_more_parts_than_the_part_file_cap_and_keeps_no_files_is_refused(
    tmp_path,
):
    """Named parts and no file: nothing says the parts are kept in solids."""
    named = ExecResult(
        ok=True,
        volume=1.0,
        bbox=(1.0, 1.0, 1.0),
        parts=[{"index": n, "name": f"p{n}"} for n in range(65)],
    )

    with pytest.raises(RebuildRefused, match="step 1 built 65 parts") as refused:
        rebuild_steps(
            [BOX],
            tmp_path,
            scale=1.0,
            settings=_settings(),
            rebuild=_Builder(writes=(), results=[named]),
        )

    assert refused.value.too_large


@pytest.mark.parametrize("name", ["assembly.json", "assembly.glb"])
def test_a_directory_under_a_whole_build_file_s_name_is_not_kept(tmp_path, name):
    builder = _Builder(writes=("model.stl",))

    def with_a_directory(code, **kwargs):
        (Path(kwargs["export_dir"]) / name / "inside").mkdir(parents=True)
        return builder(code, **kwargs)

    (step,) = rebuild_steps(
        [BOX], tmp_path, scale=1.0, settings=_settings(), rebuild=with_a_directory
    )

    assert set(step.files) == {"stl"}
    assert not (tmp_path / "step-1" / name).exists()


def test_a_link_to_a_plain_file_under_the_motion_s_name_is_not_kept(tmp_path):
    """The file it reaches is a plain one, and still not the build's to name."""
    elsewhere = tmp_path / "elsewhere.json"
    elsewhere.write_text("{}")
    builder = _Builder(writes=("model.stl",))

    def with_a_link(code, **kwargs):
        (Path(kwargs["export_dir"]) / "assembly.json").symlink_to(elsewhere)
        return builder(code, **kwargs)

    (step,) = rebuild_steps(
        [BOX], tmp_path / "out", scale=1.0, settings=_settings(), rebuild=with_a_link
    )

    assert set(step.files) == {"stl"}
    assert not (tmp_path / "out" / "step-1" / "assembly.json").is_symlink()
    assert elsewhere.read_text() == "{}"


def test_a_step_that_keeps_no_solids_says_nothing_of_placements(tmp_path):
    (step,) = rebuild_steps([BOX], tmp_path, scale=1.0, settings=_settings(), rebuild=_Builder())

    assert step.placements is None


def test_a_step_that_kept_solids_and_did_not_place_them_is_refused(tmp_path):
    measured = ExecResult(
        ok=True, volume=1.0, bbox=(1.0, 1.0, 1.0), parts=[{"index": 0, "name": "a"}]
    )

    with pytest.raises(RebuildRefused, match="did not say where"):
        rebuild_steps(
            [BOX],
            tmp_path,
            scale=1.0,
            settings=_settings(),
            rebuild=_Builder(writes=_KEPT, results=[measured]),
        )


def test_volume_box_and_part_names_are_the_rebuild_s(tmp_path):
    measured = ExecResult(
        ok=True,
        volume=7.5,
        bbox=(4.0, 5.0, 6.0),
        parts=[{"index": 0, "name": "base"}, {"index": 1, "name": "lid"}],
    )

    (step,) = rebuild_steps(
        [BOX], tmp_path, scale=1.0, settings=_settings(), rebuild=_Builder(results=[measured])
    )

    assert (step.volume, step.bbox, step.parts) == (7.5, (4.0, 5.0, 6.0), ["base", "lid"])


def test_a_step_is_keyed_with_each_param_typed_as_its_literal_is_written(tmp_path):
    (step,) = rebuild_steps([BOX], tmp_path, scale=1.0, settings=_settings(), rebuild=_Builder())

    expected = leaf_key(BOX, {"w": 10.0, "n": 2}, {"w": "float", "n": "int"}, OWN)
    assert (step.key, step.unkeyed) == (expected, None)


def test_a_step_whose_worker_names_another_toolchain_is_rebuilt_unkeyed(tmp_path):
    """A worker's word is taken only where it names the toolchain this API builds the
    step on: another is left unkeyed, so no worker chooses the key a step is filed under."""
    built = ExecResult(ok=True, volume=2.0, bbox=(1.0, 2.0, 3.0), toolchain=WORKER)

    (step,) = rebuild_steps(
        [BOX], tmp_path, scale=1.0, settings=_settings(), rebuild=_Builder(results=[built])
    )

    assert step.key is None
    assert step.unkeyed.endswith("another toolchain than this API's: runtime differs")
    assert step.files


def test_a_step_whose_worker_names_no_toolchain_is_rebuilt_unkeyed(tmp_path):
    built = ExecResult(ok=True, volume=2.0, bbox=(1.0, 2.0, 3.0))

    (step,) = rebuild_steps(
        [BOX], tmp_path, scale=1.0, settings=_settings(), rebuild=_Builder(results=[built])
    )

    assert step.key is None
    assert "did not name, in the form the key library writes" in step.unkeyed
    assert step.files


def test_a_step_calling_a_helper_is_ruled_on_the_toolchain_for_its_helpers(tmp_path):
    # The worker names the toolchain for the helpers the step calls, so this
    # process's own is the one for the same helpers, not for none.
    joined = 'params = {"x": 50.0}\na, b = split_and_join(part, plane, axis, params["x"])\n'
    own = toolchain_identity(helpers_called(joined))
    built = ExecResult(ok=True, volume=2.0, bbox=(1.0, 2.0, 3.0), toolchain=own)

    (step,) = rebuild_steps(
        [joined], tmp_path, scale=1.0, settings=_settings(), rebuild=_Builder(results=[built])
    )

    assert (step.key, step.unkeyed) == (leaf_key(joined, {"x": 50.0}, {"x": "float"}, own), None)


def test_one_script_rebuilt_on_two_toolchains_is_ruled_on_each(tmp_path):
    # Each step is ruled on its own toolchain: the key one step got is not reused
    # for the same script built on another.
    results = [
        ExecResult(ok=True, volume=2.0, bbox=(1.0, 2.0, 3.0), toolchain=toolchain)
        for toolchain in (OWN, WORKER)
    ]

    first, second = rebuild_steps(
        [BOX, BOX], tmp_path, scale=1.0, settings=_settings(), rebuild=_Builder(results=results)
    )

    assert first.key == leaf_key(BOX, {"w": 10.0, "n": 2}, {"w": "float", "n": "int"}, OWN)
    assert (second.key, "another toolchain" in (second.unkeyed or "")) == (None, True)


@pytest.mark.parametrize(
    ("code", "reason"),
    [
        ('params = {"holes": [1, 2]}\nresult = Box(1, 1, 1)\n', "not a number, string or bool"),
        ('params = {"w": 1.0}\nresult = Text("hi", 5)\n', "text"),
    ],
)
def test_a_step_the_key_library_refuses_is_rebuilt_unkeyed_with_the_reason(tmp_path, code, reason):
    (step,) = rebuild_steps([code], tmp_path, scale=1.0, settings=_settings(), rebuild=_Builder())

    assert step.key is None
    assert reason in step.unkeyed
    assert step.files


def test_every_bundled_item_would_import_under_the_step_cap():
    """An item the product ships, packed and handed to another installation, has
    to be one that installation will take."""
    steps = [
        len(json.loads(manifest.read_text())["steps"])
        for manifest in (Path(__file__).parents[1] / "catalog").glob("*/*/manifest.json")
    ]

    assert steps
    assert max(steps) <= rebuilding.MOST_STEPS


def _bundled_items() -> list[Path]:
    return [
        manifest.parent
        for manifest in (Path(__file__).parents[1] / "catalog").glob("*/*/manifest.json")
    ]


def test_every_bundled_step_s_code_is_under_the_code_cap():
    sizes = [
        (item / step["code"]).stat().st_size
        for item in _bundled_items()
        for step in json.loads((item / "manifest.json").read_text())["steps"]
    ]

    assert sizes
    assert max(sizes) <= rebuilding.MOST_CODE_BYTES


def test_every_bundled_item_s_code_is_under_the_package_code_cap():
    totals = [
        sum(
            (item / step["code"]).stat().st_size
            for step in json.loads((item / "manifest.json").read_text())["steps"]
        )
        for item in _bundled_items()
    ]

    assert totals
    assert max(totals) <= rebuilding.MOST_PACKAGE_CODE_BYTES


def test_every_bundled_item_s_files_are_within_what_an_import_keeps():
    """The files a bundled item was baked with stand in for what its rebuild writes."""
    baked = [
        [path for path in (item / "artifacts").rglob("*") if path.is_file()]
        for item in _bundled_items()
    ]

    assert baked
    assert max(len(files) for files in baked) <= rebuilding.MOST_KEPT_FILES
    assert max(sum(path.stat().st_size for path in files) for files in baked) <= (
        rebuilding.MOST_KEPT_BYTES
    )


def test_the_step_cap_is_the_one_decided():
    """A change to it is a decision about what an import may cost the worker."""
    assert rebuilding.MOST_STEPS == 32


def test_the_code_caps_are_the_ones_decided():
    """A step's cap bounds what checking or building its code holds, and the
    package's how much of that an import does: a change to either is a decision
    about what an import may cost this process."""
    assert rebuilding.MOST_CODE_BYTES == 512 * 1024
    assert rebuilding.MOST_PACKAGE_CODE_BYTES == 2 * 1024 * 1024


def test_the_steps_files_are_held_to_the_ceiling_the_caller_names(tmp_path):
    # A kit's opened step has a ceiling of its own: named, it is the one that holds.
    with pytest.raises(RebuildRefused) as refused:
        rebuild_steps(
            ["result = 1\n"],
            tmp_path / "held",
            scale=1.0,
            settings=Settings(),
            rebuild=_Builder(),
            most_kept=0,
        )

    assert refused.value.too_large
    assert "keeps at most 2000 files of 0 bytes" in str(refused.value)
    # Named none, a step is held to what a package may bring, as it always was.
    kept = rebuild_steps(
        ["result = 1\n"], tmp_path / "plain", scale=1.0, settings=Settings(), rebuild=_Builder()
    )
    assert [step.index for step in kept] == [1]
