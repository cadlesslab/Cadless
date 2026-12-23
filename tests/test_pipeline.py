"""Repair-loop pipeline tests.

Unit tests inject a scripted fake generator. Execution-bearing tests are marked
build123d; the full live test is marked bedrock.
"""

import inspect
import os
import threading

import pytest

from cadless.config import Settings, settings
from cadless.pipeline import Pipeline, generate_cad
from cadless.printer_profile import AssemblySpec, BuildVolume
from cadless.vlm_critique import Critique

pytestmark = pytest.mark.usefixtures("a_generous_build_clock")

GOOD = "from build123d import *\nresult = Box(10, 10, 10)\n"
GOOD_PARAMS = (
    "from build123d import *\n"
    'params = {"size": 10}\n'
    'result = Box(params["size"], params["size"], params["size"])\n'
)
BANNED = "import os\nfrom build123d import *\nresult = Box(1, 1, 1)\n"
RUNTIME_FAIL = "from build123d import *\nresult = Box(1,1,1) - Box(1,1,1)\n"  # empty solid


class FakeGen:
    """Scripted generator: generate() returns outputs[0]; each repair() pops next."""

    def __init__(self, outputs):
        self._outputs = list(outputs)
        self.repairs = 0
        self.reading = None  # what the model "read" off the picture, when a test wants one

    def generate(
        self,
        intent,
        grounding=None,
        temperature=None,
        on_token=None,
        images=(),
        on_reading=None,
        assembly=None,
    ):
        self.last_assembly = assembly
        self.last_grounding = grounding
        self.last_temperature = temperature
        self.last_images = list(images)
        if on_reading is not None and self.reading is not None:
            on_reading(self.reading)
        out = self._outputs[0]
        if on_token is not None:  # simulate streaming: emit the code in two chunks
            mid = len(out) // 2
            for piece in (out[:mid], out[mid:]):
                if piece:
                    on_token(piece)
        return out

    def refine(self, intent, prior_code, images=(), on_reading=None, assembly=None):
        self.refine_calls = getattr(self, "refine_calls", 0) + 1
        self.last_refine = (intent, prior_code)
        self.last_images = list(images)
        if on_reading is not None and self.reading is not None:
            on_reading(self.reading)
        return self._outputs[0]

    def repair(self, intent, code, error, context=None, images=(), assembly=None, may_resplit=True):
        self.repairs += 1
        self.last_repair_context = context
        self.last_repair_error = error
        self.last_repair_images = list(images)
        self.last_repair_assembly = assembly
        return self._outputs[self.repairs]


def test_exhausted_on_persistent_validation_failure():
    # All outputs fail validation -> no execution needed (no build123d).
    gen = FakeGen([BANNED, BANNED, BANNED])
    result = Pipeline(generator=gen, config=Settings(repair_max_attempts=3)).run("x")
    assert not result.ok
    assert result.attempt_count == 3
    assert all(a.stage == "validate" for a in result.attempts)
    assert "validation" in result.error


def test_a_repair_site_cannot_inherit_an_answer_it_never_gave():
    """``_repair``'s ``may_resplit`` has no default, and that absence is what the
    call sites rely on instead of a test each.

    Most pass the turn's answer and one overrides it, and the failure that would
    actually recur is a *new* site added later and framed by whichever value the
    default happened to hold. Giving the parameter a default is a silent no-op
    today -- every existing site passes it explicitly -- so nothing else in the
    suite goes red on it, and the reasoning that makes a per-site test unnecessary
    would be gone with nothing to say so.

    Introspection rather than behaviour because there is no behaviour to observe:
    a default that is never reached changes no prompt.
    """
    default = inspect.signature(Pipeline._repair).parameters["may_resplit"].default

    assert default is inspect.Parameter.empty


def test_a_repair_round_carries_the_assembly_spec():
    """Validation failing on attempt 1 is the ordinary case, not a rare one, so a
    repair that lost the spec would quietly drop the bed and the clearance from
    most assembly turns -- on exactly the request least likely to land first
    time."""
    spec = AssemblySpec(
        volume=BuildVolume(width=210.0, depth=200.0, height=195.0), clearance_mm=0.2
    )
    gen = FakeGen([BANNED, BANNED])

    Pipeline(generator=gen, config=Settings(repair_max_attempts=2)).run("x", assembly=spec)

    assert gen.repairs == 1
    assert gen.last_repair_assembly == spec


@pytest.mark.build123d
def test_an_execution_failure_also_repairs_with_the_assembly_spec():
    """The other branch, and in production the commoner one. The test above drives
    banned code, so it only ever reaches the repair that follows a *validation*
    failure; this code validates and then fails in the worker, which is the site
    a turn actually lands on when geometry goes wrong."""
    spec = AssemblySpec(
        volume=BuildVolume(width=210.0, depth=200.0, height=195.0), clearance_mm=0.2
    )
    gen = FakeGen([RUNTIME_FAIL, RUNTIME_FAIL])

    Pipeline(generator=gen, config=Settings(repair_max_attempts=2)).run("x", assembly=spec)

    assert gen.repairs == 1
    assert gen.last_repair_assembly == spec


def test_an_ordinary_turn_repairs_with_no_spec():
    gen = FakeGen([BANNED, BANNED])

    Pipeline(generator=gen, config=Settings(repair_max_attempts=2)).run("x")

    assert gen.last_repair_assembly is None


def test_repair_count_respects_budget():
    gen = FakeGen([BANNED, BANNED])
    Pipeline(generator=gen, config=Settings(repair_max_attempts=2)).run("x")
    assert gen.repairs == 1  # 2 tries total => exactly 1 repair


def test_a_stopped_run_makes_no_repair_call():
    gen = FakeGen([BANNED, GOOD])
    result = Pipeline(
        generator=gen, config=Settings(repair_max_attempts=3), should_stop=lambda: True
    ).run("x")
    assert not result.ok
    assert gen.repairs == 0
    assert result.attempt_count == 1
    assert result.error.startswith("stopped before repairing it: validation")


@pytest.mark.build123d
def test_a_stop_at_a_repair_that_does_not_check_its_result_ends_the_run(tmp_path):
    """The review's repair site goes straight on to the next attempt with what it got
    back. A stop that arrives while the review runs must end the run there."""
    stop = threading.Event()

    class StopsWhileReviewing:
        def critique(self, intent, mesh_path):
            stop.set()
            return Critique(False, "wrong size")

    gen = FakeGen([GOOD, GOOD, GOOD])
    result = Pipeline(
        generator=gen,
        config=Settings(vlm_critique_enabled=True, repair_max_attempts=3),
        critic=StopsWhileReviewing(),
        should_stop=stop.is_set,
    ).run("a cube", export_dir=str(tmp_path))
    assert not result.ok
    assert gen.repairs == 0
    assert result.error.startswith("stopped before repairing it: critique: wrong size")


@pytest.mark.build123d
def test_a_stopped_run_asks_for_no_render_review(tmp_path):
    reviewed = []

    class Recording:
        def critique(self, intent, mesh_path):
            reviewed.append(mesh_path)
            return Critique(True, "fine")

    result = Pipeline(
        generator=FakeGen([GOOD]),
        config=Settings(vlm_critique_enabled=True),
        critic=Recording(),
        should_stop=lambda: True,
    ).run("a cube", export_dir=str(tmp_path))
    assert result.ok
    assert reviewed == []


@pytest.mark.build123d
def test_success_first_try(tmp_path):
    gen = FakeGen([GOOD])
    result = Pipeline(generator=gen).run("a 10mm cube", export_dir=str(tmp_path))
    assert result.ok, result.error
    assert result.attempt_count == 1
    assert result.volume == pytest.approx(1000, rel=1e-3)
    assert os.path.getsize(result.step_path) > 0
    assert os.path.getsize(result.glb_path) > 0
    # all registered formats are produced by the worker
    assert os.path.getsize(result.stl_path) > 0
    assert os.path.getsize(result.obj_path) > 0


@pytest.mark.build123d
def test_validation_failure_then_repair_succeeds():
    gen = FakeGen([BANNED, GOOD])
    result = Pipeline(generator=gen, config=Settings(repair_max_attempts=3)).run("x")
    assert result.ok, result.error
    assert result.attempt_count == 2
    assert result.attempts[0].stage == "validate" and result.attempts[0].error
    assert result.attempts[1].stage == "execute" and result.attempts[1].error is None


@pytest.mark.build123d
def test_execution_failure_then_repair_succeeds():
    gen = FakeGen([RUNTIME_FAIL, GOOD])
    result = Pipeline(generator=gen, config=Settings(repair_max_attempts=3)).run("x")
    assert result.ok, result.error
    assert result.attempts[0].stage == "execute" and result.attempts[0].error


def test_refine_mode_calls_refine_not_generate():
    gen = FakeGen([BANNED])  # fails validation -> no execution needed
    result = Pipeline(generator=gen, config=Settings(repair_max_attempts=1)).run(
        "make it bigger", prior_code="from build123d import *\nresult = Box(5,5,5)"
    )
    assert not result.ok
    assert getattr(gen, "refine_calls", 0) == 1
    assert gen.last_refine == ("make it bigger", "from build123d import *\nresult = Box(5,5,5)")


def test_run_threads_grounding_into_fresh_generation():
    """Pipeline.run forwards grounding to the fresh-generation branch.

    The grounding block must reach CodeGenerator.generate (and thus the provider
    prompt) so dynamic RAG is actually live, not just a dormant seam.
    """
    gen = FakeGen([BANNED])  # fails validation -> no execution needed
    Pipeline(generator=gen, config=Settings(repair_max_attempts=1)).run(
        "a bracket", grounding="SOME GROUNDING"
    )
    assert gen.last_grounding == "SOME GROUNDING"


def _one_image():
    from cadless.llm.types import ContentBlock

    return ContentBlock.of_image(data="aGVsbG8=", media_type="image/png")


def test_run_threads_images_into_fresh_generation():
    gen = FakeGen([BANNED])  # fails validation -> no execution needed
    images = [_one_image()]
    Pipeline(generator=gen, config=Settings(repair_max_attempts=1)).run("a bracket", images=images)
    assert gen.last_images == images


def test_run_threads_images_into_the_refine_branch():
    gen = FakeGen([BANNED])
    images = [_one_image()]
    Pipeline(generator=gen, config=Settings(repair_max_attempts=1)).run(
        "make it taller", prior_code="result = Box(1,1,1)", images=images
    )
    assert gen.last_images == images


def test_a_repair_round_still_has_the_picture():
    # The first output fails validation, so the pipeline asks for a repair. That
    # round is fixing the shape, which is the thing the picture describes.
    gen = FakeGen([BANNED, BANNED])
    images = [_one_image()]
    Pipeline(generator=gen, config=Settings(repair_max_attempts=2)).run("a bracket", images=images)
    assert gen.repairs >= 1
    assert gen.last_repair_images == images


def test_every_forge_candidate_carries_the_picture():
    gen = FakeGen([BANNED])
    images = [_one_image()]
    Pipeline(generator=gen, config=Settings(repair_max_attempts=1)).run_candidates(
        "a bracket", n=3, images=images
    )
    assert gen.last_images == images


def test_grounding_reaches_provider_prompt():
    """end-to-end through the real CodeGenerator -> provider prompt.

    Asserts the grounding text appears in the user message the provider sees, via
    a fake provider spy on stream_turn().
    """
    from cadless.llm.providers import StreamChunk
    from cadless.llm.types import StreamEvent
    from cadless.prompts import CodeGenerator

    class SpyProvider:
        def __init__(self):
            self.last_user = None

        def stream_turn(self, *, model, system, messages, tools, params):
            self.last_user = "".join(b.text or "" for b in messages[-1].content if b.text)
            yield StreamChunk(StreamEvent.TEXT_DELTA, {"text": f"```python\n{BANNED}```"})

    spy = SpyProvider()
    gen = CodeGenerator(provider=spy, model="fake-model")
    Pipeline(generator=gen, config=Settings(repair_max_attempts=1)).run(
        "a bracket", grounding="SOME GROUNDING"
    )
    assert "SOME GROUNDING" in spy.last_user


def test_a_cut_off_script_fails_validation_as_cut_off_and_the_repair_is_told():
    # The syntax error a cut script produces is a symptom; the repair is asked
    # to fix the cause, which is the length.
    from cadless.prompts import CutOffScript

    cut = CutOffScript("from build123d import *\nresult = Box(", limit=2000)
    gen = FakeGen([cut, BANNED])
    result = Pipeline(generator=gen, config=Settings(repair_max_attempts=2)).run("a bookshelf")

    first = result.attempts[0]
    assert first.stage == "validate"
    assert "cut off" in first.error and "2000" in first.error
    assert "syntax error" not in first.error
    assert gen.last_repair_error == first.error


def test_a_params_block_a_version_cannot_record_fails_validation_and_the_repair_is_told():
    """Built, it would be a version whose record cannot be written, which ended
    the turn; refused here, the repair is told which entry and why."""
    unrecordable = "from build123d import *\nparams = {'holes': {1, 2}}\nresult = Box(1, 1, 1)\n"
    gen = FakeGen([unrecordable, BANNED])
    result = Pipeline(generator=gen, config=Settings(repair_max_attempts=2)).run("a plate")

    first = result.attempts[0]
    assert first.stage == "validate"
    assert "`params` entry 'holes' holds a set" in first.error
    assert gen.last_repair_error == first.error


def test_a_script_the_parser_cannot_read_is_refused_not_raised():
    """The gate refuses it; what is asked beside the gate must not raise on it."""
    gen = FakeGen(["x = " + "-" * 6_000 + "1\n"])
    result = Pipeline(generator=gen, config=Settings(repair_max_attempts=1)).run("a plate")

    assert result.attempts[0].stage == "validate" and "too large" in result.attempts[0].error


def test_a_set_outside_the_params_block_is_not_refused_for_it():
    kept = "import os\nkept = {1, 2}\nparams = {'holes': [1, 2]}\nresult = 1\n"
    gen = FakeGen([kept])
    result = Pipeline(generator=gen, config=Settings(repair_max_attempts=1)).run("a plate")

    first = result.attempts[0]
    assert first.stage == "validate" and "os" in first.error
    assert "a set" not in first.error


def test_an_edit_whose_blocks_did_not_apply_fails_and_is_never_returned():
    # The failed patch is the unchanged prior script; passed as though edited,
    # it would build, succeed and be stored as the edit the user asked for.
    from cadless.prompts import PatchFailed

    prior = "from build123d import *\nresult = Box(5, 5, 5)\n"
    failed = PatchFailed(prior, reason="the reply's blocks could not be applied: block 1")
    gen = FakeGen([failed, BANNED])
    result = Pipeline(generator=gen, config=Settings(repair_max_attempts=2)).run(
        "make it 20mm", prior_code=prior
    )

    first = result.attempts[0]
    assert first.stage == "validate"
    assert "could not be applied" in first.error
    assert first.code == prior
    assert gen.last_repair_error == first.error


def test_run_without_grounding_is_unchanged():
    """default grounding=None keeps the legacy no-retrieval prompt."""
    gen = FakeGen([BANNED])
    Pipeline(generator=gen, config=Settings(repair_max_attempts=1)).run("a bracket")
    assert gen.last_grounding is None


@pytest.mark.build123d
def test_refine_success_produces_geometry(tmp_path):
    refined = (
        "from build123d import *\n"
        'params = {"size": 20}\n'
        'result = Box(params["size"], params["size"], params["size"])\n'
    )
    gen = FakeGen([refined])
    result = Pipeline(generator=gen).run(
        "make it 20mm",
        export_dir=str(tmp_path),
        prior_code="from build123d import *\nresult = Box(5,5,5)",
    )
    assert result.ok, result.error
    assert result.volume == pytest.approx(8000, rel=1e-3)
    assert result.parameters == {"size": 20}


@pytest.mark.build123d
def test_success_captures_parameters(tmp_path):
    gen = FakeGen([GOOD_PARAMS])
    result = Pipeline(generator=gen).run("a 10mm cube", export_dir=str(tmp_path))
    assert result.ok, result.error
    assert result.parameters == {"size": 10}


@pytest.mark.build123d
def test_success_without_params_block_yields_empty_dict(tmp_path):
    gen = FakeGen([GOOD])  # no params block
    result = Pipeline(generator=gen).run("a 10mm cube", export_dir=str(tmp_path))
    assert result.ok, result.error
    assert result.parameters == {}


def test_execution_failure_threads_repair_context(monkeypatch):
    """On execution failure the worker's RepairContext reaches generator.repair()."""
    from cadless import pipeline as pipeline_mod
    from cadless.worker import ExecResult, RepairContext

    ctx = RepairContext(
        error_type="StdFail_NotDone",
        message="BRep_API: command not done",
        offending_line="result = Cylinder(5, 10)",
        last_traceback="Traceback (most recent call last):\nStdFail_NotDone: ...",
    )

    def fake_run_code(
        code,
        *,
        export_dir=None,
        export_scale=1.0,
        check_assembly=False,
        assembly_turn=False,
        config=None,
    ):
        return ExecResult(ok=False, error="boom", repair_context=ctx)

    monkeypatch.setattr(pipeline_mod, "run_code", fake_run_code)
    gen = FakeGen([GOOD, GOOD])  # GOOD passes validation, fake exec always fails
    Pipeline(generator=gen, config=Settings(repair_max_attempts=2)).run("x")
    assert gen.repairs == 1
    assert gen.last_repair_context is ctx


def test_a_build_the_worker_could_not_take_is_never_repaired(monkeypatch):
    """A busy or unreachable worker is not the script's fault, so a repair would
    spend a model call rewriting code that never ran, and then queue again."""
    from cadless.worker import ExecResult

    busy = ExecResult(
        ok=False,
        unavailable=True,
        error="every build slot stayed busy for 30s, so this build never started",
    )
    gen = _pipeline_with_exec(monkeypatch, busy, [GOOD, GOOD, GOOD])

    result = Pipeline(generator=gen, config=Settings(repair_max_attempts=3)).run("x")

    assert not result.ok
    assert gen.repairs == 0
    assert result.attempt_count == 1
    assert result.last_stage == "unavailable"
    assert result.error.startswith("no result came back from the build service")


def _exec_ok(**kw):
    """Build a successful ExecResult with sane geometry defaults for assertions."""
    from cadless.worker import ExecResult

    base = dict(
        ok=True,
        volume=1000.0,
        bbox=(10.0, 10.0, 10.0),
        part_count=1,
        manifold=True,
        min_wall_thickness=2.0,
        step_path="s",
        glb_path="g",
        stl_path="t",
        obj_path="o",
    )
    base.update(kw)
    return ExecResult(**base)


def _pipeline_with_exec(monkeypatch, exec_result, outputs):
    from cadless import pipeline as pipeline_mod

    monkeypatch.setattr(
        pipeline_mod,
        "run_code",
        lambda code, *, export_dir=None, export_scale=1.0, check_assembly=False, assembly_turn=False, config=None: (
            exec_result
        ),
    )
    gen = FakeGen(outputs)
    return gen


def test_a_generation_carries_the_toolchain_its_build_ran_on(monkeypatch):
    from cadless.worker import ExecResult

    built = ExecResult(ok=True, volume=1.0, bbox=(1, 1, 1), toolchain="the worker's toolchain")
    gen = _pipeline_with_exec(monkeypatch, built, [GOOD])

    result = Pipeline(generator=gen).run("x")

    assert result.ok, result.error
    assert result.toolchain == "the worker's toolchain"


def test_run_forwards_export_scale_to_worker(monkeypatch):
    """Pipeline.run passes export_scale through to run_code (issue #30)."""
    from cadless import pipeline as pipeline_mod

    seen = {}

    def fake_run_code(
        code,
        *,
        export_dir=None,
        export_scale=1.0,
        check_assembly=False,
        assembly_turn=False,
        config=None,
    ):
        seen["export_scale"] = export_scale
        return _exec_ok()

    monkeypatch.setattr(pipeline_mod, "run_code", fake_run_code)
    result = Pipeline(generator=FakeGen([GOOD])).run("x", export_scale=1000.0)
    assert result.ok
    assert seen["export_scale"] == 1000.0
    # default stays the identity scale (legacy callers unchanged)
    Pipeline(generator=FakeGen([GOOD])).run("x")
    assert seen["export_scale"] == 1.0


def test_generate_cad_forwards_export_scale(monkeypatch):
    """The convenience entry point threads export_scale into Pipeline.run (#30)."""
    from cadless import pipeline as pipeline_mod

    seen = {}

    class FakePipeline:
        def run(
            self,
            intent,
            export_dir=None,
            on_progress=None,
            prior_code=None,
            assertions=None,
            export_scale=1.0,
            images=(),
            on_reading=None,
        ):
            seen["export_scale"] = export_scale
            return "res"

    monkeypatch.setattr(pipeline_mod, "Pipeline", lambda: FakePipeline())
    assert generate_cad("x", export_scale=1000.0) == "res"
    assert seen["export_scale"] == 1000.0


def test_passing_assertion_produces_no_repair_signal(monkeypatch):
    from cadless.assertions import GeometryAssertions

    gen = _pipeline_with_exec(monkeypatch, _exec_ok(bbox=(10.0, 10.0, 10.0)), [GOOD, GOOD])
    result = Pipeline(generator=gen, config=Settings(repair_max_attempts=3)).run(
        "x", assertions=GeometryAssertions(bbox=(10.0, 10.0, 10.0), bbox_tolerance=0.5)
    )
    assert result.ok
    assert gen.repairs == 0  # no repair signal raised
    assert result.attempt_count == 1


def test_failing_assertion_adds_repair_signal_not_hard_stop(monkeypatch):
    from cadless.assertions import GeometryAssertions

    # First build violates bbox; the (forced) repair yields a second GOOD build
    # that satisfies it -> the run still succeeds (no hard stop).
    results = iter([_exec_ok(bbox=(20.0, 10.0, 10.0)), _exec_ok(bbox=(10.0, 10.0, 10.0))])
    from cadless import pipeline as pipeline_mod

    monkeypatch.setattr(
        pipeline_mod,
        "run_code",
        lambda code, *, export_dir=None, export_scale=1.0, check_assembly=False, assembly_turn=False, config=None: (
            next(results)
        ),
    )
    gen = FakeGen([GOOD, GOOD])
    result = Pipeline(generator=gen, config=Settings(repair_max_attempts=3)).run(
        "x", assertions=GeometryAssertions(bbox=(10.0, 10.0, 10.0), bbox_tolerance=0.5)
    )
    assert result.ok  # not a hard stop
    assert gen.repairs == 1  # the failed assertion produced a repair signal
    # the repair prompt carried the assertion failure
    assert "bounding box" in str(gen.last_repair_error).lower()


def test_failing_assertion_at_budget_end_does_not_hard_stop(monkeypatch):
    """A failed assertion on the last attempt returns the build, never raises."""
    from cadless.assertions import GeometryAssertions

    gen = _pipeline_with_exec(monkeypatch, _exec_ok(part_count=5), [GOOD])
    result = Pipeline(generator=gen, config=Settings(repair_max_attempts=1)).run(
        "x", assertions=GeometryAssertions(expected_part_count=1)
    )
    # budget exhausted, but the build itself was valid -> returned, not a failure.
    assert result.ok
    assert gen.repairs == 0


def test_a_successful_run_carries_the_build_s_part_names(monkeypatch):
    parts = [{"index": 0, "name": "wheel", "path": [], "color": None}]
    gen = _pipeline_with_exec(monkeypatch, _exec_ok(parts=parts), [GOOD])

    result = Pipeline(generator=gen).run("x")

    assert result.ok
    assert result.parts == parts


def test_a_successful_run_carries_the_whole_assembly_paths(monkeypatch):
    exec_result = _exec_ok(
        assembly_glb_path="/d/assembly.glb", assembly_step_path="/d/assembly.step"
    )
    gen = _pipeline_with_exec(monkeypatch, exec_result, [GOOD])

    result = Pipeline(generator=gen).run("x")

    assert (result.assembly_glb_path, result.assembly_step_path) == (
        "/d/assembly.glb",
        "/d/assembly.step",
    )


def test_missing_assertions_never_blocks(monkeypatch):
    gen = _pipeline_with_exec(monkeypatch, _exec_ok(), [GOOD])
    result = Pipeline(generator=gen).run("x")  # no assertions arg
    assert result.ok
    assert gen.repairs == 0


@pytest.mark.build123d
def test_assertion_drives_repair_on_real_build(tmp_path):
    """End-to-end (real OCCT): a bbox assertion the first build fails, the repair
    fixes -> the run succeeds via the assertion repair signal."""
    from cadless.assertions import GeometryAssertions

    small = "from build123d import *\nresult = Box(10, 10, 10)\n"
    big = "from build123d import *\nresult = Box(20, 20, 20)\n"
    gen = FakeGen([small, big])
    result = Pipeline(generator=gen, config=Settings(repair_max_attempts=3)).run(
        "a 20mm cube",
        export_dir=str(tmp_path),
        assertions=GeometryAssertions(bbox=(20.0, 20.0, 20.0), bbox_tolerance=0.5),
    )
    assert result.ok, result.error
    assert gen.repairs == 1
    assert result.bbox == pytest.approx((20, 20, 20), rel=1e-3)


@pytest.mark.bedrock
def test_live_end_to_end(tmp_path):
    os.environ.setdefault("AWS_REGION", "us-east-1")
    result = generate_cad(
        "A rectangular plate 50x30x5 mm with a 10 mm hole through the centre.",
        export_dir=str(tmp_path),
    )
    assert result.ok, result.error
    assert result.volume and result.volume > 0
    assert os.path.getsize(result.step_path) > 0
    assert os.path.getsize(result.glb_path) > 0


def test_pipeline_snapshots_config_at_construction():
    """A pipeline answers to the settings it was built with, not to later edits.

    The settings layer applies a change by mutating the shared singleton in
    place, so a pipeline holding that object would pick up an edit part-way
    through a turn. That leaves the turn attributable to no single
    configuration, which is exactly what an A/B of a quality knob needs it to
    be. `build_pipeline()` runs per request, so each request still sees the
    current values.
    """
    before = settings.repair_max_attempts
    pipeline = Pipeline(generator=FakeGen([GOOD]))
    try:
        settings.repair_max_attempts = before + 5
        assert pipeline._cfg.repair_max_attempts == before
    finally:
        settings.repair_max_attempts = before


def test_explicit_config_is_also_snapshotted():
    """An injected Settings is copied too — the caller keeps their own object."""
    cfg = Settings(repair_max_attempts=2)
    pipeline = Pipeline(generator=FakeGen([GOOD]), config=cfg)

    cfg.repair_max_attempts = 7

    assert pipeline._cfg.repair_max_attempts == 2
