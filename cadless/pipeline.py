"""The generate -> validate -> execute -> repair loop.

Ties the pieces together: a CodeGenerator (/3276) produces build123d code,
the static validator gates it, the execution worker runs it
and exports artifacts (/3280). On any failure the error is fed back to the
model for a bounded number of repair attempts (``repair_max_attempts``, total
tries including the first generation).

Progress events
--------------------------
``run`` calls ``on_progress(event)`` as it works. Three event shapes are emitted
here; the API layer adds ``done``/``error`` when the version is persisted:

  {"event": "start",  "intent": str, "max_tries": int, "mode": "generate"|"refine"}
      once, before any work.
  {"event": "stage",  "phase": str, "status": "begin"|"ok"|"error",
                      "attempt": int, "error"?: str}
      the granular lifecycle. ``phase`` is one of ``STAGE_PHASES``:
      interpret -> generate|refine ->
      (validate -> build -> mesh [-> critique] [-> assembly] [-> assert]
       [-> guide])*
      with ``repair`` between failed attempts. ``attempt`` is the 1-based try
      (0 for the pre-loop interpret/generate phases). Meshing happens inside the
      worker alongside ``build``; ``mesh`` is reported ``ok`` once artifacts exist.
  {"event": "attempt", "n": int, "stage": str, "ok": bool, "error": str|None}
      one per attempt — retained for the existing UI consumer (do not remove).

Consumers must ignore unknown event types and fields for forward compatibility.
"""

from __future__ import annotations

import base64
import contextlib
import fnmatch
import json
import logging
import os
import tempfile
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path

from cadless import binary_stl
from cadless.artifact_kinds import placements
from cadless.assembly_check import (
    ASSEMBLY_CHECKS,
    PARTS_CHECKS,
    SIZE_CHECK,
    AssemblyReport,
    CheckRequest,
    evaluate_assembly,
    evaluate_lone_part,
    evaluate_requested_size,
    read_check_request,
)
from cadless.assembly_measure import MEASURED_PARTS_MOST
from cadless.assembly_motion import parse_motion
from cadless.assertions import (
    GeometryAssertions,
    GeometrySignature,
    evaluate_assertions,
)
from cadless.config import Settings, settings
from cadless.exporters import derive_each, exported_parts, solid_files
from cadless.llm.types import ContentBlock
from cadless.params import extract_params, unrecordable
from cadless.printer_profile import AssemblySpec, assembly_spec
from cadless.prompts import CodeGenerator, CutOffScript, PatchFailed
from cadless.server_paths import told, told_logged
from cadless.staging import StagingRefused, hold, write_file
from cadless.validation import ValidationResult, validate_code
from cadless.worker import ExecResult, run_code

logger = logging.getLogger(__name__)


def _part_names(parts, count: int) -> list[str | None] | None:
    """The ``count`` parts' names in part order, from a worker's part list.

    ``None`` where there is no list, or one that does not line up with the
    measured parts: the list crosses a process boundary, and a name read
    against the wrong part is worse than a number.
    """
    if not isinstance(parts, list) or len(parts) != count:
        return None
    if not all(isinstance(part, dict) and part.get("index") == i for i, part in enumerate(parts)):
        return None
    return [part.get("name") for part in parts]


# What a build that did not ask for an assembly is measured against. The parts
# checks it faces need no printer, so the defaults serve only to describe its
# joints, and nothing here reads a user's settings.
_UNASKED = assembly_spec()


def _judge_parts(
    res: ExecResult, assembly: AssemblySpec | None, attempt: int, export_scale: float = 1.0
) -> tuple[dict | None, AssemblyReport | None]:
    """The verdict on a build's parts, and the report it was read from.

    A build that asked for an assembly (``assembly`` given) is held to every check
    against its printer; any other build of several parts to the parts checks
    alone (see :mod:`cadless.assembly_check`). Where nothing was measured, a build
    that asked gets a verdict saying so and no report, and any other gets
    ``(None, None)`` -- except a build that asked and came back as one solid too
    big for the bed, which gets a refusal and its report: the model giving up on
    the split is the one answer the per-part checks never see, and the bed is the
    one thing a lone part can still be held to.

    A build that asked and whose spec carries the size the request gave is held
    to that size as well, whichever of those it is: the worker's whole box
    measures any build, and one it could not read is unchecked rather than
    passed, while a model shrunk until it fits passes everything else. Its
    finding leads the report, as the one every other depends on.

    ``export_scale`` is the authoring-units-to-millimetre factor the worker's
    ``bbox`` was measured without; the part boxes are already in millimetres.

    The verdict is the dict :attr:`GenerationResult.assembly` documents.
    """
    size = (
        evaluate_requested_size(res.bbox, assembly, export_scale=export_scale)
        if assembly is not None and assembly.requested_mm is not None
        else None
    )
    if res.assembly is None:
        if assembly is None:
            return None, None
        lone_part = res.bbox is not None and res.part_count == 1
        lone = (
            evaluate_lone_part(res.bbox, assembly, export_scale=export_scale)
            if lone_part
            else AssemblyReport()
        )
        _lead_with(lone, size)
        if not lone.ok:
            verdict = {
                "ok": False,
                "order": None,
                "attempt": attempt,
                "measured": True,
                "failures": list(lone.failures),
                "unchecked": list(lone.unchecked),
                "notes": list(lone.notes),
                "joints": None,
                "releases": [],
                "checks": [
                    check
                    for check, held in (("fit", lone_part), (SIZE_CHECK, size is not None))
                    if held
                ],
            }
            return verdict, lone
        # Asked, and nothing came back: one solid that fits the bed, which is not
        # an assembly and has nothing else to check; or a shape whose solids could
        # not be counted or split, whose box spans whatever was exported and so
        # says nothing about any one part. Recorded rather than
        # passed over silently, so a reader can tell this from a build that never
        # asked -- both of which otherwise leave the result carrying nothing at all.
        return {"ok": None, "order": None, "attempt": attempt, "measured": False}, None
    checks = ASSEMBLY_CHECKS if assembly is not None else PARTS_CHECKS
    report = evaluate_assembly(
        res.assembly,
        assembly or _UNASKED,
        checks=checks,
        names=_part_names(res.parts, len(res.assembly.part_bboxes)),
    )
    _lead_with(report, size)
    if size is not None:
        checks = checks | {SIZE_CHECK}
    verdict = {
        "ok": report.ok,
        "order": report.order,
        "attempt": attempt,
        "measured": True,
        "failures": list(report.failures),
        "unchecked": list(report.unchecked),
        # What the check saw and held against nothing: for a reader, and no part
        # of ``ok`` or of what a repair is sent after.
        "notes": list(report.notes),
        "joints": report.joints,
        # Off the measurements rather than the verdict: which way a part came out
        # is something measured, not something ruled, and the report carries
        # rulings.
        "releases": list(res.assembly.releases),
        "checks": sorted(checks),
    }
    return verdict, report


def _lead_with(report: AssemblyReport, size: AssemblyReport | None) -> None:
    """Put the requested-size finding ahead of the rest of ``report``'s."""
    if size is not None:
        report.failures[:0] = size.failures
        report.unchecked[:0] = size.unchecked


# Lifecycle phases emitted as {"event": "stage", "phase": ..., "status": ...}.
STAGE_PHASES = (
    "interpret",
    "generate",
    "refine",
    "validate",
    "build",
    "mesh",
    "critique",
    "assembly",
    "assert",
    "guide",
    "repair",
)


@dataclass
class Attempt:
    n: int
    code: str
    stage: str  # "validate" | "execute" | "unavailable" | "critique" | "assembly" | "assert"
    error: str | None  # None == this attempt succeeded


@dataclass
class GenerationResult:
    ok: bool
    intent: str
    code: str | None = None
    error: str | None = None
    volume: float | None = None
    bbox: tuple[float, float, float] | None = None
    step_path: str | None = None
    glb_path: str | None = None
    stl_path: str | None = None
    obj_path: str | None = None
    parameters: dict = field(default_factory=dict)
    attempts: list[Attempt] = field(default_factory=list)
    #: The toolchain the build this result carries ran on, as the worker's reply
    #: names it, which the store checks the solid's key against; ``None`` where
    #: none was named.
    toolchain: str | None = None
    #: The render review of the build this result carries, as
    #: ``{"matches": bool, "attempt": int}``, or ``None`` where that build was
    #: not reviewed — a verdict never outlives the attempt it was taken for.
    #: Deliberately carries no text. The orchestrator needs to know the reviewer
    #: disagreed — otherwise it announces a finished part beside a verdict saying
    #: it is wrong — but the reviewer's own words are a vision model's free prose
    #: written from a prompt holding the user's, and handing that to the
    #: orchestrator as fact is the thing the transcript already refuses to do.
    critique: dict | None = None
    #: The assembly check of the build this result carries, or ``None`` where
    #: there was nothing to check: a build of one part on a turn that did not ask
    #: for an assembly. ``{"ok", "order", "attempt", "measured"}``, plus
    #: ``failures``, ``unchecked``, ``notes`` (what was seen and held against
    #: nothing), ``joints``, ``releases`` and ``checks`` (which of them the build
    #: was held to) once something was measured.
    #:
    #: ``joints`` is one sorted neighbour list per part, and ``releases`` one unit
    #: heading per part -- the way the order search took that part out -- with an
    #: empty entry for the part left standing, which nothing had to be freed from.
    #: Both are indexed like ``order``. Every value here is JSON-safe on purpose:
    #: this dict is serialised onward whole, and a shape ``json.dumps`` retypes
    #: silently would arrive on the far side as something else.
    #:
    #: ``measured`` is false when the turn asked but nothing came back — the model
    #: produced a single solid that fits the bed, or the worker could not split the
    #: shape; a single solid too big for the bed, or any build whose whole box is
    #: not the size the request gave, is measured and refused. ``ok`` is
    #: then ``None`` rather than ``True``: not checked is not the same as passed,
    #: and without this the result is indistinguishable from a turn that never
    #: asked.
    #:
    #: ``order`` is the sequence the parts go together in, **indexed from zero to
    #: match the exported ``model_p{i}`` files** rather than ``failures``, which
    #: call a part by its build's name or count from one, because a person reads
    #: them. Whichever the assembly guide shows, it converts here rather than
    #: assuming.
    #:
    #: Unlike :attr:`critique` this may carry its findings' text: those are this
    #: engine's own sentences about geometry it measured, not a vision model's
    #: prose written from a prompt holding the user's.
    assembly: dict | None = None
    #: How the parts go together, as a reader is shown it: ``{"parts", "steps",
    #: "frames"}``, or ``None`` where there was no assembly to describe. Written
    #: only once the split has been accepted -- a guide to a build about to be
    #: refused describes an assembly nobody receives.
    #:
    #: ``frames`` counts the drawings stored beside the parts, which a reader
    #: addresses by index. Zero is ordinary rather than a failure: a build whose
    #: headings were never measured gets its written steps and no pictures.
    guide: dict | None = None
    #: The build's parts as its tree names them, one ``{"index", "name", "path",
    #: "color"}`` per part in part order -- the worker result's ``parts``, carried
    #: through for the build this result returns.
    parts: list[dict] | None = None
    #: The whole build as one GLB and one STEP: the worker result's, carried through.
    assembly_glb_path: str | None = None
    assembly_step_path: str | None = None

    @property
    def attempt_count(self) -> int:
        return len(self.attempts)

    @property
    def last_stage(self) -> str | None:
        """The repair stage of the final attempt (e.g. ``validate``/``execute``).

        This is where the loop last acted — the failing stage on a failed run, or
        ``execute`` on a successful one. Surfaced so the orchestrator can detect a
        repeated 'Nth failure at the same stage' cycle. ``None`` when no
        attempt ran.
        """
        return self.attempts[-1].stage if self.attempts else None


#: The stage of an attempt that got no result back from the build service, for a
#: reason that is not the script's. Not a stage a repair can get past, so whoever
#: reads it stops.
UNAVAILABLE_STAGE = "unavailable"


def _gated(code: str) -> ValidationResult:
    """The gate's verdict on ``code``, refusing as well a ``params`` block a version
    could not record or give back, so the repair is told why rather than the
    build failing to be recorded, or being read back as something else, once it
    has run.

    Asked beside the gate rather than by it: the gate is the sandbox's first
    layer and is copied as it is where this package is not.
    """
    verdict = validate_code(code)
    unrecorded = unrecordable(extract_params(code))
    if unrecorded is None:
        return verdict
    return ValidationResult(ok=False, reasons=[*verdict.reasons, unrecorded])


class Pipeline:
    def __init__(
        self,
        generator: CodeGenerator | None = None,
        config: Settings | None = None,
        critic=None,
        guide_writer=None,
        should_stop: Callable[[], bool] | None = None,
    ):
        self._gen = generator or CodeGenerator()
        # Asked before every model call a run would make after its first draft: a
        # repair, the render review, the guide writer's names. Once it answers yes
        # the run makes none of them, and a run that needed a repair ends there,
        # failed. A build already running finishes; nothing here can cut one short.
        # Given here rather than to each run, so every run made with this pipeline
        # answers to it without each caller having to pass it on.
        self._should_stop = should_stop
        # Snapshot, not the live object. The settings layer applies a change by
        # mutating the shared singleton in place, so holding it would let an
        # edit land part-way through a turn and leave that turn attributable to
        # no single configuration — which is precisely what an A/B of a quality
        # knob needs it to be. `build_pipeline()` runs per request, so a request
        # still sees the current values; only a turn already under way is
        # insulated. `CodeGenerator` already pins its model the same way.
        self._cfg = (config or settings).model_copy()
        self._critic = critic  # optional VlmCritic
        # Optional GuideWriter. Without one the guide is still written, from the
        # order and the joints alone -- what a writer adds is names for the parts,
        # and the sentences are the engine's either way.
        self._guide_writer = guide_writer

    @property
    def config(self) -> Settings:
        """The snapshot this pipeline runs under.

        Exposed so everything else a turn touches can be handed the same
        configuration. Grounding retrieval in particular happens outside the
        pipeline (``backend/routers/chat.py``), and reading the live singleton
        there would put a turn's retrieval and its generation under two
        different settings — the split this snapshot exists to prevent.
        """
        return self._cfg

    def _stop_asked(self) -> bool:
        return self._should_stop is not None and self._should_stop()

    @property
    def critic(self):
        """The reviewer this pipeline would use, or ``None`` where it would not.

        Gated on the setting as well as on injection, because the forge judge's
        rung asks only whether it was given one. Handing it a reviewer this
        pipeline would not itself run would leave the setting off for one path
        and on for the other, and the one it was on for is the expensive one.
        """
        return self._critic if self._cfg.vlm_critique_enabled else None

    def run(
        self,
        intent: str,
        export_dir: str | None = None,
        on_progress=None,
        prior_code: str | None = None,
        assertions: GeometryAssertions | None = None,
        grounding: str | None = None,
        temperature: float | None = None,
        export_scale: float = 1.0,
        images: Sequence[ContentBlock] = (),
        on_reading: Callable[[str], None] | None = None,
        critique: bool = True,
        assembly: AssemblySpec | None = None,
    ) -> GenerationResult:
        """Generate (or, when ``prior_code`` is given, refine) then validate/execute.

        Refinement edits ``prior_code`` to satisfy the change request ``intent``;
        a fresh generation builds from ``intent`` alone. The validate -> execute ->
        repair loop is identical in both modes.

        ``grounding`` is the optional dynamic-RAG block of retrieved
        known-good examples. It is forwarded ONLY to the fresh-generation branch
        (``generate``); refinement is out of B4 scope and never sees it. Purely
        additive: ``None`` (the default) reproduces the legacy no-retrieval prompt.

        ``assertions`` are optional, deterministic post-conditions checked
        after a successful build. A failed assertion adds a repair signal through the
        same mechanism the VLM critique uses; it never hard-stops and a missing
        assertion never blocks. This is the "run the unit tests" gate for geometry.

        ``temperature`` overrides the provider default for the *fresh*
        generation call only; the best-of-N fan-out raises it for diversity.
        ``None`` (the default) keeps the legacy single-run temperature, so the
        normal path is unchanged. It is ignored on the refine path.

        ``images`` are the turn's reference pictures. Unlike ``grounding``, they
        reach BOTH branches and the repair rounds: a picture is what the request
        actually is, so an edit or a repair that lost it would be working from the
        half of the request least able to describe the shape. ``()`` (the default)
        leaves every call on the path it took before.

        ``export_scale`` (issue #30) is the authoring-units -> millimetre factor
        applied to exported artifacts only (never the volume/bbox geometry
        summary), matching how catalog goldens bake at the domain registry's
        scale. The default ``1.0`` keeps every legacy caller byte-identical.

        ``critique`` lets a caller opt this run out of the render review even
        where one is configured. It exists for the best-of-N fan-out, where the
        judge has a vision rung of its own and each candidate would otherwise
        pay separately for a signal that rung derives once.
        """
        attempts: list[Attempt] = []
        max_tries = max(1, self._cfg.repair_max_attempts)
        mode = "refine" if prior_code else "generate"
        # Which repair rounds of this turn may redesign the split. A fresh run
        # has no split to preserve, so every one of its repairs is entitled; an
        # edit acts on a model already cut, so its repairs are not -- they are
        # fixing what the edit produced, not answering how the thing comes apart.
        # Computed once here rather than at each repair site so they cannot drift
        # apart, and changed at exactly one: the assembly check, where the split
        # is what failed and a redesign is the answer. From there on it stays
        # granted, because every later repair in the run is repairing that
        # redesign -- a reply cut off at the output limit, a script that does not
        # run, a render the reviewer rejects -- and framed by the edit's rules,
        # which keep every seam where it is, it could only patch half a split.
        #
        # Truthiness rather than `is None`, to read `prior_code` the same way the
        # lines around it do. An empty string takes the fresh-generation branch
        # below, so under identity it would be handed a fresh design on the first
        # round and edit framing on every repair of it -- one turn arguing with
        # itself. No caller reaches it today; the point is that every reading of
        # `prior_code` in this loop agrees whoever does.
        may_resplit = not prior_code
        _emit(
            on_progress, {"event": "start", "intent": intent, "max_tries": max_tries, "mode": mode}
        )
        _emit_stage(on_progress, "interpret", "ok", 0)

        _emit_stage(on_progress, mode, "begin", 1)
        if prior_code:
            # Refine's deltas are not shown live, so it takes no token sink.
            code = self._gen.refine(
                intent, prior_code, images=images, on_reading=on_reading, assembly=assembly
            )
        else:
            # Fresh generation streams its tokens as a ``codegen`` progress event so
            # the chat layer can show the code being written live. The
            # token sink is wired ONLY when a progress listener is present, so the
            # forge fan-out (candidates run without on_progress) and offline callers
            # pass no ``on_token`` kwarg at all, and a generator that predates it is
            # called as it always was.
            on_token = _codegen_on_token(on_progress)
            extra = {"on_token": on_token} if on_token is not None else {}
            code = self._gen.generate(
                intent,
                grounding,
                temperature=temperature,
                images=images,
                on_reading=on_reading,
                assembly=assembly,
                **extra,
            )
        _emit_stage(on_progress, mode, "ok", 1)
        last_error = "no attempts ran"
        last_critique: dict | None = None
        last_assembly: dict | None = None
        stopped = False

        def repair(*args, **kwargs) -> str | None:
            """``_repair``, unless the run was asked to stop: then no repair, and the
            loop ends at its next turn, where it finds no code to build."""
            nonlocal stopped
            if self._stop_asked():
                stopped = True
                return None
            return self._repair(*args, **kwargs)

        for n in range(1, max_tries + 1):
            # The repair sites that ``continue`` rather than checking leave here.
            if code is None:
                break
            # Cleared here rather than beside the critique, so that every way an
            # attempt can end reaches it — a build that fails to execute never
            # gets as far as a review, and carrying the previous attempt's
            # verdict past it attaches a pass to a build that is not the one
            # being returned. The assembly verdict is cleared here for exactly
            # the same reason and must stay beside it.
            last_critique = None
            last_assembly = None
            _emit_stage(on_progress, "validate", "begin", n)
            # A script the provider cut off is judged on that, not on the
            # syntax error the cut left: a repair asked to fix the syntax
            # writes the same script again, and is cut again. An edit whose
            # blocks did not apply carries the unchanged script it was meant
            # to change, which would otherwise pass as though edited.
            if isinstance(code, CutOffScript | PatchFailed):
                verdict = ValidationResult(ok=False, reasons=[code.reason])
            else:
                verdict = _gated(code)
            if not verdict.ok:
                last_error = "validation: " + "; ".join(verdict.reasons)
                _emit_stage(on_progress, "validate", "error", n, last_error)
                self._record(attempts, on_progress, Attempt(n, code, "validate", last_error))
                code = repair(
                    on_progress,
                    intent,
                    code,
                    last_error,
                    n,
                    max_tries,
                    may_resplit=may_resplit,
                    images=images,
                    assembly=assembly,
                )
                if code is None:
                    break
                continue
            _emit_stage(on_progress, "validate", "ok", n)

            _emit_stage(on_progress, "build", "begin", n)
            # Always asked: the worker measures only a build of several parts,
            # so a one-part build pays nothing, and whether the turn asked for an
            # assembly decides how the measurement is judged, not whether it is
            # taken -- and which clock the build runs on.
            res = run_code(
                code,
                export_dir=export_dir,
                export_scale=export_scale,
                check_assembly=True,
                assembly_turn=assembly is not None,
                config=self._cfg,
            )
            if res.ok:
                # VLM critique: a valid solid may still be the wrong shape.
                #
                # Every attempt is reviewed, the last one included. Skipping the
                # last — which is what a `n < max_tries` gate does — leaves the
                # build actually delivered as the one build nobody looked at,
                # and makes "ran out of budget" indistinguishable from "was
                # never checked". On the last attempt there is no budget to
                # repair with, so the finding is reported and the part is
                # handed over with it attached.
                crit = (
                    self._try_critique(on_progress, intent, res, n)
                    if critique and self._should_critique(res) and not self._stop_asked()
                    else None
                )
                if crit is not None:
                    last_critique = {"matches": crit.matches, "attempt": n}
                    if not crit.matches:
                        last_error = "critique: " + crit.feedback
                        _emit_stage(on_progress, "critique", "error", n, last_error)
                        if n < max_tries:
                            self._record(
                                attempts, on_progress, Attempt(n, code, "critique", last_error)
                            )
                            code = repair(
                                on_progress,
                                intent,
                                code,
                                last_error,
                                n,
                                max_tries,
                                may_resplit=may_resplit,
                                forced=True,
                                images=images,
                                assembly=assembly,
                            )
                            continue
                    else:
                        _emit_stage(on_progress, "critique", "ok", n)
                # Do the parts actually go together? Once the model produced more
                # than one part -- a lone part against the build volume is
                # print_fit's question, except on a turn that asked for an
                # assembly, where a lone part is the split given up on and is
                # held to the bed here. A turn that asked is held to every check
                # against its printer; any other build to the parts checks alone
                # (see assembly_check).
                #
                # Runs on every attempt including the last, for the reason the
                # critique does: a `n < max_tries` gate leaves the build actually
                # delivered as the one nobody checked. On a turn that asked, it
                # then refuses that build rather than handing it over with the
                # finding attached -- a vision model disagreeing about a shape is
                # an opinion, whereas two parts occupying the same space is not,
                # and printing it wastes hours and material. On a turn that did
                # not ask, the last attempt is handed over with the verdict on
                # it: nobody asked for an assembly, and a model whose parts were
                # found wanting is still the model that was asked for.
                parts_verdict, fit = _judge_parts(res, assembly, n, export_scale)
                if parts_verdict is not None:
                    last_assembly = parts_verdict
                if fit is not None:
                    asked = assembly is not None
                    _emit_stage(on_progress, "assembly", "begin", n)
                    signal = fit.repair_signal()
                    if signal is not None and not asked:
                        last_error = "assembly: " + signal
                        _emit_stage(on_progress, "assembly", "error", n, last_error)
                        # Only a failure is repaired. A check that could not be
                        # established found no fault for a repair to fix, so it
                        # is reported instead.
                        if fit.failures and n < max_tries:
                            self._record(
                                attempts, on_progress, Attempt(n, code, "assembly", last_error)
                            )
                            code = repair(
                                on_progress,
                                intent,
                                code,
                                last_error,
                                n,
                                max_tries,
                                may_resplit=may_resplit,
                                forced=True,
                                images=images,
                                assembly=None,
                            )
                            continue
                    elif signal is not None:
                        last_error = "assembly: " + signal
                        _emit_stage(on_progress, "assembly", "error", n, last_error)
                        self._record(
                            attempts, on_progress, Attempt(n, code, "assembly", last_error)
                        )
                        if n >= max_tries:
                            break
                        # The one site that changes the turn's answer: the split
                        # is what failed here, so this round is the one a
                        # redesign answers -- on an edit as much as on a fresh
                        # run. Withholding the brief would leave it failing the
                        # same check until the budget ran out.
                        may_resplit = True
                        code = repair(
                            on_progress,
                            intent,
                            code,
                            last_error,
                            n,
                            max_tries,
                            may_resplit=may_resplit,
                            forced=True,
                            images=images,
                            assembly=assembly,
                        )
                        continue
                    else:
                        _emit_stage(on_progress, "assembly", "ok", n)
                # Deterministic geometry post-conditions: a failed
                # assertion is a semantic repair signal via the same channel as the
                # VLM critique. Optional and additive — only when budget remains and
                # at least one assertion was requested; never a hard stop.
                if assertions is not None and n < max_tries:
                    _emit_stage(on_progress, "assert", "begin", n)
                    report = evaluate_assertions(_signature(res), assertions)
                    signal = report.repair_signal()
                    if signal is not None:
                        last_error = "assertion: " + signal
                        _emit_stage(on_progress, "assert", "error", n, last_error)
                        self._record(attempts, on_progress, Attempt(n, code, "assert", last_error))
                        code = repair(
                            on_progress,
                            intent,
                            code,
                            last_error,
                            n,
                            max_tries,
                            # Inherits rather than overriding, and one assertion
                            # class argues for the other reading: an expected part
                            # count is answered only by cutting the model
                            # differently. Left inheriting because on the paths
                            # that carry a spec today the turn's answer is already
                            # the right one, so an override here would be
                            # behaviour nothing in this tree can exercise.
                            # Revisit when a caller wires an assembly spec and
                            # geometry assertions together.
                            may_resplit=may_resplit,
                            forced=True,
                            images=images,
                            assembly=assembly,
                        )
                        continue
                    _emit_stage(on_progress, "assert", "ok", n)
                _emit_stage(on_progress, "build", "ok", n)
                # Meshing/export ran inside the worker; artifacts now exist.
                _emit_stage(on_progress, "mesh", "ok", n)
                # Last, and only on a split that was accepted. A guide written
                # earlier would describe an assembly a later check still refuses.
                guide = self._guide(
                    on_progress,
                    intent,
                    code,
                    last_assembly,
                    export_dir,
                    n,
                    # A stopped run makes no more model calls, so its parts are
                    # numbered rather than named.
                    asked=assembly is not None and not self._stop_asked(),
                    names=(
                        _part_names(res.parts, len(res.assembly.part_bboxes))
                        if res.assembly is not None
                        else None
                    ),
                    parts=res.parts,
                )
                self._record(attempts, on_progress, Attempt(n, code, "execute", None))
                return GenerationResult(
                    ok=True,
                    intent=intent,
                    code=code,
                    volume=res.volume,
                    bbox=res.bbox,
                    step_path=res.step_path,
                    glb_path=res.glb_path,
                    stl_path=res.stl_path,
                    obj_path=res.obj_path,
                    parameters=extract_params(code),
                    attempts=attempts,
                    toolchain=res.toolchain,
                    critique=last_critique,
                    assembly=last_assembly,
                    guide=guide,
                    parts=res.parts,
                    assembly_glb_path=res.assembly_glb_path,
                    assembly_step_path=res.assembly_step_path,
                )
            if res.unavailable:
                # No result came back, for a reason that is not the script's:
                # rewriting it cannot help, and a repaired one would only go to
                # the same build service again.
                last_error = "no result came back from the build service: " + (
                    res.error or "unknown"
                )
                _emit_stage(on_progress, "build", "error", n, last_error)
                self._record(attempts, on_progress, Attempt(n, code, UNAVAILABLE_STAGE, last_error))
                break
            last_error = "execution: " + (res.error or "unknown")
            _emit_stage(on_progress, "build", "error", n, last_error)
            self._record(attempts, on_progress, Attempt(n, code, "execute", last_error))
            code = repair(
                on_progress,
                intent,
                code,
                last_error,
                n,
                max_tries,
                may_resplit=may_resplit,
                context=res.repair_context,
                images=images,
                assembly=assembly,
            )
            if code is None:
                break

        if stopped:
            last_error = f"stopped before repairing it: {last_error}"
        return GenerationResult(
            ok=False,
            intent=intent,
            code=attempts[-1].code if attempts else None,
            error=last_error,
            attempts=attempts,
            critique=last_critique,
            assembly=last_assembly,
        )

    def run_candidates(
        self,
        intent: str,
        n: int | None = None,
        export_dir: str | None = None,
        assertions: GeometryAssertions | None = None,
        grounding: str | None = None,
        temperature: float | None = None,
        images: Sequence[ContentBlock] = (),
        on_reading: Callable[[str], None] | None = None,
        assembly: AssemblySpec | None = None,
    ) -> list[GenerationResult]:
        """Best-of-N fan-out (C1): run N *fresh* generations in parallel.

        Produces ``n`` candidate :class:`GenerationResult`s for a single fresh
        request by running ``n`` independent ``run`` calls concurrently on a thread
        pool. The LLM call is IO-bound and OCCT executes in subprocesses, so threads
        give real wall-clock parallelism: N candidates cost ~one run of time (you
        pay N× tokens + compute, not N× latency).

        Scope is fresh generation only — there is no ``prior_code`` parameter, since
        edit_model (low variance) and set_parameters (deterministic) are out of
        scope per the epic. Each candidate gets its OWN export dir (derived from
        ``export_dir`` with a per-candidate suffix) so their artifacts never collide.

        ``n`` defaults to ``forge_candidate_count``. When ``n <= 1`` this is a single
        normal ``run`` at the default temperature (no fan-out overhead, no forge
        temperature) — identical to calling :meth:`run` directly. Otherwise the
        ``temperature`` (defaulting to ``forge_temperature``) is applied to every
        candidate for diversity.

        Robustness: a candidate that raises does NOT sink the others — it is captured
        and surfaced as a failed ``GenerationResult`` (same shape ``run`` returns on
        failure). The returned list always has ``max(1, n)`` entries.

        C1 only provides this primitive; it is NOT wired into the live agent/chat
        path (that is gated behind C4) and does not pick a winner (C2).
        """
        count = self._cfg.forge_candidate_count if n is None else n
        if count <= 1:
            # No fan-out: a plain single run at the default temperature so behavior
            # matches the legacy path exactly (no forge temperature applied).
            return [
                self.run(
                    intent,
                    export_dir=export_dir,
                    assertions=assertions,
                    grounding=grounding,
                    images=images,
                    on_reading=on_reading,
                    critique=False,
                    assembly=assembly,
                )
            ]

        temp = self._cfg.forge_temperature if temperature is None else temperature

        # A candidate does not critique, and both branches of this method agree
        # on that. The fan-out runs with no progress sink, so a candidate's
        # captures and verdict are thrown away the moment they are produced,
        # while the cost multiplies by the candidate count.
        #
        # The signal reaches a forge turn through the judge instead, whose own
        # rung compares candidates by vision and is handed this pipeline's
        # reviewer, gated on the same setting. So it is not absent from the
        # turn, only from the attempt: a candidate is never repaired against a
        # verdict, and the review happens once, on the field, where there is
        # somebody to show it to. It runs when more than one candidate survives
        # the hard filter — a race settled before then needs no tie broken.

        def _one(idx: int) -> GenerationResult:
            cand_dir = candidate_dir(export_dir, idx)
            try:
                return self.run(
                    intent,
                    export_dir=cand_dir,
                    assertions=assertions,
                    grounding=grounding,
                    temperature=temp,
                    images=images,
                    on_reading=on_reading,
                    critique=False,
                    assembly=assembly,
                )
            except Exception as exc:  # isolate: one bad candidate must not sink others
                return GenerationResult(
                    ok=False,
                    intent=intent,
                    error=told_logged(
                        f"candidate {idx} raised: {exc!r}", logger, "a candidate failed"
                    ),
                )

        with ThreadPoolExecutor(max_workers=count) as pool:
            # map preserves input order, so results[i] is candidate i.
            return list(pool.map(_one, range(count)))

    def _record(self, attempts: list[Attempt], on_progress, attempt: Attempt) -> None:
        attempts.append(attempt)
        _emit(
            on_progress,
            {
                "event": "attempt",
                "n": attempt.n,
                "stage": attempt.stage,
                "ok": attempt.error is None,
                "error": attempt.error,
            },
        )

    def _should_critique(self, res) -> bool:
        # Gated on what the critic's renderer is shown, resolved as the critique
        # resolves it: gating on any other file lets a call through to one it
        # cannot read, or stops this rung for a build kept in solids, which
        # writes no STL of its own.
        return bool(self._critic and self._cfg.vlm_critique_enabled and critique_path(res))

    def _try_critique(self, on_progress, intent: str, res, n: int):
        """The reviewer's verdict, or ``None`` where it could not be taken.

        The critique is an extra signal on a build that has already succeeded,
        so a model that cannot see — or a provider that cannot be reached — has
        to leave that build alone. Letting the exception out instead turns every
        successful turn into a failed one wherever the configured model is not
        vision-capable, which is the whole deployment now that this runs by
        default.

        Reported rather than swallowed. A reviewer that never ran looks exactly
        like one that always agreed, and that is the version of this failure
        nobody would notice.

        What it is shown is the whole build rather than the scalar path, which on
        a multi-part build names one piece. Parts the renderer cannot read raise
        and land in the guard below, which is a review that did not happen --
        never one that passed.
        """
        _emit_stage(on_progress, "critique", "begin", n)
        # Read inside the guard, as all else here is: a stage that is never fatal
        # cannot fail on what it imports either.
        held: tuple[type[Exception], ...] = ()
        try:
            from cadless.catalog.thumbnail import DrawingTooLarge, MeshesTooLarge  # noqa: PLC0415

            held = (DrawingTooLarge, MeshesTooLarge)
            confirm_sighted(self._critic)
            with critique_subject(critique_path(res), res.parts) as subject:
                crit = self._critic.critique(intent, subject)
            # Publishing sits inside the guard as well. It reads the verdict's
            # captures, so a critic composed outside this tree that returns
            # something shaped differently would otherwise raise here — past the
            # catch, and straight through the successful build this exists to
            # protect. Published before the caller branches, so the round that
            # settles the part is shown as well as the rounds that did not.
            _emit_critique(on_progress, n, crit)
            return crit
        except Exception as exc:  # noqa: BLE001 — additive signal, never fatal
            # A bound on bytes or on drawing held is an expected answer, so one
            # line, as the guide's.
            logger.warning(
                "render critique unavailable, skipping: %s", exc, exc_info=not isinstance(exc, held)
            )
            _emit_stage(on_progress, "critique", "error", n, told(f"critique unavailable: {exc}"))
            return None

    def _guide(
        self,
        on_progress,
        intent: str,
        code: str,
        verdict,
        export_dir,
        n: int,
        *,
        asked=True,
        names=None,
        parts=None,
    ):
        """How the accepted parts go together, or ``None`` where there is no assembly.

        Only a turn that asked for an assembly has the parts its build left
        unnamed named by the writer's model; any other build numbers them, so
        measuring every build of several parts adds no model call to a turn that
        did not ask. The rest is :func:`_write_guide`'s.
        """
        return _write_guide(
            on_progress,
            intent,
            code,
            verdict,
            export_dir,
            n,
            writer=self._guide_writer if asked else None,
            names=names,
            parts=parts,
        )

    @staticmethod
    def _write_motion(export_dir, order, releases, parts=None) -> None:
        """Write the order and headings the viewport plays beside the exports.

        Nowhere to write to is an ordinary answer, as it is for the frames. A
        write that fails is logged and leaves no file: a disk that fills fails
        part-way, and what was left would be taken up as this version's motion
        and read back as something no build wrote. A non-finite heading never
        reaches the file as ``Infinity`` or ``NaN``, which are not JSON and would
        make the whole file unreadable: an infinite one fails the write the same
        way, and a NaN one is no direction at all, so its part is written as the
        one that stays put.

        How far each part travels is measured from the exported meshes, read
        here rather than handed over by the drawing so that the motion stands
        whether or not anything is drawn. Parts that cannot be read cost the
        travel and not the motion: the file is written without it, and the
        viewport spaces the parts the way it did before travel was measured.
        So do parts past the bound :func:`_read_meshes` holds, a kit of hundreds
        of parts among them. An order of more than :data:`MOTION_MOST_PARTS`
        parts is written as no motion at all: spacing compares each part with
        every part placed before it, and that work is held to a bound.
        """
        if not export_dir:
            return
        if len(order) > MOTION_MOST_PARTS:
            logger.warning(
                "assembly motion: %d parts, past %d, writing none",
                len(order),
                MOTION_MOST_PARTS,
            )
            return
        try:
            from cadless.assembly_guide import MOTION_FILE, motion_payload  # noqa: PLC0415

            meshes = _exported_meshes(Path(export_dir), parts)
            text = json.dumps(motion_payload(order, releases, meshes), allow_nan=False)
            _write_beside_the_exports(export_dir, {MOTION_FILE: text.encode("utf-8")})
        except Exception as exc:  # noqa: BLE001 — the motion, never the build
            logger.warning("assembly motion: could not write: %s", exc, exc_info=True)
            _clear_assembly_motion(export_dir)

    @staticmethod
    def _draw_guide(export_dir, order, releases, parts=None) -> int:
        """Write the guide's frames beside the exports; how many were drawn.

        Zero is an ordinary answer, and never an error: a turn with no export
        directory, parts in a format the renderer cannot read, or a build whose
        headings were never measured. Failing to draw must not take the written
        steps with it -- they stand on the order alone, which is measured whether
        or not there is anything to draw from.
        """
        if not export_dir:
            return 0
        directory = Path(export_dir)
        try:
            from cadless.assembly_guide import guide_frames  # noqa: PLC0415
            from cadless.catalog import thumbnail  # noqa: PLC0415

            # Through the shared reader rather than by spelling the part names
            # here: a second spelling drifts from the writer's quietly, and a
            # guide drawn from the wrong files describes a model nobody built.
            # A count that disagrees with the order draws nothing, which
            # ``guide_frames`` already treats as an ordinary answer, and parts
            # past the bound the reader holds draw nothing either.
            meshes = _read_meshes(directory, "assembly guide: drawing none", parts)
            if meshes is None:
                _clear_guide_frames(export_dir)
                return 0
            try:
                drawn = guide_frames(
                    meshes,
                    order,
                    releases,
                    most_drawn=thumbnail.DRAWN_MOST_TRIANGLES,
                    most_seconds=thumbnail.DRAWN_MOST_SECONDS,
                )
            except thumbnail.DrawingTooLarge as exc:
                # A bound held is an expected answer, so one line, as the read's.
                logger.warning("assembly guide: drawing none: %s", exc)
                _clear_guide_frames(export_dir)
                return 0
            # Writing is inside the guard too. Reading and drawing are not the
            # only halves that can fail -- a full disk gives up part-way through
            # the set, and leaving that half-written would both lose the steps
            # and file frames no guide refers to.
            _write_beside_the_exports(
                directory,
                {f"guide_f{position}.png": png for position, (_, png) in enumerate(drawn)},
            )
        except Exception as exc:  # noqa: BLE001 — a picture, never the words
            logger.warning(
                "assembly guide: drawing failed, keeping the steps: %s", exc, exc_info=True
            )
            _clear_guide_frames(export_dir)
            return 0
        return len(drawn)

    def _repair(
        self,
        on_progress,
        intent,
        code,
        error,
        n,
        max_tries,
        *,
        may_resplit: bool,
        forced: bool = False,
        context=None,
        images: Sequence[ContentBlock] = (),
        assembly: AssemblySpec | None = None,
    ) -> str | None:
        """Ask the model to fix ``code``; return None if the budget is exhausted.

        ``forced`` is used by the critique path, which has already guaranteed
        ``n < max_tries`` before calling. ``context`` is the structured
        :class:`~cadless.worker.RepairContext` from an execution failure; validation/critique failures pass ``None``.

        ``may_resplit`` has no default on purpose. The generator's own parameter
        does -- it is a public surface with callers that predate the question --
        but here the answer depends on which stage failed, which only the call
        site knows, so a default would let a new repair site inherit an answer it
        never gave and be wrong in whichever direction the default happened to
        point.
        """
        if not forced and n >= max_tries:
            return None
        _emit_stage(on_progress, "repair", "begin", n, error)
        repaired = self._gen.repair(
            intent, code, error, context, images=images, assembly=assembly, may_resplit=may_resplit
        )
        _emit_stage(on_progress, "repair", "ok", n)
        return repaired


def confirm_sighted(critic) -> None:
    """Raise where ``critic`` says the model it asks cannot see, before anything is
    drawn or derived for it to look at.

    Asked of a critic that can say (``confirm_images``); one that cannot is taken
    at its word when it is shown the subject, as before: what it is shown is
    made for it alone, and a blind model makes it wasted work.
    """
    confirm = getattr(critic, "confirm_images", None)
    if confirm is not None:
        confirm()


def critique_path(result) -> str | None:
    """The file a build's critique is resolved from, or ``None`` where it has none to show.

    A build's STL where it wrote one; for a build kept in solids, which writes
    no file of any part, its whole-assembly GLB, beside which its kept solids
    are, and from which :func:`critique_subject` finds them. Public because the
    forge judge gates its critique on the same file.
    """
    if result.stl_path:
        return result.stl_path
    if placements(result.parts) is not None:
        return result.assembly_glb_path
    return None


@contextlib.contextmanager
def critique_subject(stl_path: str, parts: list[dict] | None = None) -> Iterator[str | list[str]]:
    """What the reviewer is shown for a build, the whole of it, for as long as the block runs.

    A build kept in solids -- its ``parts`` say which solid each places and
    where, and its solids' GLBs are beside ``stl_path`` -- is shown each part
    derived from those meshes, placed as the build placed it, into a directory
    that lives for the block alone: the meshes the build keeps, rather than the
    part files it may stop writing. Where they cannot be derived it raises, as
    a part the renderer cannot read does: a review that did not happen, never
    one shown less than the build. Past the triangles a drawing takes, counted
    before any mesh is decoded, it raises ``MeshesTooLarge``, a bound held. Any
    other build is shown its part files. ``stl_path`` is what
    :func:`critique_path` resolves: for a build kept in solids, a file beside
    its kept solids; one whose parts say where they place solids none of which
    is beside it raises rather than being shown that file.

    Public because the forge judge reviews candidates through the same rung and
    must resolve them the same way. One definition rather than the same rule
    spelled twice, for the reason the reader it calls gives.

    ``stl_path`` is the *first* part of a multi-part build -- for one solid that
    is the model, and for an assembly it is a fragment. Reviewing that alone asks
    about a piece while the verdict is filed against the model, so a wrong split
    can pass and a sound one can be repaired against a mismatch nobody built.

    Multiplicity is read off the directory rather than carried in a second field
    beside the scalar, which would be a second place for the two to disagree.
    Fewer than two parts hands the scalar straight back, so a one-solid build
    takes the route it has always taken and a directory that answers nothing
    degrades to it rather than raising. A forge candidate needs no special case:
    its parts sit beside its own scalar.

    This leans on the export step clearing both namings before it writes: a
    directory holding one build's ``model`` beside another's ``model_p*`` would
    answer with the wrong set, and the answer would be a quiet fall back to the
    fragment rather than an error. Whoever changes that clearing owes this a
    look.
    """
    from cadless.catalog.thumbnail import (  # noqa: PLC0415 - as the critique reads them
        DRAWN_MOST_TRIANGLES,
        MeshesTooLarge,
    )
    from cadless.mesh_files import MeshTooLarge  # noqa: PLC0415 - as above

    directory = Path(stl_path).parent
    solids = solid_files(directory, "solid_glb") if placements(parts) is not None else []
    if not solids and not exported_parts(directory, "stl") and not stl_path.endswith(".stl"):
        raise ValueError("the build's meshes are not beside the file it is shown from")
    if solids:
        with tempfile.TemporaryDirectory(prefix="cadless-critique-") as scratch:
            try:
                shown = derive_each(
                    "stl", solids, parts, scratch, most_triangles=DRAWN_MOST_TRIANGLES
                )
            except MeshTooLarge as past:
                raise MeshesTooLarge(f"{past.held} {past.what} to draw, past {past.most}") from None
            yield shown[0] if len(shown) < 2 else shown
        return
    found = exported_parts(directory, "stl")
    yield stl_path if len(found) < 2 else [str(part) for part in found]


#: What a candidate's export directory is named before its number.
_CANDIDATE = "candidate-"


def is_candidate_dir(name: str) -> bool:
    """Whether ``name`` is one :func:`candidate_dir` gives a candidate's directory."""
    number = name.removeprefix(_CANDIDATE)
    return number != name and number.isascii() and number.isdigit() and str(int(number)) == number


def candidate_dir(export_dir: str | None, idx: int) -> str | None:
    """Per-candidate export dir so fan-out artifacts never collide.

    ``None`` in (no export requested) -> ``None`` out. Otherwise nest a
    ``candidate-{idx}`` subdirectory under the requested export dir and create it.
    """
    if export_dir is None:
        return None
    cand = os.path.join(export_dir, f"{_CANDIDATE}{idx}")
    os.makedirs(cand, exist_ok=True)
    return cand


def _write_guide(
    on_progress,
    intent: str,
    code: str,
    verdict,
    export_dir,
    n: int,
    *,
    writer=None,
    names=None,
    describe: bool = True,
    parts=None,
):
    """How the accepted parts go together, or ``None`` where there is no assembly.

    ``parts`` is the build's part list, which says, for a build kept in solids,
    where each part places which solid: its meshes are then read from those.
    The parts are called what their build named them. ``writer`` names the parts
    its build left unnamed with a model; without one they are numbered, and the
    sentences are the engine's either way. ``describe=False`` stops after the
    motion, returning ``None``.

    Never fatal, and for a sharper reason than the critique's: by this point the
    parts are built, measured and accepted, so a build that failed here would
    throw away a finished capability over its description.

    The drawings are written beside the exports rather than returned, because
    this has no store of its own to put them in: the export directory is the
    hand-off, and what it holds when a build finishes is what is taken up. That
    is also why the sweep below runs before anything else and on every call,
    rather than where the drawing happens: callers reuse one export directory
    across the builds of a turn, so a build that draws nothing would otherwise
    leave the previous one's frames to be taken up as its own -- describing one
    model with pictures of another.

    The motion the viewport plays is written the same way, swept the same way,
    and before the description rather than inside it: it is the measured order
    and headings, not anything said about them, so a writer or a drawing that
    fails costs the guide and leaves the motion standing.
    """
    _clear_guide_frames(export_dir)
    _clear_assembly_motion(export_dir)
    if not (verdict and verdict.get("ok") and verdict.get("order")):
        return None
    order = verdict["order"]
    if len(order) < 2:
        return None

    Pipeline._write_motion(export_dir, order, verdict.get("releases") or [], parts)
    if not describe:
        return None
    try:
        _emit_stage(on_progress, "guide", "begin", n)
        from cadless.guide_writer import plain_guide  # noqa: PLC0415

        joints = verdict.get("joints") or []
        written = (
            writer.write(intent, code, order, joints, names=names)
            if writer
            else plain_guide(order, joints, names=names)
        )
        frames = Pipeline._draw_guide(export_dir, order, verdict.get("releases") or [], parts)
        _emit_stage(on_progress, "guide", "ok", n)
        return {**written.as_payload(), "frames": frames}
    except Exception as exc:  # noqa: BLE001 — a description, never the build
        logger.warning("assembly guide unavailable, skipping: %s", exc, exc_info=True)
        # Returning nothing has to mean nothing on disk, here as well as one level
        # down: frames can already be written by the time something after them
        # raises, and left there they are filed against a version whose guide is
        # absent.
        _clear_guide_frames(export_dir)
        _emit_stage(on_progress, "guide", "error", n, told(f"guide unavailable: {exc}"))
        return None


@dataclass(frozen=True)
class Rebuild:
    """One run of edited code, judged as the loop judges its last attempt.

    ``result`` is the worker's own. ``ok`` is false where the build failed or
    where an assembly's parts were refused; ``assembly`` and ``guide`` are what
    :class:`GenerationResult` carries under the same names.
    """

    result: ExecResult
    ok: bool
    error: str | None
    assembly: dict | None
    guide: dict | None


def judge_rebuilt(
    res: ExecResult, assembly: AssemblySpec | None, export_scale: float = 1.0
) -> tuple[dict | None, str | None]:
    """The verdict on the parts of a build no model repairs, and why it is refused, if it is.

    Judged as a build's last attempt is: one that asked for an assembly
    (``assembly`` given) is refused when its parts fail or cannot be checked,
    and any other is handed over with its verdict on it.
    """
    verdict, report = _judge_parts(res, assembly, 1, export_scale)
    signal = report.repair_signal() if report is not None else None
    if signal is not None and assembly is not None:
        return verdict, "assembly: " + signal
    return verdict, None


def rebuild(
    code: str,
    *,
    export_dir: str | None = None,
    assembly: AssemblySpec | None = None,
    describe: bool = True,
    config: Settings | None = None,
    export_scale: float = 1.0,
    motion: bytes | None = None,
) -> Rebuild:
    """Run ``code`` once and judge its parts as :meth:`Pipeline.run` judges a build.

    For code that is not the model's to repair -- an edit to a model's numbers --
    so there is one attempt, and it is judged as the loop judges its last: a
    build that asked for an assembly (``assembly`` given) is refused when its
    parts fail or cannot be checked, and any other is handed over with its
    verdict on it. An accepted build of several parts has its motion and the
    guide's drawings written beside the exports and the guide returned, with no
    model call: nothing that edits numbers should cost one.

    ``describe=False`` writes the motion alone, for a caller with nowhere to show
    a guide: its drawings are rendered on the CPU and would be made for nobody.
    ``config`` and ``export_scale`` reach the run unchanged: a caller rebuilding
    code it received sets its own clock and the units it was authored in.

    ``motion`` is the motion file stored with the version the code came from, as
    its bytes. Its order and headings are handed to the check as a hint, which
    is confirmed in a ruling a part rather than searched for, and searched past
    where it no longer holds -- on probes of its own, so the order takes at
    most twice the probes it would without the hint, and never more time than
    the measurement's share of the clock. The order is the check's to prove
    either way, so a stale or foreign file costs time, and a verdict only where
    that time runs the measurement out of its clock. One that cannot be
    read as an order is no hint, and the order is searched for as without one.
    """
    hint = _hint_from(motion)
    # Passed only when there is one, so a run with no hint asks what it always did.
    hinted = {} if hint is None else {"check": hint}
    res = run_code(
        code,
        export_dir=export_dir,
        check_assembly=True,
        assembly_turn=assembly is not None,
        config=config,
        export_scale=export_scale,
        **hinted,
    )
    if hint is not None and res.assembly is not None and len(res.assembly.part_bboxes) < 2:
        # A build that came back in one part has no order to hint at, and is
        # judged as a lone part, as it is without a hint; the worker measures
        # one part only because an order was declared for it.
        res = replace(res, assembly=None)
    if not res.ok:
        return Rebuild(res, False, res.error, None, None)
    verdict, refusal = judge_rebuilt(res, assembly, export_scale)
    if refusal is not None:
        # Swept rather than left: the export directory is shared by a turn's builds,
        # and a refused build must not hand on an earlier build's motion as its own.
        _write_guide(None, "", code, None, export_dir, 1)
        return Rebuild(res, False, refusal, verdict, None)
    names = _part_names(res.parts, len(res.assembly.part_bboxes)) if res.assembly else None
    guide = _write_guide(
        None,
        "",
        code,
        verdict,
        export_dir,
        1,
        names=names,
        describe=describe,
        parts=res.parts,
    )
    return Rebuild(res, True, None, verdict, guide)


def write_measured_motion(
    res: ExecResult, parts: list[dict], export_dir: str, export_scale: float = 1.0
) -> None:
    """Write beside the exports the motion a measurement of several parts found, as
    :func:`rebuild` has it written for a build it accepts.

    For parts put together and measured with no script run, a kit rebuilt from
    its stored solids: ``res`` is that measurement, and ``parts`` the build's
    parts, each saying which kept solid it places and where, since the meshes
    the motion's travel is read from are those solids'. Writes nothing where
    the measurement found no order, as :func:`rebuild` writes none.
    """
    verdict, _ = judge_rebuilt(res, None, export_scale)
    names = _part_names(res.parts, len(res.assembly.part_bboxes)) if res.assembly else None
    _write_guide(None, "", "", verdict, export_dir, 1, names=names, describe=False, parts=parts)


def _hint_from(motion: bytes | None) -> CheckRequest | None:
    """The order a stored motion file holds, as a hint to the check; ``None`` where there is none.

    Only the order and the headings are read. Whatever else the file says is
    about how the parts are shown, not whether they go together.

    An order of more parts than :data:`~cadless.assembly_measure.MEASURED_PARTS_MOST`
    is no hint: the check measures no build of more parts than that, so no such
    order could be confirmed, and handing it on would only have the check read
    a list in full to find it cannot rule it.
    """
    if motion is None:
        return None
    try:
        payload = parse_motion(motion)
        if not isinstance(payload, dict) or payload.get("order") is None:
            raise ValueError("the motion holds no order")
        if isinstance(payload["order"], list) and len(payload["order"]) > MEASURED_PARTS_MOST:
            raise ValueError(f"the motion's order names more than {MEASURED_PARTS_MOST} parts")
        return read_check_request(
            {"order": payload.get("order"), "releases": payload.get("releases"), "binds": False}
        )
    except ValueError as exc:
        logger.warning("stored motion not used as a hint: %s", exc)
        return None


def _signature(res) -> GeometrySignature:
    """Build the assertion input from a successful ExecResult's geometry metrics."""
    return GeometrySignature(
        volume=res.volume,
        bbox=res.bbox,
        part_count=res.part_count,
        manifold=res.manifold,
        min_wall_thickness=res.min_wall_thickness,
    )


def _write_beside_the_exports(export_dir, files: dict[str, bytes]) -> None:
    """Write ``files``, by name, into the export directory, each a file made new.

    The directory is opened without following a link, and each file is made in
    it rather than opened: a link a build left in either place would otherwise
    have this process write wherever it points. The sweeps before this clear an
    earlier build's files, so a name still taken is refused, as a directory that
    is a link is.
    """
    held = hold(Path(export_dir))
    try:
        for name, data in files.items():
            write_file(held, name, data)
    finally:
        os.close(held)


def _clear_guide_frames(export_dir) -> None:
    """Drop any guide frames already in the export directory.

    Never raises: this runs to keep a later build from taking up an earlier one's
    pictures, and failing to tidy must not fail the build that is tidying. The
    sibling sweep in the worker child takes the opposite stance and lets its
    failures out, which is right there and wrong here -- that one runs before a
    build is accepted, so abandoning it loudly costs nothing already earned.

    One file that will not go does not stop the rest: a partial sweep leaves
    fewer frames to be taken up by mistake than an abandoned one.
    """
    _sweep_the_exports(
        export_dir, lambda name: fnmatch.fnmatchcase(name, "guide_f*.png"), "assembly guide"
    )


def _clear_assembly_motion(export_dir) -> None:
    """Drop an earlier build's motion file from the export directory.

    A file that will not go is logged, never raised, for the reason the frame
    sweep above gives: this tidies so a later build cannot take up an earlier
    one's file, and failing to tidy must not fail the build doing it.
    """
    from cadless.assembly_guide import MOTION_FILE  # noqa: PLC0415

    _sweep_the_exports(export_dir, lambda name: name == MOTION_FILE, "assembly motion")


def _sweep_the_exports(export_dir, swept, what: str) -> None:
    """Remove each name ``swept`` accepts from the export directory, logging what will not go.

    The directory is opened without following a link, as the writes after a
    sweep open it: a link in its place has nothing removed through it.
    """
    if not export_dir:
        return
    try:
        held = hold(Path(export_dir))
    except StagingRefused as exc:
        logger.warning("%s: could not clear the export directory: %s", what, exc)
        return
    try:
        with os.scandir(held) as entries:
            names = [entry.name for entry in entries if swept(entry.name)]
        for name in names:
            try:
                os.unlink(name, dir_fd=held)
            except OSError as exc:
                logger.warning("%s: could not clear %s: %s", what, name, exc)
    except OSError as exc:
        logger.warning("%s: could not list the export directory: %s", what, exc)
    finally:
        os.close(held)


#: The most part files a build's meshes are read from in this process, to
#: measure its motion's travel or draw its guide, and the most bytes between
#: them: as many as a binary STL of 200,000 triangles. Reading takes memory and
#: time in proportion to the triangles, in the process serving everyone, and
#: whoever's code built the meshes decides how many there are. Past either the
#: motion is written without travel, and the guide drawn without frames.
MESHES_MOST_PARTS = 64
MESHES_MOST_BYTES = binary_stl.length_of(200_000)

#: The most parts an order's motion is written for. Spacing the parts compares
#: each with every part placed before it, so the order is held to a bound rather
#: than left to whatever a reply says; the same number as
#: :data:`~cadless.assembly_measure.MEASURED_PARTS_MOST`, so an order of no more
#: parts than the check measures is never refused its motion here.
MOTION_MOST_PARTS = MEASURED_PARTS_MOST


#: The most triangles a build kept in solids is read to, over every placement:
#: as many as :data:`MESHES_MOST_BYTES` holds of part files, so a build kept in
#: solids is held to what the same build's part files were.
MESHES_MOST_TRIANGLES = 200_000


def _read_meshes(directory: Path, past: str, parts: list[dict] | None = None) -> list | None:
    """The exported parts as triangle arrays, in part order, held to the bounds above.

    A build kept in solids -- ``parts`` say which solid each places and where,
    and its kept meshes are in ``directory`` -- is read from those meshes, each
    once, every part placed where the build placed it: the meshes it keeps,
    rather than part files it no longer writes. Any other build is read from its
    part files.

    ``None`` past a bound, before any part is read: more parts than
    :data:`MESHES_MOST_PARTS`, more bytes between the files than
    :data:`MESHES_MOST_BYTES`, read as
    :func:`~cadless.catalog.thumbnail.load_meshes` holds them, or, kept in
    solids, more than :data:`MESHES_MOST_TRIANGLES` over every placement. That
    is logged on one line, opening with ``past``: a bound held is an expected
    answer, not a failure. A part that cannot be read raises.
    """
    from cadless.catalog.thumbnail import (  # noqa: PLC0415
        DrawingTooLarge,
        MeshesTooLarge,
        load_meshes,
        load_placed_meshes,
    )

    placed = placements(parts)
    solids = solid_files(directory, "solid_glb") if placed is not None else []
    try:
        if solids:
            if len(placed) > MESHES_MOST_PARTS:
                raise MeshesTooLarge(f"{len(placed)} parts, past {MESHES_MOST_PARTS}")
            return load_placed_meshes(
                solids,
                placed,
                most_bytes=MESHES_MOST_BYTES,
                most_drawn=MESHES_MOST_TRIANGLES,
            )
        files = exported_parts(directory, "stl")
        if len(files) > MESHES_MOST_PARTS:
            raise MeshesTooLarge(f"{len(files)} part files, past {MESHES_MOST_PARTS}")
        return load_meshes(files, most_bytes=MESHES_MOST_BYTES)
    except (MeshesTooLarge, DrawingTooLarge) as exc:
        logger.warning("%s: %s", past, exc)
        return None


def _exported_meshes(directory: Path, parts: list[dict] | None = None) -> list | None:
    """The exported parts as triangle arrays, or ``None`` where one cannot be read.

    Through the shared reader, for the reason the guide's drawing gives: a
    second spelling of the part names drifts from the writer's quietly. One part
    that cannot be read, or parts past the bound :func:`_read_meshes` holds, are
    logged and cost the whole travel, since a travel measured without a part
    would clear everything but that part.
    """
    try:
        return _read_meshes(directory, "assembly motion: writing no travel", parts)
    except Exception as exc:  # noqa: BLE001 — the travel, never the motion
        logger.warning("assembly motion: parts not read, writing no travel: %s", exc)
        return None


def _emit(on_progress, event: dict) -> None:
    """Invoke the optional progress callback, ignoring its return value."""
    if on_progress is not None:
        on_progress(event)


def _codegen_on_token(on_progress):
    """A token sink that re-emits each codegen delta as a ``codegen`` progress event.

    Returns ``None`` when there is no progress listener, so the generator's deltas
    go nowhere (forge candidates, offline callers).
    """
    if on_progress is None:
        return None
    return lambda text: _emit(on_progress, {"event": "codegen", "text": text})


def _emit_stage(
    on_progress, phase: str, status: str, attempt: int, error: str | None = None
) -> None:
    """Emit a granular {"event": "stage", ...} lifecycle event."""
    event = {"event": "stage", "phase": phase, "status": status, "attempt": attempt}
    if error is not None:
        event["error"] = error
    _emit(on_progress, event)


def _emit_critique(on_progress, attempt: int, crit) -> None:
    """Emit what the reviewer saw and what it concluded, on a channel of its own.

    Not a ``stage`` event. That shape is phase/status/attempt/error and every
    stage emits it, so widening it to carry pictures would reach every emitter
    and every consumer for the sake of one — and stage events are collected and
    replayed after the tool settles, which is after this loop has finished. A
    capture is only worth showing while the round it belongs to is running.

    The bytes go out base64-encoded because every consumer of this stream ends
    at ``json.dumps``.
    """
    _emit(
        on_progress,
        {
            "event": "critique",
            "attempt": attempt,
            "matches": bool(crit.matches),
            "feedback": crit.feedback,
            "views": [
                {"name": name, "png_b64": base64.standard_b64encode(png).decode("ascii")}
                for name, png in crit.captures
            ],
        },
    )


def generate_cad(
    intent: str,
    export_dir: str | None = None,
    on_progress=None,
    prior_code: str | None = None,
    assertions: GeometryAssertions | None = None,
    export_scale: float = 1.0,
) -> GenerationResult:
    """Convenience entry point using a default pipeline on the configured provider."""
    return Pipeline().run(
        intent,
        export_dir=export_dir,
        on_progress=on_progress,
        prior_code=prior_code,
        assertions=assertions,
        export_scale=export_scale,
    )
