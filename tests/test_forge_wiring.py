"""Forge live-wiring at the agent layer (C4).

When a turn is forge-active (``ToolContext.forge`` + ``forge_n > 1``), a FRESH
``generate_model`` must go through the C1 (fan-out) -> C2 (judge) race instead of a
single ``pipeline.run``, returning the winner as the normal tool payload AND
surfacing the losing candidates so the chat layer can persist them as non-current
rows. ``edit_model`` / ``set_parameters`` NEVER forge. A forge-inactive turn (no
opt-in, or N<=1) is byte-for-byte the legacy single-run path.

Driven entirely offline: a fake pipeline records ``run`` vs ``run_candidates``.
"""

from __future__ import annotations

import dataclasses
import json

import pytest

from cadless.agent import Agent, ToolContext
from cadless.llm.providers.fake import FakeChatProvider
from cadless.llm.types import ContentBlock
from cadless.pipeline import GenerationResult
from cadless.printer_profile import AssemblySpec, BuildVolume


class RacePipeline:
    """Records whether the agent called the single-run path or the fan-out race."""

    def __init__(self, candidates: list[GenerationResult]) -> None:
        self._candidates = candidates
        self.run_calls: list[tuple[str, str | None]] = []
        self.candidate_calls: list[int | None] = []
        # What each path was told about the printer. Recorded on both because the
        # two gates are independent: a turn can be forging and asking for an
        # assembly at once, and a race that quietly dropped the spec would still
        # produce a model -- one no longer split for the bed the turn asked about.
        self.run_assemblies: list = []
        self.candidate_assemblies: list = []

    def run(
        self,
        intent,
        export_dir=None,
        on_progress=None,
        prior_code=None,
        grounding=None,
        temperature=None,
        images=(),
        on_reading=None,
        assembly=None,
        export_scale=1.0,
    ):
        self.run_calls.append((intent, prior_code))
        self.run_assemblies.append(assembly)
        return self._candidates[0]

    def run_candidates(
        self,
        intent,
        n=None,
        export_dir=None,
        assertions=None,
        grounding=None,
        temperature=None,
        images=(),
        on_reading=None,
        assembly=None,
    ):
        self.candidate_calls.append(n)
        self.candidate_assemblies.append(assembly)
        return self._candidates


class ScoringProvider(FakeChatProvider):
    """A provider whose cheap-judge scores disagree with the candidates' input order.

    Rung (d) of the ladder asks for one integer per candidate and keeps the highest
    (``judge._llm_score``). Keying the reply off the candidate's code lets a test
    tell "the judge chose" apart from "the first ok candidate fell through", which
    are indistinguishable whenever the score happens to agree with input order.
    """

    def __init__(self, scores: dict[str, int]) -> None:
        super().__init__()
        self._scores = scores
        self.scored: list[str] = []

    def complete(self, *, model, system, user, temperature=None) -> str:
        for fragment, score in self._scores.items():
            if fragment in user:
                self.scored.append(fragment)
                return str(score)
        return "0"


def _cand(code, *, ok=True, volume=None) -> GenerationResult:
    return GenerationResult(
        ok=ok, intent="a bracket", code=code, volume=volume, parameters={}, glb_path=None
    )


def _gen_block(spec="a bracket"):
    return ContentBlock.of_tool_use(id="tu-1", name="generate_model", input={"spec": spec})


def _agent():
    return Agent(provider=FakeChatProvider(), model="fake-model")


def test_forge_active_generate_uses_race_not_single_run():
    """Forge-active fresh generation fans out N candidates via run_candidates."""
    good = _cand("result = Box(2,2,2)", ok=True, volume=8.0)
    pipe = RacePipeline([good, _cand("bad1", ok=False), _cand("bad2", ok=False)])
    ctx = ToolContext(pipeline=pipe, forge=True, forge_n=3)

    block, payload = _agent()._execute_one(_gen_block(), ctx)

    assert pipe.candidate_calls == [3]  # raced
    assert pipe.run_calls == []  # NOT the single-run path
    assert payload["ok"] is True
    assert payload["code"] == "result = Box(2,2,2)"


def test_a_forge_generation_replaces_the_model_a_later_edit_inherits_from():
    """A raced fresh model replaces the one the turn started on, as a single run's
    does, so an edit after it is not judged as the model it replaced."""
    spec = AssemblySpec(
        volume=BuildVolume(width=210.0, depth=200.0, height=195.0), clearance_mm=0.2
    )
    pipe = RacePipeline([_cand("result = Box(2,2,2)", ok=True, volume=8.0)])
    ctx = ToolContext(pipeline=pipe, forge=True, forge_n=3, inherited_assembly=spec)

    _agent()._execute_one(_gen_block(), ctx)

    assert pipe.candidate_calls == [3]  # the race ran
    assert ctx.inherited_assembly is None


def test_a_forge_turn_still_carries_the_assembly_spec():
    """The two gates are independent, so a turn can be forging AND asking for an
    assembly. A race that dropped the spec would still return a model -- one
    connected solid, from a turn that asked for parts -- and no stage would say so.
    """
    spec = AssemblySpec(
        volume=BuildVolume(width=210.0, depth=200.0, height=195.0), clearance_mm=0.2
    )
    pipe = RacePipeline([_cand("result = Box(2,2,2)", ok=True, volume=8.0)])
    ctx = ToolContext(pipeline=pipe, forge=True, forge_n=3, assembly=spec)

    _agent()._execute_one(_gen_block(), ctx)

    assert pipe.candidate_assemblies == [spec]


def test_a_single_run_turn_carries_the_assembly_spec():
    spec = AssemblySpec(
        volume=BuildVolume(width=210.0, depth=200.0, height=195.0), clearance_mm=0.2
    )
    pipe = RacePipeline([_cand("result = Box(1,1,1)", ok=True, volume=1.0)])
    ctx = ToolContext(pipeline=pipe, forge=False, assembly=spec)

    _agent()._execute_one(_gen_block(), ctx)

    assert pipe.run_assemblies == [spec]


def test_an_edit_still_carries_the_assembly_spec():
    """This used to assert the opposite, on the reasoning that an edit acts on a
    model that has already chosen how many parts it is in, so re-stating the split
    instruction would invite a rewrite rather than an edit. That reasoning is sound
    and is now answered where it belongs -- in ``cadless/prompts.py``, which frames
    an edit by the constraints alone -- rather than by withholding the spec here.

    Withholding it would cost both halves at once: it would lose the bed and the
    clearance the model was split for, and its parts would be held only to the
    check for a build nobody asked to split.
    """
    spec = AssemblySpec(
        volume=BuildVolume(width=210.0, depth=200.0, height=195.0), clearance_mm=0.2
    )
    pipe = RacePipeline([_cand("result = Box(1,1,1)", ok=True, volume=1.0)])
    ctx = ToolContext(pipeline=pipe, current_code="result = Box(1,1,1)", assembly=spec)
    edit = ContentBlock.of_tool_use(id="tu-1", name="edit_model", input={"change": "taller"})

    _agent()._execute_one(edit, ctx)

    assert pipe.run_assemblies == [spec]


def test_forge_active_surfaces_losers_for_persistence():
    """The winner payload carries the losing candidates so the chat layer can
    persist them as non-current rows."""
    good = _cand("result = Box(2,2,2)", ok=True, volume=8.0)
    bad1 = _cand("bad1", ok=False)
    bad2 = _cand("bad2", ok=False)
    pipe = RacePipeline([good, bad1, bad2])
    ctx = ToolContext(pipeline=pipe, forge=True, forge_n=3)

    _, payload = _agent()._execute_one(_gen_block(), ctx)

    forge = payload.get("forge")
    assert forge is not None
    loser_codes = {lc.code for lc in forge["losers"]}
    assert loser_codes == {"bad1", "bad2"}


def test_forge_inactive_generate_uses_single_run():
    """No opt-in => the legacy single-run path; no race, no forge payload."""
    pipe = RacePipeline([_cand("result = Box(1,1,1)", ok=True, volume=1.0)])
    ctx = ToolContext(pipeline=pipe, forge=False, forge_n=3)

    _, payload = _agent()._execute_one(_gen_block(), ctx)

    assert pipe.run_calls == [("a bracket", None)]
    assert pipe.candidate_calls == []
    assert payload.get("forge") is None


def test_forge_active_but_n_one_uses_single_run():
    """forge_n<=1 is not a race (budget bought one sample): legacy single-run."""
    pipe = RacePipeline([_cand("result = Box(1,1,1)", ok=True, volume=1.0)])
    ctx = ToolContext(pipeline=pipe, forge=True, forge_n=1)

    _, payload = _agent()._execute_one(_gen_block(), ctx)

    assert pipe.run_calls == [("a bracket", None)]
    assert pipe.candidate_calls == []
    assert payload.get("forge") is None


def test_forge_winner_is_judged_rather_than_first_in_input_order():
    """The race must hand the judge a provider, so rung (d) actually decides.

    Without one every rung below the hard filter is skipped and ``select_winner``
    returns ``contenders[0]`` — best-of-N degrades to "keep whichever candidate
    happens to be first", at N times the tokens and N times the execution.
    """
    first = _cand("result = Box(1,1,1)", ok=True, volume=1.0)
    better = _cand("result = Box(2,2,2)", ok=True, volume=8.0)
    pipe = RacePipeline([first, better])
    provider = ScoringProvider({"Box(1,1,1)": 2, "Box(2,2,2)": 9})
    ctx = ToolContext(pipeline=pipe, forge=True, forge_n=2)

    _, payload = Agent(provider=provider, model="fake-model")._execute_one(_gen_block(), ctx)

    assert provider.scored, "the judge was never given a provider, so rung (d) never ran"
    assert payload["code"] == "result = Box(2,2,2)"


def test_forge_race_survives_a_judge_provider_failure():
    """A raising provider must not sink the turn — the ladder still names a winner.

    A provider that is down degrades the race to input order rather than turning a
    working generation into an error.
    """

    class BrokenProvider(FakeChatProvider):
        def complete(self, *, model, system, user, temperature=None) -> str:
            raise RuntimeError("judge model unavailable")

    good = _cand("result = Box(2,2,2)", ok=True, volume=8.0)
    other = _cand("result = Box(3,3,3)", ok=True, volume=27.0)
    pipe = RacePipeline([good, other])
    ctx = ToolContext(pipeline=pipe, forge=True, forge_n=2)

    _, payload = Agent(provider=BrokenProvider(), model="fake-model")._execute_one(
        _gen_block(), ctx
    )

    assert payload["ok"] is True
    assert payload["code"] == "result = Box(2,2,2)"


def test_forge_never_applies_to_edit_model():
    """edit_model is low-variance: it must always take the single-run path."""
    pipe = RacePipeline([_cand("result = Box(1,1,1)", ok=True, volume=1.0)])
    ctx = ToolContext(pipeline=pipe, forge=True, forge_n=3, current_code="result = Box(1,1,1)")
    edit = ContentBlock.of_tool_use(
        id="tu-2", name="edit_model", input={"change": "make it bigger"}
    )

    _, payload = _agent()._execute_one(edit, ctx)

    assert pipe.candidate_calls == []  # never raced
    assert pipe.run_calls == [("make it bigger", "result = Box(1,1,1)")]
    assert payload.get("forge") is None


def test_forge_never_applies_to_set_parameters():
    """set_parameters is deterministic: no race, ever."""
    pipe = RacePipeline([_cand("result = Box(1,1,1)", ok=True)])
    recorded = {}

    def reparam(code, overrides):
        recorded["called"] = (code, overrides)
        return {"ok": True, "code": code, "parameters": overrides}

    ctx = ToolContext(
        pipeline=pipe,
        forge=True,
        forge_n=3,
        current_code="result = Box(1,1,1)",
        reparametrize=reparam,
    )
    setp = ContentBlock.of_tool_use(id="tu-3", name="set_parameters", input={"params": {"size": 5}})

    _, payload = _agent()._execute_one(setp, ctx)

    assert pipe.candidate_calls == []
    assert recorded["called"] == ("result = Box(1,1,1)", {"size": 5})
    assert payload.get("forge") is None


# --- the size the request gave travels with the turn's spec ------------------

_SPEC = AssemblySpec(volume=BuildVolume(width=210.0, depth=200.0, height=195.0), clearance_mm=0.2)
_BOARD = (300.0, 250.0, 18.0)


def _sized_call(size, *, spec="a shelf board", name="generate_model", call_id="tu-1"):
    key = "spec" if name == "generate_model" else "change"
    return ContentBlock.of_tool_use(
        id=call_id, name=name, input={key: spec, "requested_mm": list(size)}
    )


def _one_build():
    return RacePipeline([_cand("result = Box(1,1,1)", ok=True, volume=1.0)])


def test_a_requested_size_reaches_the_build_on_the_turn_s_spec():
    pipe = _one_build()
    ctx = ToolContext(pipeline=pipe, assembly=_SPEC)

    _agent()._execute_one(_sized_call(_BOARD), ctx)

    assert pipe.run_assemblies == [dataclasses.replace(_SPEC, requested_mm=_BOARD)]


def test_the_turn_s_own_spec_is_left_without_the_size():
    # A parameter edit takes the turn's spec, and must stay free to resize.
    ctx = ToolContext(pipeline=_one_build(), assembly=_SPEC)

    _agent()._execute_one(_sized_call(_BOARD), ctx)

    # Not an equality with _SPEC: a spec changed in place is that same object.
    assert ctx.assembly.requested_mm is None


def test_a_later_build_in_the_turn_is_held_to_the_first_size_asked_for():
    # Refused, an orchestrator can restate the request smaller; the turn is still
    # the request it started as.
    pipe = _one_build()
    ctx = ToolContext(pipeline=pipe, assembly=_SPEC)

    _agent()._execute_one(_sized_call(_BOARD), ctx)
    _agent()._execute_one(_sized_call((200.0, 200.0, 18.0), spec="one part", call_id="tu-2"), ctx)

    assert [spec.requested_mm for spec in pipe.run_assemblies] == [_BOARD, _BOARD]


def test_a_later_build_that_states_no_size_is_held_to_the_first():
    pipe = _one_build()
    ctx = ToolContext(pipeline=pipe, assembly=_SPEC)

    _agent()._execute_one(_sized_call(_BOARD), ctx)
    _agent()._execute_one(_gen_block("one part"), ctx)

    assert [spec.requested_mm for spec in pipe.run_assemblies] == [_BOARD, _BOARD]


def test_a_forge_race_is_held_to_the_requested_size():
    pipe = RacePipeline([_cand("result = Box(2,2,2)", ok=True, volume=8.0)])
    ctx = ToolContext(pipeline=pipe, forge=True, forge_n=3, assembly=_SPEC)

    _agent()._execute_one(_sized_call(_BOARD), ctx)

    assert pipe.candidate_assemblies == [dataclasses.replace(_SPEC, requested_mm=_BOARD)]


def test_an_edit_of_an_assembly_is_held_to_the_requested_size():
    pipe = _one_build()
    ctx = ToolContext(pipeline=pipe, current_code="result = Box(1,1,1)", inherited_assembly=_SPEC)

    _agent()._execute_one(_sized_call(_BOARD, spec="split it", name="edit_model"), ctx)

    assert pipe.run_assemblies == [dataclasses.replace(_SPEC, requested_mm=_BOARD)]


def test_a_size_on_a_turn_that_is_no_assembly_holds_nothing():
    pipe = _one_build()
    ctx = ToolContext(pipeline=pipe)

    _agent()._execute_one(_sized_call(_BOARD), ctx)

    assert pipe.run_assemblies == [None]


@pytest.mark.parametrize(
    "size",
    [
        [],
        [300, 0, 18],
        [300, -1, 18],
        ["wide", 250, 18],
        [True, 250, 18],
        [300, float("inf"), 18],
        [300, 250, 18, 5],
        [10**400, 250, 18],
        "300 x 250 x 18",
        None,
    ],
)
def test_a_size_that_is_not_one_to_three_positive_lengths_is_not_held_to(size):
    pipe = _one_build()
    ctx = ToolContext(pipeline=pipe, assembly=_SPEC)
    call = ContentBlock.of_tool_use(
        id="tu-1", name="generate_model", input={"spec": "a board", "requested_mm": size}
    )

    _agent()._execute_one(call, ctx)

    assert pipe.run_assemblies == [_SPEC]


def test_a_size_that_could_not_be_read_does_not_take_the_turn_s_pin():
    pipe = _one_build()
    ctx = ToolContext(pipeline=pipe, assembly=_SPEC)

    _agent()._execute_one(_sized_call((300.0, -1.0, 18.0)), ctx)
    _agent()._execute_one(_sized_call(_BOARD, call_id="tu-2"), ctx)

    assert [spec.requested_mm for spec in pipe.run_assemblies] == [None, _BOARD]


# --- a regeneration after an edit is the model being edited ------------------

_EDITED = "result = Box(1,1,1)"


def _edit_call(call_id="tu-e"):
    return ContentBlock.of_tool_use(id=call_id, name="edit_model", input={"change": "450 mm wide"})


def _editing(pipe, **kw):
    """A turn that opened on a model recorded as an assembly, without asking."""
    return ToolContext(pipeline=pipe, current_code=_EDITED, inherited_assembly=_SPEC, **kw)


class _EditsRaise(RacePipeline):
    """Every edit dies before it builds anything."""

    def run(self, intent, prior_code=None, **kw):
        if prior_code is not None:
            raise RuntimeError("the edit's build died")
        return super().run(intent, prior_code=prior_code, **kw)


def _refuses(code, overrides):
    return {"ok": False, "error": "part 1 does not fit the printer's build volume"}


_SET_WIDTH = ContentBlock.of_tool_use(
    id="tu-p", name="set_parameters", input={"params": {"width": 450}}
)


@pytest.mark.parametrize(
    "make_pipe, first_call",
    [
        (_one_build, _edit_call()),
        (lambda: _EditsRaise([_cand("result = Box(1,1,1)", ok=True)]), _edit_call()),
        (_one_build, _SET_WIDTH),
    ],
    ids=["an edit", "an edit that raised", "a refused parameter change"],
)
def test_a_generation_after_the_turn_worked_on_the_model_is_held_to_its_spec(make_pipe, first_call):
    # Edits that would not validate, then "a fresh, clean model instead": the
    # same design regenerated, for the printer the model was split for.
    pipe = make_pipe()
    ctx = _editing(pipe, reparametrize=_refuses)

    _agent()._execute_one(first_call, ctx)
    _agent()._execute_one(_gen_block("the same shelf, 450 mm wide"), ctx)

    assert pipe.run_assemblies[-1] == _SPEC


def test_a_regeneration_leaves_the_edited_model_s_spec_for_the_rest_of_the_turn():
    # A later edit or parameter change acts on the regenerated model, which is
    # still the assembly.
    ctx = _editing(_one_build())

    _agent()._execute_one(_edit_call(), ctx)
    _agent()._execute_one(_gen_block(), ctx)

    assert ctx.inherited_assembly == _SPEC


def test_a_generation_with_no_edit_before_it_still_inherits_nothing():
    # "Forget that, make me a simple cube": a new model, an assembly only if asked.
    pipe = _one_build()
    ctx = _editing(pipe)

    _agent()._execute_one(_gen_block("a simple cube"), ctx)

    assert pipe.run_assemblies == [None]
    assert ctx.inherited_assembly is None


def test_a_forge_regeneration_after_an_edit_is_held_to_the_spec_the_edit_had():
    pipe = RacePipeline([_cand("result = Box(2,2,2)", ok=True, volume=8.0)])
    ctx = _editing(pipe, forge=True, forge_n=3)

    _agent()._execute_one(_edit_call(), ctx)
    _agent()._execute_one(_gen_block(), ctx)

    assert pipe.candidate_assemblies == [_SPEC]


def test_a_regeneration_carries_the_size_the_turn_pinned():
    pipe = _one_build()
    ctx = _editing(pipe)

    _agent()._execute_one(_sized_call(_BOARD, spec="450 mm wide", name="edit_model"), ctx)
    _agent()._execute_one(_gen_block(), ctx)

    assert pipe.run_assemblies[1] == dataclasses.replace(_SPEC, requested_mm=_BOARD)


def test_the_toolchain_a_build_ran_on_is_carried_for_the_chat_and_not_shown_to_the_model():
    built = dataclasses.replace(
        _cand("result = Box(1,1,1)", volume=1.0), toolchain="the worker's toolchain"
    )
    ctx = ToolContext(pipeline=RacePipeline([built]))

    block, payload = _agent()._execute_one(_gen_block(), ctx)

    assert payload["toolchain"] == "the worker's toolchain"
    assert "toolchain" not in json.loads(block.content)


def test_a_regeneration_is_marked_for_the_chat_and_not_shown_to_the_model():
    ctx = _editing(_one_build())

    _agent()._execute_one(_edit_call(), ctx)
    block, payload = _agent()._execute_one(_gen_block(), ctx)

    assert payload["regenerates"] is True
    assert "regenerates" not in json.loads(block.content)


def test_a_fresh_generation_is_not_marked_as_a_regeneration():
    _, payload = _agent()._execute_one(_gen_block(), _editing(_one_build()))

    assert not payload.get("regenerates")
