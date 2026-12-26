"""Tests for the provider-agnostic agent loop.

The loop depends ONLY on the ``cadless.llm`` seam + a tool registry, so every
test here is driven by an offline :class:`FakeChatProvider` script — no network,
no AWS, no real LLM. The CAD pipeline and the ``reparametrize`` primitive are
injected (or monkeypatched) so the agent's *control flow* (tool dispatch, caps,
debounce, block assembly) is what's under test, not build123d geometry.
"""

from __future__ import annotations

import json
import logging
import re
import time
import tracemalloc
from collections.abc import Iterator, Sequence

import pytest

from cadless.agent import (
    STOPPED_STOP,
    Agent,
    AgentResult,
    ListSteerSource,
    ToolContext,
    build_tools,
    stated_lengths,
)
from cadless.config import settings
from cadless.llm.providers import StreamChunk
from cadless.llm.providers.fake import FakeChatProvider
from cadless.llm.types import (
    Capabilities,
    Message,
    StreamEvent,
    ToolDef,
    TurnParams,
)
from cadless.printer_profile import assembly_spec

# --- fakes -----------------------------------------------------------------


def _text_turn(text: str) -> list[StreamChunk]:
    """A scripted assistant turn that says ``text`` and stops (end_turn)."""
    return [
        StreamChunk(StreamEvent.TURN_START),
        StreamChunk(StreamEvent.TEXT_DELTA, {"text": text}),
        StreamChunk(StreamEvent.TURN_DELTA, {"stop_reason": "end_turn"}),
        StreamChunk(StreamEvent.USAGE, {"input_tokens": 10, "output_tokens": 5}),
        StreamChunk(StreamEvent.TURN_STOP),
    ]


def _thinking_then_text_turn(thinking: str, text: str) -> list[StreamChunk]:
    """A scripted turn that streams a reasoning delta + a thinking block, then text.

    Mirrors the bedrock adapter: a ``THINKING_DELTA`` (the streamed summary) and,
    at block stop, a neutral ``thinking`` :class:`ContentBlock` carrying
    ``provider``/``provider_raw`` for verbatim replay.
    """
    from cadless.llm.types import ContentBlock

    block = ContentBlock.of_thinking(
        thinking,
        provider="bedrock",
        provider_raw={
            "reasoningContent": {"reasoningText": {"text": thinking, "signature": "sig-xyz"}}
        },
    )
    return [
        StreamChunk(StreamEvent.TURN_START),
        StreamChunk(StreamEvent.THINKING_DELTA, {"text": thinking}),
        StreamChunk(StreamEvent.THINKING_STOP, {"text": thinking, "block": block}),
        StreamChunk(StreamEvent.TEXT_DELTA, {"text": text}),
        StreamChunk(StreamEvent.TURN_DELTA, {"stop_reason": "end_turn"}),
        StreamChunk(StreamEvent.USAGE, {"input_tokens": 10, "output_tokens": 5}),
        StreamChunk(StreamEvent.TURN_STOP),
    ]


def _tool_turn(*, tool_use_id: str, name: str, tool_input: dict) -> list[StreamChunk]:
    """A scripted assistant turn that calls a tool and stops (tool_use)."""
    from cadless.llm.types import ContentBlock

    block = ContentBlock.of_tool_use(id=tool_use_id, name=name, input=tool_input)
    return [
        StreamChunk(StreamEvent.TURN_START),
        StreamChunk(
            StreamEvent.TOOL_USE_STOP,
            {"id": tool_use_id, "name": name, "input": tool_input, "block": block},
        ),
        StreamChunk(StreamEvent.TURN_DELTA, {"stop_reason": "tool_use"}),
        StreamChunk(StreamEvent.USAGE, {"input_tokens": 10, "output_tokens": 5}),
        StreamChunk(StreamEvent.TURN_STOP),
    ]


class ScriptedProvider(FakeChatProvider):
    """A fake that returns a *different* scripted turn on each ``stream_turn`` call.

    The base ``FakeChatProvider`` replays one fixed script forever; a multi-turn
    agent loop needs the model's reply to change after it sees a tool_result, so
    this subclass pops the next turn-script from a queue.
    """

    def __init__(self, turns: Sequence[list[StreamChunk]]) -> None:
        super().__init__()
        self._turns = list(turns)
        self._i = 0

    def stream_turn(self, **kwargs) -> Iterator[StreamChunk]:
        # Snapshot messages — the agent mutates the live list across turns.
        kwargs = {**kwargs, "messages": list(kwargs["messages"])}
        self.calls.append(kwargs)
        turn = self._turns[min(self._i, len(self._turns) - 1)]
        self._i += 1
        yield from turn


class CapProvider(ScriptedProvider):
    """A scripted provider whose capabilities are configurable per test."""

    def __init__(self, turns: Sequence[list[StreamChunk]], *, caps: Capabilities) -> None:
        super().__init__(turns)
        self._caps = caps

    def capabilities(self, model: str) -> Capabilities:
        return self._caps


class LoopForeverProvider(FakeChatProvider):
    """A fake that asks for the same tool on every turn — never says end_turn."""

    def __init__(self, *, tool_input: dict) -> None:
        super().__init__()
        self._input = tool_input
        self._n = 0

    def stream_turn(self, **kwargs) -> Iterator[StreamChunk]:
        kwargs = {**kwargs, "messages": list(kwargs["messages"])}
        self.calls.append(kwargs)
        self._n += 1
        # Vary the tool_use id each turn so this isn't caught by the debounce —
        # only the iteration cap can stop it.
        yield from _tool_turn(
            tool_use_id=f"tu-{self._n}", name="generate_model", tool_input=self._input
        )


# --- tool-context spies -----------------------------------------------------


class SpyPipeline:
    """Stand-in for the CAD pipeline; records calls, returns a canned result."""

    def __init__(self, guide=None) -> None:
        self.calls: list[tuple[str, str | None]] = []
        self.groundings: list[str | None] = []
        self.scales: list[float] = []
        self.guide = guide

    def run(
        self,
        intent,
        export_dir=None,
        on_progress=None,
        prior_code=None,
        grounding=None,
        images=(),
        on_reading=None,
        assembly=None,
        export_scale=1.0,
    ):
        from cadless.pipeline import GenerationResult

        self.calls.append((intent, prior_code))
        self.scales.append(export_scale)
        self.groundings.append(grounding)
        return GenerationResult(
            ok=True,
            intent=intent,
            code='params = {"size": 10}\nresult = None\n',
            volume=1000.0,
            bbox=(10, 10, 10),
            glb_path="/tmp/model.glb",
            parameters={"size": 10},
            guide=self.guide,
        )


def test_the_loop_refuses_an_image_a_blind_model_cannot_read():
    """The backstop on the other entry point.

    A chat turn is refused at the request boundary, so this is unreachable from
    HTTP. It is here for anything driving the loop directly, which would otherwise
    hand the picture to a vendor and get back that vendor's word for "malformed".
    """
    from cadless.llm.provider import ImagesUnsupported
    from cadless.llm.types import ContentBlock

    provider = CapProvider(
        [_text_turn("never reached")],
        caps=Capabilities(supports_thinking=False, supports_images=False),
    )
    context = _context()
    context.images = [ContentBlock.of_image(data="aGVsbG8=", media_type="image/png")]
    agent = Agent(provider=provider, model="fake-model")

    try:
        agent.run_turn(user_text="build this", context=context)
    except ImagesUnsupported:
        pass
    else:  # pragma: no cover - the assertion below is the failure report
        raise AssertionError("an image reached a model that cannot read one")
    assert provider.calls == []  # refused before anything was sent


def _context(
    pipeline=None, reparametrize=None, grounding=None, assembly=None, inherited_assembly=None
) -> ToolContext:
    return ToolContext(
        pipeline=pipeline or SpyPipeline(),
        reparametrize=reparametrize,
        current_code='params = {"size": 10}\nresult = None\n',
        current_params={"size": 10},
        grounding=grounding,
        assembly=assembly,
        inherited_assembly=inherited_assembly,
    )


# --- (a) scripted tool_use -> tool_result -> end_turn -----------------------


def test_scripted_tool_use_then_end_turn_executes_tool_and_terminates():
    pipeline = SpyPipeline()
    provider = ScriptedProvider(
        [
            _tool_turn(
                tool_use_id="tu-1",
                name="generate_model",
                tool_input={"spec": "a 10mm cube"},
            ),
            _text_turn("Done — here's your cube."),
        ]
    )
    agent = Agent(provider=provider, model="fake-model")
    result = agent.run_turn(user_text="make a 10mm cube", context=_context(pipeline=pipeline))

    assert isinstance(result, AgentResult)
    # The tool actually ran against the pipeline.
    assert pipeline.calls == [("a 10mm cube", None)]
    # The loop terminated on end_turn (exactly 2 provider turns: tool, then text).
    assert len(provider.calls) == 2
    assert result.stop_reason == "end_turn"
    # Assembled blocks include the tool_use, its tool_result, and the final text.
    kinds = [b.kind for b in result.blocks]
    assert "tool_use" in kinds
    assert "tool_result" in kinds
    assert kinds[-1] == "text"
    assert "Done" in result.blocks[-1].text


# --- (b) iteration cap stops an infinite loop -------------------------------


def test_infinite_tool_loop_stopped_at_iteration_cap():
    pipeline = SpyPipeline()
    provider = LoopForeverProvider(tool_input={"spec": "a cube"})
    agent = Agent(provider=provider, model="fake-model", max_tool_iters=6)
    result = agent.run_turn(user_text="loop forever", context=_context(pipeline=pipeline))

    # Stopped at the cap, not by end_turn.
    assert result.stopped_on_cap is True
    # At most ``max_tool_iters`` tool executions happened.
    assert len(pipeline.calls) <= 6
    # The provider was not called unboundedly.
    assert len(provider.calls) <= 7


# --- (c) identical repeated tool calls are debounced ------------------------


def test_identical_repeated_tool_calls_are_debounced():
    pipeline = SpyPipeline()
    same = {"spec": "a 10mm cube"}
    provider = ScriptedProvider(
        [
            _tool_turn(tool_use_id="tu-1", name="generate_model", tool_input=same),
            _tool_turn(tool_use_id="tu-2", name="generate_model", tool_input=same),
            _text_turn("ok"),
        ]
    )
    agent = Agent(provider=provider, model="fake-model")
    result = agent.run_turn(user_text="cube", context=_context(pipeline=pipeline))

    # The pipeline ran only ONCE despite two identical tool calls.
    assert len(pipeline.calls) == 1
    # The second (debounced) call still produced a tool_result block (an error one)
    # so the transcript stays well-formed for the provider.
    tool_results = [b for b in result.blocks if b.kind == "tool_result"]
    assert len(tool_results) == 2
    assert any(b.is_error for b in tool_results)


class _DeniedPipeline(SpyPipeline):
    """A pipeline whose run raises what a run raises where the artifacts
    directory cannot be written."""

    def run(self, intent, export_dir=None, **_):
        raise PermissionError(13, "Permission denied", "/srv/data/artifacts/161")


def test_a_tool_that_raises_naming_a_server_directory_is_told_without_it():
    # The stored block, the stream and the model are all told the same text,
    # so the model is never shown a directory to repeat.
    provider = ScriptedProvider(
        [
            _tool_turn(tool_use_id="tu-1", name="generate_model", tool_input={"spec": "a cube"}),
            _text_turn("done"),
        ]
    )
    agent = Agent(provider=provider, model="fake-model")
    events = list(agent.stream_turn(user_text="cube", context=_context(_DeniedPipeline())))

    said = "PermissionError: [Errno 13] Permission denied: '161'"
    (streamed,) = [e.data for e in events if e.kind == "tool_result"]
    assert streamed["error"] == said
    result = next(e for e in events if e.kind == "turn_end").data["result"]
    (kept,) = [b for b in result.blocks if b.kind == "tool_result"]
    assert kept.content == said
    assert "/srv/data" not in repr(provider.calls[1]["messages"])


def test_the_directory_a_tool_s_failure_loses_is_logged(caplog):
    provider = ScriptedProvider(
        [
            _tool_turn(tool_use_id="tu-1", name="generate_model", tool_input={"spec": "a cube"}),
            _text_turn("done"),
        ]
    )
    agent = Agent(provider=provider, model="fake-model")
    with caplog.at_level(logging.WARNING, logger="cadless.agent"):
        list(agent.stream_turn(user_text="cube", context=_context(_DeniedPipeline())))

    assert "/srv/data/artifacts/161" in caplog.text


# --- (d) set_parameters uses reparametrize, no model/pipeline call ----------


def test_set_parameters_uses_reparametrize_without_model_call():
    calls: list[dict] = []

    def fake_reparametrize(code: str, params: dict) -> dict:
        calls.append(params)
        return {
            "ok": True,
            "code": code,
            "parameters": {**{"size": 10}, **params},
            "volume": 8000.0,
            "bbox": (20, 20, 20),
            "glb_path": "/tmp/reparam.glb",
        }

    pipeline = SpyPipeline()
    provider = ScriptedProvider(
        [
            _tool_turn(
                tool_use_id="tu-1",
                name="set_parameters",
                tool_input={"params": {"size": 20}},
            ),
            _text_turn("resized"),
        ]
    )
    agent = Agent(provider=provider, model="fake-model")
    ctx = _context(pipeline=pipeline, reparametrize=fake_reparametrize)
    result = agent.run_turn(user_text="make it 20", context=ctx)

    # reparametrize was used with the override...
    assert calls == [{"size": 20}]
    # ...and the LLM-backed pipeline was NOT called for set_parameters.
    assert pipeline.calls == []
    assert result.stop_reason == "end_turn"


# --- registry + prompt assembly --------------------------------------------


def test_build_tools_registers_all_tools():
    tools = build_tools()
    names = {t.name for t in tools}
    assert names == {
        "generate_model",
        "edit_model",
        "set_parameters",
        "ask_clarification",
        "submit_plan",
    }
    assert all(isinstance(t, ToolDef) for t in tools)


def test_edit_model_tool_description_demands_surgical_preserving_edit():
    """the edit_model tool must steer the model to a minimal edit.

    Regression for the over-simplification bug — the tool description (which the
    model reads when choosing a tool) must say the edit is surgical/preserving and
    point pure-dimension changes at set_parameters.
    """
    edit = next(t for t in build_tools() if t.name == "edit_model")
    desc = edit.description.lower()
    assert "surgical" in desc or "minimal" in desc
    assert "preserve" in desc or "preserves" in desc or "identical" in desc
    assert "set_parameters" in desc


def test_operating_instructions_demand_surgical_edit_for_edit_model():
    """The system-prompt operating rules echo the surgical-edit mandate."""
    from cadless.agent import build_agent_system_prompt

    prompt = build_agent_system_prompt().lower()
    assert "surgical edit" in prompt
    assert "small request must yield a small diff" in prompt


def test_edit_model_passes_current_code_as_prior_code():
    pipeline = SpyPipeline()
    provider = ScriptedProvider(
        [
            _tool_turn(
                tool_use_id="tu-1",
                name="edit_model",
                tool_input={"change": "make the hole bigger"},
            ),
            _text_turn("edited"),
        ]
    )
    agent = Agent(provider=provider, model="fake-model")
    ctx = _context(pipeline=pipeline)
    agent.run_turn(user_text="edit it", context=ctx)

    # edit_model refines the *current* code (prior_code is threaded through).
    assert pipeline.calls == [("make the hole bigger", ctx.current_code)]
    # grounding is for FRESH generation only — never the refine path.
    assert pipeline.groundings == [None]


def test_generate_model_threads_context_grounding_into_pipeline():
    """ToolContext.grounding reaches pipeline.run for generate_model."""
    pipeline = SpyPipeline()
    provider = ScriptedProvider(
        [
            _tool_turn(
                tool_use_id="tu-1",
                name="generate_model",
                tool_input={"spec": "a 10mm cube"},
            ),
            _text_turn("done"),
        ]
    )
    agent = Agent(provider=provider, model="fake-model")
    ctx = _context(pipeline=pipeline, grounding="SOME GROUNDING")
    agent.run_turn(user_text="make a cube", context=ctx)

    assert pipeline.calls == [("a 10mm cube", None)]
    assert pipeline.groundings == ["SOME GROUNDING"]


# --- ask_clarification: blocking turn + 3-question cap ------------


def _clarify_turn(*, tool_use_id: str, questions: list[dict]) -> list[StreamChunk]:
    """A scripted assistant turn that calls ``ask_clarification`` and stops."""
    from cadless.llm.types import ContentBlock

    tool_input = {"questions": questions}
    block = ContentBlock.of_tool_use(id=tool_use_id, name="ask_clarification", input=tool_input)
    return [
        StreamChunk(StreamEvent.TURN_START),
        StreamChunk(
            StreamEvent.TOOL_USE_STOP,
            {
                "id": tool_use_id,
                "name": "ask_clarification",
                "input": tool_input,
                "block": block,
            },
        ),
        StreamChunk(StreamEvent.TURN_DELTA, {"stop_reason": "tool_use"}),
        StreamChunk(StreamEvent.USAGE, {"input_tokens": 10, "output_tokens": 5}),
        StreamChunk(StreamEvent.TURN_STOP),
    ]


def test_ask_clarification_ends_the_turn_and_does_not_continue():
    pipeline = SpyPipeline()
    # A second turn is scripted but must NEVER be consumed: clarification is
    # terminal — the loop ends awaiting the user's reply.
    provider = ScriptedProvider(
        [
            _clarify_turn(
                tool_use_id="tu-1",
                questions=[{"text": "Metric or imperial?", "options": ["mm", "in"]}],
            ),
            _text_turn("should not be reached"),
        ]
    )
    agent = Agent(provider=provider, model="fake-model")
    result = agent.run_turn(user_text="make a bolt", context=_context(pipeline=pipeline))

    # The loop ended the turn on the clarification (no auto-continue): exactly ONE
    # provider call, and the pipeline never ran.
    assert len(provider.calls) == 1
    assert pipeline.calls == []
    assert result.stop_reason == "clarification"


def test_ask_clarification_persists_a_clarification_block_with_questions():
    provider = ScriptedProvider(
        [
            _clarify_turn(
                tool_use_id="tu-1",
                questions=[
                    {"text": "Metric or imperial?", "options": ["mm", "in"]},
                    {"text": "Through-hole or blind?"},
                ],
            ),
        ]
    )
    agent = Agent(provider=provider, model="fake-model")
    result = agent.run_turn(user_text="make a bolt", context=_context())

    clar = [b for b in result.blocks if b.kind == "clarification"]
    assert len(clar) == 1
    questions = clar[0].input["questions"]
    assert [q["text"] for q in questions] == [
        "Metric or imperial?",
        "Through-hole or blind?",
    ]
    assert questions[0]["options"] == ["mm", "in"]


def test_ask_clarification_truncates_to_three_questions():
    five = [{"text": f"Q{i}?"} for i in range(5)]
    provider = ScriptedProvider([_clarify_turn(tool_use_id="tu-1", questions=five)])
    agent = Agent(provider=provider, model="fake-model")
    result = agent.run_turn(user_text="ambiguous", context=_context())

    clar = next(b for b in result.blocks if b.kind == "clarification")
    questions = clar.input["questions"]
    # Hard cap: at most 3 questions survive.
    assert len(questions) == 3
    assert [q["text"] for q in questions] == ["Q0?", "Q1?", "Q2?"]


def test_stream_turn_emits_clarification_event_and_ends_turn():
    provider = ScriptedProvider(
        [
            _clarify_turn(
                tool_use_id="tu-1",
                questions=[{"text": "Round or square?", "options": ["round", "square"]}],
            ),
            _text_turn("should not be reached"),
        ]
    )
    agent = Agent(provider=provider, model="fake-model")
    events = list(agent.stream_turn(user_text="make a tube", context=_context()))

    kinds = [e.kind for e in events]
    assert "clarification" in kinds
    clar = next(e for e in events if e.kind == "clarification")
    assert clar.data["questions"][0]["text"] == "Round or square?"
    assert clar.data["questions"][0]["options"] == ["round", "square"]
    end = next(e for e in events if e.kind == "turn_end")
    assert end.data["stop_reason"] == "clarification"
    # Terminal: only one provider turn consumed.
    assert len(provider.calls) == 1


def test_system_prompt_extends_cad_prompt_with_operating_instructions():
    from cadless.agent import build_agent_system_prompt
    from cadless.system_prompt import SYSTEM_PROMPT

    prompt = build_agent_system_prompt()
    # Extends, not replaces, the static CAD system prompt.
    assert SYSTEM_PROMPT in prompt
    # Mentions the tools so the model knows when to use each.
    assert "generate_model" in prompt
    assert "edit_model" in prompt
    assert "set_parameters" in prompt


def test_replay_persisted_blocks_are_sent_as_neutral_messages():
    from cadless.llm.types import ContentBlock

    prior = [
        Message(role="user", content=[ContentBlock.of_text("earlier request")]),
        Message(role="assistant", content=[ContentBlock.of_text("earlier reply")]),
    ]
    provider = ScriptedProvider([_text_turn("hi")])
    agent = Agent(provider=provider, model="fake-model")
    agent.run_turn(user_text="now this", history=prior, context=_context())

    sent: Sequence[Message] = provider.calls[0]["messages"]
    # History replayed first, then the new user turn.
    assert sent[0].content[0].text == "earlier request"
    assert sent[1].content[0].text == "earlier reply"
    assert sent[-1].role == "user"
    # The new user message's text block carries the user's request (a current-model
    # context block may precede it).
    assert "now this" in sent[-1].content[-1].text


def test_current_model_summarized_into_context_block():
    provider = ScriptedProvider([_text_turn("ok")])
    agent = Agent(provider=provider, model="fake-model")
    ctx = _context()
    agent.run_turn(user_text="what is the current model?", context=ctx)

    sent: Sequence[Message] = provider.calls[0]["messages"]
    blob = "\n".join(b.text or "" for m in sent for b in m.content if b.kind == "text")
    # The current code + params are summarized somewhere in the replayed context.
    assert "size" in blob
    assert 'params = {"size": 10}' in blob or "size" in blob


# --- submit_plan: ordered plan before acting ---------------------


def _plan_turn(*, tool_use_id: str, steps: list[str]) -> list[StreamChunk]:
    """A scripted assistant turn that calls ``submit_plan`` and stops (tool_use)."""
    from cadless.llm.types import ContentBlock

    tool_input = {"steps": steps}
    block = ContentBlock.of_tool_use(id=tool_use_id, name="submit_plan", input=tool_input)
    return [
        StreamChunk(StreamEvent.TURN_START),
        StreamChunk(
            StreamEvent.TOOL_USE_STOP,
            {
                "id": tool_use_id,
                "name": "submit_plan",
                "input": tool_input,
                "block": block,
            },
        ),
        StreamChunk(StreamEvent.TURN_DELTA, {"stop_reason": "tool_use"}),
        StreamChunk(StreamEvent.USAGE, {"input_tokens": 10, "output_tokens": 5}),
        StreamChunk(StreamEvent.TURN_STOP),
    ]


def test_submit_plan_is_registered_as_a_tool():
    names = {t.name for t in build_tools()}
    assert "submit_plan" in names


def test_submit_plan_persists_an_ordered_plan_block_and_continues():
    """A plan is NOT terminal: it persists a `plan` block, then the loop acts."""
    pipeline = SpyPipeline()
    provider = ScriptedProvider(
        [
            _plan_turn(tool_use_id="tu-0", steps=["base plate", "bolt circle"]),
            _tool_turn(
                tool_use_id="tu-1",
                name="generate_model",
                tool_input={"spec": "a flange"},
            ),
            _text_turn("Done — built your flange."),
        ]
    )
    agent = Agent(provider=provider, model="fake-model")
    result = agent.run_turn(user_text="make a flange", context=_context(pipeline=pipeline))

    # The plan did not end the turn: the action tool still ran afterwards.
    assert pipeline.calls == [("a flange", None)]
    assert result.stop_reason == "end_turn"

    plans = [b for b in result.blocks if b.kind == "plan"]
    assert len(plans) == 1
    assert plans[0].input["steps"] == ["base plate", "bolt circle"]

    # The plan block precedes the action tool_use (generate_model) that acts on it.
    plan_idx = next(i for i, b in enumerate(result.blocks) if b.kind == "plan")
    action_idx = next(
        i
        for i, b in enumerate(result.blocks)
        if b.kind == "tool_use" and b.name == "generate_model"
    )
    assert plan_idx < action_idx


def test_stream_turn_emits_plan_event_before_tool_start():
    pipeline = SpyPipeline()
    provider = ScriptedProvider(
        [
            _plan_turn(tool_use_id="tu-0", steps=["sketch", "extrude", "fillet"]),
            _tool_turn(
                tool_use_id="tu-1",
                name="generate_model",
                tool_input={"spec": "a bracket"},
            ),
            _text_turn("done"),
        ]
    )
    agent = Agent(provider=provider, model="fake-model")
    events = list(
        agent.stream_turn(user_text="make a bracket", context=_context(pipeline=pipeline))
    )
    kinds = [e.kind for e in events]

    assert "plan" in kinds
    plan = next(e for e in events if e.kind == "plan")
    assert plan.data["steps"] == ["sketch", "extrude", "fillet"]
    # Ordering: the plan event is emitted BEFORE the action card's tool_start.
    assert kinds.index("plan") < kinds.index("tool_start")


def test_plan_is_optional_trivial_turn_omits_it_without_error():
    """A trivial turn that never calls submit_plan produces no plan block/event."""
    pipeline = SpyPipeline()
    provider = ScriptedProvider(
        [
            _tool_turn(
                tool_use_id="tu-1",
                name="generate_model",
                tool_input={"spec": "a cube"},
            ),
            _text_turn("done"),
        ]
    )
    agent = Agent(provider=provider, model="fake-model")
    events = list(agent.stream_turn(user_text="make a cube", context=_context(pipeline=pipeline)))
    assert all(e.kind != "plan" for e in events)
    result = next(e for e in events if e.kind == "turn_end").data["result"]
    assert all(b.kind != "plan" for b in result.blocks)
    assert result.stop_reason == "end_turn"


def test_submit_plan_drops_blank_steps():
    provider = ScriptedProvider(
        [
            _plan_turn(tool_use_id="tu-0", steps=["real", "  ", "", "second"]),
            _tool_turn(
                tool_use_id="tu-1",
                name="generate_model",
                tool_input={"spec": "x"},
            ),
            _text_turn("done"),
        ]
    )
    agent = Agent(provider=provider, model="fake-model")
    result = agent.run_turn(user_text="x", context=_context())
    plan = next(b for b in result.blocks if b.kind == "plan")
    assert plan.input["steps"] == ["real", "second"]


def _built_with_guide(guide):
    """One ordinary build turn, whose pipeline returns ``guide`` on the result."""
    pipeline = SpyPipeline(guide=guide)
    provider = ScriptedProvider(
        [
            _tool_turn(
                tool_use_id="tu-1",
                name="generate_model",
                tool_input={"spec": "a long bracket"},
            ),
            _text_turn("done"),
        ]
    )
    agent = Agent(provider=provider, model="fake-model")
    return agent.run_turn(user_text="a long bracket", context=_context(pipeline=pipeline))


def test_a_built_assembly_puts_its_guide_in_the_transcript():
    # Persisted as a block rather than streamed: a guide is worth keeping, and
    # keeping it is what puts it back in front of a reader after a reload.
    result = _built_with_guide(
        {"parts": ["base", "arm"], "steps": ["Start with base.", "Fit arm to base."], "frames": 2}
    )
    guides = [b for b in result.blocks if b.kind == "guide"]
    assert len(guides) == 1
    assert guides[0].input["parts"] == ["base", "arm"]
    assert guides[0].input["steps"] == ["Start with base.", "Fit arm to base."]
    assert guides[0].input["frames"] == 2


def test_the_guide_follows_the_build_it_describes():
    result = _built_with_guide({"parts": ["base", "arm"], "steps": ["Start with base."]})
    kinds = [b.kind for b in result.blocks]
    assert kinds.index("tool_result") < kinds.index("guide")


def test_a_build_with_no_guide_adds_no_block():
    assert all(b.kind != "guide" for b in _built_with_guide(None).blocks)


@pytest.mark.parametrize(
    "guide",
    [
        {"steps": []},
        {"parts": ["base"]},
        {"steps": ["", None]},
        "not a guide at all",
        [],
    ],
)
def test_a_guide_that_cannot_be_read_costs_no_more_than_itself(guide):
    # It crosses the tool boundary as plain JSON. A turn that built a working set
    # of parts must not fail over the shape of the sentence describing them.
    result = _built_with_guide(guide)
    assert result.stop_reason == "end_turn"
    assert all(b.kind != "guide" for b in result.blocks)


def test_the_streaming_path_carries_the_guide_too():
    # Two loops in this module assemble blocks, and only one of them is what the
    # chat route runs. A guide wired into the other alone passes every test above
    # and reaches no reader -- which is what happened while this was written.
    pipeline = SpyPipeline(guide={"parts": ["base", "arm"], "steps": ["Start with base."]})
    provider = ScriptedProvider(
        [
            _tool_turn(tool_use_id="tu-1", name="generate_model", tool_input={"spec": "a bracket"}),
            _text_turn("done"),
        ]
    )
    agent = Agent(provider=provider, model="fake-model")
    events = list(agent.stream_turn(user_text="a bracket", context=_context(pipeline=pipeline)))
    end = next(e for e in events if e.kind == "turn_end")
    guides = [b for b in end.data["result"].blocks if b.kind == "guide"]
    assert len(guides) == 1
    assert guides[0].input["steps"] == ["Start with base."]


def test_the_guide_is_never_replayed_to_the_provider():
    # A terminal artifact for the reader, like plan. Put back into the turn's
    # next message it would read as something the model itself had said about
    # the build.
    pipeline = SpyPipeline(guide={"parts": ["base"], "steps": ["Start with base."]})
    provider = ScriptedProvider(
        [
            _tool_turn(tool_use_id="tu-1", name="generate_model", tool_input={"spec": "a bracket"}),
            _text_turn("done"),
        ]
    )
    agent = Agent(provider=provider, model="fake-model")
    result = agent.run_turn(user_text="a bracket", context=_context(pipeline=pipeline))
    replayed = [b.kind for message in result.messages for b in (message.content or [])]
    assert "guide" not in replayed


def test_provider_protocol_only_imports_no_vendor_sdk():
    """The agent module must not *import* boto3 or anthropic (only the llm seam).

    Prose in docstrings may name the vendors; what's forbidden is a real import,
    so we inspect the module's AST import nodes rather than the raw source text.
    """
    import ast
    import inspect

    import cadless.agent as agent_mod

    tree = ast.parse(inspect.getsource(agent_mod))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "boto3" not in imported
    assert "anthropic" not in imported


def test_capabilities_gate_does_not_break_offline_run():
    # A provider with permissive capabilities runs cleanly offline.
    provider = ScriptedProvider([_text_turn("ok")])
    assert isinstance(provider.capabilities("fake-model"), Capabilities)
    agent = Agent(provider=provider, model="fake-model")
    out = agent.run_turn(user_text="hi", context=_context())
    assert out.stop_reason == "end_turn"
    # The agent passed neutral TurnParams + tools to the provider.
    assert isinstance(provider.calls[0]["params"], TurnParams)
    assert all(isinstance(t, ToolDef) for t in provider.calls[0]["tools"])


# --- thinking: capability gating + tool_choice constraint --------


def test_thinking_requested_only_when_capabilities_support_it():
    """``params.thinking`` is True iff the model reports ``supports_thinking``."""
    yes = CapProvider([_text_turn("ok")], caps=Capabilities(supports_thinking=True))
    Agent(provider=yes, model="m").run_turn(user_text="hi", context=_context())
    assert yes.calls[0]["params"].thinking is True

    no = CapProvider([_text_turn("ok")], caps=Capabilities(supports_thinking=False))
    Agent(provider=no, model="m").run_turn(user_text="hi", context=_context())
    assert no.calls[0]["params"].thinking is False


def test_tool_choice_not_forced_while_thinking_is_on():
    """While thinking is on, ``tool_choice`` is NOT forced (no 'any' constraint).

    Forcing tool_choice is incompatible with extended thinking, so the loop must
    leave it unset (``None``) when thinking is enabled, even though tools are
    offered.
    """
    provider = CapProvider(
        [_text_turn("ok")],
        caps=Capabilities(supports_thinking=True, supports_tool_choice=True),
    )
    Agent(provider=provider, model="m").run_turn(user_text="hi", context=_context())
    params = provider.calls[0]["params"]
    assert params.thinking is True
    assert params.tool_choice != "any"
    assert params.tool_choice is None


def test_streamed_thinking_block_round_trips_verbatim_via_provider_raw():
    """A ``thinking`` block is persisted with its provider_raw replayed unchanged.

    The block the agent records must carry the EXACT ``provider_raw`` the provider
    emitted (signature included) — never reserialized from ``text``.
    """
    provider = ScriptedProvider([_thinking_then_text_turn("reasoning here", "answer")])
    result = Agent(provider=provider, model="m").run_turn(user_text="hi", context=_context())
    thinking = [b for b in result.blocks if b.kind == "thinking"]
    assert len(thinking) == 1
    blk = thinking[0]
    assert blk.provider == "bedrock"
    # provider_raw preserved byte-for-byte (signature intact), NOT rebuilt.
    assert blk.provider_raw == {
        "reasoningContent": {"reasoningText": {"text": "reasoning here", "signature": "sig-xyz"}}
    }


def test_stream_turn_surfaces_thinking_delta_events():
    """``Agent.stream_turn`` emits a ``thinking_delta`` UI event per reasoning chunk."""
    provider = ScriptedProvider([_thinking_then_text_turn("pondering", "answer")])
    agent = Agent(provider=provider, model="m")
    events = list(agent.stream_turn(user_text="hi", context=_context()))
    deltas = [e for e in events if e.kind == "thinking_delta"]
    assert deltas and deltas[0].data["text"] == "pondering"
    # The persisted blocks (carried on turn_end) include the verbatim thinking block.
    end = [e for e in events if e.kind == "turn_end"][-1]
    blocks = end.data["result"].blocks
    assert any(b.kind == "thinking" and b.provider == "bedrock" for b in blocks)


# --- mid-run message queuing / steer -----------------------------


def test_steer_message_injected_at_next_iteration_boundary():
    """A steer message queued mid-turn is injected before the next model call.

    The provider runs three iterations (two tool calls, then text). A steer
    source yields one message; the loop must inject it as a user turn at a
    boundary, so a *later* provider call sees it in its ``messages``.
    """
    pipeline = SpyPipeline()
    provider = ScriptedProvider(
        [
            _tool_turn(tool_use_id="tu-1", name="generate_model", tool_input={"spec": "a"}),
            _tool_turn(tool_use_id="tu-2", name="edit_model", tool_input={"change": "b"}),
            _text_turn("done"),
        ]
    )
    # The steer message "arrives" only after the first boundary poll, modelling a
    # user who types mid-stream (the registry-backed source behaves the same way).
    polls = {"n": 0}

    def steer() -> str | None:
        polls["n"] += 1
        if polls["n"] == 2:
            return "actually make it red"
        return None

    agent = Agent(provider=provider, model="fake-model")
    result = agent.run_turn(
        user_text="make a part", context=_context(pipeline=pipeline), steer=steer
    )

    # The injected steer text reached the model: some later provider call's
    # messages contain a user block carrying the steer text.
    def _has_steer(call) -> bool:
        for msg in call["messages"]:
            if msg.role != "user":
                continue
            for block in msg.content:
                if block.kind == "text" and "actually make it red" in (block.text or ""):
                    return True
        return False

    assert any(_has_steer(c) for c in provider.calls)
    # The steer message is persisted in order as a neutral user text block,
    # appearing AFTER the first tool_result and BEFORE the final assistant text.
    steer_idx = next(
        i
        for i, b in enumerate(result.blocks)
        if b.kind == "text" and "actually make it red" in (b.text or "")
    )
    first_tool_result_idx = next(i for i, b in enumerate(result.blocks) if b.kind == "tool_result")
    last_text_idx = max(
        i for i, b in enumerate(result.blocks) if b.kind == "text" and "done" in (b.text or "")
    )
    assert first_tool_result_idx < steer_idx < last_text_idx
    assert result.stop_reason == "end_turn"


def test_steer_source_drained_once_consumed():
    """A steer message is consumed exactly once (not re-injected every boundary)."""
    pipeline = SpyPipeline()
    provider = ScriptedProvider(
        [
            _tool_turn(tool_use_id="tu-1", name="generate_model", tool_input={"spec": "a"}),
            _tool_turn(tool_use_id="tu-2", name="edit_model", tool_input={"change": "b"}),
            _text_turn("done"),
        ]
    )
    steer = ListSteerSource(["one steer only"])
    agent = Agent(provider=provider, model="fake-model")
    result = agent.run_turn(user_text="go", context=_context(pipeline=pipeline), steer=steer)
    injected = [b for b in result.blocks if b.kind == "text" and "one steer only" in (b.text or "")]
    assert len(injected) == 1


def test_steer_does_not_bypass_iteration_cap():
    """Steering must never let a turn exceed the hard tool-iteration cap."""
    pipeline = SpyPipeline()
    provider = LoopForeverProvider(tool_input={"spec": "a cube"})
    # A steer source that keeps offering messages forever must NOT extend the loop.
    steer = ListSteerSource(["steer"] * 100)
    agent = Agent(provider=provider, model="fake-model", max_tool_iters=4)
    result = agent.run_turn(user_text="loop", context=_context(pipeline=pipeline), steer=steer)
    assert result.stopped_on_cap is True
    assert len(pipeline.calls) <= 4


def test_stream_turn_emits_steer_event_when_injected():
    """``Agent.stream_turn`` surfaces an injected steer message as a UI event."""
    provider = ScriptedProvider(
        [
            _tool_turn(tool_use_id="tu-1", name="generate_model", tool_input={"spec": "a"}),
            _text_turn("done"),
        ]
    )
    steer = ListSteerSource(["steer me"])
    agent = Agent(provider=provider, model="fake-model")
    events = list(agent.stream_turn(user_text="go", context=_context(), steer=steer))
    steered = [e for e in events if e.kind == "steer"]
    assert steered and steered[0].data["text"] == "steer me"


# --- stopping a turn at its next boundary -----------------------------------


def _turn_end(events):
    return [e for e in events if e.kind == "turn_end"][-1]


def _closing_text(events) -> str:
    return [e for e in events if e.kind == "text_delta"][-1].data["text"]


def test_a_stop_before_the_first_call_makes_no_model_call():
    provider = ScriptedProvider([_text_turn("never sent")])
    agent = Agent(provider=provider, model="m")

    events = list(agent.stream_turn(user_text="go", context=_context(), stop=lambda: True))

    assert provider.calls == []
    assert _turn_end(events).data["stop_reason"] == STOPPED_STOP
    assert _closing_text(events) == "\n\nStopped before anything was built."


def test_a_stop_during_the_model_call_runs_none_of_the_tools_it_asked_for():
    """The call that was running when the user stopped finishes; its build does not run."""
    pipeline = SpyPipeline()
    provider = ScriptedProvider(
        [
            _tool_turn(tool_use_id="tu-1", name="generate_model", tool_input={"spec": "a"}),
            _text_turn("never sent"),
        ]
    )
    agent = Agent(provider=provider, model="m")

    events = list(
        agent.stream_turn(
            user_text="go",
            context=_context(pipeline=pipeline),
            stop=lambda: len(provider.calls) >= 1,
        )
    )

    assert len(provider.calls) == 1
    assert pipeline.calls == []
    assert not [e for e in events if e.kind == "tool_start"]
    assert _turn_end(events).data["stop_reason"] == STOPPED_STOP


def test_a_stop_during_a_build_makes_no_further_model_call():
    pipeline = SpyPipeline()
    provider = ScriptedProvider(
        [
            _tool_turn(tool_use_id="tu-1", name="generate_model", tool_input={"spec": "a"}),
            _text_turn("never sent"),
        ]
    )
    agent = Agent(provider=provider, model="m")

    events = list(
        agent.stream_turn(
            user_text="go",
            context=_context(pipeline=pipeline),
            stop=lambda: len(pipeline.calls) >= 1,
        )
    )

    assert len(pipeline.calls) == 1
    assert len(provider.calls) == 1
    assert _turn_end(events).data["stop_reason"] == STOPPED_STOP
    assert _closing_text(events) == "\n\nStopped. Kept the last build."
    # The closing line is persisted with the turn, so a reload reads it too.
    assert _turn_end(events).data["result"].blocks[-1].text == "\n\nStopped. Kept the last build."


def test_a_stop_between_two_tools_skips_the_second():
    pipeline = SpyPipeline()
    two_builds = [
        StreamChunk(StreamEvent.TURN_START),
        *_tool_turn(tool_use_id="tu-1", name="generate_model", tool_input={"spec": "a"})[1:2],
        *_tool_turn(tool_use_id="tu-2", name="edit_model", tool_input={"change": "b"})[1:],
    ]
    provider = ScriptedProvider([two_builds, _text_turn("never sent")])
    agent = Agent(provider=provider, model="m")

    events = list(
        agent.stream_turn(
            user_text="go",
            context=_context(pipeline=pipeline),
            stop=lambda: len(pipeline.calls) >= 1,
        )
    )

    assert len(pipeline.calls) == 1
    assert [e.data["tool"] for e in events if e.kind == "tool_start"] == ["generate_model"]
    assert _turn_end(events).data["stop_reason"] == STOPPED_STOP


# --- attempt-count + stage surfacing / same-stage escalation ------


class FailingPipeline:
    """Stand-in pipeline whose every run fails at a fixed final stage.

    Records calls and returns a multi-attempt :class:`GenerationResult` whose
    last attempt failed at ``stage`` — the shape the repair loop produces when it
    burns its budget without converging.
    """

    def __init__(self, *, stage: str = "execute", attempts: int = 3) -> None:
        self._stage = stage
        self._attempts = attempts
        self.calls: list[tuple[str, str | None]] = []

    def run(
        self,
        intent,
        export_dir=None,
        on_progress=None,
        prior_code=None,
        grounding=None,
        images=(),
        on_reading=None,
        assembly=None,
        export_scale=1.0,
    ):
        from cadless.pipeline import Attempt, GenerationResult

        self.calls.append((intent, prior_code))
        atts = [
            Attempt(n=i + 1, code="bad", stage=self._stage, error=f"{self._stage} boom")
            for i in range(self._attempts)
        ]
        return GenerationResult(
            ok=False,
            intent=intent,
            code="bad",
            error=f"{self._stage}: boom",
            attempts=atts,
        )


def test_result_summary_surfaces_attempt_count_and_last_stage():
    from cadless.agent import _result_summary
    from cadless.pipeline import Attempt, GenerationResult

    result = GenerationResult(
        ok=False,
        intent="a widget",
        code="bad",
        error="execution: boom",
        attempts=[
            Attempt(n=1, code="bad", stage="validate", error="validation: boom"),
            Attempt(n=2, code="bad", stage="execute", error="execution: boom"),
            Attempt(n=3, code="bad", stage="execute", error="execution: boom"),
        ],
    )
    summary = _result_summary(result)

    assert summary["attempt_count"] == 3
    # The last attempt's stage is surfaced so the orchestrator knows WHERE it failed.
    assert summary["last_stage"] == "execute"


def test_successful_result_surfaces_attempt_count_and_execute_stage():
    from cadless.agent import _result_summary
    from cadless.pipeline import Attempt, GenerationResult

    result = GenerationResult(
        ok=True,
        intent="a cube",
        code="good",
        volume=1000.0,
        bbox=(10, 10, 10),
        attempts=[Attempt(n=1, code="good", stage="execute", error=None)],
    )
    summary = _result_summary(result)

    assert summary["ok"] is True
    assert summary["attempt_count"] == 1
    assert summary["last_stage"] == "execute"


def test_repeated_same_stage_failure_escalates_to_ask_clarification():
    """A 2nd failed generate/edit at the SAME stage adds an escalation hint.

    Layered above the identical-tool-call debounce: the inputs DIFFER each call
    (so the debounce never fires), yet the agent still notices convergence on the
    same failing stage and steers the model toward ``ask_clarification`` instead
    of burning more of the repair budget.
    """
    pipeline = FailingPipeline(stage="execute")
    provider = ScriptedProvider(
        [
            _tool_turn(
                tool_use_id="tu-1", name="generate_model", tool_input={"spec": "attempt one"}
            ),
            _tool_turn(
                tool_use_id="tu-2", name="generate_model", tool_input={"spec": "attempt two"}
            ),
            _text_turn("giving up"),
        ]
    )
    agent = Agent(provider=provider, model="fake-model")
    result = agent.run_turn(user_text="make it", context=_context(pipeline=pipeline))

    # Both calls really ran (distinct inputs -> debounce did NOT fire).
    assert len(pipeline.calls) == 2
    tool_results = [b for b in result.blocks if b.kind == "tool_result"]
    assert len(tool_results) == 2
    # The 2nd same-stage failure carries the escalation guidance.
    assert "ask_clarification" in (tool_results[1].content or "")
    assert "execute" in (tool_results[1].content or "")
    # The 1st failure does NOT (only one occurrence so far).
    assert "ask_clarification" not in (tool_results[0].content or "")


def test_an_escalated_result_is_still_the_builds_summary():
    # The chat reads a refused build's verdict back out of the stored tool
    # result on a reload, so the escalation rides inside the summary rather
    # than after it.
    provider = ScriptedProvider(
        [
            _tool_turn(tool_use_id="tu-1", name="generate_model", tool_input={"spec": "one"}),
            _tool_turn(tool_use_id="tu-2", name="generate_model", tool_input={"spec": "two"}),
            _text_turn("giving up"),
        ]
    )
    agent = Agent(provider=provider, model="fake-model")
    result = agent.run_turn(
        user_text="make it", context=_context(pipeline=FailingPipeline(stage="execute"))
    )

    escalated = [b for b in result.blocks if b.kind == "tool_result"][1]
    summary = json.loads(escalated.content or "")
    assert summary["last_stage"] == "execute"
    assert "ask_clarification" in summary["agent_note"]


def _busy_then_retry():
    return ScriptedProvider(
        [
            _tool_turn(tool_use_id="tu-1", name="generate_model", tool_input={"spec": "one"}),
            _tool_turn(tool_use_id="tu-2", name="generate_model", tool_input={"spec": "two"}),
            _text_turn("never reached"),
        ]
    )


def test_a_build_the_worker_could_not_take_ends_the_turn():
    """Retrying would only queue for the same busy worker, so the loop stops and
    says why rather than handing the model another go."""
    pipeline = FailingPipeline(stage="unavailable", attempts=1)
    agent = Agent(provider=_busy_then_retry(), model="fake-model")

    result = agent.run_turn(user_text="make it", context=_context(pipeline=pipeline))

    assert len(pipeline.calls) == 1
    assert result.blocks[-1].kind == "text"
    assert "No result came back from the build service" in (result.blocks[-1].text or "")


def test_a_streamed_turn_ends_on_a_build_the_worker_could_not_take():
    pipeline = FailingPipeline(stage="unavailable", attempts=1)
    agent = Agent(provider=_busy_then_retry(), model="fake-model")

    events = list(agent.stream_turn(user_text="make it", context=_context(pipeline=pipeline)))

    assert len(pipeline.calls) == 1
    said = "".join(e.data.get("text", "") for e in events if e.kind == "text_delta")
    assert "No result came back from the build service" in said
    result = next(e for e in events if e.kind == "turn_end").data["result"]
    assert "No result came back from the build service" in (result.blocks[-1].text or "")


def _two_builds_in_one_turn():
    from cadless.llm.types import ContentBlock

    chunks = [StreamChunk(StreamEvent.TURN_START)]
    for tool_use_id, spec in (("tu-1", "one"), ("tu-2", "two")):
        tool_input = {"spec": spec}
        block = ContentBlock.of_tool_use(id=tool_use_id, name="generate_model", input=tool_input)
        chunks.append(
            StreamChunk(
                StreamEvent.TOOL_USE_STOP,
                {"id": tool_use_id, "name": "generate_model", "input": tool_input, "block": block},
            )
        )
    return [
        *chunks,
        StreamChunk(StreamEvent.TURN_DELTA, {"stop_reason": "tool_use"}),
        StreamChunk(StreamEvent.USAGE, {"input_tokens": 10, "output_tokens": 5}),
        StreamChunk(StreamEvent.TURN_STOP),
    ]


def test_a_build_left_in_the_batch_is_not_run_after_one_came_back_empty():
    # Each would wait on the same service for its whole clock before ending the
    # turn anyway.
    pipeline = FailingPipeline(stage="unavailable", attempts=1)
    agent = Agent(provider=ScriptedProvider([_two_builds_in_one_turn()]), model="fake-model")

    result = agent.run_turn(user_text="make two", context=_context(pipeline=pipeline))

    assert len(pipeline.calls) == 1
    second = [b for b in result.blocks if b.kind == "tool_result"][1]
    assert (second.content or "").startswith("Not run")


def test_a_streamed_build_left_in_the_batch_is_not_run_after_one_came_back_empty():
    pipeline = FailingPipeline(stage="unavailable", attempts=1)
    agent = Agent(provider=ScriptedProvider([_two_builds_in_one_turn()]), model="fake-model")

    events = list(agent.stream_turn(user_text="make two", context=_context(pipeline=pipeline)))

    assert len(pipeline.calls) == 1
    results = [e.data for e in events if e.kind == "tool_result"]
    assert [r["error"] for r in results][1] == "not run"


def test_a_build_the_worker_could_not_take_is_never_escalated():
    from cadless.llm.types import ContentBlock

    agent = Agent(provider=ScriptedProvider([]), model="fake-model")
    block = ContentBlock.of_tool_result(tool_use_id="tu-1", content='{"ok": false}')
    stage_failures = {"unavailable": 5}

    out = agent._escalate_on_repeated_stage(
        block, {"ok": False, "last_stage": "unavailable"}, stage_failures
    )

    assert "ask_clarification" not in (out.content or "")


def test_distinct_failing_stages_do_not_escalate():
    """Failures at DIFFERENT stages are not a convergence cycle — no escalation."""
    provider = ScriptedProvider(
        [
            _tool_turn(tool_use_id="tu-1", name="generate_model", tool_input={"spec": "one"}),
            _tool_turn(tool_use_id="tu-2", name="edit_model", tool_input={"change": "two"}),
            _text_turn("done"),
        ]
    )
    agent = Agent(provider=provider, model="fake-model")

    # First call fails at "validate", second at "execute".
    pipelines = iter([FailingPipeline(stage="validate"), FailingPipeline(stage="execute")])

    class SwitchingPipeline:
        def __init__(self) -> None:
            self.calls: list[tuple[str, str | None]] = []

        def run(
            self,
            intent,
            export_dir=None,
            on_progress=None,
            prior_code=None,
            grounding=None,
            images=(),
            on_reading=None,
            assembly=None,
            export_scale=1.0,
        ):
            self.calls.append((intent, prior_code))
            return next(pipelines).run(
                intent, export_dir, on_progress, prior_code, grounding=grounding
            )

    result = agent.run_turn(user_text="make it", context=_context(pipeline=SwitchingPipeline()))
    tool_results = [b for b in result.blocks if b.kind == "tool_result"]
    assert len(tool_results) == 2
    assert all("ask_clarification" not in (b.content or "") for b in tool_results)


# --- max_tokens truncation ---------------------------------------


def _truncated_tool_turn(*, tool_use_id: str, name: str) -> list[StreamChunk]:
    """A turn that emits a tool_use but is cut off (empty input, max_tokens stop)."""
    from cadless.llm.types import ContentBlock

    block = ContentBlock.of_tool_use(id=tool_use_id, name=name, input={})
    return [
        StreamChunk(StreamEvent.TURN_START),
        StreamChunk(StreamEvent.THINKING_DELTA, {"text": "lots of reasoning about slabs"}),
        StreamChunk(StreamEvent.TEXT_DELTA, {"text": "I'll align the second-floor slab."}),
        StreamChunk(
            StreamEvent.TOOL_USE_STOP,
            {"id": tool_use_id, "name": name, "input": {}, "block": block},
        ),
        StreamChunk(StreamEvent.TURN_DELTA, {"stop_reason": "max_tokens"}),
        StreamChunk(StreamEvent.USAGE, {"input_tokens": 10, "output_tokens": 5}),
        StreamChunk(StreamEvent.TURN_STOP),
    ]


def test_orchestrator_turn_requests_large_max_tokens():
    """The agent asks for ample output so a thinking+tool turn isn't truncated."""
    from cadless.config import settings

    provider = ScriptedProvider([_text_turn("hi")])
    agent = Agent(provider=provider, model="fake-model")
    list(agent.stream_turn(user_text="hello", context=_context(pipeline=SpyPipeline())))
    assert provider.calls[0]["params"].max_tokens == settings.agent_max_tokens


def test_max_tokens_truncated_tool_turn_surfaces_note_and_skips_tool():
    """A cut-off tool call (empty input, max_tokens) must NOT silently no-op: the
    tool doesn't run and the user is told the response was truncated."""
    pipeline = SpyPipeline()
    provider = ScriptedProvider([_truncated_tool_turn(tool_use_id="tu-1", name="edit_model")])
    agent = Agent(provider=provider, model="fake-model")
    events = list(
        agent.stream_turn(user_text="align the floors", context=_context(pipeline=pipeline))
    )
    # The truncated tool call never executed.
    assert pipeline.calls == []
    assert not any(e.kind == "tool_result" for e in events)
    # The turn surfaces a "cut off" note rather than ending as a silent success.
    text = "".join(e.data.get("text", "") for e in events if e.kind == "text_delta")
    assert "cut off" in text
    assert any(e.kind == "turn_end" for e in events)


# --- the turn budgets: an assembly turn has its own, and a stop says so -----


def _two_builds_then_text() -> ScriptedProvider:
    """Two tool rounds and then a reply: room for a budget to stop the turn between them."""
    return ScriptedProvider(
        [
            _tool_turn(tool_use_id="tu-1", name="generate_model", tool_input={"spec": "a shelf"}),
            _tool_turn(
                tool_use_id="tu-2", name="generate_model", tool_input={"spec": "a shelf, split"}
            ),
            _text_turn("done"),
        ]
    )


def _budgets(*, plain: float, assembly: float):
    return settings.model_copy(
        update={"agent_time_budget_secs": plain, "assembly_agent_time_budget_secs": assembly}
    )


def test_an_assembly_turn_runs_under_the_assembly_time_budget():
    pipeline = SpyPipeline()
    agent = Agent(
        provider=_two_builds_then_text(),
        model="fake-model",
        config=_budgets(plain=0.0, assembly=60.0),
    )
    result = agent.run_turn(
        user_text="a bookshelf, as an assembly",
        context=_context(pipeline=pipeline, assembly=assembly_spec()),
    )
    assert result.stopped_on_cap is False
    assert result.stop_reason == "end_turn"
    assert len(pipeline.calls) == 2


def test_an_inherited_assembly_turn_runs_under_the_assembly_time_budget():
    pipeline = SpyPipeline()
    agent = Agent(
        provider=_two_builds_then_text(),
        model="fake-model",
        config=_budgets(plain=0.0, assembly=60.0),
    )
    result = agent.run_turn(
        user_text="make the shelves thicker",
        context=_context(pipeline=pipeline, inherited_assembly=assembly_spec()),
    )
    assert result.stopped_on_cap is False
    assert len(pipeline.calls) == 2


def test_the_stream_runs_an_assembly_turn_under_the_assembly_time_budget():
    pipeline = SpyPipeline()
    agent = Agent(
        provider=_two_builds_then_text(),
        model="fake-model",
        config=_budgets(plain=0.0, assembly=60.0),
    )
    events = list(
        agent.stream_turn(
            user_text="a bookshelf, as an assembly",
            context=_context(pipeline=pipeline, assembly=assembly_spec()),
        )
    )
    result = next(e for e in events if e.kind == "turn_end").data["result"]
    assert result.stopped_on_cap is False
    assert len(pipeline.calls) == 2


def test_a_plain_turn_keeps_the_plain_time_budget():
    pipeline = SpyPipeline()
    agent = Agent(
        provider=_two_builds_then_text(),
        model="fake-model",
        config=_budgets(plain=0.0, assembly=60.0),
    )
    result = agent.run_turn(user_text="a cube", context=_context(pipeline=pipeline))
    assert result.stopped_on_cap is True
    assert len(pipeline.calls) == 1


def test_a_turn_the_time_budget_stops_ends_with_a_line_saying_so():
    agent = Agent(provider=_two_builds_then_text(), model="fake-model", time_budget_secs=0.0)
    result = agent.run_turn(user_text="a cube", context=_context())
    assert result.stopped_on_cap is True
    assert result.blocks[-1].kind == "text"
    assert "time budget" in result.blocks[-1].text


def test_a_turn_the_token_budget_stops_ends_with_a_line_saying_so():
    agent = Agent(provider=_two_builds_then_text(), model="fake-model", token_budget=0)
    result = agent.run_turn(user_text="a cube", context=_context())
    assert result.stopped_on_cap is True
    assert result.blocks[-1].kind == "text"
    assert "token budget" in result.blocks[-1].text


def test_the_stream_carries_the_line_a_budget_stop_adds():
    agent = Agent(provider=_two_builds_then_text(), model="fake-model", time_budget_secs=0.0)
    events = list(agent.stream_turn(user_text="a cube", context=_context()))
    streamed = "".join(e.data.get("text", "") for e in events if e.kind == "text_delta")
    assert "time budget" in streamed
    result = next(e for e in events if e.kind == "turn_end").data["result"]
    assert result.blocks[-1].kind == "text"
    assert "time budget" in result.blocks[-1].text


def test_the_stream_carries_the_line_the_iteration_cap_adds():
    provider = LoopForeverProvider(tool_input={"spec": "a cube"})
    agent = Agent(provider=provider, model="fake-model", max_tool_iters=2)
    events = list(agent.stream_turn(user_text="loop forever", context=_context()))
    streamed = "".join(e.data.get("text", "") for e in events if e.kind == "text_delta")
    assert "tool-iteration cap" in streamed


def test_a_cut_off_reply_in_run_turn_says_so_as_the_stream_does():
    provider = ScriptedProvider([_truncated_tool_turn(tool_use_id="tu-1", name="generate_model")])
    agent = Agent(provider=provider, model="fake-model")
    result = agent.run_turn(user_text="a cube", context=_context())
    assert result.stop_reason == "max_tokens"
    assert result.blocks[-1].kind == "text"
    assert "cut off" in result.blocks[-1].text


def test_a_parameter_edit_carries_the_rebuild_s_part_names(monkeypatch):
    from cadless import agent as agent_mod
    from cadless.worker import ExecResult

    parts = [{"index": 0, "name": "lid", "path": [], "color": None}]
    monkeypatch.setattr(
        "cadless.pipeline.run_code", lambda code, **_kwargs: ExecResult(ok=True, parts=parts)
    )

    out = agent_mod._default_reparametrize("params = {'size': 10}\nresult = 1\n", {"size": 20})

    assert agent_mod._reparam_summary(out)["parts"] == parts


def test_a_parameter_edit_carries_the_toolchain_its_rebuild_ran_on(monkeypatch):
    from cadless import agent as agent_mod
    from cadless.worker import ExecResult

    built = ExecResult(ok=True, toolchain="the worker's toolchain")
    monkeypatch.setattr("cadless.pipeline.run_code", lambda code, **_kwargs: built)

    out = agent_mod._default_reparametrize("params = {'size': 10}\nresult = 1\n", {"size": 20})

    assert agent_mod._reparam_summary(out)["toolchain"] == "the worker's toolchain"


def test_a_parameter_edit_the_worker_could_not_take_says_so(monkeypatch):
    from cadless import agent as agent_mod
    from cadless.worker import ExecResult

    busy = ExecResult(ok=False, unavailable=True, error="every build slot stayed busy for 30s")
    monkeypatch.setattr("cadless.pipeline.run_code", lambda code, **_kwargs: busy)

    out = agent_mod._default_reparametrize("params = {'size': 10}\nresult = 1\n", {"size": 20})

    assert agent_mod._reparam_summary(out)["last_stage"] == "unavailable"


def test_a_turn_ends_on_a_parameter_edit_the_worker_could_not_take():
    calls: list[dict] = []

    def busy_reparametrize(code: str, params: dict) -> dict:
        calls.append(params)
        return {"ok": False, "error": "every build slot stayed busy", "last_stage": "unavailable"}

    provider = ScriptedProvider(
        [
            _tool_turn(tool_use_id="tu-1", name="set_parameters", tool_input={"params": {"a": 1}}),
            _tool_turn(tool_use_id="tu-2", name="set_parameters", tool_input={"params": {"a": 2}}),
            _text_turn("never reached"),
        ]
    )
    agent = Agent(provider=provider, model="fake-model")

    result = agent.run_turn(
        user_text="make it 20", context=_context(reparametrize=busy_reparametrize)
    )

    assert calls == [{"a": 1}]
    assert "No result came back from the build service" in (result.blocks[-1].text or "")


def _spec():
    from cadless.printer_profile import AssemblySpec, BuildVolume

    return AssemblySpec(volume=BuildVolume(210.0, 200.0, 195.0), clearance_mm=0.2)


def _record_default_edits(monkeypatch) -> list[tuple]:
    """Stand in for the model-free rebuild behind the context's default edit; the
    scales it was asked to build at are kept in ``_record_default_edits.scales``."""
    calls: list[tuple] = []
    scales: list[float] = []
    _record_default_edits.scales = scales

    def fake(code, overrides, *, export_dir=None, assembly=None, export_scale=1.0):
        calls.append((export_dir, assembly))
        scales.append(export_scale)
        return {"ok": True, "code": code, "parameters": overrides}

    monkeypatch.setattr("cadless.agent._default_reparametrize", fake)
    return calls


@pytest.mark.parametrize(
    "asked", [True, False], ids=["the turn asked", "the model was built as one"]
)
def test_set_parameters_rebuilds_into_the_turn_s_export_dir_against_its_assembly(
    monkeypatch, asked
):
    calls = _record_default_edits(monkeypatch)
    spec = _spec()
    provider = ScriptedProvider(
        [
            _tool_turn(
                tool_use_id="tu-1", name="set_parameters", tool_input={"params": {"size": 20}}
            ),
            _text_turn("resized"),
        ]
    )
    ctx = _context()
    ctx.export_dir = "/tmp/turn-staging"
    # An edit acts on the model that already exists, so what it was built as
    # counts as much as what this turn asked for.
    if asked:
        ctx.assembly = spec
    else:
        ctx.inherited_assembly = spec

    Agent(provider=provider, model="fake-model").run_turn(user_text="make it 20", context=ctx)

    assert calls == [("/tmp/turn-staging", spec)]


def test_a_parameter_edit_s_verdict_and_guide_reach_the_chat_and_the_model():
    verdict = {"ok": False, "failures": ["left and right share 500.0 mm³"], "checks": ["overlap"]}
    guide = {"parts": ["left", "right"], "steps": ["Fit right to left."], "frames": 0}

    def fake_reparametrize(code, params):
        return {"ok": True, "code": code, "parameters": params, "assembly": verdict, "guide": guide}

    provider = ScriptedProvider(
        [
            _tool_turn(
                tool_use_id="tu-1", name="set_parameters", tool_input={"params": {"size": 20}}
            ),
            _text_turn("resized"),
        ]
    )
    agent = Agent(provider=provider, model="fake-model")
    events = list(
        agent.stream_turn(
            user_text="make it 20", context=_context(reparametrize=fake_reparametrize)
        )
    )

    result = next(e for e in events if e.kind == "tool_result")
    assert result.data["assembly"] == verdict
    shown_to_model = next(
        b
        for e in events
        if e.kind == "turn_end"
        for b in e.data["result"].blocks
        if b.kind == "tool_result"
    )
    assert json.loads(shown_to_model.content)["assembly"] == verdict
    assert any(
        b.kind == "guide" for e in events if e.kind == "turn_end" for b in e.data["result"].blocks
    )


@pytest.mark.parametrize(
    "pipeline", [SpyPipeline, FailingPipeline], ids=["it built", "it failed to build"]
)
def test_a_parameter_edit_after_a_fresh_build_is_not_judged_as_the_model_it_replaced(
    monkeypatch, pipeline
):
    # Built or not, the fresh attempt's code is the code the edit then works on.
    calls = _record_default_edits(monkeypatch)
    provider = ScriptedProvider(
        [
            _tool_turn(tool_use_id="tu-1", name="generate_model", tool_input={"spec": "a cube"}),
            _tool_turn(
                tool_use_id="tu-2", name="set_parameters", tool_input={"params": {"size": 20}}
            ),
            _text_turn("done"),
        ]
    )
    ctx = _context(pipeline=pipeline())
    # The turn started on a model built as an assembly...
    ctx.inherited_assembly = _spec()

    Agent(provider=provider, model="fake-model").run_turn(user_text="a cube", context=ctx)

    # ...and the edit acts on the fresh cube, which nobody asked to be one.
    assert [assembly for _, assembly in calls] == [None]


# --- the overall size the user asked for -----------------------------------


@pytest.mark.parametrize("name", ["generate_model", "edit_model"])
def test_the_build_tools_take_the_overall_size_the_user_asked_for(name):
    tool = next(t for t in build_tools() if t.name == name)
    size = tool.input_schema["properties"]["requested_mm"]
    assert size["type"] == "array"
    assert size["items"] == {"type": "number"}
    assert "converted if the user used another unit" in size["description"]
    assert "never a side of your own choosing" in " ".join(size["description"].split())
    assert "requested_mm" not in tool.input_schema["required"]


def test_the_operating_instructions_say_to_pass_the_stated_size_unchanged():
    from cadless.agent import build_agent_system_prompt

    prompt = " ".join(build_agent_system_prompt().lower().split())
    assert "pass the sides they gave as `requested_mm`" in prompt
    assert "never add a side the user did not give" in prompt
    assert "never change them to fit a printer" in prompt
    assert "converted if the user used another unit" in prompt
    assert "on an assembly turn a model larger than the bed is split" in prompt


def test_the_operating_instructions_keep_split_and_join_in_an_assembly_s_script():
    # Never told of the helper, the orchestrator once asked an edit to "replace the
    # two split_and_join calls (which don't exist in build123d)", and the parts it
    # had split came back whole and over the bed.
    from cadless.agent import build_agent_system_prompt

    prompt = " ".join(build_agent_system_prompt().split())
    assert "an assembly's seams are made with `split_and_join`" in prompt
    assert "every build script is given it, and it is not part of build123d" in prompt
    assert "never ask for it to be removed or replaced" in prompt
    assert "ask for a new seam to be made with it" in prompt


def test_the_build_tools_take_a_proportional_resize_from_the_measured_size():
    tool = next(t for t in build_tools() if t.name == "edit_model")
    description = " ".join(tool.input_schema["properties"]["requested_mm"]["description"].split())
    assert "a proportional resize of the current model" in description
    assert "the model's measured size times one factor" in description


def test_the_operating_instructions_take_a_proportional_resize_from_the_measured_size():
    from cadless.agent import build_agent_system_prompt

    prompt = " ".join(build_agent_system_prompt().lower().split())
    assert "a proportional resize of the current model" in prompt
    assert "multiply the model's measured size by one factor" in prompt
    assert "never take the factor from one unless the user named that feature" in prompt
    assert "with no measured size in the context block, pass only the side the user gave" in prompt


def test_the_operating_instructions_take_the_size_from_a_build_that_changed_the_model():
    # The context block is written once per turn, so after a build has changed the
    # model its size is the old model's.
    from cadless.agent import build_agent_system_prompt

    prompt = " ".join(build_agent_system_prompt().lower().split())
    assert (
        "once a build this turn has changed the model, the `bbox` under `metrics` "
        "in the latest build's result"
    ) in prompt


def test_the_context_block_states_the_measured_size_of_the_model():
    # With the script and its parameters alone, the orchestrator read a resize's
    # factor off one feature's constant rather than the whole model's size.
    provider = ScriptedProvider([_text_turn("ok")])
    ctx = _context()
    ctx.start_size_mm = (84.0, 66.0, 36.05)
    Agent(provider=provider, model="fake-model").run_turn(user_text="400 mm long", context=ctx)

    block = provider.calls[0]["messages"][-1].content[0].text
    assert "84 x 66 x 36.05 mm" in block


_A_SIZE = re.compile(r"\d+(?:\.\d+)? x \d+(?:\.\d+)? x \d+(?:\.\d+)? mm")


def test_the_context_block_states_no_size_when_none_was_measured():
    provider = ScriptedProvider([_text_turn("ok")])
    Agent(provider=provider, model="fake-model").run_turn(user_text="hi", context=_context())

    block = provider.calls[0]["messages"][-1].content[0].text
    assert block.startswith("Current model in this project")
    assert _A_SIZE.search(block) is None


@pytest.mark.parametrize(
    "size",
    [(float("nan"), 40.0, 10.0), (float("inf"), 40.0, 10.0), (0.0, 40.0, 10.0), (84.0, 66.0)],
)
def test_the_context_block_leaves_out_a_size_that_is_not_three_lengths(size):
    # Compared with the block no size was given for, so a size printed in any
    # wording, as "nan", "inf" or two sides, is caught as well.
    def block_for(start_size_mm):
        provider = ScriptedProvider([_text_turn("ok")])
        ctx = _context()
        ctx.start_size_mm = start_size_mm
        Agent(provider=provider, model="fake-model").run_turn(user_text="hi", context=ctx)
        return provider.calls[0]["messages"][-1].content[0].text

    assert block_for(size) == block_for(None)


@pytest.mark.parametrize("loop", ["run_turn", "stream_turn"])
def test_a_parameter_edit_in_the_turn_is_held_to_the_size_a_build_was_asked_for(monkeypatch, loop):
    # Refused for size, an orchestrator can reach for a parameter change to make
    # the model smaller; the turn is still the request the user gave. A turn that
    # pinned nothing rebuilds against its own spec, as before.
    from dataclasses import replace

    calls = _record_default_edits(monkeypatch)
    spec = _spec()
    provider = ScriptedProvider(
        [
            _tool_turn(
                tool_use_id="tu-1",
                name="generate_model",
                tool_input={"spec": "a board", "requested_mm": [300, 250, 18]},
            ),
            _tool_turn(
                tool_use_id="tu-2", name="set_parameters", tool_input={"params": {"size": 20}}
            ),
            _text_turn("done"),
        ]
    )
    ctx = _context(assembly=spec)
    ctx.export_dir = "/tmp/turn-staging"

    agent = Agent(provider=provider, model="fake-model")
    asked = "a board 300 x 250 x 18 mm, as an assembly"
    if loop == "run_turn":
        agent.run_turn(user_text=asked, context=ctx)
    else:
        list(agent.stream_turn(user_text=asked, context=ctx))

    assert calls == [("/tmp/turn-staging", replace(spec, requested_mm=(300.0, 250.0, 18.0)))]


class _SizeSpy(SpyPipeline):
    """A pipeline stand-in that also records which spec each build was held to."""

    def __init__(self) -> None:
        super().__init__()
        self.assemblies: list = []

    def run(self, intent, *args, assembly=None, **kwargs):
        self.assemblies.append(assembly)
        return super().run(intent, *args, assembly=assembly, **kwargs)


@pytest.mark.parametrize("loop", ["run_turn", "stream_turn"])
def test_a_user_who_steers_the_turn_to_a_new_size_is_held_to_the_new_one(loop):
    # The pin keeps the orchestrator to the user's request; a message the user
    # sends into the running turn is the request again, and may change it.
    pipeline = _SizeSpy()
    provider = ScriptedProvider(
        [
            _tool_turn(
                tool_use_id="tu-1",
                name="generate_model",
                tool_input={"spec": "a shelf", "requested_mm": [500, 250, 400]},
            ),
            _tool_turn(
                tool_use_id="tu-2",
                name="generate_model",
                tool_input={"spec": "a wider shelf", "requested_mm": [600, 250, 400]},
            ),
            _text_turn("done"),
        ]
    )
    polls = {"n": 0}

    def steer() -> str | None:
        polls["n"] += 1
        return "actually make it 600 mm wide" if polls["n"] == 2 else None

    agent = Agent(provider=provider, model="fake-model")
    context = _context(pipeline=pipeline, assembly=_spec())
    asked = "a shelf 500 x 250 x 400 mm, as an assembly"
    if loop == "run_turn":
        agent.run_turn(user_text=asked, context=context, steer=steer)
    else:
        list(agent.stream_turn(user_text=asked, context=context, steer=steer))

    assert [spec.requested_mm for spec in pipeline.assemblies] == [
        (500.0, 250.0, 400.0),
        (600.0, 250.0, 400.0),
    ]


@pytest.mark.parametrize(
    "text, lengths",
    [
        ("Make an RC car, 400 mm long, with four wheels on two axles", (400.0,)),
        ("a box 10 x 5 x 2.5 cm", (100.0, 50.0, 25.0)),
        ("a shelf 0.6 m wide and 18mm thick", (600.0, 18.0)),
        ('a 16" frame, 2 ft tall', (406.4, 609.6)),
        ("a 1,200 millimetre rail", (1200.0,)),
        ("make it 400 long", (400.0,)),
        ("a bracket for M3 screws, 3D printed", ()),
        ("a 400mm\u306e car", (400.0,)),
        ("a box 10cm x 5 x 2", (100.0, 50.0, 20.0)),
        ("a car 400 in length", (10160.0, 400.0)),
        ("5 \u0131nches, 7 inche\u017f", (5.0, 7.0)),
    ],
    ids=[
        "mm",
        "a box in cm",
        "metres and mm",
        "inches and feet",
        "thousands",
        "bare",
        "none",
        "a unit run into a word of another script",
        "the last unit serves the lengths after it",
        "in before a word read both ways",
        "a look-alike letter is no unit",
    ],
)
def test_the_lengths_a_message_states_are_read_in_millimetres(text, lengths):
    assert stated_lengths(text) == pytest.approx(lengths)


@pytest.mark.parametrize(
    "text",
    ["1" + " " * 20_000 + "-" + " " * 20_000 + "q"],
    ids=["a long gap"],
)
def test_a_long_message_is_read_in_time_in_proportion_to_its_length(text):
    # A message has no length limit, and a reading whose time grows with the
    # square of a run's length held a turn for minutes on one long enough.
    started = time.perf_counter()
    stated_lengths(text)
    assert time.perf_counter() - started < 1.0


@pytest.mark.parametrize(
    "text", ["1x" * 200_000, "1 " * 1_000_000], ids=["a long box", "many lengths"]
)
def test_a_long_message_costs_little_memory_to_read(text):
    # A repetition with no bound held regex memory for every character of a
    # long box, and every length read is kept for the turn.
    tracemalloc.start()
    try:
        stated_lengths(text)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 10_000_000


_RC_CAR = "Make an RC car, 400 mm long, with four wheels on two axles, to print in parts."


def _held_to(loop, user_text, call, *, start_size_mm=None, said_before=None, **more):
    """What a turn's one build was held to, given the user's words and the call's size.

    ``said_before`` is what the chat route reads from the user's earlier messages.
    """
    pipeline = _SizeSpy()
    provider = ScriptedProvider(
        [_tool_turn(tool_use_id="tu-1", name=call[0], tool_input=call[1]), _text_turn("done")]
    )
    context = _context(pipeline=pipeline, assembly=_spec())
    context.start_size_mm = start_size_mm
    context.stated_mm = said_before
    agent = Agent(provider=provider, model="fake-model")
    if loop == "run_turn":
        agent.run_turn(user_text=user_text, context=context, **more)
    else:
        list(agent.stream_turn(user_text=user_text, context=context, **more))
    return [spec.requested_mm for spec in pipeline.assemblies]


@pytest.mark.parametrize("loop", ["run_turn", "stream_turn"])
def test_a_message_s_lengths_are_read_from_the_user_s_own_words_where_given(loop):
    # The route files a form's answers numbered; the numbering is the route's,
    # and a thickness the orchestrator chose is not held for sitting beside a 2.
    call = ("generate_model", {"spec": "a plate", "requested_mm": [60, 40, 2.5]})
    filed = "1. PETG\n2. 60 x 40 mm\n3. Decide for me"
    assert _held_to(loop, filed, call) == [(60.0, 40.0, 2.0)]  # the 2 of "2."
    heard = "PETG\n60 x 40 mm\nDecide for me"
    assert _held_to(loop, filed, call, heard_text=heard) == [(60.0, 40.0)]


@pytest.mark.parametrize("loop", ["run_turn", "stream_turn"])
def test_a_side_the_user_never_gave_is_not_held_to(loop):
    # Measured: asked for "400 mm long", the orchestrator passed a width and a
    # height of its own on every call, and builds were refused for missing them.
    call = ("generate_model", {"spec": "an RC car", "requested_mm": [400, 180, 70]})
    assert _held_to(loop, _RC_CAR, call) == [(400.0,)]


@pytest.mark.parametrize("loop", ["run_turn", "stream_turn"])
def test_one_stated_length_backs_one_side_only(loop):
    # A width the orchestrator chose that happens to equal the stated length is
    # still its own choice: "400 mm long" says nothing about the width.
    call = ("generate_model", {"spec": "an RC car", "requested_mm": [400, 400, 70]})
    assert _held_to(loop, _RC_CAR, call) == [(400.0,)]


@pytest.mark.parametrize("loop", ["run_turn", "stream_turn"])
def test_a_size_the_user_gave_in_an_earlier_message_still_backs_the_build(loop):
    # Asked a clarifying question, the user answered with no size: the size given
    # a message before is still the request.
    call = ("generate_model", {"spec": "a box", "requested_mm": [300, 200, 100]})
    held = _held_to(loop, "PLA, please", call, said_before=[300.0, 200.0, 100.0])
    assert held == [(300.0, 200.0, 100.0)]


@pytest.mark.parametrize(
    "said, requested, backed",
    [
        ("sides of 100.6 mm and 101.2 mm", [101.5, 100], [100.6, 101.2]),
        ("sides of 100.6 mm and 101.2 mm", [100, 101.5], [100.6, 101.2]),
        ("sides of 100 mm and 101.5 mm", [101, 102.5], [100.0, 101.5]),
    ],
    ids=["one order", "the other", "the nearest is not the one to take"],
)
def test_which_sides_the_user_backs_does_not_depend_on_their_order(said, requested, backed):
    # Taken in the order given, or each side taking its nearest length, a side
    # can take the one length another side needed and leave it nothing.
    call = ("generate_model", {"spec": "a frame", "requested_mm": requested})
    [held] = _held_to("run_turn", said, call)
    assert sorted(held) == backed


@pytest.mark.parametrize("loop", ["run_turn", "stream_turn"])
def test_a_figure_said_again_in_a_later_message_backs_one_side(loop):
    # A retry sends the same words again; "400 mm long" twice is still one side.
    call = ("generate_model", {"spec": "an RC car", "requested_mm": [400, 400, 70]})
    held = _held_to(loop, "try again, it has to be 400 mm long", call, said_before=[400.0])
    assert held == [(400.0,)]


def test_a_turn_keeps_the_latest_two_thousand_lengths_it_hears():
    # Every message sent into a turn adds what it says to what the turn keeps.
    from cadless.agent import heard_lengths

    heard: list[float] = []
    for message in range(20):
        heard = heard_lengths(heard, " ".join(f"{message}{side:03d} mm" for side in range(200)))
    assert len(heard) == 2000
    assert heard[-1] == 19199.0


def test_a_message_keeps_the_first_two_hundred_lengths_it_states():
    # Every length read is kept for the rest of the turn.
    assert len(stated_lengths("1 mm, " * 1000)) == 200


@pytest.mark.parametrize("loop", ["run_turn", "stream_turn"])
def test_a_turn_whose_user_gave_no_size_holds_none(loop):
    call = ("generate_model", {"spec": "an RC car", "requested_mm": [400, 180, 70]})
    assert _held_to(loop, "Make an RC car to print in parts.", call) == [None]


@pytest.mark.parametrize("loop", ["run_turn", "stream_turn"])
def test_one_side_the_user_gave_is_held_to_alone(loop):
    call = ("generate_model", {"spec": "an RC car", "requested_mm": [400]})
    assert _held_to(loop, _RC_CAR, call) == [(400.0,)]


@pytest.mark.parametrize("loop", ["run_turn", "stream_turn"])
def test_a_proportional_resize_of_the_measured_model_holds_all_three(loop):
    # Two sides are the measured model's times the factor, not the user's words.
    call = ("edit_model", {"change": "500 mm long", "requested_mm": [500, 300, 112.5]})
    held = _held_to(loop, "make it 500 mm long", call, start_size_mm=(400.0, 240.0, 90.0))
    assert held == [(500.0, 300.0, 112.5)]


@pytest.mark.parametrize("loop", ["run_turn", "stream_turn"])
def test_a_new_model_in_the_measured_one_s_proportions_is_no_resize(loop):
    # A box twice a measured cube is still a new model, and its sides the
    # orchestrator's own but for the one the user gave.
    call = ("generate_model", {"spec": "a box", "requested_mm": [100, 100, 100]})
    held = _held_to(loop, "now a box 100 mm long", call, start_size_mm=(50.0, 50.0, 50.0))
    assert held == [(100.0,)]


@pytest.mark.parametrize("loop", ["run_turn", "stream_turn"])
def test_an_edit_that_is_no_proportional_resize_is_held_to_the_user_s_sides(loop):
    # Narrower and taller is no resize of the car on screen, whatever it is.
    call = ("edit_model", {"change": "500 mm long", "requested_mm": [500, 200, 150]})
    held = _held_to(loop, "make it 500 mm long", call, start_size_mm=(400.0, 240.0, 90.0))
    assert held == [(500.0,)]


@pytest.mark.parametrize("loop", ["run_turn", "stream_turn"])
def test_a_build_measured_in_another_unit_is_no_size_to_resize_from(loop):
    # With no size in millimetres at the start, a build's box is in the script's
    # own unit; a resize taken from it would hold the build to inch figures.
    pipeline = _MeasuredSpy((20.0, 12.0, 4.5))
    provider = ScriptedProvider(
        [
            _tool_turn(tool_use_id="tu-1", name="edit_model", tool_input={"change": "a lid"}),
            _tool_turn(
                tool_use_id="tu-2",
                name="edit_model",
                tool_input={"change": "25 inches long", "requested_mm": [25, 15, 5.625]},
            ),
            _text_turn("done"),
        ]
    )
    context = _context(pipeline=pipeline, assembly=_spec())
    agent = Agent(provider=provider, model="fake-model")
    asked = "add a lid, then make it 25 inches long"
    if loop == "run_turn":
        agent.run_turn(user_text=asked, context=context)
    else:
        list(agent.stream_turn(user_text=asked, context=context))

    assert [spec.requested_mm for spec in pipeline.assemblies] == [None, None]


class _MeasuredSpy(_SizeSpy):
    """A pipeline stand-in whose every build measures ``bbox``."""

    def __init__(self, bbox) -> None:
        super().__init__()
        self.bbox = bbox

    def run(self, intent, *args, **kwargs):
        from dataclasses import replace

        return replace(super().run(intent, *args, **kwargs), bbox=self.bbox)


@pytest.mark.parametrize("loop", ["run_turn", "stream_turn"])
def test_a_resize_after_a_build_in_the_turn_is_taken_from_that_build(loop):
    # Once an edit has changed the model, the instructions take the factor from
    # that build's size; the size the turn started on is no longer the model's.
    pipeline = _MeasuredSpy((400.0, 240.0, 130.0))
    provider = ScriptedProvider(
        [
            _tool_turn(
                tool_use_id="tu-1", name="edit_model", tool_input={"change": "add a spoiler"}
            ),
            _tool_turn(
                tool_use_id="tu-2",
                name="edit_model",
                tool_input={"change": "500 mm long", "requested_mm": [500, 300, 162.5]},
            ),
            _text_turn("done"),
        ]
    )
    context = _context(pipeline=pipeline, assembly=_spec())
    context.start_size_mm = (400.0, 240.0, 90.0)
    agent = Agent(provider=provider, model="fake-model")
    asked = "add a rear spoiler, then make it 500 mm long"
    if loop == "run_turn":
        agent.run_turn(user_text=asked, context=context)
    else:
        list(agent.stream_turn(user_text=asked, context=context))

    assert [spec.requested_mm for spec in pipeline.assemblies] == [None, (500.0, 300.0, 162.5)]


def _edit_then_generate_turns():
    return [
        _tool_turn(tool_use_id="tu-1", name="edit_model", tool_input={"change": "450 mm wide"}),
        _tool_turn(
            tool_use_id="tu-2", name="generate_model", tool_input={"spec": "the same shelf"}
        ),
        _text_turn("done"),
    ]


def _drive(loop, agent, context, steer=None):
    if loop == "run_turn":
        agent.run_turn(user_text="make it 450 mm wide", context=context, steer=steer)
        return []
    return list(agent.stream_turn(user_text="make it 450 mm wide", context=context, steer=steer))


@pytest.mark.parametrize("loop", ["run_turn", "stream_turn"])
def test_a_regeneration_after_an_edit_is_held_to_the_inherited_spec_in_either_loop(loop):
    pipeline = _SizeSpy()
    spec = _spec()
    agent = Agent(provider=ScriptedProvider(_edit_then_generate_turns()), model="fake-model")

    _drive(loop, agent, _context(pipeline=pipeline, inherited_assembly=spec))

    assert pipeline.assemblies == [spec, spec]


@pytest.mark.parametrize("loop", ["run_turn", "stream_turn"])
def test_a_user_who_speaks_between_the_edit_and_the_generation_gets_a_new_model(loop):
    # "Forget that, make me a simple cube", sent into the running turn: the
    # generation that follows is the user's new model, not a regeneration.
    pipeline = _SizeSpy()
    spec = _spec()
    agent = Agent(provider=ScriptedProvider(_edit_then_generate_turns()), model="fake-model")
    polls = {"n": 0}

    def steer() -> str | None:
        polls["n"] += 1
        return "forget that, make me a simple cube" if polls["n"] == 2 else None

    _drive(loop, agent, _context(pipeline=pipeline, inherited_assembly=spec), steer)

    assert pipeline.assemblies == [spec, None]


def test_the_stream_tells_the_chat_which_generation_is_a_regeneration():
    agent = Agent(provider=ScriptedProvider(_edit_then_generate_turns()), model="fake-model")

    events = _drive("stream_turn", agent, _context(pipeline=_SizeSpy(), inherited_assembly=_spec()))

    results = [e.data for e in events if e.kind == "tool_result"]
    assert [r.get("regenerates") for r in results] == [False, True]


# --- the scale a turn builds at ----------------------------------------------


def _one_tool(name: str, tool_input: dict) -> ScriptedProvider:
    return ScriptedProvider(
        [_tool_turn(tool_use_id="tu-1", name=name, tool_input=tool_input), _text_turn("done")]
    )


def test_an_edit_is_built_at_the_scale_of_the_code_it_edits():
    pipeline = SpyPipeline()
    ctx = _context(pipeline=pipeline)
    ctx.export_scale = 1000.0

    Agent(provider=_one_tool("edit_model", {"change": "wider"}), model="fake-model").run_turn(
        user_text="wider", context=ctx
    )

    assert pipeline.scales == [1000.0]


def test_a_parameter_edit_is_built_at_the_scale_of_the_code_it_edits(monkeypatch):
    _record_default_edits(monkeypatch)
    ctx = _context()
    ctx.export_scale = 1000.0

    Agent(
        provider=_one_tool("set_parameters", {"params": {"size": 20}}), model="fake-model"
    ).run_turn(user_text="make it 20", context=ctx)

    assert _record_default_edits.scales == [1000.0]


def test_a_fresh_model_is_built_at_1_and_an_edit_of_it_after():
    pipeline = SpyPipeline()
    provider = ScriptedProvider(
        [
            _tool_turn(tool_use_id="tu-1", name="generate_model", tool_input={"spec": "a cube"}),
            _tool_turn(tool_use_id="tu-2", name="edit_model", tool_input={"change": "wider"}),
            _text_turn("done"),
        ]
    )
    ctx = _context(pipeline=pipeline)
    ctx.export_scale = 1000.0

    Agent(provider=provider, model="fake-model").run_turn(user_text="a cube", context=ctx)

    assert pipeline.scales == [1.0, 1.0]


@pytest.mark.parametrize(
    ("tool", "args", "told"),
    [
        ("edit_model", {"change": "wider"}, [10000.0, 10000.0, 10000.0]),
        ("set_parameters", {"params": {"size": 20}}, [4000.0, 3000.0, 1000.0]),
    ],
)
def test_an_edit_tells_the_model_and_the_turn_its_size_in_millimetres(
    monkeypatch, tool, args, told
):
    """A build measures in its script's unit; the model is told sizes in millimetres,
    and resizes the next edit by them."""

    def rebuilt(code, overrides, *, export_dir=None, assembly=None, export_scale=1.0):
        return {"ok": True, "code": code, "parameters": overrides, "bbox": (4.0, 3.0, 1.0)}

    monkeypatch.setattr("cadless.agent._default_reparametrize", rebuilt)
    ctx = _context(pipeline=SpyPipeline())
    ctx.export_scale = 1000.0
    ctx.start_size_mm = (1.0, 1.0, 1.0)

    result = Agent(provider=_one_tool(tool, args), model="fake-model").run_turn(
        user_text="change it", context=ctx
    )

    shown = next(b for b in result.blocks if b.kind == "tool_result")
    assert json.loads(shown.content)["metrics"]["bbox"] == told
    assert list(ctx.measured_mm) == told


def test_nothing_is_built_from_code_whose_scale_cannot_be_told(monkeypatch):
    _record_default_edits(monkeypatch)
    pipeline = SpyPipeline()
    ctx = _context(pipeline=pipeline)
    ctx.export_scale = None
    provider = ScriptedProvider(
        [
            _tool_turn(tool_use_id="tu-1", name="edit_model", tool_input={"change": "wider"}),
            _tool_turn(
                tool_use_id="tu-2", name="set_parameters", tool_input={"params": {"size": 2}}
            ),
            _text_turn("done"),
        ]
    )

    Agent(provider=provider, model="fake-model").run_turn(user_text="wider", context=ctx)

    assert (pipeline.scales, _record_default_edits.scales) == ([], [])


# --- the motion stored with the model a turn starts on ----------------------


def _record_hinted_edits(monkeypatch) -> list:
    """The motion each default parameter edit was handed, ``None`` for none."""
    handed: list = []

    def fake(code, overrides, **kwargs):
        handed.append(kwargs.get("motion"))
        return {"ok": True, "code": code.replace("10", "20"), "parameters": overrides}

    monkeypatch.setattr("cadless.agent._default_reparametrize", fake)
    return handed


def test_a_parameter_edit_hands_on_the_motion_stored_with_the_model(monkeypatch):
    handed = _record_hinted_edits(monkeypatch)
    ctx = _context()
    ctx.motion = b'{"order": [1, 0]}'

    Agent(provider=_one_tool("set_parameters", {"params": {"size": 20}}), model="m").run_turn(
        user_text="make it 20", context=ctx
    )

    assert handed == [b'{"order": [1, 0]}']


def test_a_parameter_edit_after_the_turn_changed_the_code_hands_on_no_motion(monkeypatch):
    # The motion was proved of the code the turn started on; once the first edit
    # is adopted, the second edits other code.
    handed = _record_hinted_edits(monkeypatch)
    ctx = _context()
    ctx.motion = b'{"order": [1, 0]}'
    provider = ScriptedProvider(
        [
            _tool_turn(tool_use_id="tu-1", name="set_parameters", tool_input={"params": {"a": 1}}),
            _tool_turn(tool_use_id="tu-2", name="set_parameters", tool_input={"params": {"a": 2}}),
            _text_turn("done"),
        ]
    )

    Agent(provider=provider, model="m").run_turn(user_text="change it twice", context=ctx)

    assert handed == [b'{"order": [1, 0]}', None]


def test_the_stored_motion_is_read_at_the_first_parameter_edit_and_only_then(monkeypatch):
    handed = _record_hinted_edits(monkeypatch)
    reads: list = []

    def read():
        reads.append(1)
        return b'{"order": [1, 0]}'

    quiet = _context()
    quiet.read_motion = read
    Agent(provider=ScriptedProvider([_text_turn("nothing to do")]), model="m").run_turn(
        user_text="hello", context=quiet
    )
    assert reads == []

    ctx = _context()
    ctx.read_motion = read
    Agent(provider=_one_tool("set_parameters", {"params": {"size": 20}}), model="m").run_turn(
        user_text="make it 20", context=ctx
    )
    assert (reads, handed) == ([1], [b'{"order": [1, 0]}'])


# --- the node tools, behind their flag ---------------------------------------

_NODE_TOOL_NAMES = {
    "outline",
    "write_leaf",
    "edit_leaf",
    "place",
    "add_member",
    "remove_member",
    "set_step",
    "split_member",
}


def _offered(monkeypatch, on: bool):
    monkeypatch.setattr(settings, "agent_node_tools", on)
    provider = ScriptedProvider(
        [
            _tool_turn(tool_use_id="tu-1", name="outline", tool_input={"tree": {"members": []}}),
            _text_turn("Done."),
        ]
    )
    result = Agent(provider=provider, model="fake-model").run_turn(
        user_text="make a fixture plate", context=_context()
    )
    return provider.calls[0], result


def test_with_the_node_tools_off_a_turn_is_offered_and_told_what_it_always_was(monkeypatch):
    off, result = _offered(monkeypatch, False)
    on, _ = _offered(monkeypatch, True)

    assert {t.name for t in off["tools"]} == {t.name for t in build_tools()}
    assert not _NODE_TOOL_NAMES & {t.name for t in off["tools"]}
    assert (
        "path"
        not in next(t for t in off["tools"] if t.name == "set_parameters").input_schema[
            "properties"
        ]
    )
    assert on["system"].startswith(off["system"]) and len(on["system"]) > len(off["system"])
    # Called anyway, a node tool is a tool the turn does not have.
    [refused] = [b for b in result.blocks if b.kind == "tool_result"]
    assert refused.is_error and "Unknown tool" in refused.content


def test_with_the_node_tools_on_they_are_offered_beside_today_s(monkeypatch):
    on, _ = _offered(monkeypatch, True)

    names = {t.name for t in on["tools"]}
    assert names == {t.name for t in build_tools()} | _NODE_TOOL_NAMES
    assert (
        "path"
        in next(t for t in on["tools"] if t.name == "set_parameters").input_schema["properties"]
    )


def _calls_turn(*calls: tuple[str, dict]) -> list[StreamChunk]:
    """A scripted assistant turn that calls each tool of ``calls`` at once, then stops."""
    from cadless.llm.types import ContentBlock

    chunks = [StreamChunk(StreamEvent.TURN_START)]
    for i, (name, tool_input) in enumerate(calls):
        block = ContentBlock.of_tool_use(id=f"tu-{i}", name=name, input=tool_input)
        chunks.append(
            StreamChunk(
                StreamEvent.TOOL_USE_STOP,
                {"id": f"tu-{i}", "name": name, "input": tool_input, "block": block},
            )
        )
    chunks += [
        StreamChunk(StreamEvent.TURN_DELTA, {"stop_reason": "tool_use"}),
        StreamChunk(StreamEvent.USAGE, {"input_tokens": 10, "output_tokens": 5}),
        StreamChunk(StreamEvent.TURN_STOP),
    ]
    return chunks


class _Port:
    """A node port that writes every tree it is handed, numbering the versions."""

    def __init__(self) -> None:
        self.written: list = []

    def read(self):
        return None

    def write(self, tree, envelopes):
        self.written.append(tree)
        return {"ok": True, "version_id": len(self.written)}, tree


_RECIPE = "from build123d import Box\nparams = {'w': 4.0}\nresult = Box(params['w'], 2, 6)\n"


def _two_leaves():
    from cadless.node_tree import LeafNode, Member, MembersNode

    return MembersNode(
        None,
        (
            Member("a", LeafNode("a" * 64, _RECIPE, {"w": 4.0})),
            Member("b", LeafNode("b" * 64, _RECIPE, {"w": 4.0})),
        ),
    )


def _node_context(pipeline=None) -> ToolContext:
    from cadless.node_turn import Draft

    context = _context(pipeline=pipeline)
    context.nodes = _Port()
    context.draft = Draft(root=_two_leaves(), loaded=True)
    return context


def _results(result) -> list:
    return [b for b in result.blocks if b.kind == "tool_result"]


def test_after_a_tree_is_written_the_script_it_does_not_hold_is_not_edited(monkeypatch):
    monkeypatch.setattr(settings, "agent_node_tools", True)
    pipeline = SpyPipeline()
    context = _node_context(pipeline)
    provider = ScriptedProvider(
        [
            _calls_turn(("place", {"path": "b", "at": [10, 0, 0]})),
            _calls_turn(
                ("edit_model", {"change": "make it taller"}),
                ("set_parameters", {"params": {"size": 20}}),
            ),
            _text_turn("Done."),
        ]
    )

    result = Agent(provider=provider, model="fake-model").run_turn(
        user_text="move b", context=context
    )

    placed, edited, reparametrized = _results(result)
    assert not placed.is_error and len(context.nodes.written) == 1
    for refused in (edited, reparametrized):
        assert refused.is_error and "changed part by part" in refused.content
    assert pipeline.calls == []


def test_a_reply_runs_at_most_its_share_of_node_tools(monkeypatch):
    from cadless import node_turn

    monkeypatch.setattr(settings, "agent_node_tools", True)
    context = _node_context()
    most = node_turn.NODE_CALLS_PER_REPLY
    provider = ScriptedProvider(
        [
            _calls_turn(*[("place", {"path": "b", "at": [i, 0, 0]}) for i in range(most + 1)]),
            _text_turn("Done."),
        ]
    )

    result = Agent(provider=provider, model="fake-model").run_turn(
        user_text="move b", context=context
    )

    *ran, refused = _results(result)
    assert len(ran) == most
    assert refused.is_error and f"at most {most} node tools in one reply" in refused.content


def test_a_turn_writes_at_most_its_share_of_trees_and_runs_at_most_its_node_tools(monkeypatch):
    from cadless import node_turn

    monkeypatch.setattr(settings, "agent_node_tools", True)
    monkeypatch.setattr(node_turn, "TREE_WRITES_MOST", 2)
    monkeypatch.setattr(node_turn, "NODE_CALLS_MOST", 4)
    context = _node_context()
    provider = ScriptedProvider(
        [
            _calls_turn(*[("place", {"path": "b", "at": [i, 0, 0]}) for i in range(3)]),
            _calls_turn(*[("place", {"path": "a", "at": [i, 0, 0]}) for i in range(2)]),
            _text_turn("Done."),
        ]
    )

    result = Agent(provider=provider, model="fake-model").run_turn(
        user_text="move b", context=context
    )

    results = _results(result)
    assert len(context.nodes.written) == 2
    assert results[2].is_error and "writes a tree at most 2 times" in results[2].content
    assert results[4].is_error and "at most 4 node tools in a turn" in results[4].content


def test_a_turn_out_of_time_runs_no_further_tool_of_the_reply():
    pipeline = SpyPipeline()
    provider = ScriptedProvider(
        [
            _calls_turn(
                ("generate_model", {"spec": "a cube"}), ("generate_model", {"spec": "a ball"})
            ),
            _text_turn("never reached"),
        ]
    )

    result = Agent(provider=provider, model="fake-model", time_budget_secs=0.0).run_turn(
        user_text="make two", context=_context(pipeline=pipeline)
    )

    assert [intent for intent, _ in pipeline.calls] == ["a cube"]
    assert "Not run: the turn time budget is spent" in _results(result)[1].content


def test_a_streamed_turn_out_of_time_runs_no_further_tool_of_the_reply():
    pipeline = SpyPipeline()
    provider = ScriptedProvider(
        [
            _calls_turn(
                ("generate_model", {"spec": "a cube"}), ("generate_model", {"spec": "a ball"})
            ),
            _text_turn("never reached"),
        ]
    )
    agent = Agent(provider=provider, model="fake-model", time_budget_secs=0.0)

    list(agent.stream_turn(user_text="make two", context=_context(pipeline=pipeline)))

    assert [intent for intent, _ in pipeline.calls] == ["a cube"]


def test_a_stopped_turn_that_only_outlined_says_nothing_was_built(monkeypatch):
    monkeypatch.setattr(settings, "agent_node_tools", True)
    context = _node_context()
    context.draft.root = None
    provider = ScriptedProvider(
        [
            _calls_turn(
                ("outline", {"tree": {"members": [{"name": "a", "envelope": [4, 2, 6]}]}}),
                ("outline", {"tree": {"members": [{"name": "b", "envelope": [4, 2, 6]}]}}),
            ),
            _text_turn("never reached"),
        ]
    )
    agent = Agent(provider=provider, model="fake-model")

    # Asked once the first outline is drawn, before the second.
    events = list(
        agent.stream_turn(
            user_text="outline it", context=context, stop=lambda: context.draft.root is not None
        )
    )

    assert context.draft.root is not None
    said = "".join(e.data.get("text", "") for e in events if e.kind == "text_delta")
    assert "Stopped before anything was built." in said


def test_a_step_set_is_written_with_the_tree_and_shown_in_the_outline(monkeypatch):
    from cadless.node_tree import Step

    monkeypatch.setattr(settings, "agent_node_tools", True)
    step = {"path": "", "index": 1, "instruction": "Put b on a.", "members": ["a", "b"]}
    provider = ScriptedProvider([_calls_turn(("set_step", step)), _text_turn("Done.")])
    context = _node_context()

    result = Agent(provider=provider, model="fake-model").run_turn(
        user_text="say how it goes together", context=context
    )

    [said] = _results(result)
    assert not said.is_error, said.content
    [written] = context.nodes.written
    assert written.steps == (Step("Put b on a.", (0, 1)),)
    assert "root step 1: Put b on a. (a, b)" in said.content


class _UnsettledPort(_Port):
    """A port whose write is still running when the wait for it ends."""

    def write(self, tree, envelopes):
        self.written.append(tree)
        return {"ok": False, "error": "still being written", "pending": True}, None


def test_a_tree_still_being_written_keeps_the_script_out_as_a_written_one_does(monkeypatch):
    monkeypatch.setattr(settings, "agent_node_tools", True)
    pipeline = SpyPipeline()
    context = _node_context(pipeline)
    context.nodes = _UnsettledPort()
    provider = ScriptedProvider(
        [
            _calls_turn(("place", {"path": "b", "at": [10, 0, 0]})),
            _calls_turn(("edit_model", {"change": "make it taller"})),
            _text_turn("Done."),
        ]
    )

    result = Agent(provider=provider, model="fake-model").run_turn(
        user_text="move b", context=context
    )

    placed, edited = _results(result)
    assert placed.is_error and "still being written" in placed.content
    assert edited.is_error and "changed part by part" in edited.content
    assert pipeline.calls == []


def test_a_build_kept_in_its_solids_is_pictured_from_its_whole_assembly_file():
    from cadless.agent import _reparam_summary, _result_summary
    from cadless.pipeline import GenerationResult

    kept = GenerationResult(ok=True, intent="a kit", code="c", assembly_glb_path="/w/assembly.glb")

    assert _result_summary(kept)["thumbnail"] == "/w/assembly.glb"
    assert _reparam_summary({"ok": True, "assembly_glb_path": "/w/assembly.glb"})["thumbnail"] == (
        "/w/assembly.glb"
    )
