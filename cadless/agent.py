"""Provider-agnostic conversational agent loop.

The self-hosted tool-use loop — the heart of the assistant. It depends ONLY on
the :mod:`cadless.llm` seam (the :class:`~cadless.llm.provider.ChatProvider`
protocol + neutral types) and a small tool registry. It never imports a vendor
SDK (no ``boto3``, no ``anthropic``): every wire-format concern lives behind the
provider seam, so the same loop drives Bedrock, Anthropic, or the offline fake.

Flow of one user turn
---------------------
1. Assemble the request: extend the static CAD system prompt with assistant
   operating instructions; replay persisted chat as neutral ``messages``;
   summarize the current model (code + params) into a context block; append the
   new user message.
2. Stream a turn from the provider, accumulating text + ``tool_use`` blocks.
3. If the turn stopped with ``stop_reason == tool_use``: execute each requested
   tool, append the assistant's ``tool_use`` block(s) and the resulting
   ``tool_result`` block(s) to the running transcript, and loop.
4. Repeat until the model emits ``end_turn`` — or a hard cap trips.

Hard caps (a misbehaving model can never loop unboundedly):
  * ``max_tool_iters`` — tool round-trips per turn (default :data:`Settings`).
  * identical-tool-call debounce — the same ``(name, input)`` twice in a turn is
    refused with an error ``tool_result`` instead of re-executing.
  * same-stage convergence escalation — layered above the debounce:
    the repair loop's ``attempt_count``/``last_stage`` are surfaced in the tool
    result, and repeated failures at the same stage append guidance steering the
    model to ``ask_clarification`` instead of burning the repair budget.
  * per-turn token + wall-clock budget — an assembly turn, asked for or inherited,
    runs under a wall-clock budget of its own.
A cap that stops the turn — the iteration cap or a budget — ends it with a line
naming the cap, in the transcript and, when the turn is streamed, in the stream.
A build that gets no result back from the build service ends the turn the same
way, and any tool left in the same batch is not run: another go would only wait
on the same service.

Tools (lean, high-impact) — wrappers over the EXISTING pipeline / reparametrize
primitive, reused unchanged:
  * ``generate_model(spec, requested_mm)`` — fresh build123d model via the pipeline.
  * ``edit_model(change, requested_mm)``   — refine the current code via the pipeline.
    ``requested_mm``, optional on both, gives the overall sides the user asked for.
  * ``set_parameters(params)`` — deterministic re-run via ``reparametrize`` (no
    LLM; rebuilt and judged by the pipeline's ``rebuild``, never ``Pipeline.run``).

``run_turn`` returns the assembled neutral blocks for persistence.
"""

from __future__ import annotations

import bisect
import json
import logging
import math
import re
import threading
import time
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import PurePath
from typing import Any

from cadless.assembly_check import requested_slack
from cadless.catalog.manifest import StepGeometry
from cadless.config import Settings, settings
from cadless.llm.provider import ChatProvider, ImagesUnsupported
from cadless.llm.types import (
    ContentBlock,
    Message,
    StreamEvent,
    ToolDef,
    TurnParams,
)
from cadless.node_tree import MembersNode, NodeRefused
from cadless.node_turn import (
    Draft,
    Generated,
    NodePort,
    add_member,
    outline,
    outline_lines,
    place,
    recipe_of,
    remove_member,
    set_step,
    split_member,
    take,
    write_leaves,
)
from cadless.node_turn import set_parameters as set_leaf_parameters
from cadless.params import apply_param_overrides, extract_params
from cadless.pipeline import UNAVAILABLE_STAGE, GenerationResult, Pipeline, candidate_dir
from cadless.print_fit import room
from cadless.printer_profile import AssemblySpec, fmt, requested_lengths
from cadless.server_paths import told_logged
from cadless.system_prompt import SYSTEM_PROMPT

logger = logging.getLogger(__name__)

# --- tool registry ----------------------------------------------------------

GENERATE_MODEL = "generate_model"
EDIT_MODEL = "edit_model"
SET_PARAMETERS = "set_parameters"
ASK_CLARIFICATION = "ask_clarification"
SUBMIT_PLAN = "submit_plan"

# The node tools, offered only with ``settings.agent_node_tools`` on.
OUTLINE = "outline"
WRITE_LEAF = "write_leaf"
EDIT_LEAF = "edit_leaf"
PLACE = "place"
ADD_MEMBER = "add_member"
REMOVE_MEMBER = "remove_member"
SET_STEP = "set_step"
SPLIT_MEMBER = "split_member"
NODE_TOOLS = frozenset(
    {OUTLINE, WRITE_LEAF, EDIT_LEAF, PLACE, ADD_MEMBER, REMOVE_MEMBER, SET_STEP, SPLIT_MEMBER}
)

# How many leaves one write_leaf call generates at once.
_LEAVES_AT_ONCE = 4

# Hard cap: a single ``ask_clarification`` call may pose at most this many
# questions. Anything beyond is truncated (the model is told to ask sparingly).
MAX_CLARIFICATION_QUESTIONS = 3

#: The most characters of a question, of an option, and of an answer to one.
CLARIFICATION_TEXT_MOST = 2000

# Hard cap: a single ``submit_plan`` call may list at most this many steps. The
# plan is meant to be a brief overview, not an exhaustive script.
MAX_PLAN_STEPS = 8


#: The overall size the user asked for, offered on both build tools. Optional
#: because most requests give no such thing, and a statement the model cannot
#: copy is worse than none. No length bounds in the schema: a size is read as one
#: to three lengths where it is taken, and a keyword some provider rejects would
#: fail every turn.
_REQUESTED_MM = {
    "type": "array",
    "items": {"type": "number"},
    "description": (
        "The overall sides the user asked for -- its length, width or height -- in "
        "millimetres: converted if the user used another unit, otherwise exactly as "
        "given. Give only the sides the user gave, one, two or all three, in any "
        "order, and never a side of your own choosing: the sides the user left open "
        "are the design's. For a proportional resize of the current model give all "
        "three, the model's measured size times one factor, worked out as the "
        "operating instructions say. Omit it when the user gave no overall size. "
        "Never adjust them to fit a printer."
    ),
}

#: Millimetres in one of each unit a message may give a length in.
_MM_PER_UNIT = {
    "mm": 1.0,
    "millimeter": 1.0,
    "millimeters": 1.0,
    "millimetre": 1.0,
    "millimetres": 1.0,
    "cm": 10.0,
    "centimeter": 10.0,
    "centimeters": 10.0,
    "centimetre": 10.0,
    "centimetres": 10.0,
    "m": 1000.0,
    "meter": 1000.0,
    "meters": 1000.0,
    "metre": 1000.0,
    "metres": 1000.0,
    "in": 25.4,
    "inch": 25.4,
    "inches": 25.4,
    "''": 25.4,
    '"': 25.4,
    "″": 25.4,
    "ft": 304.8,
    "foot": 304.8,
    "feet": 304.8,
    "'": 304.8,
    "′": 304.8,
}

# Longest first, so "mm" is read before "m" and "inches" before "in".
_UNIT = "|".join(re.escape(unit) for unit in sorted(_MM_PER_UNIT, key=len, reverse=True))
_NUMBER = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+"
# Every gap is bounded: a message is the user's to make as long as they like, and
# unbounded gaps either side of an optional mark let a long run of spaces cost
# time in the square of its length.
_GAP = r"\s{0,3}"
# The unit is matched as ASCII: folded the Unicode way, a dotless "ı" reads as
# "i" and the word matched is then no unit this table names.
_TERM = re.compile(rf"({_NUMBER})(?:{_GAP}-?{_GAP}((?a:{_UNIT})))?", re.IGNORECASE)
# A run of lengths joined as a box is ("10 x 5 x 2 cm"), where one unit can
# serve them all: three at most, as a box has, since a repetition with no bound
# holds memory for every character of a long one while the match is tried.
# Never preceded or followed by a letter, so "M3" and "3D" are no lengths; the
# edges look at ASCII only, so a length run straight into a word of a script
# written without spaces still reads.
_LENGTHS = re.compile(
    rf"(?<![A-Za-z0-9.,])(?:{_TERM.pattern})"
    rf"(?:{_GAP}(?:[x×*]|by){_GAP}(?:{_TERM.pattern})){{0,2}}"
    r"(?![A-Za-z0-9])",
    re.IGNORECASE,
)
#: How much of one message is read for lengths, in characters. A message has no
#: length limit, and every length read is kept for the rest of the turn; past
#: this a stated size is simply not read, which holds a build to less, never to
#: more.
_READ_MOST = 100_000
#: How many lengths one message keeps, the first it states: enough for any size
#: a person writes down, and a bound on what the turn holds for each message.
_KEPT_MOST = 200
#: How many lengths a turn keeps in all, the latest: a side is backed by one,
#: so more than any request names add nothing, and every message sent into a
#: turn would otherwise cost more than the one before.
_HEARD_MOST = 2000
# "in" followed by a word may be the preposition ("400 in length") rather than
# inches ("16 in wide"), so such a length is read both ways.
_WORD_AFTER = re.compile(r"\s+[A-Za-z]")


def stated_lengths(text: str) -> tuple[float, ...]:
    """The lengths ``text`` states, in millimetres, in the order it states them.

    What holds a build is what the user said, so this reads the user's words
    rather than taking the model's word for them. Every number counts, a bare
    one as millimetres, because reading too many costs little: a length only
    ever backs a size a build call states, never invents one, so an extra one
    matters only where the call states that same figure. In a box the unit
    given once serves the lengths around it.
    """
    text = text[:_READ_MOST]
    lengths: list[float] = []
    for run in _LENGTHS.finditer(text):
        terms = [
            (float(number.replace(",", "")), unit.lower() if unit else None)
            for number, unit in _TERM.findall(run.group(0))
        ]
        # A length's own unit, else the next one the run gives, else the last:
        # one pass each way, since a run is as long as the message.
        ahead: list[str | None] = []
        nearest = None
        for _, unit in reversed(terms):
            nearest = unit or nearest
            ahead.append(nearest)
        ahead.reverse()
        behind = None
        for (value, _), unit in zip(terms, ahead, strict=True):
            behind = unit or behind or "mm"
            length = value * _MM_PER_UNIT[behind]
            if math.isfinite(length) and length > 0:
                lengths.append(length)
        value, own = terms[-1]
        if own == "in" and _WORD_AFTER.match(text, run.end()) and 0 < value < math.inf:
            lengths.append(value)
    return tuple(lengths[:_KEPT_MOST])


def heard_lengths(stated: Sequence[float] | None, text: str) -> list[float]:
    """``stated`` with the lengths ``text`` states added: each figure as many times
    as the one message that states it most.

    Not added up across messages: a retry sends the same words again, and a
    "400 mm long" said twice would back a width of 400 the orchestrator chose.
    """
    merged = list(stated or ())
    have = Counter(merged)
    for value, count in Counter(stated_lengths(text)).items():
        merged.extend([value] * (count - have[value]))
    return merged[-_HEARD_MOST:]


def _three_lengths(value: object) -> tuple[float, ...] | None:
    """``value`` where it is three positive finite lengths, else ``None``."""
    lengths = requested_lengths(value)
    return lengths if lengths is not None and len(lengths) == 3 else None


def _resizes(requested: tuple[float, ...], measured: tuple[float, ...]) -> bool:
    """Whether ``requested`` is ``measured`` times one factor, smallest side with
    smallest."""
    wants, sides = sorted(requested), sorted(measured)
    factor = wants[-1] / sides[-1]
    return all(
        abs(want - side * factor) <= requested_slack(want)
        for want, side in zip(wants, sides, strict=True)
    )


def _held_size(
    requested: tuple[float, ...] | None, context: ToolContext, *, resizing: bool
) -> tuple[float, ...] | None:
    """The part of a build call's ``requested`` size the turn holds its builds to.

    All of it where the call is ``resizing`` the model it acts on -- the one
    the turn started on, or the latest build in the turn -- and the size is that
    model's times one factor, since two of its sides are the
    model's and no words of the user's give them; a new model is never such a
    resize, whatever its proportions. Otherwise only the sides the user's words
    back (:func:`_backed`): a side the orchestrator chose itself would refuse a
    build for a number nobody asked for. Where the words are not known, the size
    is taken as stated.
    """
    if requested is None or context.stated_mm is None:
        return requested
    measured = context.measured_mm or _three_lengths(context.start_size_mm)
    if resizing and measured is not None and len(requested) == 3:
        if _resizes(requested, measured):
            return requested
    return _backed(requested, context.stated_mm) or None


def _backed(requested: tuple[float, ...], stated: Sequence[float]) -> tuple[float, ...]:
    """The sides of ``requested`` the ``stated`` lengths back, at the stated figures.

    Each stated length backs one side, so a width that happens to equal the one
    length the user gave is still the orchestrator's own. As many sides as can
    be are backed: taken in the order their reach ends, each takes the least
    stated length within its slack, which no other order beats, so the answer
    does not depend on the order the sides came in, which is the order they
    are kept in.
    """
    left = sorted(stated)
    kept: dict[int, float] = {}
    ends = {index: want + requested_slack(want) for index, want in enumerate(requested)}
    for index in sorted(ends, key=ends.__getitem__):
        want = requested[index]
        at = bisect.bisect_left(left, want - requested_slack(want))
        if at < len(left) and left[at] <= ends[index]:
            kept[index] = left.pop(at)
    return tuple(kept[index] for index in sorted(kept))


def _sized(spec: AssemblySpec | None, requested: tuple[float, ...] | None) -> AssemblySpec | None:
    """``spec`` holding a build to ``requested``, the turn's own copy untouched."""
    if spec is None or requested is None:
        return spec
    return replace(spec, requested_mm=requested)


def _generation_spec(context: ToolContext) -> AssemblySpec | None:
    """The spec a ``generate_model`` call builds against.

    What the turn asked for, or -- once the turn has called ``edit_model`` or
    ``set_parameters`` -- what the model being edited was built as: a generation
    after an edit is the orchestrator regenerating that model, not a new one the
    user asked for.
    """
    if context.assembly is not None:
        return context.assembly
    return context.inherited_assembly if context.edited_this_turn else None


def build_tools(*, node_tools: bool = False) -> list[ToolDef]:
    """The neutral tool definitions exposed to the model.

    Schemas are intentionally minimal — one high-signal field per tool, plus the
    optional overall size on the two that build — because the heavy lifting
    happens in the wrapped pipeline. ``node_tools`` adds the tools that write a
    nested project one leaf or placement at a time, and a ``path`` on
    ``set_parameters`` naming the leaf; without it the list is as it always was.
    """
    tools = _plain_tools()
    if not node_tools:
        return tools
    for tool in tools:
        if tool.name == SET_PARAMETERS:
            tool.input_schema["properties"]["path"] = {
                "type": "string",
                "description": (
                    "With the node tools: the path of the outline's leaf to re-run. "
                    "Leave it out for the current single-script model."
                ),
            }
    return tools + _node_tools()


_PATH = {"type": "string", "description": "A member's path from the root, as 'clamp/jaw'."}
_AT = {
    "type": "array",
    "items": {"type": "number"},
    "description": (
        "Where the member stands in its parent: [x, y, z] in mm, or a pose "
        "[x, y, z, qx, qy, qz, qw]."
    ),
}
_ENVELOPE = {
    "type": "array",
    "items": {"type": "number"},
    "description": "The leaf's interface: the sides it is built within, [x, y, z] in mm.",
}


def _node_tools() -> list[ToolDef]:
    """The tools that write a nested project one leaf or placement at a time."""
    member = {
        "type": "object",
        "description": (
            "A member: {name, at, envelope} for a leaf, or {name, at, members: [...]} "
            "for a sub-assembly."
        ),
    }
    return [
        ToolDef(
            name=OUTLINE,
            description=(
                "Write the project's tree with no geometry: each member's name, where it "
                "stands, and for each leaf its envelope (the sides it is built within). "
                "Checked on the envelopes. Replaces the tree, or with `under` the member "
                "at that path, which is how a large tree is written one sub-assembly at "
                "a time."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "tree": {
                        "type": "object",
                        "properties": {"members": {"type": "array", "items": member}},
                        "required": ["members"],
                    },
                    "under": _PATH,
                },
                "required": ["tree"],
            },
        ),
        ToolDef(
            name=WRITE_LEAF,
            description=(
                "Write the recipes of one or more leaves of the outline, each from its "
                "own brief, all at once. Each leaf is one solid at its own origin, built "
                "within its envelope; one that misses it is reported at its path. When "
                "every leaf is written and fits, the tree is built and saved."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "leaves": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "path": _PATH,
                                "brief": {"type": "string", "description": "What to build."},
                            },
                            "required": ["path", "brief"],
                        },
                    }
                },
                "required": ["leaves"],
            },
        ),
        ToolDef(
            name=EDIT_LEAF,
            description=(
                "Edit one written leaf's recipe: a surgical change to that leaf alone, "
                "which is how a leaf is repaired."
            ),
            input_schema={
                "type": "object",
                "properties": {"path": _PATH, "change": {"type": "string"}},
                "required": ["path", "change"],
            },
        ),
        ToolDef(
            name=PLACE,
            description="Move a member to where it stands in its parent. Builds nothing.",
            input_schema={
                "type": "object",
                "properties": {"path": _PATH, "at": _AT},
                "required": ["path", "at"],
            },
        ),
        ToolDef(
            name=ADD_MEMBER,
            description=(
                "Add a new leaf to an assembly of the outline: its name, where it stands "
                "and its envelope. Write it with write_leaf."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "path": {**_PATH, "description": "The assembly to add to; '' is the root."},
                    "name": {"type": "string"},
                    "at": _AT,
                    "envelope": _ENVELOPE,
                },
                "required": ["path", "name", "envelope"],
            },
        ),
        ToolDef(
            name=REMOVE_MEMBER,
            description="Remove a member and everything under it.",
            input_schema={
                "type": "object",
                "properties": {"path": _PATH},
                "required": ["path"],
            },
        ),
        ToolDef(
            name=SET_STEP,
            description=(
                "Set an assembly step of an assembly of the outline: its number from 1 "
                "(one past the last adds a step), what to do, and the members it fits."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "path": {**_PATH, "description": "The assembly; '' is the root."},
                    "index": {"type": "integer"},
                    "instruction": {"type": "string"},
                    "members": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["path", "index", "instruction", "members"],
            },
        ),
        ToolDef(
            name=SPLIT_MEMBER,
            description=(
                "Cut a written leaf at a seam into two members, behind and ahead, joined "
                "by split_and_join's dovetails or pegs: the plane through `origin` facing "
                "`normal`, the halves going together along `insert_along`, one of the six "
                "axis directions such as [0, 0, 1]."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "path": _PATH,
                    "origin": {"type": "array", "items": {"type": "number"}},
                    "normal": {"type": "array", "items": {"type": "number"}},
                    "insert_along": {"type": "array", "items": {"type": "integer"}},
                    "clearance": {"type": "number"},
                },
                "required": ["path", "origin", "normal", "insert_along"],
            },
        ),
    ]


def _plain_tools() -> list[ToolDef]:
    return [
        ToolDef(
            name=GENERATE_MODEL,
            description=(
                "Generate a brand-new build123d model from a natural-language "
                "specification. Use when the user wants a fresh part (not an edit "
                "of the current one). Returns build result, metrics, and a render "
                "thumbnail."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "spec": {
                        "type": "string",
                        "description": "Full natural-language description of the part to build.",
                    },
                    "requested_mm": _REQUESTED_MM,
                },
                "required": ["spec"],
            },
        ),
        ToolDef(
            name=EDIT_MODEL,
            description=(
                "Edit the CURRENT model to satisfy a change request (the current "
                "code is in your context). Makes a MINIMAL, surgical edit that "
                "preserves all existing geometry and structure — change only what "
                "the request requires, never rewrite or simplify the model from "
                "scratch. Use for incremental geometry/construction changes. For a "
                "pure dimensional change that an existing `params` value already "
                "expresses, prefer set_parameters instead. Returns build result, "
                "metrics, and a thumbnail."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "change": {
                        "type": "string",
                        "description": "The change to make, e.g. 'make the hole 8mm'.",
                    },
                    "requested_mm": _REQUESTED_MM,
                },
                "required": ["change"],
            },
        ),
        ToolDef(
            name=SET_PARAMETERS,
            description=(
                "Deterministically re-run the current model with overridden named "
                "dimensions from its `params` block. No code is regenerated — use "
                "this for pure dimensional changes that the parameters already "
                "express (faster and exact). Returns the re-run result."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "params": {
                        "type": "object",
                        "description": "Map of parameter name -> new numeric/string/bool value.",
                    }
                },
                "required": ["params"],
            },
        ),
        ToolDef(
            name=ASK_CLARIFICATION,
            description=(
                "Ask the user one or more clarifying questions when the request is "
                "genuinely ambiguous and a stated default would not do. This ENDS "
                f"your turn: you will not act until the user replies. Ask at most "
                f"{MAX_CLARIFICATION_QUESTIONS} questions, only the essential ones — "
                "prefer sensible defaults over over-asking. Provide `options` for a "
                "question when a few choices cover the likely answers, and name the one "
                "you would pick as `recommended`: the questions are shown together as "
                "one form, answered in one reply."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "questions": {
                        "type": "array",
                        "description": (f"Up to {MAX_CLARIFICATION_QUESTIONS} questions to ask."),
                        "items": {
                            "type": "object",
                            "properties": {
                                "text": {
                                    "type": "string",
                                    "description": "The question to ask the user.",
                                },
                                "options": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "description": (
                                        "Optional quick-reply choices for this question."
                                    ),
                                },
                                "recommended": {
                                    "type": "string",
                                    "description": (
                                        "Optional: the one of `options` you would pick, "
                                        "shown as the recommended choice."
                                    ),
                                },
                            },
                            "required": ["text"],
                        },
                    }
                },
                "required": ["questions"],
            },
        ),
        ToolDef(
            name=SUBMIT_PLAN,
            description=(
                "Submit a short ordered plan of the steps you are about to take, "
                "BEFORE calling generate_model/edit_model, for any non-trivial part "
                "(e.g. base plate -> bolt circle -> vented rotor -> fillets). This "
                "does NOT end your turn: after submitting the plan, call the action "
                "tool to carry it out. Skip the plan entirely for trivial requests. "
                f"List at most {MAX_PLAN_STEPS} concise steps."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "steps": {
                        "type": "array",
                        "description": (f"Up to {MAX_PLAN_STEPS} ordered, concise plan steps."),
                        "items": {"type": "string"},
                    }
                },
                "required": ["steps"],
            },
        ),
    ]


# --- tool execution context -------------------------------------------------


# A reparametrize callable: (code, overrides) -> result dict. Defaults to
# :meth:`ToolContext.edit_parameters`, which hands the turn's export directory and
# assembly to the model-free :func:`_default_reparametrize`.
ReparametrizeFn = Callable[[str, dict], dict]


@dataclass
class ToolContext:
    """Everything the tools need to run, kept out of the vendor-agnostic loop.

    ``pipeline`` is the existing CAD :class:`~cadless.pipeline.Pipeline`
    (injectable for tests). ``current_code`` / ``current_params`` describe the
    model the conversation is currently about — threaded into ``edit_model`` and
    ``set_parameters`` and summarized into the system context block.

    ``grounding`` is the dynamic-RAG block retrieved once per turn at
    the async layer (where the KB store lives) and handed down to the sync agent
    loop. It is forwarded only to ``generate_model`` (fresh generation); the
    edit/refine path never sees it. ``None`` => legacy no-retrieval behavior.

    ``forge`` + ``forge_n`` are the per-turn forge-mode gate (C4). When
    ``forge`` is True AND ``forge_n > 1``, a FRESH ``generate_model`` fans out
    ``forge_n`` candidates and judges them (best-of-N) instead of a single
    ``pipeline.run``; the winner is returned as the normal payload and the losers
    are surfaced under ``payload["forge"]`` for the chat layer to persist as
    non-current candidate rows. ``edit_model`` / ``set_parameters`` never forge.
    Default off => byte-for-byte the legacy single-run path.
    """

    pipeline: Any = None
    reparametrize: ReparametrizeFn | None = None
    current_code: str | None = None
    current_params: dict = field(default_factory=dict)
    # The scale the current code is built at, script unit to millimetres: an
    # edit is built at it again, since it keeps the script's unit, and a fresh
    # model, which the engine writes in millimetres, at 1.0. ``None`` where it
    # cannot be told, and then nothing is built from the current code.
    export_scale: float | None = 1.0
    # Where ``export_scale`` is ``None`` because only a build can show it, what
    # tells it: called at the first build from the current code rather than when
    # the turn starts, so a turn that builds nothing from that code pays for no
    # build to measure it. It may raise ``ValueError`` saying why it could not.
    measure_scale: Callable[[], float | None] | None = None
    # The measured overall size of the model the turn starts on, along X, Y and Z
    # in millimetres, or ``None`` where it is not known in them. Shown in the
    # context block because the code alone gives a resize nothing but one feature's
    # constant to scale from, and a factor taken from that is the wrong factor for
    # the whole model. It is never updated: the block is written once, before the
    # first tool, and a build later in the turn reports its own size in its result,
    # which is where the operating instructions send a resize that follows it.
    start_size_mm: tuple[float, float, float] | None = None
    # The measured size of the model a resize acts on, once a build in the turn
    # has changed it: that build's box, which the operating instructions send a
    # resize to, so the size the turn started on would hold two sides of a
    # correct resize to the old model. Kept only where ``start_size_mm`` gave
    # the turn a size in millimetres; ``None`` until a build, and then
    # ``start_size_mm`` stands.
    measured_mm: tuple[float, ...] | None = None
    # The motion file stored with the model the turn starts on, as its bytes, or
    # ``None``: a parameter edit hands its order on to the check as a hint, to be
    # confirmed rather than searched for. Dropped once the turn adopts other
    # code, since it was proved of the code it came with.
    motion: bytes | None = None
    # Where the motion is still to be read, what reads it: called at the turn's
    # first parameter edit rather than when the turn starts, so a turn that edits
    # no parameters reads no file for it. Dropped with ``motion``.
    read_motion: Callable[[], bytes | None] | None = None
    export_dir: str | None = None
    grounding: str | None = None
    # The turn's attached reference images. Unlike ``grounding`` these reach every
    # build path — fresh, edit, and each forge candidate — because the picture is
    # the request rather than an extra hint about it.
    images: list[ContentBlock] = field(default_factory=list)
    forge: bool = False
    forge_n: int = 1
    # The machine this turn is building for. This is the answer rather than one
    # of the inputs to it: whoever builds this context has already decided, and
    # ``None`` is an ordinary turn whose prompt is left exactly as it is.
    # Forwarded to every path that generates code, including an edit -- unlike
    # ``grounding``, which stops at fresh generation. That an edit acts on a model
    # which already chose how many parts it is in is a statement about what its
    # prompt should SAY, and `cadless.prompts` acts on it by framing an edit with
    # the constraints alone; it is not a reason to withhold the value, which also
    # decides which checks the parts are held to.
    assembly: AssemblySpec | None = None
    # The same machine, reached the other way: what the model being edited was
    # already built as, rather than what this turn asked for. Separate from
    # ``assembly`` because the two are not entitled to the same paths. A fresh
    # generation starts a new model, so only an explicit request may make it an
    # assembly -- inheriting there would make the opt-in permanent: switching the
    # composer's toggle off would take nothing back. An edit acts on the model that
    # already exists, so it takes either, and so does a generation that
    # regenerates the model this turn was editing (``edited_this_turn``).
    inherited_assembly: AssemblySpec | None = None
    # The overall sides the user asked for, as far as ``stated_mm`` backs them,
    # pinned by the first build call of the turn that stated any. On a turn that
    # asks for an assembly every build is held to them from then on -- the one
    # that pinned them, and a parameter change too -- until the user sends
    # another message into the running turn. Pinned
    # rather than read afresh from each call because an orchestrator refused for
    # size can restate the request smaller, or reach for a parameter change, and
    # holding that to its own statement would pass the very build the check
    # exists to refuse. A later turn starts with nothing pinned, so a resize the
    # user asks for then is free. Kept off ``assembly`` and ``inherited_assembly``
    # so the turn's own specs never change.
    requested_mm: tuple[float, ...] | None = None
    # The lengths the user's own words state, in millimetres: whatever the caller
    # read from the user's earlier messages in the conversation -- a size given
    # before a clarifying question, or before "try again", is still the request
    # -- then this turn's message and every one sent into the running turn, which
    # the loop adds through :func:`heard_lengths`. A size a build call states is
    # pinned only as far as these
    # back it, or as a proportional resize of the measured model, because the
    # orchestrator filled in sides of its own however it was told not to, and
    # builds were refused for missing them. ``None`` where the words are not
    # known -- a caller driving the tools without a turn -- and a stated size is
    # then taken as it stands.
    stated_mm: list[float] | None = None
    # Whether this turn has called ``edit_model`` or ``set_parameters``, set
    # before either builds so one that fails or raises counts too. A
    # ``generate_model`` after one is the orchestrator regenerating the model it
    # was editing -- the fallback after edits that would not validate -- rather
    # than a new model the user asked for, so it keeps the spec the edit had and
    # the model stays an assembly. The fresh build a turn opens with ("forget
    # that, make me a simple cube") is never a regeneration, since nothing has
    # set it yet, and a message the user sends into the running turn clears it,
    # as it clears the pinned size: the user may be asking for a new model.
    edited_this_turn: bool = False
    # Live token sink for streaming codegen: when set, fresh
    # ``generate_model`` codegen deltas are pushed here AS the code is written
    # (the chat layer wires it to the SSE queue), instead of being collected into
    # the post-tool progress burst. ``None`` => codegen is not surfaced live.
    on_codegen: Callable[[str], None] | None = None
    # Live sink for the render critique: the views the reviewer looked at and
    # the verdict it reached, pushed as each round settles rather than collected
    # into the post-tool burst — by then the loop they describe is over.
    # ``None`` => the captures are dropped rather than collected.
    on_critique: Callable[[dict], None] | None = None
    # Where the model's written reading of an attached picture is handed back, so
    # the chat layer can keep it beside the image and give it to later turns in
    # place of the pixels. ``None`` => nobody is collecting one.
    on_reading: Callable[[str], None] | None = None
    # Where the node tools read the project's tree and write a finished one,
    # supplied by the chat layer with the node tools on; ``None`` otherwise.
    nodes: NodePort | None = None
    # The tree the node tools are writing this turn.
    draft: Draft = field(default_factory=Draft)

    def __post_init__(self) -> None:
        if self.pipeline is None:
            self.pipeline = Pipeline()
        if self.reparametrize is None:
            self.reparametrize = self.edit_parameters

    def edit_parameters(self, code: str, overrides: dict) -> dict:
        """The default parameter edit, rebuilt where this turn collects its files.

        Read from the context when called rather than when bound, because a turn
        can replace the model it started on before it edits one. An edit acts on
        the model that already exists, so -- as for ``edit_model`` -- what it was
        built as counts as much as what this turn asked for. Kept to the
        two-argument shape a :data:`ReparametrizeFn` has, so one supplied from
        outside, or one wrapping this, is called as it always was. Held to the
        size pinned this turn, where one is, as every build of the turn is.
        """
        # Handed on only where there is one, so an edit with nothing stored asks
        # what it always did.
        if self.read_motion is not None:
            self.motion, self.read_motion = self.read_motion(), None
        hinted = {} if self.motion is None else {"motion": self.motion}
        return _default_reparametrize(
            code,
            overrides,
            export_dir=self.export_dir,
            assembly=_sized(self.assembly or self.inherited_assembly, self.requested_mm),
            export_scale=_known_scale(self),
            **hinted,
        )


def _known_scale(context: ToolContext) -> float:
    """The scale a build from ``context``'s current code is made at, refused where
    it cannot be told rather than guessed: a guess can build it at another unit's
    scale. Measured here where it waits on a measurement, once: one that raises is
    tried again at the next build."""
    if context.export_scale is None and context.measure_scale is not None:
        context.export_scale = context.measure_scale()
        context.measure_scale = None
    if context.export_scale is None:
        raise ValueError(
            "the unit this model's script is written in cannot be worked out, so "
            "nothing is built from its code; tell the user, and offer to generate a "
            "new model"
        )
    return context.export_scale


def _room_for(context: ToolContext) -> tuple[float, float, float] | None:
    """The printer's room, width, depth and height, on an assembly turn; else ``None``."""
    spec = context.assembly or context.inherited_assembly
    if spec is None:
        return None
    space = room(spec.volume)
    return (space.width, space.depth, space.height)


def _generated(res: GenerationResult) -> Generated:
    return Generated(
        ok=res.ok,
        code=res.code,
        params=res.parameters,
        sides=_three_lengths(res.bbox),
        error=res.error,
    )


def _measured_leaf(recipe: str, params: dict, context: ToolContext) -> Generated:
    """``recipe`` built with ``params``, as a parameter edit builds a script, for its sides."""
    out = _default_reparametrize(recipe, params, export_dir=candidate_dir(context.export_dir, 0))
    return Generated(
        ok=bool(out.get("ok")),
        code=recipe,
        params=params,
        sides=_three_lengths(out.get("bbox")),
        error=out.get("error"),
    )


def _generate_leaves(asked: list[tuple[str, str]], context: ToolContext) -> list[Generated]:
    """One generation for each leaf ``asked`` names, run at once as forge runs its candidates.

    Each its own reply, under the cap any generation has, and each into a
    directory of its own; one that raises is a failed leaf, not a failed call.
    """

    def one(index: int, brief: str) -> Generated:
        try:
            res = context.pipeline.run(brief, export_dir=candidate_dir(context.export_dir, index))
        except Exception as exc:  # noqa: BLE001 - one leaf failing leaves the others standing
            said = told_logged(f"{type(exc).__name__}: {exc}", logger, "a leaf failed")
            return Generated(False, error=said)
        return _generated(res)

    with ThreadPoolExecutor(max_workers=min(len(asked), _LEAVES_AT_ONCE)) as pool:
        return list(pool.map(one, range(len(asked)), [brief for _, brief in asked]))


def _default_reparametrize(
    code: str,
    overrides: dict,
    *,
    export_dir: str | None = None,
    assembly: AssemblySpec | None = None,
    export_scale: float = 1.0,
    motion: bytes | None = None,
) -> dict:
    """Deterministic, LLM-free re-run using the existing ``params`` primitive.

    Splices ``overrides`` into the script's ``params`` literal
    (:func:`cadless.params.apply_param_overrides`) and rebuilds the edited script
    with :func:`cadless.pipeline.rebuild`, so its parts are measured and judged
    as a generated build's are and its files land where the turn collects them.
    ``assembly`` is the machine the model is built for, if it is an assembly.
    ``motion`` is the motion stored with ``code``, which the rebuild hands on as
    a hint. No model call.
    """
    from cadless.pipeline import rebuild

    new_code = apply_param_overrides(code, overrides)
    rb = rebuild(
        new_code,
        export_dir=export_dir,
        assembly=assembly,
        export_scale=export_scale,
        motion=motion,
    )
    res = rb.result
    return {
        "ok": rb.ok,
        "error": rb.error,
        "code": new_code,
        "parameters": {**extract_params(code), **overrides},
        "volume": res.volume,
        "bbox": res.bbox,
        "glb_path": res.glb_path,
        "step_path": res.step_path,
        "stl_path": res.stl_path,
        "obj_path": res.obj_path,
        "assembly_glb_path": res.assembly_glb_path,
        "parts": res.parts,
        "toolchain": res.toolchain,
        "assembly": rb.assembly,
        "guide": rb.guide,
        # Only a build that got no result back carries a stage: an edit has no
        # repair loop, so there is no other stage for it to report.
        "last_stage": UNAVAILABLE_STAGE if res.unavailable else None,
    }


def _route_live_events(on_progress, on_codegen, on_critique=None):
    """Wrap a pipeline ``on_progress`` so the live-only events stream as they happen.

    Two kinds of event are worth nothing after the fact. Codegen token events
    (``{"event": "codegen", "text": …}``) are the code being written, and
    critique events (``{"event": "critique", "views": …}``) are what the
    reviewer saw mid-loop. Both are forwarded to their live sink the moment they
    arrive (the chat layer pushes them to the SSE queue) and are NOT added to
    the collected progress events, which burst as one ``tool_progress`` after
    the tool settles — by which time the loop they describe is over. Leaving
    them in the collected stream as well would deliver each of them twice.

    Every other progress event flows to ``on_progress`` unchanged. With no sink
    for a live kind, that kind is dropped rather than collected: hundreds of
    token rows, or several hundred kilobytes of base64, are no use to a
    consumer that cannot show them as they arrive.
    """

    def _route(event: dict) -> None:
        kind = event.get("event")
        if kind == "codegen":
            if on_codegen is not None:
                on_codegen(event.get("text", ""))
            return
        if kind == "critique":
            if on_critique is not None:
                on_critique(event)
            return
        if on_progress is not None:
            on_progress(event)

    return _route


def _result_summary(result: GenerationResult) -> dict:
    """The result + metrics + thumbnail payload; the model is shown it as JSON.

    ``attempt_count`` and ``last_stage`` surface the internal repair
    loop's convergence state so the orchestrator can detect a repeated 'Nth
    failure at the same stage' cycle and escalate to ``ask_clarification`` instead
    of burning the repair budget on the same failure.

    ``critique`` carries the render review's last verdict and nothing else — a
    boolean and an attempt number, never the reviewer's words. Without it a
    build that ran out of repair budget still reports a clean ``ok: True``, and
    the model announces a finished part beside a review saying it is wrong. With
    the words it would instead be handed a vision model's free prose, written
    from a prompt carrying the user's own, as something to act on.

    ``assembly`` carries the geometric verdict on a multi-part build, for the
    same reason ``critique`` is here: without it the orchestrator announces a set
    of parts with no idea whether they go together, and it is the only place the
    assembly order is readable once the loop has finished. It does carry its
    findings' text, unlike ``critique`` — they are the engine's own sentences
    about geometry it measured rather than a model's prose.
    """
    return {
        "ok": result.ok,
        "error": result.error,
        "code": result.code,
        "attempt_count": result.attempt_count,
        "last_stage": result.last_stage,
        "critique": result.critique,
        "assembly": result.assembly,
        # How the parts go together, in the words a reader is shown. Here for the
        # reason assembly is: the orchestrator otherwise announces a set of parts
        # while the one thing saying how to put them together sits unmentioned.
        "guide": result.guide,
        "metrics": {
            "volume": result.volume,
            "bbox": list(result.bbox) if result.bbox else None,
            "parameters": result.parameters,
        },
        # GLB render is the thumbnail artifact: a build kept in solids writes no
        # part GLB, and its whole-assembly GLB is its picture.
        "thumbnail": result.glb_path or result.assembly_glb_path,
        # For the chat layer to store with the version; kept out of the tool
        # result the model reads, as ``forge`` is.
        "parts": result.parts,
        # For the chat layer's store to check the solid's key against; kept out
        # the same way.
        "toolchain": result.toolchain,
    }


def _guide_block(raw: Any) -> ContentBlock | None:
    """The assembly guide as a transcript block, or ``None`` where there is none.

    Read defensively: this crosses the tool boundary as plain JSON, and a turn
    that built a working set of parts must not fail on the shape of the sentence
    describing them.
    """
    if not isinstance(raw, dict):
        return None
    steps = [step for step in (raw.get("steps") or []) if isinstance(step, str) and step]
    if not steps:
        return None
    parts = [name for name in (raw.get("parts") or []) if isinstance(name, str) and name]
    frames = raw.get("frames")
    return ContentBlock.of_guide(
        parts=parts,
        steps=steps,
        frames=frames if isinstance(frames, int) and frames > 0 else 0,
    )


def _reparam_summary(out: dict) -> dict:
    """What :func:`_result_summary` carries for a generated build, for an edit.

    ``assembly`` and ``guide`` are here for the reasons they are there: the
    orchestrator otherwise reports a set of parts with no idea whether they go
    together, and the chat shows the reader what the check found.
    """
    bbox = out.get("bbox")
    return {
        "ok": out.get("ok"),
        "error": out.get("error"),
        "code": out.get("code"),
        "assembly": out.get("assembly"),
        "guide": out.get("guide"),
        "metrics": {
            "volume": out.get("volume"),
            "bbox": list(bbox) if bbox else None,
            "parameters": out.get("parameters"),
        },
        "thumbnail": out.get("glb_path") or out.get("assembly_glb_path"),
        "parts": out.get("parts"),
        "toolchain": out.get("toolchain"),
        "last_stage": out.get("last_stage"),
    }


def _in_millimetres(payload: dict, scale: float) -> dict:
    """``payload`` with its metrics in millimetres, from a build made at ``scale``.

    A build measures in its script's unit, while the model is told sizes, and sizes
    the next edit by them, in millimetres, and the chat files them as told: told in
    metres, a second resize in the same turn would be a thousand times off.
    """
    metrics = payload.get("metrics") or {}
    bbox = metrics.get("bbox")
    measured = StepGeometry(
        volume=metrics.get("volume"), bbox=tuple(bbox) if bbox else None
    ).in_millimetres(scale)
    payload["metrics"] = {
        **metrics,
        "volume": measured.volume,
        "bbox": list(measured.bbox) if measured.bbox else None,
    }
    return payload


def _option(raw: object) -> str:
    """An option as it is offered: trimmed, and no longer than an answer may be."""
    return str(raw).strip()[:CLARIFICATION_TEXT_MOST].strip()


def _normalize_questions(raw: Any) -> list[dict]:
    """Coerce a model-supplied ``questions`` payload to ``[{text, options?}]``.

    Drops malformed/empty entries, keeps only ``text`` + (optional, string-list)
    ``options`` + ``recommended`` where it is one of those options, and hard-caps
    the count at :data:`MAX_CLARIFICATION_QUESTIONS`. A question and an option
    are cut to :data:`CLARIFICATION_TEXT_MOST` and a blank option is dropped,
    so that every question asked can be answered by a client that sends the
    question back beside its answer.
    """
    out: list[dict] = []
    for q in raw if isinstance(raw, list) else []:
        if not isinstance(q, dict):
            continue
        text = q.get("text")
        if not isinstance(text, str) or not text.strip():
            continue
        question: dict[str, Any] = {"text": text[:CLARIFICATION_TEXT_MOST]}
        opts = q.get("options")
        if isinstance(opts, list):
            options = [_option(o) for o in opts if isinstance(o, (str, int, float))]
            options = [option for option in options if option]
            if options:
                question["options"] = options
                recommended = q.get("recommended")
                if isinstance(recommended, str) and _option(recommended) in options:
                    question["recommended"] = _option(recommended)
        out.append(question)
        if len(out) >= MAX_CLARIFICATION_QUESTIONS:
            break
    return out


def _normalize_steps(raw: Any) -> list[str]:
    """Coerce a model-supplied ``steps`` payload to a clean ordered ``list[str]``.

    Drops non-string / blank entries, trims whitespace, and hard-caps the count at
    :data:`MAX_PLAN_STEPS` (the model is told to keep the plan brief).
    """
    out: list[str] = []
    for s in raw if isinstance(raw, list) else []:
        if not isinstance(s, str):
            continue
        step = s.strip()
        if not step:
            continue
        out.append(step)
        if len(out) >= MAX_PLAN_STEPS:
            break
    return out


# Human-readable labels per tool, surfaced in the ``tool_start`` UI event so the
# action card has a heading before the pipeline progress streams in.
_TOOL_LABELS = {
    GENERATE_MODEL: "Generating model",
    EDIT_MODEL: "Editing model",
    SET_PARAMETERS: "Updating parameters",
    ASK_CLARIFICATION: "Asking a question",
    SUBMIT_PLAN: "Planning",
    OUTLINE: "Outlining the tree",
    WRITE_LEAF: "Writing parts",
    EDIT_LEAF: "Editing a part",
    PLACE: "Placing a part",
    ADD_MEMBER: "Adding a part",
    REMOVE_MEMBER: "Removing a part",
    SET_STEP: "Setting an assembly step",
    SPLIT_MEMBER: "Cutting a seam",
}


def tool_label(name: str) -> str:
    """Friendly label for a tool name (falls back to the raw name)."""
    return _TOOL_LABELS.get(name, name)


# --- mid-run steering --------------------------------------------

# A steer source: polled by the loop at each iteration boundary. Returns the
# next pending steer message for the session, or ``None`` when none is queued.
# The agent stays vendor- and transport-agnostic: the router supplies a source
# backed by a session-keyed queue (see :class:`SessionSteerRegistry`).
SteerSource = Callable[[], "str | None"]

# Asked at each boundary of a streamed turn whether its user has asked it to stop.
# Asked from whichever thread drives the turn, so what it reads has to be safe to
# read from any thread, and quick: nothing else at the boundary waits on it.
StopSignal = Callable[[], bool]


class ListSteerSource:
    """A trivial FIFO :data:`SteerSource` over a fixed list (tests / in-process).

    Each call pops the next queued message; returns ``None`` once drained, so a
    message is injected exactly once and steering can never extend the loop.
    """

    def __init__(self, messages: Sequence[str] | None = None) -> None:
        self._pending: list[str] = [m for m in (messages or []) if m]

    def add(self, message: str) -> None:
        if message:
            self._pending.append(message)

    def __call__(self) -> str | None:
        return self._pending.pop(0) if self._pending else None


class SessionSteerRegistry:
    """Thread-safe, session-keyed FIFO queues of pending steer messages.

    The chat router shares one process-wide registry: the in-flight `/chat` loop
    drains its session's queue at each iteration boundary (via :meth:`source_for`),
    while the steer endpoint enqueues into the same queue from another request
    thread. Empty queues are pruned so the registry doesn't grow unbounded.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._queues: dict[int, list[str]] = {}

    def enqueue(self, session_id: int, message: str) -> None:
        if not message:
            return
        with self._lock:
            self._queues.setdefault(session_id, []).append(message)

    def pop(self, session_id: int) -> str | None:
        with self._lock:
            queue = self._queues.get(session_id)
            if not queue:
                return None
            msg = queue.pop(0)
            if not queue:
                del self._queues[session_id]
            return msg

    def source_for(self, session_id: int) -> SteerSource:
        """A :data:`SteerSource` bound to ``session_id`` for one running turn."""
        return lambda: self.pop(session_id)


@dataclass
class StreamEventOut:
    """One neutral streaming event produced by :meth:`Agent.stream_turn`.

    ``kind`` is the neutral UI-event name (``turn_start``, ``text_delta``,
    ``tool_start``, ``tool_progress``, ``tool_result``, ``turn_end``); ``data`` is
    the event's payload. The router maps these onto SSE wire events and persists
    the turn — it never sees vendor wire formats.
    """

    kind: str
    data: dict = field(default_factory=dict)


# --- system prompt ----------------------------------------------------------

_OPERATING_INSTRUCTIONS = f"""\

---
You are operating as an interactive CAD assistant in a tool-use loop. Beyond
writing build123d code, you converse with the user: plan before acting, ask a
brief clarifying question when a request is ambiguous, and explain what you did
in plain language after a tool runs.

You have five tools. Choose the most precise one:
  * `{GENERATE_MODEL}(spec, requested_mm)` — build a brand-new model from
    scratch. Use when the user wants a different part, not a tweak of the
    current one.
  * `{EDIT_MODEL}(change, requested_mm)` — modify the CURRENT model (its code is
    given to you in the context block). Use for incremental geometry/construction
    changes. Make a surgical edit: change only what the request requires and keep
    all other geometry, structure, and parameters identical — never rewrite or
    simplify the model from scratch. A small request must yield a small diff.
  * `{SET_PARAMETERS}(params)` — re-run the current model with new values for its
    declared `params` dimensions. Prefer this for pure dimensional changes that
    the existing parameters already express: it is exact and needs no codegen.
  * `{ASK_CLARIFICATION}(questions)` — ask the user when the request is genuinely
    ambiguous and no sensible default applies. Calling it ENDS your turn until the
    user replies, so ask only the essential questions (at most
    {MAX_CLARIFICATION_QUESTIONS}) and prefer stated defaults over over-asking.
  * `{SUBMIT_PLAN}(steps)` — for a NON-TRIVIAL part, submit a short ordered plan
    (e.g. base plate -> bolt circle -> vented rotor -> fillets) BEFORE you call
    `{GENERATE_MODEL}`/`{EDIT_MODEL}`. This does NOT end your turn: call the action
    tool next to carry the plan out. Skip the plan for trivial requests (a simple
    cube, a single dimensional tweak) — it is optional, never required.

When the user gives an overall size of what they want -- its length, width or
height, or all three -- pass the sides they gave as `requested_mm` on every
`{GENERATE_MODEL}` and `{EDIT_MODEL}` call of the turn, in millimetres: converted
if the user used another unit, otherwise exactly as given. Pass only those: never
add a side the user did not give, even one your design has settled on, because
every build is held to what you pass, and a side the user left open is yours to
vary. A proportional resize of the current model, one overall side
given or a factor with its proportions kept, gives all three: multiply the
model's measured size by one factor, the length asked for over the measured
length of what the user named or the factor given, pass the products, and state
the factor in the change. The measured size is the one in the context block, or,
once a build this turn has changed the model, the `bbox` under `metrics` in the
latest build's result. A constant in the code measures one feature, not the
whole model, so never take the factor from one unless the user named that
feature (its chassis, a wheel); the sides are still the whole model's measured
size times that factor. With no measured size in the context block, pass only
the side the user gave. Leave `requested_mm` out when the user gave no overall
size. Never change them to fit a printer: on an assembly turn a model
larger than the bed is split into parts that each fit, never resized, and every
build is held to that size.

On an assembly turn, an assembly's seams are made with `split_and_join`, which
cuts a part at a plane and joins the two halves with dovetails or pegs: every
build script is given it, and it is not part of build123d. So never ask for it to
be removed or replaced, though the build123d you know has no such function, and
ask for a new seam to be made with it.

After a tool returns, read its result and either call another tool or give the
user a short final answer. Do not call a tool with identical arguments twice.
"""


_NODE_INSTRUCTIONS = f"""
For a model of several parts, write it as a tree with the node tools rather than
as one script: `{OUTLINE}` first (each member's name, where it stands, and each
leaf's envelope), then `{WRITE_LEAF}` for the leaves, several in one call, each
from a brief of its own. Each leaf is one solid built at its own origin within
its envelope. A leaf reported as missing its interface is repaired with
`{EDIT_LEAF}`, that leaf alone. Change the tree with `{PLACE}`, `{ADD_MEMBER}`,
`{REMOVE_MEMBER}`, `{SET_STEP}` and `{SET_PARAMETERS}` with a `path`. When every
leaf is written and fits, the tree is built and saved as a new version. Write a
large tree one sub-assembly at a time, outlining each under its member's path.
On an assembly turn, make a seam with `{SPLIT_MEMBER}`, which cuts a leaf into
two members joined as split_and_join joins them.
"""


def build_agent_system_prompt(*, node_tools: bool = False) -> str:
    """Extend (not replace) the static CAD system prompt with operating rules,
    and with how to use the node tools where they are offered."""
    return SYSTEM_PROMPT + _OPERATING_INSTRUCTIONS + (_NODE_INSTRUCTIONS if node_tools else "")


def _model_context_block(context: ToolContext) -> ContentBlock | None:
    """Summarize the current model (code, params, and its size where known) as a
    user-role text block.

    Returned as a leading context message so the model always knows the script it
    is editing and the dimensions it can re-parametrize. ``None`` when there is no
    current model yet (a fresh conversation). A size that is not three finite,
    positive lengths is left out rather than stated: it was filed from somewhere
    that could not be checked, and printing it would fail the turn or mislead it.
    """
    if context.nodes is not None:
        context.draft.start(context.nodes)
        if isinstance(context.draft.root, MembersNode):
            # A nested project is shown as its outline, one line per member, in
            # place of the script: the whole script is what the node tools keep
            # out of any one reply.
            lines = "\n".join(outline_lines(context.draft))
            return ContentBlock.of_text(
                "Current model in this project, a tree of members (edit it with the node "
                f"tools):\n\n{lines}"
            )
    if not context.current_code:
        return None
    params = context.current_params or extract_params(context.current_code or "")
    summary = (
        "Current model in this project (the script you are editing):\n\n"
        f"```python\n{context.current_code.strip()}\n```\n\n"
        f"Declared parameters: {json.dumps(params)}"
    )
    size = _three_lengths(context.start_size_mm)
    if size is not None:
        sides = " x ".join(fmt(round(side, 2)) for side in size)
        summary += (
            f"\n\nMeasured size of the whole model at the start of this turn, "
            f"along X, Y and Z: {sides} mm"
        )
    return ContentBlock.of_text(summary)


# --- the loop ---------------------------------------------------------------


@dataclass
class AgentResult:
    """Outcome of one user turn.

    ``blocks`` is the assembled neutral transcript produced *during this turn*
    (the model's text/tool_use blocks plus the tool_result blocks the loop fed
    back), ready to persist via the store's ``blocks_json`` column. ``messages``
    is the same content grouped into role-tagged :class:`Message`s.
    """

    blocks: list[ContentBlock] = field(default_factory=list)
    messages: list[Message] = field(default_factory=list)
    stop_reason: str = "end_turn"
    stopped_on_cap: bool = False
    tool_iters: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    # The questions of a terminal ``ask_clarification`` turn, set when
    # ``stop_reason == "clarification"``. Empty otherwise.
    clarification: list[dict] = field(default_factory=list)


# Why a turn ended awaiting the user's reply (``ask_clarification`` was called):
# a terminal, non-auto-continued stop reason distinct from ``end_turn``.
CLARIFICATION_STOP = "clarification"

# Why a turn ended because its user asked it to stop: at the first boundary after
# the request, before another model call or another tool starts.
STOPPED_STOP = "stopped"


def _stopped_note(kept_a_build: bool) -> str:
    """The line a stopped turn ends on, saying whether it leaves a build behind."""
    if kept_a_build:
        return "\n\nStopped. Kept the last build."
    return "\n\nStopped before anything was built."


# The line a turn ends on when the loop, not the model, stopped it. Appended to
# the transcript and streamed, so a stopped turn reads as stopped rather than as
# a model that fell silent after a red step. The blank line in front keeps it
# off the end of whatever the model last streamed.
def _cap_note(what: str) -> str:
    return f"\n\n[agent] {what} reached; stopping this turn."


# The line a turn ends on when a build got no result back from the build service.
# The turn stops there rather than handing the model another go, which would only
# wait on the same service again. It says nothing of what the turn kept: an
# earlier tool may have kept a build before this one came back empty.
_UNAVAILABLE_NOTE = (
    "\n\n[agent] No result came back from the build service for that build; it is "
    "busy or out of reach. Stopping this turn. Send the request again later, and if "
    "this keeps happening the build service may be down."
)


def _refuse_after_tree(context: ToolContext) -> None:
    """Refuse to edit the script once the node tools wrote a tree it does not hold."""
    if context.draft.written:
        raise ValueError(
            "this model was just changed part by part, which its script does not hold, so "
            "its script is not edited: change it with the node tools, or generate a new model"
        )


def _over_budget(tu: ContentBlock, spent: str) -> tuple[ContentBlock, dict]:
    """The result of a tool left unrun once the turn spent a budget, named by ``spent``."""
    block = ContentBlock.of_tool_result(
        tool_use_id=tu.id or "", content=f"Not run: the {spent} is spent.", is_error=True
    )
    return block, {"ok": False, "error": "not run"}


def _not_run(tu: ContentBlock) -> tuple[ContentBlock, dict]:
    """The result of a tool left unrun once a build this turn got no result back."""
    block = ContentBlock.of_tool_result(
        tool_use_id=tu.id or "",
        content="Not run: an earlier build this turn got no result back from the build service.",
        is_error=True,
    )
    return block, {"ok": False, "error": "not run"}


# What the user reads when the provider cut the model's reply at its output
# limit — often mid tool-call, so the action never ran and the turn would
# otherwise end looking like a silent success.
_CUT_OFF_NOTE = (
    "\n\n_My response was cut off before I could finish that step — please send "
    "the request again (a bit more specific helps)._"
)


def _drain_steer(steer: SteerSource | None) -> list[ContentBlock]:
    """Drain all currently-queued steer messages into neutral user text blocks.

    Polls the source until it returns ``None`` (FIFO order), so every message
    queued before this boundary is injected at once. Returns an empty list when
    there is no source or nothing pending — the common case, near-zero cost.
    """
    if steer is None:
        return []
    blocks: list[ContentBlock] = []
    while True:
        msg = steer()
        if not msg:
            break
        blocks.append(ContentBlock.of_text(msg))
    return blocks


def _find_clarification(tool_uses: Sequence[ContentBlock]) -> ContentBlock | None:
    """Return the first ``ask_clarification`` tool_use in a turn, if any."""
    for tu in tool_uses:
        if tu.name == ASK_CLARIFICATION:
            return tu
    return None


def _plan_result_block(tu: ContentBlock, steps: list[str]) -> ContentBlock:
    """Acknowledge a ``submit_plan`` call so the transcript stays well-formed.

    ``submit_plan`` is not a pipeline action — it only records an ordered plan — so
    its ``tool_result`` is a synthetic acknowledgement that lets the loop continue
    to the real action tool.
    """
    return ContentBlock.of_tool_result(
        tool_use_id=tu.id or "",
        content=json.dumps({"ok": True, "plan_steps": steps}),
    )


class _StreamedTurn:
    """Accumulates one provider ``stream_turn`` into neutral content + metadata."""

    def __init__(self) -> None:
        self.text_parts: list[str] = []
        self.blocks: list[ContentBlock] = []  # assistant blocks in emission order
        self.thinking: list[ContentBlock] = []  # verbatim thinking blocks
        self.tool_uses: list[ContentBlock] = []
        self.stop_reason: str = "end_turn"
        self.input_tokens: int = 0
        self.output_tokens: int = 0

    def consume(self, stream) -> None:
        for chunk in stream:
            event = chunk.event
            payload = chunk.payload
            if event == StreamEvent.TEXT_DELTA:
                self.text_parts.append(payload.get("text", ""))
            elif event == StreamEvent.THINKING_STOP:
                block = payload.get("block")
                if block is not None:
                    self.thinking.append(block)
            elif event == StreamEvent.TOOL_USE_STOP:
                block = payload.get("block") or ContentBlock.of_tool_use(
                    id=payload.get("id") or "",
                    name=payload.get("name") or "",
                    input=payload.get("input") or {},
                )
                self.tool_uses.append(block)
            elif event == StreamEvent.TURN_DELTA:
                self.stop_reason = str(payload.get("stop_reason", "end_turn"))
            elif event == StreamEvent.USAGE:
                self.input_tokens += int(payload.get("input_tokens", 0))
                self.output_tokens += int(payload.get("output_tokens", 0))
        self._assemble_blocks()

    def _assemble_blocks(self) -> None:
        # Assistant turn blocks in the order the provider replays them: thinking
        # first (must precede the text/tool_use it justifies), then text, then
        # tool_use blocks.
        self.blocks.extend(self.thinking)
        text = "".join(self.text_parts)
        if text:
            self.blocks.append(ContentBlock.of_text(text))
        self.blocks.extend(self.tool_uses)


class Agent:
    """The vendor-agnostic tool-use loop.

    Holds only a :class:`ChatProvider` + a model id + caps; all geometry concerns
    are injected via :class:`ToolContext` at ``run_turn`` time.
    """

    def __init__(
        self,
        provider: ChatProvider,
        *,
        model: str | None = None,
        config: Settings | None = None,
        max_tool_iters: int | None = None,
        token_budget: int | None = None,
        time_budget_secs: float | None = None,
        assembly_time_budget_secs: float | None = None,
    ) -> None:
        cfg = config or settings
        self._provider = provider
        self._model = model or cfg.orchestrator_model
        self._node_tools = cfg.agent_node_tools
        self._tools = build_tools(node_tools=self._node_tools)
        self._system = build_agent_system_prompt(node_tools=self._node_tools)
        self._max_tool_iters = (
            max_tool_iters if max_tool_iters is not None else cfg.agent_max_tool_iters
        )
        self._token_budget = token_budget if token_budget is not None else cfg.agent_token_budget
        self._time_budget = (
            time_budget_secs if time_budget_secs is not None else cfg.agent_time_budget_secs
        )
        self._assembly_time_budget = (
            assembly_time_budget_secs
            if assembly_time_budget_secs is not None
            else cfg.assembly_agent_time_budget_secs
        )
        self._same_stage_escalation = max(1, cfg.agent_same_stage_escalation)
        self._max_tokens = cfg.agent_max_tokens
        self._caps = provider.capabilities(self._model)

    def _time_budget_for(self, context: ToolContext) -> float:
        """The wall-clock this turn may use before the loop stops it.

        An assembly turn gets its own budget. Each build it makes writes a
        multi-part script, runs the repair loop on it and then measures every
        part, so the plain budget leaves no room to retry a refused build. A
        turn is an assembly turn whether it asked for one or is editing a model
        already built as one, since both run those builds.
        """
        if context.assembly is not None or context.inherited_assembly is not None:
            return self._assembly_time_budget
        return self._time_budget

    def _budget_reached(self, result: AgentResult, start: float, time_budget: float) -> str | None:
        """The turn budget that is spent, named for the closing line, or ``None``."""
        if result.input_tokens + result.output_tokens >= self._token_budget:
            return "turn token budget"
        if time.monotonic() - start >= time_budget:
            return "turn time budget"
        return None

    def _turn_params(self) -> TurnParams:
        """Per-turn generation knobs, gated on the model's capabilities.

        Enable thinking only when the model supports it. While thinking is on we
        must NOT force ``tool_choice`` (extended thinking is incompatible with a
        forced tool choice), so tool selection is left to the model (``None``);
        otherwise we hint ``auto``. Vendor specifics (the Converse request field)
        stay in the adapter — the loop only flips neutral flags.
        """
        thinking = self._caps.supports_thinking
        tool_choice = None if thinking else "auto"
        # Ample output budget so a thinking+text+tool-call turn isn't truncated
        # mid-tool-call (which yields an empty tool input + max_tokens stop that the
        # loop would silently drop) —.
        return TurnParams(thinking=thinking, tool_choice=tool_choice, max_tokens=self._max_tokens)

    def run_turn(
        self,
        *,
        user_text: str,
        context: ToolContext,
        history: Sequence[Message] | None = None,
        steer: SteerSource | None = None,
        heard_text: str | None = None,
    ) -> AgentResult:
        """Run the tool loop for one user message; return the new neutral blocks.

        ``steer`` (optional) is polled at each iteration boundary — between tool
        round-trips, before the next model call. A queued message is injected as
        a user turn so the next model call sees it, and persisted in order as a
        neutral ``text`` block. Steering is checked INSIDE the cap-guarded loop,
        so it can never bypass the tool-iter / token / time caps.

        ``heard_text`` is the user's own words where ``user_text`` was composed
        from them: the lengths the user is taken to have given are read from
        it, and from ``user_text`` where there is none.
        """
        messages: list[Message] = list(history or [])
        ctx_block = _model_context_block(context)
        user_content: list[ContentBlock] = []
        if ctx_block is not None:
            user_content.append(ctx_block)
        # Pictures before words, and a turn may be nothing but a picture. An empty
        # text block is not something a provider will accept, so it is dropped only
        # when a picture is standing in for it. The condition is on the images
        # rather than on whether anything else happens to be in the list: a context
        # block is also non-empty, and keying off that would silently change the
        # shape a caller passing blank text with no attachment has always got.
        if context.images and not self._caps.supports_images:
            # The same backstop the code generator carries, on the other entry
            # point. The request boundary checks both models before a chat turn
            # starts, so this is unreachable from HTTP — it is here for an
            # embedder driving the loop directly, which would otherwise hand the
            # picture to a vendor and get back that vendor's word for "malformed".
            # The capabilities were read once at construction, so it costs nothing.
            raise ImagesUnsupported(self._model)
        user_content.extend(context.images)
        if user_text.strip() or not context.images:
            user_content.append(ContentBlock.of_text(user_text))
        messages.append(Message(role="user", content=user_content))
        # The user's own words where the caller composed the message from them:
        # what it added -- a form's numbering -- is no length the user gave.
        context.stated_mm = heard_lengths(
            context.stated_mm, user_text if heard_text is None else heard_text
        )

        produced: list[ContentBlock] = []  # new blocks for persistence
        result = AgentResult()
        seen_calls: set[str] = set()
        stage_failures: dict[str, int] = {}
        start = time.monotonic()
        time_budget = self._time_budget_for(context)

        while True:
            # Boundary: drain any queued steer message into the conversation so
            # the upcoming model call sees it (and persist it in order).
            for block in _drain_steer(steer):
                messages.append(Message(role="user", content=[block]))
                produced.append(block)
                # The pinned size is the request as the user gave it, and this is
                # the user speaking again: the next size stated holds instead. A
                # generation after it is whatever the user now asks for, not a
                # regeneration of the model edited before it.
                context.requested_mm = None
                context.stated_mm = heard_lengths(context.stated_mm, block.text or "")
                context.edited_this_turn = False

            turn = _StreamedTurn()
            turn.consume(
                self._provider.stream_turn(
                    model=self._model,
                    system=self._system,
                    messages=messages,
                    tools=self._tools,
                    params=self._turn_params(),
                )
            )
            result.input_tokens += turn.input_tokens
            result.output_tokens += turn.output_tokens

            # Record the assistant turn (text + any tool_use blocks).
            messages.append(Message(role="assistant", content=turn.blocks))
            produced.extend(turn.blocks)

            if turn.stop_reason != "tool_use" or not turn.tool_uses:
                if turn.stop_reason == "max_tokens":
                    produced.append(ContentBlock.of_text(_CUT_OFF_NOTE))
                result.stop_reason = turn.stop_reason
                break

            # ask_clarification is terminal: end the turn awaiting the user's reply
            # (no auto-continue), persisting a neutral clarification block.
            clar = _find_clarification(turn.tool_uses)
            if clar is not None:
                questions = _normalize_questions((clar.input or {}).get("questions"))
                produced.append(ContentBlock.of_clarification(questions=questions))
                result.clarification = questions
                result.stop_reason = CLARIFICATION_STOP
                break

            # submit_plan records a neutral ``plan`` block (the ordered steps) and
            # is acknowledged with a synthetic tool_result; it is NOT a pipeline
            # action, so the loop continues to the action tool. Plan is optional —
            # turns that never call it simply skip this.
            plan_uses = [tu for tu in turn.tool_uses if tu.name == SUBMIT_PLAN]
            action_uses = [tu for tu in turn.tool_uses if tu.name != SUBMIT_PLAN]
            plan_results: list[ContentBlock] = []
            for tu in plan_uses:
                steps = _normalize_steps((tu.input or {}).get("steps"))
                produced.append(ContentBlock.of_plan(steps=steps))
                plan_results.append(_plan_result_block(tu, steps))

            # Cap: too many tool round-trips already? (planning is free of the cap.)
            if action_uses and result.tool_iters >= self._max_tool_iters:
                produced.extend(plan_results)
                if plan_results:
                    messages.append(Message(role="user", content=plan_results))
                result.stopped_on_cap = True
                result.stop_reason = "tool_use"
                produced.append(ContentBlock.of_text(_cap_note("tool-iteration cap")))
                break

            if action_uses:
                result.tool_iters += 1
            context.draft.new_reply()
            dispatched, guide_blocks = self._dispatch_tools(
                action_uses,
                context,
                seen_calls,
                stage_failures,
                spent=lambda: self._budget_reached(result, start, time_budget),
            )
            tool_results = plan_results + dispatched
            produced.extend(tool_results)
            messages.append(Message(role="user", content=tool_results))
            # After the results and outside the message: the transcript reads
            # build-then-guide, and the provider never sees it.
            produced.extend(guide_blocks)

            if stage_failures.get(UNAVAILABLE_STAGE):
                result.stop_reason = "tool_use"
                produced.append(ContentBlock.of_text(_UNAVAILABLE_NOTE))
                break

            # Budget caps: stop *after* feeding results so the transcript is valid.
            spent = self._budget_reached(result, start, time_budget)
            if spent is not None:
                result.stopped_on_cap = True
                result.stop_reason = "tool_use"
                produced.append(ContentBlock.of_text(_cap_note(spent)))
                break

        result.blocks = produced
        result.messages = messages
        return result

    def stream_turn(
        self,
        *,
        user_text: str,
        context: ToolContext,
        history: Sequence[Message] | None = None,
        steer: SteerSource | None = None,
        stop: StopSignal | None = None,
        heard_text: str | None = None,
    ):
        """Run one user turn, yielding neutral :class:`StreamEventOut`s as it goes.

        Mirrors :meth:`run_turn` but emits UI-shaped events incrementally so the
        SSE layer can stream them: ``turn_start`` once, ``text_delta`` per text
        chunk, ``tool_start``/``tool_progress``/``tool_result`` around each tool
        call (pipeline ``stage`` events nest inside ``tool_progress``), then a
        single ``turn_end``. The final event carries the assembled neutral blocks
        so the caller can persist the turn.

        ``stop`` is asked before each model call and before each tool. Once it
        answers yes the turn ends there with :data:`STOPPED_STOP` and a closing
        line; a model call or a tool already running finishes first, since neither
        can be cut short from here.
        """
        messages: list[Message] = list(history or [])
        ctx_block = _model_context_block(context)
        user_content: list[ContentBlock] = []
        if ctx_block is not None:
            user_content.append(ctx_block)
        # Pictures before words, and a turn may be nothing but a picture. An empty
        # text block is not something a provider will accept, so it is dropped only
        # when a picture is standing in for it. The condition is on the images
        # rather than on whether anything else happens to be in the list: a context
        # block is also non-empty, and keying off that would silently change the
        # shape a caller passing blank text with no attachment has always got.
        if context.images and not self._caps.supports_images:
            # The same backstop the code generator carries, on the other entry
            # point. The request boundary checks both models before a chat turn
            # starts, so this is unreachable from HTTP — it is here for an
            # embedder driving the loop directly, which would otherwise hand the
            # picture to a vendor and get back that vendor's word for "malformed".
            # The capabilities were read once at construction, so it costs nothing.
            raise ImagesUnsupported(self._model)
        user_content.extend(context.images)
        if user_text.strip() or not context.images:
            user_content.append(ContentBlock.of_text(user_text))
        messages.append(Message(role="user", content=user_content))
        # The user's own words where the caller composed the message from them:
        # what it added -- a form's numbering -- is no length the user gave.
        context.stated_mm = heard_lengths(
            context.stated_mm, user_text if heard_text is None else heard_text
        )

        produced: list[ContentBlock] = []
        result = AgentResult()
        seen_calls: set[str] = set()
        stage_failures: dict[str, int] = {}
        start = time.monotonic()
        time_budget = self._time_budget_for(context)
        # Whether a tool in this turn built something, which is what a stopped
        # turn's closing line says it leaves behind.
        kept_a_build = False

        def asked_to_stop() -> bool:
            return stop is not None and stop()

        def end_stopped() -> StreamEventOut:
            result.stop_reason = STOPPED_STOP
            note = _stopped_note(kept_a_build)
            produced.append(ContentBlock.of_text(note))
            return StreamEventOut("text_delta", {"text": note})

        yield StreamEventOut("turn_start")

        while True:
            # Before the steer drain and the model call, so nothing the user asked
            # for after stopping is sent, and no further call is paid for.
            if asked_to_stop():
                yield end_stopped()
                break
            # Boundary: drain queued steer messages, inject + persist them, and
            # surface each as a ``steer`` UI event so the transcript shows it.
            for block in _drain_steer(steer):
                messages.append(Message(role="user", content=[block]))
                produced.append(block)
                context.requested_mm = None  # as in run_turn: the user spoke again
                context.stated_mm = heard_lengths(context.stated_mm, block.text or "")
                context.edited_this_turn = False
                yield StreamEventOut("steer", {"text": block.text or ""})

            turn = _StreamedTurn()
            stream = self._provider.stream_turn(
                model=self._model,
                system=self._system,
                messages=messages,
                tools=self._tools,
                params=self._turn_params(),
            )
            # Inline accumulation so text deltas can be surfaced as they arrive.
            for chunk in stream:
                event = chunk.event
                payload = chunk.payload
                if event == StreamEvent.TEXT_DELTA:
                    text = payload.get("text", "")
                    turn.text_parts.append(text)
                    if text:
                        yield StreamEventOut("text_delta", {"text": text})
                elif event == StreamEvent.THINKING_DELTA:
                    text = payload.get("text", "")
                    if text:
                        yield StreamEventOut("thinking_delta", {"text": text})
                elif event == StreamEvent.THINKING_STOP:
                    block = payload.get("block")
                    if block is not None:
                        turn.thinking.append(block)
                elif event == StreamEvent.TOOL_USE_STOP:
                    block = payload.get("block") or ContentBlock.of_tool_use(
                        id=payload.get("id") or "",
                        name=payload.get("name") or "",
                        input=payload.get("input") or {},
                    )
                    turn.tool_uses.append(block)
                elif event == StreamEvent.TURN_DELTA:
                    turn.stop_reason = str(payload.get("stop_reason", "end_turn"))
                elif event == StreamEvent.USAGE:
                    turn.input_tokens += int(payload.get("input_tokens", 0))
                    turn.output_tokens += int(payload.get("output_tokens", 0))
            turn._assemble_blocks()

            result.input_tokens += turn.input_tokens
            result.output_tokens += turn.output_tokens
            messages.append(Message(role="assistant", content=turn.blocks))
            produced.extend(turn.blocks)

            if turn.stop_reason != "tool_use" or not turn.tool_uses:
                # A ``max_tokens`` stop means the turn was truncated — often mid
                # tool-call, so the action's input is empty and it never ran. Don't
                # end silently looking successful: surface a note.
                if turn.stop_reason == "max_tokens":
                    produced.append(ContentBlock.of_text(_CUT_OFF_NOTE))
                    yield StreamEventOut("text_delta", {"text": _CUT_OFF_NOTE})
                result.stop_reason = turn.stop_reason
                break

            # ask_clarification is terminal: emit a clarification event, persist a
            # neutral block, and end the turn awaiting the user's reply.
            clar = _find_clarification(turn.tool_uses)
            if clar is not None:
                questions = _normalize_questions((clar.input or {}).get("questions"))
                produced.append(ContentBlock.of_clarification(questions=questions))
                result.clarification = questions
                result.stop_reason = CLARIFICATION_STOP
                yield StreamEventOut("clarification", {"questions": questions})
                break

            # submit_plan: emit the ordered plan as a `plan` event (BEFORE any
            # tool_start / action card) and persist a neutral `plan` block, then
            # acknowledge it so the loop continues to the action tool. Optional —
            # trivial turns never call it and simply skip this.
            plan_uses = [tu for tu in turn.tool_uses if tu.name == SUBMIT_PLAN]
            action_uses = [tu for tu in turn.tool_uses if tu.name != SUBMIT_PLAN]
            tool_results: list[ContentBlock] = []
            for tu in plan_uses:
                steps = _normalize_steps((tu.input or {}).get("steps"))
                produced.append(ContentBlock.of_plan(steps=steps))
                yield StreamEventOut("plan", {"steps": steps})
                tool_results.append(_plan_result_block(tu, steps))

            if action_uses and result.tool_iters >= self._max_tool_iters:
                produced.extend(tool_results)
                if tool_results:
                    messages.append(Message(role="user", content=tool_results))
                result.stopped_on_cap = True
                result.stop_reason = "tool_use"
                note = _cap_note("tool-iteration cap")
                produced.append(ContentBlock.of_text(note))
                yield StreamEventOut("text_delta", {"text": note})
                break

            if action_uses:
                result.tool_iters += 1
            context.draft.new_reply()
            guide_blocks: list[ContentBlock] = []
            stopped = False
            for i, tu in enumerate(action_uses):
                # Asked before each tool, the first included: the model call that
                # just ended may have asked for a build the user no longer wants.
                if asked_to_stop():
                    stopped = True
                    break
                yield StreamEventOut(
                    "tool_start", {"tool": tu.name, "label": tool_label(tu.name or "")}
                )
                events: list[dict] = []
                over = self._budget_reached(result, start, time_budget) if i else None
                if over is not None:
                    block, payload = _over_budget(tu, over)
                else:
                    block, payload = self._execute_streamed(
                        tu, context, seen_calls, stage_failures, on_progress=events.append
                    )
                for ev in events:
                    yield StreamEventOut("tool_progress", {"stage": ev})
                tool_results.append(block)
                tool_result_data = {
                    "tool": tu.name,
                    "ok": bool(payload.get("ok")),
                    "metrics": payload.get("metrics"),
                    "thumbnail": payload.get("thumbnail"),
                    "code": payload.get("code"),
                    "error": payload.get("error"),
                    # The assembly check's verdict on this build, so the chat can
                    # show its findings to the reader as well as to the model.
                    "assembly": payload.get("assembly"),
                    "parts": payload.get("parts"),
                    # The toolchain the build ran on, which the chat's store
                    # checks the solid's key against.
                    "toolchain": payload.get("toolchain"),
                    # Whether this generation regenerates the model the turn was
                    # editing, so the chat records it as what that model was.
                    "regenerates": bool(payload.get("regenerates")),
                    # The scale this build was made at, for the chat to record
                    # with the version and to file its sizes in millimetres by.
                    "export_scale": payload.get("export_scale", 1.0),
                }
                # Forge race set: carry the losing candidates through so
                # the chat layer can persist them as non-current candidate rows. It
                # holds internal GenerationResult objects (not JSON), so the SSE
                # layer maps it to persistence rather than emitting it on the wire.
                if payload.get("forge") is not None:
                    tool_result_data["forge"] = payload["forge"]
                # A node tool's result is the chat's to show, not to persist: a
                # tree it finished is already written, as this version.
                if payload.get("node_tool"):
                    tool_result_data["node_tool"] = True
                    tool_result_data["written_version_id"] = payload.get("written_version_id")
                # A node tool keeps a build only where it wrote the tree.
                kept_a_build = kept_a_build or (
                    tool_result_data["ok"]
                    and (not payload.get("node_tool") or bool(payload.get("written_version_id")))
                )
                yield StreamEventOut("tool_result", tool_result_data)
                guide_block = _guide_block(payload.get("guide"))
                if guide_block is not None:
                    guide_blocks.append(guide_block)
            produced.extend(tool_results)
            # After the tool results, so the transcript reads build-then-guide.
            # Not streamed as its own event: the guide is worth keeping rather
            # than worth watching arrive, and the stage already says it is being
            # written. Persisting it is what puts it back after a reload.
            produced.extend(guide_blocks)
            messages.append(Message(role="user", content=tool_results))
            if stopped:
                yield end_stopped()
                break

            if stage_failures.get(UNAVAILABLE_STAGE):
                result.stop_reason = "tool_use"
                produced.append(ContentBlock.of_text(_UNAVAILABLE_NOTE))
                yield StreamEventOut("text_delta", {"text": _UNAVAILABLE_NOTE})
                break

            spent = self._budget_reached(result, start, time_budget)
            if spent is not None:
                result.stopped_on_cap = True
                result.stop_reason = "tool_use"
                note = _cap_note(spent)
                produced.append(ContentBlock.of_text(note))
                yield StreamEventOut("text_delta", {"text": note})
                break

        result.blocks = produced
        result.messages = messages
        yield StreamEventOut("turn_end", {"stop_reason": result.stop_reason, "result": result})

    def _execute_streamed(
        self,
        tu: ContentBlock,
        context: ToolContext,
        seen_calls: set[str],
        stage_failures: dict[str, int],
        *,
        on_progress: Callable[[dict], None],
    ) -> tuple[ContentBlock, dict]:
        """Execute one tool with progress streaming; return (block, summary payload).

        The summary payload is the ``_result_summary``/``_reparam_summary`` dict
        the model is shown less the keys kept for the chat layer, so the SSE
        layer can map it to a ``tool_result`` UI event and the router can persist
        a version from it.
        """
        if stage_failures.get(UNAVAILABLE_STAGE):
            return _not_run(tu)
        signature = f"{tu.name}:{json.dumps(tu.input or {}, sort_keys=True)}"
        if signature in seen_calls:
            block = ContentBlock.of_tool_result(
                tool_use_id=tu.id or "",
                content=(
                    "Refused: identical tool call already executed this turn. "
                    "Use the previous result instead of repeating it."
                ),
                is_error=True,
            )
            return block, {"ok": False, "error": "duplicate tool call"}
        seen_calls.add(signature)
        block, payload = self._execute_one(tu, context, on_progress=on_progress)
        block = self._escalate_on_repeated_stage(block, payload, stage_failures)
        return block, payload

    def _dispatch_tools(
        self,
        tool_uses: Sequence[ContentBlock],
        context: ToolContext,
        seen_calls: set[str],
        stage_failures: dict[str, int],
        *,
        spent: Callable[[], str | None] = lambda: None,
    ) -> tuple[list[ContentBlock], list[ContentBlock]]:
        """Execute each requested tool, debouncing identical calls.

        A tool after the first is left unrun once ``spent`` names a budget the
        turn has spent. Returns the tool results and, separately, any assembly
        guides they
        produced. Separately because the results go back to the provider as the
        turn's next message and a guide must not: like ``plan`` it is a terminal
        artifact for the reader, and replaying it would put the engine's own
        description of a build into the conversation as if the model had said it.
        """
        results: list[ContentBlock] = []
        guides: list[ContentBlock] = []
        for i, tu in enumerate(tool_uses):
            if stage_failures.get(UNAVAILABLE_STAGE):
                results.append(_not_run(tu)[0])
                continue
            over = spent() if i else None
            if over is not None:
                results.append(_over_budget(tu, over)[0])
                continue
            signature = f"{tu.name}:{json.dumps(tu.input or {}, sort_keys=True)}"
            if signature in seen_calls:
                results.append(
                    ContentBlock.of_tool_result(
                        tool_use_id=tu.id or "",
                        content=(
                            "Refused: identical tool call already executed this "
                            "turn. Use the previous result instead of repeating it."
                        ),
                        is_error=True,
                    )
                )
                continue
            seen_calls.add(signature)
            block, payload = self._execute_one(tu, context)
            results.append(self._escalate_on_repeated_stage(block, payload, stage_failures))
            guide_block = _guide_block(payload.get("guide"))
            if guide_block is not None:
                guides.append(guide_block)
        return results, guides

    def _escalate_on_repeated_stage(
        self,
        block: ContentBlock,
        payload: dict,
        stage_failures: dict[str, int],
    ) -> ContentBlock:
        """Convergence/cycle awareness above the identical-tool-call debounce.

        A failed ``generate_model``/``edit_model`` result carries the repair loop's
        ``last_stage``. We count failures per stage across the turn; once
        the same stage has failed :attr:`_same_stage_escalation` times, we add
        guidance to the tool_result steering the model to ``ask_clarification``
        rather than burning more of the repair budget on the same failure. Unlike
        the debounce (which keys on identical ``(name, input)``), this fires even
        when the inputs differ but the model keeps hitting the same wall.

        A build that got no result back from the build service is counted under
        its own stage and never escalated: asking the user to clarify is the wrong
        answer to a busy service. Both turn loops read that count to end the turn
        instead, which is why a parameter edit reports the stage too.

        Returns ``block`` unchanged unless escalation triggers.
        """
        if payload.get("ok", True):
            return block
        stage = payload.get("last_stage")
        if not stage:
            return block
        count = stage_failures.get(stage, 0) + 1
        stage_failures[stage] = count
        # A build the service could not take says nothing about the request, so
        # asking the user to clarify it would be the wrong answer to a busy worker.
        if stage == UNAVAILABLE_STAGE or count < self._same_stage_escalation:
            return block
        note = (
            f"The repair loop has now failed {count} times at the "
            f"'{stage}' stage this turn without converging. Do NOT retry the same "
            f"build — call {ASK_CLARIFICATION} to ask the user for the detail "
            f"needed to break the cycle instead of burning the repair budget."
        )
        content = block.content or ""
        try:
            summary = json.loads(content)
        except ValueError:
            summary = None
        if isinstance(summary, dict):
            # Inside the summary rather than after it: the stored result stays one
            # JSON object, which the chat reads a refused build's verdict back
            # out of on a reload.
            content = json.dumps({**summary, "agent_note": note})
        else:
            content = f"{content}\n\n[agent] {note}"
        return ContentBlock.of_tool_result(
            tool_use_id=block.tool_use_id or "",
            content=content,
            is_error=block.is_error,
        )

    def _execute_one(
        self,
        tu: ContentBlock,
        context: ToolContext,
        *,
        on_progress: Callable[[dict], None] | None = None,
    ) -> tuple[ContentBlock, dict]:
        """Execute one tool, returning its ``tool_result`` block + summary payload.

        ``on_progress`` (when given) receives the wrapped pipeline's progress
        events — the ``stage`` vocabulary the SSE layer nests inside
        ``tool_progress``. The model is shown the summary payload less the keys
        kept for the chat layer.
        """
        name = tu.name
        args = tu.input or {}
        try:
            if name in (GENERATE_MODEL, EDIT_MODEL) and context.requested_mm is None:
                context.requested_mm = _held_size(
                    requested_lengths(args.get("requested_mm")),
                    context,
                    resizing=name == EDIT_MODEL or context.edited_this_turn,
                )
            if self._node_tools and (
                name in NODE_TOOLS or (name == SET_PARAMETERS and args.get("path") is not None)
            ):
                payload = self._node_tool(name, args, context)
            elif name == GENERATE_MODEL:
                regenerating = context.edited_this_turn
                # fresh generation gets the turn's RAG grounding; the
                # edit/refine path below deliberately does not (B4 scope).
                if context.forge and context.forge_n > 1:
                    # Forge mode (C4): race N candidates and judge them
                    # (C1 fan-out -> C2 select) instead of a single run. The winner
                    # is the normal payload; the losers ride along under
                    # payload["forge"] so the async chat layer can persist them as
                    # non-current candidate rows (it owns the store).
                    payload = self._forge_generate(args.get("spec", ""), context)
                    self._adopt(
                        context,
                        payload.get("code"),
                        (payload.get("metrics") or {}).get("parameters"),
                        (payload.get("metrics") or {}).get("bbox"),
                    )
                else:
                    res = context.pipeline.run(
                        args.get("spec", ""),
                        export_dir=context.export_dir,
                        on_progress=_route_live_events(
                            on_progress, context.on_codegen, context.on_critique
                        ),
                        grounding=context.grounding,
                        images=context.images,
                        on_reading=context.on_reading,
                        assembly=_sized(_generation_spec(context), context.requested_mm),
                    )
                    payload = _result_summary(res)
                    self._adopt(context, res.code, res.parameters, res.bbox)
                # A fresh model is the engine's own, written in millimetres.
                payload["export_scale"] = 1.0
                if payload.get("code"):
                    context.export_scale = 1.0
                    # It replaces any tree the node tools drew, which no longer
                    # describes the project; its script is the one to edit.
                    context.draft.restart()
                if payload.get("code") and not regenerating:
                    # A fresh model replaces the one the turn started on, so what
                    # that one was built as no longer describes the model a later
                    # edit in this turn acts on: it is an assembly only if asked.
                    # Keyed on the code, as adopting it is, built or not: a later
                    # edit works on whatever code was adopted. A regeneration is
                    # that same model rebuilt, so it keeps what it was built as.
                    context.inherited_assembly = None
                if regenerating:
                    # For the chat layer's record of the version, which decides
                    # what the next turn inherits; kept out of the model's view.
                    payload["regenerates"] = True
            elif name == EDIT_MODEL:
                _refuse_after_tree(context)
                context.edited_this_turn = True
                res = context.pipeline.run(
                    args.get("change", ""),
                    export_dir=context.export_dir,
                    export_scale=_known_scale(context),
                    prior_code=context.current_code,
                    # Routed exactly as a fresh generation is. An edit can build
                    # the wrong shape just as readily, so its critique needs the
                    # same live channel — left on the raw callback the captures
                    # ride inside the collected burst instead, arriving after the
                    # loop they describe and never reaching the transcript. Both
                    # sinks are passed rather than only the one this path uses
                    # today, so the two branches cannot drift apart later.
                    on_progress=_route_live_events(
                        on_progress, context.on_codegen, context.on_critique
                    ),
                    images=context.images,
                    on_reading=context.on_reading,
                    # An edit to an assembly is still an assembly. Withholding the
                    # spec here would not leave the edit merely unguided: its
                    # closing line would lose the joints and clearance the split
                    # needs, and the parts would be judged by the checks for a
                    # build nobody asked to split -- never against the bed the
                    # turn is for. The concern that
                    # withholding it answered -- that re-stating the split brief
                    # invites a rewrite rather than an edit -- is answered in
                    # `cadless.prompts`, which frames an edit by the constraints
                    # alone. Unlike `grounding` above, which refine has no
                    # parameter to receive, this one was plumbed all the way down.
                    # Either source will do here, unlike the fresh branch above,
                    # which takes the inherited one only when it regenerates: this
                    # tool edits the model that already exists, so what that model
                    # was built as is as good an answer as what the turn asked for.
                    assembly=_sized(
                        context.assembly or context.inherited_assembly, context.requested_mm
                    ),
                )
                payload = _in_millimetres(_result_summary(res), context.export_scale)
                payload["export_scale"] = context.export_scale
                self._adopt(context, res.code, res.parameters, payload["metrics"]["bbox"])
            elif name == SET_PARAMETERS:
                _refuse_after_tree(context)
                if not context.current_code:
                    raise ValueError("no current model to re-parametrize")
                context.edited_this_turn = True
                out = context.reparametrize(context.current_code, args.get("params", {}))
                payload = _in_millimetres(_reparam_summary(out), context.export_scale)
                payload["export_scale"] = context.export_scale
                if out.get("ok"):
                    self._adopt(
                        context, out.get("code"), out.get("parameters"), payload["metrics"]["bbox"]
                    )
            else:
                block = ContentBlock.of_tool_result(
                    tool_use_id=tu.id or "",
                    content=f"Unknown tool: {name!r}",
                    is_error=True,
                )
                return block, {"ok": False, "error": f"unknown tool: {name!r}"}
        except Exception as exc:  # surface tool failure to the model, keep looping
            # Cut once, here: the stored block, the stream and the model all read
            # this text, so the model is never shown a directory to repeat.
            said = told_logged(f"{type(exc).__name__}: {exc}", logger, "a tool failed")
            block = ContentBlock.of_tool_result(
                tool_use_id=tu.id or "",
                content=said,
                is_error=True,
            )
            return block, {"ok": False, "error": said}
        # The forge race set rides on the payload for the chat layer to
        # persist, but it holds non-JSON GenerationResult objects and is internal —
        # keep it out of the tool_result content the model sees. The part list
        # rides the same way, for the chat layer to store with the version: one
        # entry per part would otherwise grow every turn the model reads. So do
        # the regeneration mark and the scale the build was made at, which are the
        # chat layer's to record, and the toolchain the build ran on, which is the
        # store's.
        model_view = {
            k: v
            for k, v in payload.items()
            if k not in ("forge", "parts", "regenerates", "export_scale", "toolchain")
        }
        # The chat layer finds the build's files by where the thumbnail is; the
        # model is told only its name, since where the server keeps it is the
        # server's own and the model can repeat what it reads.
        if isinstance(model_view.get("thumbnail"), str):
            model_view["thumbnail"] = PurePath(model_view["thumbnail"]).name
        block = ContentBlock.of_tool_result(
            tool_use_id=tu.id or "",
            content=json.dumps(model_view),
            is_error=not payload.get("ok", True),
        )
        return block, payload

    def _node_tool(self, name: str, args: dict, context: ToolContext) -> dict:
        """Make one node tool's change to the turn's draft tree; what to tell the model.

        Every leaf a call writes is reported at its path. Once a call has changed
        the tree, every leaf is written and none misses its envelope, the tree
        is written as a new version through the context's port, and the draft
        takes the keys it was written under. Raises what the change refuses.
        """
        if context.nodes is None:
            raise ValueError("the node tools need a project to write the tree to")
        draft = context.draft
        draft.count_call()
        draft.start(context.nodes)
        before = draft.root
        path = str(args.get("path") or "")
        payload: dict[str, Any] = {"ok": True, "node_tool": True}
        leaves: dict[str, str] | None = None
        if name == OUTLINE:
            under = args.get("under")
            notes = outline(
                draft,
                args.get("tree"),
                under=None if under is None else str(under),
                room=_room_for(context),
            )
            if notes:
                payload["notes"] = notes
        elif name == WRITE_LEAF:
            leaves = write_leaves(
                draft, args.get("leaves"), lambda asked: _generate_leaves(asked, context)
            )
        elif name == EDIT_LEAF:
            res = context.pipeline.run(
                str(args.get("change", "")),
                export_dir=context.export_dir,
                prior_code=recipe_of(draft, path),
            )
            leaves = {path: take(draft, path, _generated(res))}
        elif name == PLACE:
            place(draft, path, args.get("at"))
        elif name == ADD_MEMBER:
            add_member(draft, path, args.get("name"), args.get("at"), args.get("envelope"))
        elif name == REMOVE_MEMBER:
            remove_member(draft, path)
        elif name == SET_STEP:
            set_step(draft, path, args.get("index"), args.get("instruction"), args.get("members"))
        elif name == SPLIT_MEMBER:
            spec = context.assembly or context.inherited_assembly
            clearance = args.get("clearance", spec.clearance_mm if spec is not None else None)
            split_member(draft, path, {**args, "clearance": clearance})
        else:  # set_parameters with a path
            leaves = {
                path: set_leaf_parameters(
                    draft,
                    path,
                    args.get("params"),
                    lambda recipe, params: _measured_leaf(recipe, params, context),
                )
            }
        if leaves is not None:
            payload["leaves"] = leaves
            failed = {p: said for p, said in leaves.items() if said != "written"}
            if failed:
                payload["ok"] = False
                payload["error"] = "; ".join(f"{p}: {said}" for p, said in failed.items())
        unwritten = draft.unwritten()
        if unwritten:
            payload["unwritten"] = unwritten
        if draft.root is not before and draft.complete():
            try:
                draft.count_write()
            except NodeRefused as refused:
                said, keyed = {"ok": False, "error": str(refused)}, None
            else:
                said, keyed = context.nodes.write(draft.tree(), draft.envelopes_by_place())
            payload["written"] = said
            if keyed is None:
                payload["ok"] = False
                payload["error"] = said.get("error") or "the tree was not written"
                # A tree still being written may yet be made current, which the
                # turn's script would then not hold either.
                draft.written = draft.written or bool(said.get("pending"))
            else:
                draft.root, draft.written = keyed, True
                payload["written_version_id"] = said.get("version_id")
        payload["outline"] = outline_lines(draft)
        return payload

    def _forge_generate(self, spec: str, context: ToolContext) -> dict:
        """Best-of-N fresh generation (C4): fan out -> judge -> summarize.

        Runs ``forge_n`` candidates in parallel (C1 ``run_candidates``) and selects
        the winner (C2 ``select_winner``). Returns the same summary dict a single
        ``generate_model`` produces (so the existing persist-as-current path is
        unchanged) plus a ``forge`` key carrying the losing candidates + the parent
        version for the chat layer to persist as non-current candidate rows.

        When the judge finds no passing candidate, the least-bad result is summarized
        as the (failing) payload and no losers are surfaced — nothing should be
        promoted over the existing model, so a failed race never replaces a working one.

        The turn's own provider is handed to the judge so its cheap-LLM rung can
        actually decide. Without it every rung below the hard filter is skipped and
        the ladder falls through to input order, which buys arbitrary selection at N
        times the tokens and N times the execution. The judge resolves its own (fast,
        cheaper) model, so this shares the connection rather than the model choice.
        """
        from cadless.forge import race_and_judge

        judged, candidates = race_and_judge(
            context.pipeline,
            spec,
            n=context.forge_n,
            provider=self._provider,
            export_dir=context.export_dir,
            grounding=context.grounding,
            images=context.images,
            on_reading=context.on_reading,
            assembly=_sized(_generation_spec(context), context.requested_mm),
            # Without this the judge's render rung was unreachable: it runs only
            # when handed a reviewer, and nothing ever handed it one, so a ladder
            # rung that looked live had never decided anything. The same failure
            # the chat route's own wiring assertion exists for, one seam over.
            # The pipeline gates its own setting, so an installation with the
            # review switched off pays nothing here either.
            # Read off the context rather than required of it: this pipeline is
            # injectable and loosely typed, and a stand-in with no reviewer means
            # there is no reviewer, which a bare Pipeline is too. The pipeline
            # gates its own setting, so an installation with the review off pays
            # nothing here either.
            critic=getattr(context.pipeline, "critic", None),
        )
        win = judged.winner
        payload = (
            _result_summary(win)
            if win is not None
            else {
                "ok": False,
                "error": "forge: no candidates",
                "code": None,
                "metrics": {"volume": None, "bbox": None, "parameters": {}},
                "thumbnail": None,
            }
        )
        if win is not None and not judged.no_winner:
            payload["forge"] = {
                "losers": [c for c in candidates if c is not win],
                "winner": win,
            }
        return payload

    @staticmethod
    def _adopt(
        context: ToolContext, code: str | None, params: dict | None, bbox: object = None
    ) -> None:
        """Make the just-built model the 'current' one for subsequent tools.

        Its box, in millimetres, becomes the size a resize acts on where the turn
        started from a size, which only ``start_size_mm`` gives.
        """
        if code:
            if code != context.current_code:
                context.motion, context.read_motion = None, None
            context.current_code = code
            context.current_params = params or extract_params(code)
        size = _three_lengths(bbox)
        if size is not None and _three_lengths(context.start_size_mm) is not None:
            context.measured_mm = size
