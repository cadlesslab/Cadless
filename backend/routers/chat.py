"""Chat SSE turn endpoint: agent loop -> neutral -> UI events.

``POST /projects/{id}/chat`` (SSE) accepts a user message, resolves the project's
single chat session, runs the provider-agnostic agent loop
(:mod:`cadless.agent`), and streams UI events mapped from the agent's neutral
:class:`~cadless.agent.StreamEventOut`s. The full vocabulary is listed in
``docs/pipeline.md`` ("Two SSE paths"); this router shapes ``tool_result``
itself, as ``{version_id,ok,metrics,thumbnail,tool,error,assembly_findings}``,
and adds ``codegen_delta``, ``critique`` and ``error`` of its own.

The existing pipeline ``stage`` events NEST inside ``tool_progress`` so the
frontend ``StagedProgress`` is reused verbatim.

The turn is persisted like ``persist_generation``: a user message plus
a ``pending`` assistant message written up-front, settled with ``blocks_json`` at
the end. Each successful tool call persists a real ``ScriptVersion`` (+ artifacts)
so ``tool_result`` can link ``version_id`` and a served thumbnail URL. The reply
settles ``ok``; ``error`` when its last build or its provider failed; ``stopped``
when a stop reached the turn at a boundary before it ended; or ``interrupted`` when
the server's going away cut it short. None is left ``pending``. The turn belongs to
the app (:mod:`backend.turns`), not to its response, so a client that goes away does
not end it.

This reuses the SSE plumbing pattern from ``backend/routers/generation.py``; it
does not reinvent it.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import logging
from collections.abc import Callable, Coroutine
from functools import partial
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator
from sse_starlette.sse import EventSourceResponse
from starlette.concurrency import run_in_threadpool

from backend import artifact_io, node_edits
from backend.assembly import assembly_findings, assembly_spec_for
from backend.catalog_state import (
    authoring_units,
    built_scale,
    is_unverified_copy,
    reject_if_catalog,
)
from backend.deps import get_store
from backend.node_edits import BuildFailed, NodeBusy
from backend.routers.versions import ScaleUnmeasured, scale_to_build
from backend.run_dir import HeldRun, hand_over
from backend.solid_tasks import SolidTasks
from backend.sse import SSE_HEADERS
from backend.turns import INTERRUPTED_NOTE, RunningTurn, TurnRegistry
from backend.unstoppable import to_completion
from backend.version_solid import keep_solid
from cadless import user_settings
from cadless.agent import (
    CLARIFICATION_TEXT_MOST,
    GENERATE_MODEL,
    MAX_CLARIFICATION_QUESTIONS,
    STOPPED_STOP,
    Agent,
    SessionSteerRegistry,
    ToolContext,
    heard_lengths,
)
from cadless.catalog.thumbnail import DRAWN_MOST_SECONDS, DRAWN_MOST_TRIANGLES, render_views
from cadless.closure import ClosureRefused
from cadless.compaction import compact_history
from cadless.config import settings
from cadless.distill import auto_distill
from cadless.forge import persist_losers
from cadless.guide_writer import GuideWriter
from cadless.held_files import is_named
from cadless.llm.registry import build_provider  # monkeypatched in tests
from cadless.llm.types import ContentBlock
from cadless.node_tree import NodeConflict, NodeNotFound, NodeRefused
from cadless.params import extract_params
from cadless.pipeline import MESHES_MOST_BYTES, Pipeline, is_candidate_dir
from cadless.rag import retrieve_grounding
from cadless.scoped_store import ScopedStore
from cadless.server_paths import told
from cadless.store import Project, ScriptVersion
from cadless.vlm_critique import VlmCritic

logger = logging.getLogger(__name__)

router = APIRouter(tags=["chat"])

# Process-wide steer registry: the in-flight `/chat` loop drains its
# session's queue at each iteration boundary; `POST /chat/steer` enqueues into it.
_steer_registry = SessionSteerRegistry()

# How long the turn's thread waits for a write it handed to the event loop. A write
# takes far less; the bound only matters when the loop is shutting down and will
# never run it, where an unbounded wait would hold the process open.
_BRIDGE_TIMEOUT_S = 120.0

# What a reply says when its turn failed before it began. Fixed rather than the
# failure's own text, which can carry a path or a provider's detail and would be
# served to whoever reads the transcript.
CANNOT_START_NOTE = "This turn could not start."


class ImageAttachment(BaseModel):
    """One reference image the user attached to a turn."""

    media_type: str
    data: str  # base64; decoded once at the boundary to measure and to validate


#: The most characters of a question or of an answer to one a turn carries:
#: what a question asked may hold, so every one asked can be answered.
ANSWER_MOST_CHARS = CLARIFICATION_TEXT_MOST


class ClarificationAnswer(BaseModel):
    """One answer of a clarification form: the question as it was asked, and the reply."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=ANSWER_MOST_CHARS)
    # Held to its length once the space around it is gone: an answer of nothing
    # but space would be filed as a numbered line saying nothing.
    answer: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1, max_length=ANSWER_MOST_CHARS),
    ]


class ChatRequest(BaseModel):
    message: str = ""
    # The answers to the questions the last reply asked, each beside its
    # question, sent together where a client shows them as one form. ``None``
    # from a client that answers in ``message`` alone, as a typed reply does.
    answers: list[ClarificationAnswer] | None = Field(
        default=None, min_length=1, max_length=MAX_CLARIFICATION_QUESTIONS
    )
    # Reference images for this turn. They reach the model that writes the script
    # and are not carried into later turns — see ``_replay_history``.
    images: list[ImageAttachment] = Field(default_factory=list)
    # Per-turn forge opt-in (C4): a fresh generation races best-of-N when
    # this is True AND the global ``forge_enabled`` kill-switch is on (both-true
    # gate). Default False => today's single-generation behavior. Forge is no
    # persistent project setting: a turn opts in by naming it, and the one turn
    # that has it without doing so is a reply to a clarification that names no
    # flag, which keeps the asking turn's (``_kept_flags``).
    forge: bool = False
    # Per-turn assembly opt-in: the model is asked for interlocking parts sized to
    # the saved printer when this is True AND the global ``assembly_enabled``
    # kill-switch is on (the same both-true gate ``forge`` uses).
    #
    # It is one of two ways in, not the only one. The other is the version's own
    # record: a model built as an assembly stays one, so an edit sent with this flag
    # False -- switched off for the turn, or from a client that does not start it
    # from the record -- is still framed and checked as an assembly. This
    # field therefore means "this turn is asking", never "this turn is the only
    # thing that decides" -- unlike ``forge``, which no version's record brings
    # back, because forgetting a race costs a cheaper generation while forgetting
    # an assembly drops the bed and the clearance a model in pieces was split for.
    assembly: bool = False

    @model_validator(mode="after")
    def _needs_something_to_act_on(self) -> ChatRequest:
        """A turn must say something, in words or in pictures.

        ``message`` used to be non-empty by construction. It cannot be any more:
        handing over a photograph with no caption is a real way to ask for a part,
        and rejecting it would make the attachment useless on its own.
        """
        if not self.message.strip() and not self.images and not self.answers:
            raise ValueError("a turn needs a message, an answer or at least one image")
        return self


class StopRequest(BaseModel):
    """The stop body: an empty JSON object.

    Asked for although it carries nothing, so that a page on another site cannot
    send a stop without the browser first asking this server whether it may: a
    browser sends a JSON body across sites only after asking, and an empty POST
    without.
    """

    model_config = ConfigDict(extra="forbid")


class SteerRequest(BaseModel):
    """The steer body — deliberately narrower than :class:`ChatRequest`.

    Steering injects a bare string into a running loop, so there is nowhere for an
    image to go. Sharing ``ChatRequest`` would make this route accept one and drop
    it without a word, which is worse than refusing it.
    """

    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1)
    # Accepted and ignored, exactly as it was while this route shared ``ChatRequest``.
    # ``extra="forbid"`` is aimed at ``images``; leaving ``forge`` off it would turn
    # a body that has always been accepted into a 422 for a reason that has nothing
    # to do with why the model was narrowed.
    forge: bool = False
    # Declared here for the reason directly above, before a client can send it:
    # the composer puts this on every chat body, and a steer issued from the same
    # component would 422 on a field that has nothing to do with why this model
    # exists. Accepted and ignored -- steering injects a string into a loop whose
    # parts were already decided by the generation it is steering.
    assembly: bool = False


def build_pipeline(should_stop: Callable[[], bool] | None = None) -> Pipeline:
    """Build the CAD pipeline the agent's tools run against (monkeypatched in tests).

    ``should_stop`` is the turn's stop flag, so a stopped turn's build makes no
    further model call of its own: no repair, no review, no names for its parts.

    This is where a render critic is injected. A pipeline built with no critic
    never critiques whatever the setting says, so the setting is necessary and
    not sufficient — which is what keeps a caller that should not be paying for
    vision, an eval measuring a baseline among them, off it by default.

    The critic's provider is left unbuilt. It resolves on the first critique, so
    a turn that never reaches one — a text-only reply, a build that fails —
    costs nothing here and cannot fail for want of a credential it never used.

    The guide writer is injected on the same terms and for a different reason:
    without it a multi-part build is still described, from the order and the
    joints the engine measured. What a writer adds is names for the parts, so a
    pipeline built without one loses vocabulary rather than the guide.

    The renderer is handed the size its captures are drawn at, and told to draw
    the creases as lines: flat shading gives faces that point the same way one
    colour, so without them a step between such faces is not in the picture the
    reviewer is asked about. The critic is told nothing about how a mesh becomes
    an image, so both travel with the renderer rather than through the critic's
    settings. It reads and draws the meshes in this process, which serves
    everyone, so it is held to the pipeline's ``MESHES_MOST_BYTES`` rather than a
    bound of its own, and to ``DRAWN_MOST_TRIANGLES`` and ``DRAWN_MOST_SECONDS``,
    the bounds on drawing a build somebody else's code made.
    """
    return Pipeline(
        critic=VlmCritic(
            renderer=partial(
                render_views,
                size=settings.vlm_critique_view_size,
                edges=True,
                most_bytes=MESHES_MOST_BYTES,
                most_drawn=DRAWN_MOST_TRIANGLES,
                most_seconds=DRAWN_MOST_SECONDS,
            )
        ),
        guide_writer=GuideWriter(),
        should_stop=should_stop,
    )


def _refusal(detail: str) -> EventSourceResponse:
    """Answer a turn that cannot run with one error event and nothing else.

    The reason is for the person typing — "that image is too large" belongs in
    the conversation, as the turn's own ``error`` event. It also has to happen
    *before* the turn starts: once running, an exception settles the turn and
    reverts the project to its last good version (see ``run``), which is a
    destructive way to report a rejected attachment.
    """

    async def _one():
        yield {"data": json.dumps({"event": "error", "detail": detail})}

    return EventSourceResponse(_one(), headers=SSE_HEADERS)


def _encoded_ceiling(decoded_limit: int) -> int:
    """The largest base64 string that could still decode within ``decoded_limit``."""
    return (decoded_limit + 2) // 3 * 4 + 4


def _check_images(images: list[ImageAttachment]) -> None:
    """Gate the turn's attachments, or raise ``ValueError`` saying which limit broke.

    Returns nothing: the decoded bytes are not the product here, only the verdict.
    The blocks the turn goes on to carry are built from the base64 the request
    already holds, so keeping every decoded image alive to hand back would double
    the peak for no reader.

    Every limit names itself and the value that broke it, so the message is
    something the user can act on rather than a bare refusal.
    """
    if len(images) > settings.chat_image_max_count:
        raise ValueError(
            f"at most {settings.chat_image_max_count} images per turn; "
            f"this turn carried {len(images)}"
        )

    allowed = settings.chat_image_media_types
    total = 0
    for n, image in enumerate(images, start=1):
        if image.media_type not in allowed:
            raise ValueError(
                f"attachment {n}: {image.media_type} is not a format this can send; "
                f"supported formats are {', '.join(allowed)}"
            )
        # Refuse on the encoded length first. Decoding is where the cost is, and a
        # ceiling checked afterwards is a ceiling the caller has already spent.
        # base64 is four characters per three bytes, so the encoded form is never
        # shorter than this bound — a string past it cannot decode to something
        # within the limit, whatever its padding.
        if len(image.data) > _encoded_ceiling(settings.chat_image_max_bytes):
            raise ValueError(
                f"attachment {n} is too large, over the "
                f"{settings.chat_image_max_bytes}-byte limit for one image"
            )
        try:
            raw = base64.b64decode(image.data, validate=True)
        except (binascii.Error, ValueError) as exc:
            # Unreadable rather than oversized: refuse instead of forwarding bytes
            # no adapter could encode.
            raise ValueError(f"attachment {n} is not valid base64 data") from exc
        if len(raw) > settings.chat_image_max_bytes:
            raise ValueError(
                f"attachment {n} is too large: {len(raw)} bytes, over the "
                f"{settings.chat_image_max_bytes}-byte limit for one image"
            )
        total += len(raw)
        if total > settings.chat_image_max_turn_bytes:
            # Checked inside the loop so a turn already over its ceiling stops
            # decoding rather than finishing the batch to say so — which is also
            # why the message says "already more than" rather than quoting a
            # running total the user would read as everything they sent.
            raise ValueError(
                "the attachments already come to more than the "
                f"{settings.chat_image_max_turn_bytes}-byte limit for one turn"
            )


def _blind_role(provider) -> str | None:
    """The name of a model in this turn's path that cannot read an image.

    Two models see the picture: the orchestrator reads it to decide what to build,
    and the codegen model gets it again when it writes the script. An image that
    only reaches the first would leave the part built from a description of the
    picture rather than the picture. ``bedrock_model_slug`` is the codegen slug
    despite its name — it is what :class:`~cadless.prompts.CodeGenerator` resolves.
    """
    for slug in dict.fromkeys((settings.orchestrator_model, settings.bedrock_model_slug)):
        if not provider.capabilities(slug).supports_images:
            return slug
    return None


def _refuse_from_tree() -> float | None:
    """Refuse to build from a script a node edit left behind, saying why."""
    raise ValueError(
        "this model was last changed part by part, which its script does not hold, so its "
        "script is not edited or rebuilt: tell the user it can be edited from the version "
        "before it, and offer to generate a new model"
    )


def _measured_scale(
    bridge: Callable[..., Any],
    store: ScopedStore,
    project: Project,
    version: ScriptVersion,
) -> float | None:
    """The scale :func:`scale_to_build` tells for ``version``, run on the loop from
    the turn's thread; a build that fails to measure it is said as the edit's
    failure, since it says nothing of the model's unit."""
    try:
        return bridge(scale_to_build(store, project, version))
    except ScaleUnmeasured as exc:
        raise ValueError(
            "a build of this model's own code, made to measure the scale its files "
            "were made at, failed, so nothing was built from it; tell the user"
        ) from exc


def _stored_motion(bridge: Callable[..., Any], store: ScopedStore, version_id: int) -> bytes | None:
    """The motion stored with ``version_id``, read on the loop from the turn's thread."""
    return bridge(artifact_io.stored_motion(store, version_id))


async def _current_model(
    store: ScopedStore, project_id: int
) -> tuple[str | None, dict, bool, tuple[float, float, float] | None, ScriptVersion | None]:
    """Resolve the current code, params, assembly-ness and size for the agent's edit context.

    The third value comes from the version rather than from this turn's request on
    purpose: the turn that edits an assembly may arrive with the per-turn option
    off, and the model is in pieces either way. It is
    read here rather than fetched separately because this is already the one place
    that loads the current version.

    The fourth is the version's measured size, and only where its scripts are
    written in millimetres: a copy of an item in another unit may hold the size an
    earlier release filed in that unit, which cannot be read as millimetres.
    None for a version marked as a copy of a package's files, whose size is the
    package's claim rather than a measurement.

    The fifth is the version itself, which bounds the earlier messages a
    requested size is read from (:func:`_earlier_lengths`), or ``None``.
    """
    project = await store.get_project(project_id)
    if not project or project.current_version_id is None:
        return None, {}, False, None, None
    version = await store.get_version(project.current_version_id)
    if not version or not version.code:
        return None, {}, False, None, None
    size = None
    if (
        version.bbox
        and not is_unverified_copy(version)
        and await authoring_units(store, project) == "mm"
    ):
        size = version.bbox
    return (
        version.code,
        # Off the loop: a script of a megabyte is seconds of parsing.
        version.parameters or await asyncio.to_thread(extract_params, version.code),
        version.built_as_assembly,
        size,
        version,
    )


# How the reviewer's stored sentence opens, so ``_replayed_block`` can know it
# again. It is written here for the reader of a reloaded transcript and for
# nobody else: the text after it is free prose a vision model wrote from a
# prompt carrying the user's own words, and replayed as an assistant block it
# would reach the orchestrator on every later turn as something the assistant
# itself had established. The display need does not want that, so it does not
# get it.
_CRITIQUE_PREFIX = "Reviewed the build from "


def _critique_line(event: dict) -> str:
    """The reviewer's own sentence, stored beside the captures it belongs to.

    An image on an assistant turn replays as nothing and carries no verdict of
    its own, so without this a reload would show four renders and no account of
    what they were for — a reader left to guess what the reviewer concluded.
    """
    # A critic composed outside this tree can return a verdict with no captures,
    # and "Reviewed the build from : …" is what naming nothing produces.
    seen = ", ".join(view["name"] for view in event.get("views", ())) or "its render"
    if event.get("matches"):
        return f"{_CRITIQUE_PREFIX}{seen}: it matches the request."
    finding = event.get("feedback") or "it does not match the request"
    return f"{_CRITIQUE_PREFIX}{seen}: {finding}."


def _replayed_block(block: ContentBlock, role: str = "user") -> str:
    """What one stored block contributes to the replayed conversation, as text.

    An image replays as words, never as pixels. This function only ever sees past
    turns — the current turn's attachments are handed to the agent directly — so
    an image reaching here is by definition one the model has already looked at,
    and the cached reading is what it wrote down at the time. Sending the picture
    again would charge for every turn that follows it.

    **Nothing the render critique stored contributes anything.** Its captures
    and its sentence are kept so a reload can show them again, and both are on
    the assistant turn — but neither was something the model said. Replaying
    four images per turn as "[reference image: …]" would misdescribe where they
    came from and grow without bound down a long session, and replaying the
    sentence would hand the orchestrator a vision model's free prose, written
    from a prompt carrying the user's own words, as a fact the assistant had
    itself established.

    Everything else that is not conversational text contributes nothing, as before:
    replaying past tool and thinking plumbing builds an invalid transcript.
    """
    if block.kind == "text":
        text = (block.text or "").strip()
        return "" if role == "assistant" and text.startswith(_CRITIQUE_PREFIX) else text
    if block.kind == "image" and role != "assistant":
        return f"[reference image: {block.reading}]" if block.reading else "[a reference image]"
    if block.kind == "clarification" and role == "assistant":
        return _asked_text(_asked_questions(block.input))
    return ""


def _asked_questions(asked: object) -> list[dict]:
    """The questions a stored clarification block holds, each a ``text`` with its
    ``options`` and the one ``recommended`` where it has them."""
    raw = asked.get("questions") if isinstance(asked, dict) else None
    questions = []
    for question in raw if isinstance(raw, list) else []:
        if isinstance(question, dict) and isinstance(question.get("text"), str):
            questions.append(question)
    return questions


def _asked_text(questions: list[dict]) -> str:
    """A clarification's questions as the assistant's own words, numbered.

    Replayed so the next turn reads what was asked beside what was answered:
    the answers of a form are numbered as these are, and without the questions
    a provider had to repeat each as prose for the reply to mean anything.
    """
    lines = []
    for number, question in enumerate(questions, start=1):
        options = question.get("options")
        offered = ""
        if isinstance(options, list) and options:
            offered = f" (options: {' / '.join(str(option) for option in options)}"
            if question.get("recommended") in options:
                offered += f"; recommended: {question['recommended']}"
            offered += ")"
        lines.append(f"{number}. {question['text']}{offered}")
    return "I asked:\n" + "\n".join(lines) if lines else ""


#: How a reply's row is marked where its turn did not run to its end.
_UNFINISHED = frozenset({"error", "interrupted", "stopped"})


def _asked_by(row) -> dict | None:
    """The clarification a reply's row holds, or ``None``."""
    if row.role != "assistant":
        return None
    for block in row.blocks:
        if block.kind == "clarification" and isinstance(block.input, dict):
            return block.input
    return None


def _filed_from_answers(row) -> bool:
    """Whether a user's row was filed from a form's answers rather than typed."""
    return row.role == "user" and any(
        block.kind == "clarification"
        and isinstance(block.input, dict)
        and isinstance(block.input.get("answers"), list)
        for block in row.blocks
    )


def _answers_block(answers: list[ClarificationAnswer], typed: str) -> ContentBlock:
    """The mark a user's row carries where its message was filed from a form's answers.

    Kept in the kind the questions were asked in, under keys no reader of
    questions looks at, so it shows as nothing and replays as nothing; the
    row's words are its message. ``typed`` is what was typed beside the
    answers, kept apart so the row's own words can be read without the
    numbering the message files them under (:func:`_said_by`).
    """
    mark: dict = {"answers": [answer.model_dump() for answer in answers]}
    if typed:
        mark["typed"] = typed
    return ContentBlock(kind="clarification", input=mark)


def _heard_of(answers: list[str], typed: str) -> str:
    """The user's own words in a form's turn: each answer, then what was typed."""
    said = "\n".join(answers)
    return f"{said}\n\n{typed}" if said and typed else said or typed


def _heard_text(body: ChatRequest) -> str:
    """What the user said on this turn, for the lengths they are taken to have given.

    The message as it is, but for a form: its answers are filed numbered as
    their questions were, and read as lengths that 1, 2 and 3 would back a
    side of a few millimetres nobody gave.
    """
    if not body.answers:
        return body.message
    return _heard_of([given.answer for given in body.answers], body.message.strip())


def _said_by(row) -> str:
    """What the user said in a stored row, as :func:`_heard_text` reads a turn."""
    for block in row.blocks:
        if block.kind == "clarification" and isinstance(block.input, dict):
            answers = block.input.get("answers")
            if isinstance(answers, list):
                given = [
                    a["answer"]
                    for a in answers
                    if isinstance(a, dict) and isinstance(a.get("answer"), str)
                ]
                typed = block.input.get("typed")
                return _heard_of(given, typed if isinstance(typed, str) else "")
    return row.content or ""


def _pending_clarification(rows: list) -> dict | None:
    """What the last reply asked, where the transcript ends on a clarification.

    The last reply's own question is the one pending, however that reply's turn
    ended: a turn that failed after asking still asked. Where the last reply
    holds none, it is read past only if its turn did not run to its end and was
    filed from a form's answers: those answers were stored and answered by
    nothing, and sending them again is the same reply to the same questions.
    Such a turn's answers were to the questions reached this way when it was
    sent, so the questions reached past it are the ones it answered. A message
    typed since has moved the conversation on, whether or not its turn failed,
    and so has a form's turn that ran to its end.
    """
    end = len(rows)
    while end:
        asked = _asked_by(rows[end - 1])
        if asked is not None:
            return asked
        if end < 2 or rows[end - 1].role != "assistant" or rows[end - 1].status not in _UNFINISHED:
            return None
        if not _filed_from_answers(rows[end - 2]):
            return None
        end -= 2
    return None


def _answered_text(body: ChatRequest, pending: dict | None) -> str:
    """The turn's message: a form's answers, numbered as their questions were, then
    whatever was typed beside them. ``body.message`` as it is where no form was sent.

    Raises ``ValueError`` where an answer is to a question the last reply did
    not ask. The questions are not repeated here: they are the model's words,
    and the turn's message is read as what the user said -- a size in a
    question would otherwise stand as one the user gave. One answer to the one
    question asked, with nothing typed, is the bare reply a tapped option sends.
    """
    if not body.answers:
        return body.message
    asked = [question["text"] for question in _asked_questions(pending)]
    placed: dict[int, str] = {}
    for given in body.answers:
        at = next(
            (i for i, text in enumerate(asked) if text == given.question and i not in placed),
            None,
        )
        if at is None:
            raise ValueError(
                "these answers are to a question the last reply did not ask; answer the "
                "questions it shows, or type a reply"
            )
        placed[at] = given.answer.strip()
    typed = body.message.strip()
    if len(asked) == 1 and not typed:
        return placed[0]
    answers = "\n".join(f"{at + 1}. {placed[at]}" for at in sorted(placed))
    return f"{answers}\n\n{typed}" if typed else answers


def _kept_flags(body: ChatRequest, pending: dict | None) -> ChatRequest:
    """``body`` with the opt-ins of the turn whose question it answers still on.

    A reply to a clarification continues the request that was asked about, and
    a tapped option or another client's form carries no toggle of its own: the
    answer to a question about an assembly would otherwise build one part. Only
    a flag the request does not name is kept so. One it names, on or off, is
    this turn's own: a message typed with a toggle off is about whatever it
    says, and is not opted in by the question before it.
    """
    turn = pending.get("turn") if pending is not None else None
    if not isinstance(turn, dict):
        return body
    kept = {
        flag: True
        for flag in ("assembly", "forge")
        if flag not in body.model_fields_set and turn.get(flag) is True
    }
    return body.model_copy(update=kept)


def _with_turn_flags(blocks: list, body: ChatRequest) -> list:
    """``blocks`` with the turn's opt-ins written into each clarification among them,
    for :func:`_kept_flags` to read when it is answered."""
    return [
        block.model_copy(
            update={
                "input": {
                    **(block.input or {}),
                    "turn": {"assembly": body.assembly, "forge": body.forge},
                }
            }
        )
        if block.kind == "clarification"
        else block
        for block in blocks
    ]


async def _replay_history(store: ScopedStore, session_id: int) -> list:
    """Replay the persisted transcript as neutral agent ``Message``s — text only.

    A stored turn flattens its whole agent loop into one message's blocks
    (e.g. ``[thinking, tool_use, tool_result, text]``). Replaying those verbatim
    builds an INVALID Bedrock transcript — a ``toolResult`` or signed ``thinking``
    block plus a trailing ``text`` inside a single ``assistant`` message, which the
    model rejects ("This model doesn't support the text field for assistant
    messages"). Past-turn reasoning / tool plumbing isn't needed for context (the
    current code is the source of truth, handed to the agent separately), so we
    replay only the conversational text. Consecutive same-role messages are merged
    so a dropped tool-only/clarification turn can't leave an invalid role sequence.
    """
    return _replay_rows(await store.list_messages(session_id))


def _replay_rows(rows: list) -> list:
    """The replay :func:`_replay_history` describes, of rows already loaded."""
    from cadless.llm.types import Message

    messages: list[Message] = []
    for m in rows:
        parts = [_replayed_block(b, m.role) for b in m.blocks]
        text = "\n\n".join(p for p in parts if p) or (m.content or "").strip()
        if not text:
            continue
        if messages and messages[-1].role == m.role:  # keep roles alternating
            messages[-1].content.append(ContentBlock.of_text(text))
        else:
            messages.append(Message(role=m.role, content=[ContentBlock.of_text(text)]))
    return messages


#: The most recent of the user's earlier messages a requested size is read from.
_EARLIER_MOST = 20


def _since_current_model(rows: list, version: ScriptVersion | None) -> list:
    """The rows written after ``version``, the current model, was built.

    By when each was written, not by the transcript's links: every settled turn
    names the current version, a clarifying question and a failed build too, so
    the first row naming a version made outside a chat turn -- in the parameter
    panel, or a branch's seed -- is the next turn's reply, and its message would
    be lost. A turn's message is stored before the model it asks for is built,
    and a copy keeps the times of what it copies.
    """
    if version is None:
        return rows
    return [row for row in rows if row.created_at > version.created_at]


def _earlier_lengths(rows: list, version: ScriptVersion | None) -> list[float]:
    """The lengths the user's earlier messages state, in mm, since the current
    model, ``version``, was built.

    Read from each user row's own words (:func:`_said_by`) -- what the user
    typed or answered, or what a copied project's transcript carried over,
    without the numbering a form's answers are filed under -- rather than from
    the replayed
    history: that carries an image's reading and, once compacted, a synopsis,
    both written by a model, and a figure from either would back a side the
    orchestrator chose. Only rows since the current model was built, since
    before it the user was asking for that model, and a figure from then
    ("make the wheels 70 mm") would back a side of whatever comes next; and
    only the most recent few, so a turn's cost does not grow with the session.
    Merged as :func:`cadless.agent.heard_lengths` merges them, so a retry that
    repeats a size does not back a second side.
    """
    said = [_said_by(row) for row in _since_current_model(rows, version) if row.role == "user"]
    lengths: list[float] = []
    for text in said[-_EARLIER_MOST:]:
        lengths = heard_lengths(lengths, text)
    return lengths


def _built_in(staging: Path, thumbnail: object) -> Path | None:
    """The directory ``thumbnail`` is in, where it is one a build of the turn writes
    into: ``staging`` itself, or a candidate's directly inside it, neither a link.

    Compared as named, never resolved: resolving follows a link left in the place
    of one of them, to wherever it points, and every build of the turn is handed
    its directory by these names.
    """
    if not isinstance(thumbnail, str) or not thumbnail:
        return None
    found = Path(thumbnail).parent
    if found != staging and not (found.parent == staging and is_candidate_dir(found.name)):
        return None
    # A held run's own name is a link to it, and the one link not refused: a
    # candidate's directory under it is an entry of the run, and checked.
    linked = [p for p in {staging, found} if not (p == staging and is_named(p))]
    if any(p.is_symlink() for p in linked) or not found.is_dir():
        return None
    return found


_STILL_WRITING = (
    "the tree is still being written, and becomes the current version if it succeeds: "
    "write no other tree while it is, and tell the user to look again in a moment"
)


def _tree_write_wait() -> float:
    """How long a node tool waits for its tree to be written: its builds' clocks, and the store's."""
    return settings.exec_timeout_secs + settings.assembly_exec_timeout_secs + _BRIDGE_TIMEOUT_S


class _TurnNodes:
    """The node tools' way to a chat turn's project: its current tree, and a finished tree written.

    Each call runs on the turn's loop through its ``bridge``, as a persisted
    version does, and a written tree is recorded as the turn's latest version.
    A write waits as long as its builds may take; one still running when the
    wait ends goes on, holding its place among the changes made at once, and is
    made current if it succeeds, so it is said as ``pending``. No other tree is
    written while it runs: a second writer would build on the version the first
    is about to replace. Once it has ended, either way, the turn may write again,
    over whatever is then current.
    """

    def __init__(
        self, bridge, store: ScopedStore, project_id: int, prompt: str, *, built_as_assembly: bool
    ) -> None:
        self._bridge = bridge
        self._store = store
        self._project_id = project_id
        self._prompt = prompt
        self._assembly = built_as_assembly
        #: What a write still running when its wait ended holds, until it ends.
        self._unsettled: dict | None = None

    def read(self):
        return self._bridge(self._current_tree())

    async def _current_tree(self):
        """The current version's tree, where it records one built in mm; else ``None``.

        A tree built at another scale holds solids in its script's unit, and the
        node tools build in millimetres, so such a project is outlined afresh.
        """
        project = await self._store.get_project(self._project_id)
        if project is None or project.current_version_id is None:
            return None
        try:
            _version, tree = await node_edits.read_tree(self._store, project.current_version_id)
        except (NodeNotFound, NodeConflict):
            return None
        version = await self._store.get_version(project.current_version_id)
        if version is None or await built_scale(self._store, project, version) != 1.0:
            return None
        return tree

    def write(self, tree, envelopes):
        if self._unsettled is not None:
            if not self._unsettled.get("ended"):
                return {"ok": False, "error": _STILL_WRITING, "pending": True}, None
            self._unsettled = None
        held: dict = {}
        try:
            version_id = self._bridge(
                self._written(tree, envelopes, held),
                keeps_version=True,
                timeout=_tree_write_wait(),
            )
        except TimeoutError:
            self._unsettled = held
            return {"ok": False, "error": _STILL_WRITING, "pending": True}, None
        except (
            NodeNotFound,
            NodeRefused,
            NodeConflict,
            ClosureRefused,
            BuildFailed,
            NodeBusy,
        ) as refused:
            return {"ok": False, "error": str(refused)}, None
        changed = held.get("changed")
        if version_id is None or changed is None:
            return {"ok": False, "error": "the turn ended before the tree was written"}, None
        return (
            {
                "ok": True,
                "version_id": version_id,
                "root_key": changed.version.root_key,
                "assembly_findings": changed.assembly_findings,
                # Why the version's script does not hold this tree, where it
                # could not be written as one: for the turn to tell its user.
                "script_kept": changed.script_kept,
            },
            changed.tree,
        )

    async def _written(self, tree, envelopes, held: dict) -> int:
        try:
            return await self._write(tree, envelopes, held)
        finally:
            held["ended"] = True

    async def _write(self, tree, envelopes, held: dict) -> int:
        project = await self._store.get_project(self._project_id)
        parent = (
            None
            if project is None or project.current_version_id is None
            else await self._store.get_version(project.current_version_id)
        )
        was = None
        if parent is not None:
            try:
                _version, was = await node_edits.read_tree(self._store, parent.id)
            except (NodeNotFound, NodeConflict):
                was = None
        # One of the places a change by route takes: a turn's tree is built
        # and has its script written as theirs is.
        async with node_edits.edit_place(self._store.principal.key):
            changed = await node_edits.write_tree(
                self._store,
                self._project_id,
                tree,
                parent=parent,
                was=was,
                prompt=self._prompt,
                built_as_assembly=self._assembly,
                envelopes=envelopes,
            )
        held["changed"] = changed
        return changed.version.id


async def _persist_tool_version(
    store: ScopedStore,
    project_id: int,
    intent: str,
    payload: dict,
    plan_step: int | None = None,
    parent_version_id: int | None = None,
    built_as_assembly: bool = False,
    *,
    staging: Path,
    solid_tasks: SolidTasks,
) -> int | None:
    """Persist a ScriptVersion (+ artifacts) for a successful tool result.

    Returns the new version id, or ``None`` when the tool failed (nothing to
    persist). Mirrors ``persist_generation``'s artifact copy + set-current logic.

    ``plan_step`` is the OPTIONAL active plan-step pointer at the moment
    this checkpoint is written, so the UI can later narrate "rolled back to step N".
    It is ``None`` for unplanned turns; passing it through is purely additive.

    ``parent_version_id`` chains this checkpoint onto the model it was built from
    (the version current when the turn started, then the previous tool's version),
    so the version lineage stays connected across chat turns instead of every turn
    becoming a disconnected root.

    ``staging`` is the directory this turn's builds export into. The files are
    copied from the directory the payload's thumbnail is in only when that is
    one of the turn's own (:func:`_built_in`): the path is the build's report,
    and a directory taken from it on trust is any directory the report names,
    another owner's version included.

    The build's solid is kept in a task of ``solid_tasks``, which this returns
    without waiting for: it is called under the turn's write lock, and from a
    thread that waits for it only so long.
    """
    if not payload.get("ok"):
        return None
    metrics = payload.get("metrics") or {}
    bbox = metrics.get("bbox")
    scale = payload.get("export_scale", 1.0)
    # Filed as given: they are in millimetres where the model is told them.
    version = await store.add_version(
        project_id,
        intent,
        payload.get("code"),
        True,
        None,
        metrics.get("volume"),
        tuple(bbox) if bbox else None,
        parameters=metrics.get("parameters") or {},
        parent_version_id=parent_version_id,
        plan_step=plan_step,
        built_as_assembly=built_as_assembly,
        parts=payload.get("parts"),
        export_scale=scale,
    )
    src_dir = _built_in(staging, payload.get("thumbnail"))
    built = src_dir is not None
    if built:
        await artifact_io.copy_and_register(store, version.id, src_dir)
    await store.set_current_version(project_id, version.id)
    if built:
        await keep_solid(
            solid_tasks,
            store,
            version.id,
            src_dir,
            payload.get("code"),
            built_on=payload.get("toolchain"),
        )
    return version.id


@router.post("/projects/{project_id}/chat")
async def chat(
    project_id: int, body: ChatRequest, request: Request, store: ScopedStore = Depends(get_store)
):
    if not await store.get_project(project_id):
        raise HTTPException(status_code=404, detail="project not found")
    # A turn persists a new version and moves current, so catalog items refuse
    # it. Ahead of the credentials guard: a read-only item is not a key problem.
    await reject_if_catalog(store, project_id, "edit it with chat")

    # Keyless-first-run guard: if the selected provider has no usable credentials,
    # guide the user to Settings instead of running a doomed LLM call that fails
    # with a cryptic vendor error (or silently no-ops on ambient creds).
    if not user_settings.has_credentials():
        return _refusal(user_settings.credentials_hint())

    provider = build_provider()
    image_blocks: list[ContentBlock] = []
    if body.images:
        try:
            _check_images(body.images)
        except ValueError as exc:
            return _refusal(str(exc))
        blind = _blind_role(provider)
        if blind is not None:
            return _refusal(
                f"the configured model {blind!r} cannot read images. Remove the "
                "attachment, or pick a vision-capable model in Settings."
            )
        image_blocks = [
            ContentBlock.of_image(data=i.data, media_type=i.media_type) for i in body.images
        ]

    session = await store.get_or_create_session(project_id)
    # Read before this turn's message is stored: the turn reads its own words.
    earlier = await store.list_messages(session.id)
    pending = _pending_clarification(earlier)
    if body.answers and pending is None:
        return _refusal("there is no question waiting for these answers; type a reply instead")
    filed_from = list(body.answers or [])
    typed_beside, heard = body.message.strip(), _heard_text(body)
    try:
        body = _kept_flags(body, pending).model_copy(
            update={"message": _answered_text(body, pending), "answers": None}
        )
    except ValueError as exc:
        return _refusal(str(exc))
    history = _replay_rows(earlier)
    code, params, current_is_assembly, current_size, current = await _current_model(
        store, project_id
    )
    said_before = await asyncio.to_thread(_earlier_lengths, earlier, current)

    # A non-empty ``blocks`` stops ``MessageOut.of`` synthesizing a text block from
    # ``content``, so once there is a picture the words have to be carried beside it
    # explicitly or they disappear from the transcript.
    user_blocks = list(image_blocks)
    if filed_from:
        # Marked as a form's answers, for a later turn to know a reply sent again.
        user_blocks.append(_answers_block(filed_from, typed_beside))
    if user_blocks and body.message.strip():
        user_blocks.append(ContentBlock.of_text(body.message))
    user_message = await store.add_message(
        session.id, "user", body.message, blocks=user_blocks or None
    )
    # The first reading the turn produces wins. Repair rounds see the same picture
    # and would each write another, and a later one is a reading of a build that
    # went wrong rather than of the reference.
    readings: list[str] = []

    def _keep_first_reading(reading: str) -> None:
        if not readings:
            readings.append(reading)

    turns: TurnRegistry = request.app.state.turns
    solid_tasks: SolidTasks = request.app.state.solid_tasks
    assistant = await store.add_message(session.id, "assistant", None, status="pending")
    turn = RunningTurn(project_id=project_id, session_id=session.id, assistant_id=assistant.id)
    # Counted as running from here, ahead of a lead-up that can take a model call,
    # so a stop asked for meanwhile reaches it.
    turns.register(turn)
    # Made inside the lead-up below, where a failure is settled; removed by
    # whichever of the turn's task and its thread finishes last.
    held_run: HeldRun | None = None

    queue: asyncio.Queue = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def emit(event: dict) -> None:
        # Once the task has finished nobody reads the stream, and on a shutdown the
        # loop may already be closed to the thread that outlived it.
        if turn.finished.is_set():
            return
        loop.call_soon_threadsafe(queue.put_nowait, event)

    def bridge(work, *, keeps_version: bool = False, timeout: float | None = None):
        """Run ``work`` on the loop from the turn's thread and wait for what it returns.

        Dropped, returning ``None``, once the turn's reply has settled: a version
        persisted after that would move the project's current model out from under
        the reply. Not even handed over once the turn's task has finished, since the
        loop may be closing. The wait is bounded, so a thread waiting on a loop that
        is shutting down cannot hold the process open.

        With ``keeps_version``, ``work`` saves a version and returns its id, which is
        recorded as the turn's latest in the same locked step: a settle that cuts the
        turn short a moment later still finds it, though this thread has not yet
        been told. ``timeout`` replaces the usual wait, for work that builds.
        """
        if turn.finished.is_set():
            work.close()
            return None
        # In the turn's run, so the work holds it open past a timeout here.
        handed = hand_over(held_run, _unless_settled(turn, work, keeps_version=keeps_version), loop)
        if handed is None:
            work.close()
            return None
        return handed.result(timeout=_BRIDGE_TIMEOUT_S if timeout is None else timeout)

    # The reviewer's rounds, going two ways at once. Every round streams to the
    # client verbatim — the payload is already the shape it reads, and
    # re-wrapping it here would put the field names in two places. Only the
    # newest round is kept for the transcript: the stream is what shows the work
    # as it happens, while a reload wants the state the turn ended in, and
    # keeping every round would multiply a turn's stored bytes by however many
    # it took to settle.
    critique_blocks: list[ContentBlock] = []

    def _relay_critique(event: dict) -> None:
        nonlocal critique_blocks
        critique_blocks = [
            ContentBlock.of_text(_critique_line(event)),
            *(
                ContentBlock.of_image(
                    data=view["png_b64"],
                    media_type="image/png",
                    reading=f"a render of the part this turn built, seen from the {view['name']}",
                )
                for view in event.get("views", ())
            ),
        ]
        emit(event)

    # Everything from here to the launch can fail while the reply row exists and
    # the turn's own clean-up has not started, so a failure is settled here.
    try:
        held_run = HeldRun(store.artifacts_dir)
        staging = held_run.path
        # Session hygiene: fold older turns of a long transcript into a
        # rolling synopsis so the agent's context stays bounded. The durable code
        # source of truth stays the persisted script_versions chain — this only
        # rewrites the conversational history replayed to the model. Purely additive:
        # a short session (at/below threshold) yields today's full history unchanged.
        history = await compact_history(history, provider)
        pipeline = build_pipeline(should_stop=turn.stop.is_set)
        # Forge both-true gate (C4): race best-of-N only when the turn opted in
        # AND the global kill-switch is on. N is budget-scaled (config), not hard-coded.
        forge_active = bool(body.forge and settings.forge_enabled)
        forge_n = settings.forge_scaled_n() if forge_active else 1
        # The same both-true gate, and the printer read once here rather than deeper
        # down: the prompt has to describe one machine, and the saved file is on disk
        # -- reading it per candidate in a forge race would be the same answer bought
        # N times, with nothing stopping the two halves disagreeing mid-turn.
        # Asking on this turn is one way in; the other is editing a model that was
        # already built as one, because the option is per-turn: a turn can arrive with
        # it off -- the user switched it off for one turn, or a client that does not
        # start it from the record -- while the model stays in pieces.
        spec = await assembly_spec_for(bool(body.assembly or current_is_assembly))
        # The same spec, split by where the answer came from, because the two are not
        # entitled to the same tools: a fresh generation starts a new model and may
        # only be an assembly if this turn asked, unless it regenerates the model the
        # turn was editing, while an edit acts on the model that already exists and
        # takes either. Without the split the opt-in would be permanent — every later
        # turn in the project would inherit, including "forget that, make me a simple
        # cube", and switching the composer's toggle off would take nothing back.
        asked_spec = spec if body.assembly else None
        inherited_spec = spec if current_is_assembly else None
        # The current version (if any) is the parent the race branches off, so winner +
        # loser candidate rows hang off the model the turn started from.
        project = await store.get_project(project_id)
        parent_version_id = project.current_version_id if project else None
        # The scale the current model's files were made at, which an edit of its
        # code is built at again; a turn with no model starts at the engine's 1.0.
        # Where only a build of that code can show it, the build waits for the
        # turn's first one from the code (``measure_scale``).
        scale = (
            1.0
            if project is None or current is None
            else await built_scale(store, project, current)
        )
        measure_scale = (
            None
            if scale is not None or project is None or current is None
            else partial(_measured_scale, bridge, store, project, current)
        )
        if current is not None and current.from_tree:
            # Its script is its parent's and does not hold the node edit that
            # wrote it, so nothing is built from it: an edit of that script, or
            # its parameters changed, would undo the edit. A new model is free.
            scale, measure_scale = None, _refuse_from_tree
        # Stream fresh-generation codegen tokens to the client live as the model
        # writes the build123d code: the agent pushes each delta here, and we map it
        # to a ``codegen_delta`` SSE event onto the same queue the UI events use.
        context = ToolContext(
            pipeline=pipeline,
            current_code=code,
            current_params=params,
            export_scale=scale,
            measure_scale=measure_scale,
            start_size_mm=current_size,
            read_motion=(
                None if current is None else partial(_stored_motion, bridge, store, current.id)
            ),
            stated_mm=said_before,
            export_dir=str(staging),
            images=image_blocks,
            on_reading=_keep_first_reading if image_blocks else None,
            forge=forge_active,
            forge_n=forge_n,
            assembly=asked_spec,
            inherited_assembly=inherited_spec,
            on_codegen=lambda text: emit({"event": "codegen_delta", "text": text}),
            on_critique=_relay_critique,
            nodes=(
                _TurnNodes(
                    bridge,
                    store,
                    project_id,
                    body.message,
                    built_as_assembly=bool(asked_spec is not None or current_is_assembly),
                )
                if settings.agent_node_tools
                else None
            ),
        )
        agent = Agent(provider=provider)
    except BaseException as exc:
        if held_run is not None:
            held_run.close_when_idle()
        turns.discard(turn)
        interrupted = isinstance(exc, asyncio.CancelledError)
        # A fixed line rather than the exception's text: the reply is served to
        # whoever reads the transcript, and the text can carry a path or a
        # provider's detail. The exception itself goes on up, raised again below.
        await to_completion(
            _settle_unfinished(
                store,
                turn,
                [],
                interrupted=interrupted,
                note=INTERRUPTED_NOTE if interrupted else CANNOT_START_NOTE,
            )
        )
        raise

    async def run() -> None:
        produced_blocks: list = []
        # Whether the turn's latest tool result failed: the turn's outcome.
        last_failed = False
        settled = False
        # Set when a cancel reached the turn. A closed page no longer can, so it
        # means the server is going away mid-turn.
        interrupted = False
        # Why the agent ended the turn, as its ``turn_end`` reports it.
        stop_reason: str | None = None
        # The last successful tool result of the turn — its code + metrics seed the
        # auto-distill flywheel once the turn settles ok.
        last_good: dict | None = None
        try:
            # The agent loop is synchronous; drive it in a worker thread and bridge
            # each yielded neutral event onto the asyncio queue.
            # Plan-step narration: track the active plan submitted this
            # turn so each subsequent action checkpoint is stamped with the 1-based
            # step it advanced. ``plan_total`` is 0 until a plan event arrives, in
            # which case ``plan_step`` stays None (unplanned behavior unchanged).
            plan_total = 0
            plan_cursor = 0
            # Keep the version lineage connected: each persisted checkpoint chains
            # onto the previous one, starting from the model the turn began on, so a
            # chat turn refines its predecessor instead of forking a new root.
            chain_parent = parent_version_id
            # Whether the model a non-generating tool, or a regeneration, acts on
            # was built as an assembly: the starting model's answer until the turn
            # replaces it.
            inherits_assembly = current_is_assembly

            def drive() -> None:
                nonlocal produced_blocks, last_failed, last_good, stop_reason
                nonlocal plan_total, plan_cursor, chain_parent, inherits_assembly
                for ev in agent.stream_turn(
                    user_text=body.message,
                    heard_text=heard,
                    context=context,
                    history=history,
                    steer=_steer_registry.source_for(session.id),
                    stop=turn.stop.is_set,
                ):
                    if ev.kind == "plan":
                        plan_total = len(ev.data.get("steps") or [])
                        plan_cursor = 0
                    if ev.kind == "tool_result":
                        # Persist a version for a successful tool, link it + a served
                        # thumbnail URL into the UI event (scheduled on the loop).
                        ok = bool(ev.data.get("ok"))
                        # The latest result, not any of them: an attempt the turn
                        # then repaired is not what it delivered, and it keeps its
                        # own tool result and findings in the message.
                        last_failed = not ok
                        # A generation the agent marked as regenerating the model
                        # the turn was editing counts as that model, as an edit does.
                        regenerates = bool(ev.data.get("regenerates"))
                        plan_step = None
                        if plan_total:
                            plan_cursor = min(plan_cursor + 1, plan_total)
                            plan_step = plan_cursor
                        # A node tool wrote the tree it finished itself, as
                        # this version, and an unfinished tree writes nothing.
                        version_id = (
                            ev.data.get("written_version_id")
                            if ev.data.get("node_tool")
                            else bridge(
                                _persist_tool_version(
                                    store,
                                    project_id,
                                    body.message,
                                    ev.data,
                                    plan_step,
                                    parent_version_id=chain_parent,
                                    staging=staging,
                                    solid_tasks=solid_tasks,
                                    # An assembly when this turn built it as one --
                                    # asked for, with the switch on to give it the
                                    # spec -- or when it derives from a current model
                                    # that is one. A fresh generation starts a new
                                    # model and derives from nothing, unless it
                                    # regenerates the model the turn was editing. The
                                    # inherited half reads the current version's record
                                    # rather than the spec, because the kill-switch being
                                    # off must leave that memory alone rather than erase it.
                                    built_as_assembly=asked_spec is not None
                                    or (
                                        (ev.data.get("tool") != GENERATE_MODEL or regenerates)
                                        and inherits_assembly
                                    ),
                                ),
                                keeps_version=True,
                            )
                        )
                        if version_id is not None:
                            chain_parent = version_id  # next tool chains onto this one
                        # A fresh model replaces the one the turn started on, so a
                        # later edit in this turn derives from it, not from what
                        # the starting model was built as -- once its code is the
                        # one the agent edits, which holds whether or not it built.
                        if (
                            ev.data.get("tool") == GENERATE_MODEL
                            and ev.data.get("code")
                            and not regenerates
                        ):
                            inherits_assembly = False
                        # Blueprint rollback policy (D3): on a failed step
                        # WITHIN a planned (Blueprint) turn, auto-revert current to
                        # the last OK version straight away (reusing D1's last_ok
                        # logic) so a bad step never leaves the project on broken or
                        # partial geometry mid-turn. The failed tool_result is still
                        # fed back to the orchestrator below (the existing error
                        # channel) so it can retry/replan rather than collapsing the
                        # turn — bounding stays with Phase A's escalation + the
                        # tool-iteration cap. This is a thin policy reaction at the
                        # existing tool-call boundary, NOT a 1:1 plan-step executor.
                        # Gated on a plan being active (``plan_total``): ordinary
                        # unplanned turns keep today's behavior (settlement-only
                        # revert) untouched.
                        if not ok and plan_total:
                            bridge(_revert_to_last_ok(store, project_id))
                        # Forge race: the winner was just persisted as the
                        # current version above; record the losing candidates as
                        # non-current rows tied to it (same async-store bridge).
                        forge_race = ev.data.get("forge")
                        if version_id is not None and forge_race:
                            bridge(
                                persist_losers(
                                    store,
                                    project_id,
                                    body.message,
                                    forge_race.get("losers", []),
                                    winner_version_id=version_id,
                                    parent_version_id=parent_version_id,
                                    # A forge race is always a generation, so its
                                    # losers follow the winner's rule above.
                                    built_as_assembly=asked_spec is not None
                                    or (regenerates and inherits_assembly),
                                )
                            )
                        # A build kept with its parts found not to go together
                        # is no example to learn from, and the turn's message
                        # now describes it rather than the build before it.
                        verdict = ev.data.get("assembly")
                        parts_failed = isinstance(verdict, dict) and verdict.get("ok") is False
                        if ok and parts_failed:
                            last_good = None
                        elif ok and ev.data.get("code") and version_id is not None:
                            last_good = {
                                "version_id": version_id,
                                "code": ev.data.get("code"),
                                "metrics": ev.data.get("metrics") or {},
                            }
                        data = {
                            "version_id": version_id,
                            "ok": ok,
                            "metrics": ev.data.get("metrics"),
                            "thumbnail": (
                                f"/versions/{version_id}/artifacts/glb"
                                if version_id is not None
                                else None
                            ),
                            "tool": ev.data.get("tool"),
                            "error": ev.data.get("error"),
                            "assembly_findings": assembly_findings(ev.data.get("assembly")),
                        }
                        emit({"event": "tool_result", **data})
                    elif ev.kind == "turn_end":
                        result = ev.data.get("result")
                        if result is not None:
                            produced_blocks = _with_turn_flags(result.blocks, body)
                        stop_reason = ev.data.get("stop_reason")
                        emit({"event": "turn_end", "stop_reason": stop_reason})
                    else:
                        emit({"event": ev.kind, **ev.data})

            # Dynamic RAG: retrieve known-good KB grounding for this
            # turn's request and hand it to the agent via the context. Retrieval is
            # async (the KB store), but the agent loop runs sync-in-threadpool, so we
            # retrieve HERE at the async layer (same place auto_distill runs) and
            # thread the grounding string down through ToolContext. Best-effort: a
            # retrieval failure must never fail the turn, mirroring the distill hook.
            try:
                # The pipeline's snapshot, not the live singleton: retrieval and
                # generation belong to the same turn, so a save landing between
                # them must not put them under different settings. None at all
                # once a stop has been asked for: the turn ends at its first
                # boundary, and retrieval's embedding call would buy nothing.
                context.grounding = (
                    ""
                    if turn.stop.is_set()
                    else await retrieve_grounding(
                        store, provider, intent=body.message, config=pipeline.config
                    )
                )
            except Exception:  # noqa: BLE001  (best-effort grounding — never fail the turn)
                logger.warning(
                    "RAG grounding retrieval failed for project %s; continuing without grounding",
                    project_id,
                    exc_info=True,
                )
                context.grounding = ""

            def drive_to_its_end() -> None:
                try:
                    drive()
                finally:
                    turn.drive_done.set()
                    # The task gave up waiting and has already gone, so the
                    # staging directory is this thread's to remove.
                    if turn.finished.is_set():
                        held_run.close_when_idle()

            await run_in_threadpool(drive_to_its_end)
            # A stopped turn says so whatever its last build did: the user ended it,
            # and the agent's closing line already says what it leaves behind. The
            # version follows the usual rule, so a stop after a failed build still
            # falls back to the last good one.
            if stop_reason == STOPPED_STOP:
                status, error = "stopped", None
            elif last_failed:
                status, error = "error", "a tool call failed"
            else:
                status, error = "ok", None
            async with turn.writes:
                version_id = await _latest_version_id(last_failed, store, project_id)
                await store.update_message(
                    assistant.id,
                    status=status,
                    blocks=[*produced_blocks, *critique_blocks],
                    version_id=version_id,
                    error=error,
                )
                settled = turn.settled = True
            # Flywheel: a turn that settled ok+asserted auto-distills its
            # known-good result into a KB entry. Best-effort and AFTER the turn has
            # settled, so a distill failure can never affect the user's turn. Only a
            # turn that ran to its end: a stopped one was cut short of the repairs
            # or the review that might have changed its answer.
            if status == "ok" and last_good is not None:
                await auto_distill(
                    store,
                    provider,
                    project_id=project_id,
                    version_id=last_good["version_id"],
                    intent=body.message,
                    code=last_good["code"],
                    ok=True,
                    metrics=last_good["metrics"],
                )
        except Exception as exc:  # noqa: BLE001  (abort / provider failure)
            # The access log records 200 for this POST however the stream ends,
            # and the error event below reaches the browser and nowhere else, so
            # without this a failed turn leaves no trace in the server log at
            # all. Logged before the revert, so a revert that throws in turn
            # cannot take the original cause down with it.
            #
            # Never add exc.request or exc.body to this call. A provider SDK's
            # error keeps the outgoing request on the exception, headers and
            # all, so the API key is one attribute access away; the message and
            # the traceback carry neither.
            logger.exception("chat turn failed for project %s", project_id)
            # Logged whole above; a person is told it without the server's paths.
            said = told(str(exc))
            # Auto-revert policy: an aborted/failed turn must never leave
            # current pointing at a failed/partial version — guarantee last OK.
            # Under the write lock, since a write whose wait timed out in the
            # thread may still be running.
            async with turn.writes:
                fallback_id = await _revert_to_last_ok(store, project_id)
                await store.update_message(
                    assistant.id,
                    status="error",
                    error=said,
                    blocks=[*produced_blocks, *critique_blocks],
                    version_id=fallback_id,
                )
                settled = turn.settled = True
            emit({"event": "error", "detail": said})
        except BaseException:
            interrupted = True
            raise
        finally:
            try:
                # A cancel landing while a failure is being recorded above is raised
                # from inside that handler, where the clause for it never sees it.
                current = asyncio.current_task()
                interrupted = interrupted or (current is not None and current.cancelling() > 0)
                if not settled:
                    # Shielded, so the cancel that brought the turn here cannot
                    # also stop the write that records how it ended.
                    await to_completion(
                        _settle_unfinished(
                            store,
                            turn,
                            [*produced_blocks, *critique_blocks],
                            interrupted=interrupted,
                            note=INTERRUPTED_NOTE if interrupted else "This turn was aborted.",
                        )
                    )
                # Keep the reading beside the picture it describes. In ``finally``
                # because a turn that aborted after codegen still read the reference,
                # and best-effort because a cache that could fail a turn would be a
                # worse trade than no cache at all.
                if readings:
                    try:
                        await store.update_message(
                            user_message.id,
                            blocks=[
                                b.model_copy(update={"reading": readings[0]})
                                if b.kind == "image"
                                else b
                                for b in user_blocks
                            ],
                        )
                    except Exception:  # noqa: BLE001  (the cache is never worth a turn)
                        logger.warning(
                            "could not store the reference reading for project %s",
                            project_id,
                            exc_info=True,
                        )
            finally:
                # Never behind an await: a second cancel must not skip these.
                turn.finished.set()
                if turn.drive_done.is_set():
                    held_run.close_when_idle()
                else:
                    # The thread outlives the task. Its reply is settled, so it
                    # should start nothing more: no model call, no build.
                    turn.stop.set()
                loop.call_soon_threadsafe(queue.put_nowait, None)  # sentinel

    turns.launch(turn, run())

    async def events():
        # Reads what the turn sends and nothing more. It never waits on the turn,
        # because a client that goes away cancels this generator, and a cancel
        # passed on through an await of the turn's task would end the turn with it.
        while True:
            event = await queue.get()
            if event is None:
                break
            yield {"data": json.dumps(event)}

    return EventSourceResponse(events(), headers=SSE_HEADERS)


@router.post("/projects/{project_id}/chat/steer", status_code=202)
async def steer(project_id: int, body: SteerRequest, store: ScopedStore = Depends(get_store)):
    """Queue a steer message for the project's in-flight `/chat` turn.

    The message is enqueued into the session's steer queue; the running agent loop
    drains it at its next iteration boundary, injecting it so the next model call
    sees it (and persisting it in order on the assistant turn). Idempotent w.r.t.
    whether a turn is active: if none is running, the message simply waits for the
    next turn's first boundary. Hard caps are unaffected — the loop checks them
    independently of steering.
    """
    if not await store.get_project(project_id):
        raise HTTPException(status_code=404, detail="project not found")
    session = await store.get_or_create_session(project_id)
    _steer_registry.enqueue(session.id, body.message)
    return {"queued": True}


@router.post("/projects/{project_id}/chat/stop", status_code=202)
async def stop(
    project_id: int,
    body: StopRequest,
    request: Request,
    store: ScopedStore = Depends(get_store),
):
    """Ask the project's running chat turn to stop at its next boundary.

    Answers at once. The turn ends on its own at its next boundary, keeping what it
    built, and settles ``stopped``; what is already running — a model call, a build
    — finishes first, and a turn that ends without reaching another boundary settles
    as it would have. ``stopping`` is false when no turn was left to stop — none
    running, or the one running has already settled — so asking twice is harmless,
    and a stop never carries over to the next turn.
    """
    if not await store.get_project(project_id):
        raise HTTPException(status_code=404, detail="project not found")
    session = await store.get_or_create_session(project_id)
    turns: TurnRegistry = request.app.state.turns
    return {"stopping": turns.request_stop(session.id)}


async def _last_ok_version_id(store: ScopedStore, project_id: int) -> int | None:
    """The id of the project's last OK (current-eligible) version, or ``None``.

    Pillar 4 safety net: the explicit "last good model" the project
    should fall back to when a turn fails or aborts.
    """
    version = await store.last_ok_version(project_id)
    return version.id if version else None


async def _revert_to_last_ok(store: ScopedStore, project_id: int) -> int | None:
    """Auto-revert policy: guarantee the project's current is its last OK version.

    Formalizes the previously-implicit "current = last good" behavior.
    Both the failed-turn settlement and the abort/except path call this so a failed
    or partial version can never be left as the project's current. Returns the
    resulting current version id (the last OK one, or ``None`` if none exists).
    """
    target = await _last_ok_version_id(store, project_id)
    if target is not None:
        await store.set_current_version(project_id, target)
    return target


async def _unless_settled[T](
    turn: RunningTurn, work: Coroutine[Any, Any, T], *, keeps_version: bool = False
) -> T | None:
    """Run a write the turn's thread handed over, unless the turn's reply has settled.

    Under the turn's write lock, which a settle holds as well: a write already
    running when a settle starts finishes first, and one arriving after it finds
    the reply settled and is dropped. With ``keeps_version`` the write's result is
    the id of a version it saved, recorded on the turn before the lock is let go.
    """
    async with turn.writes:
        if turn.settled:
            work.close()
            return None
        result = await work
        if keeps_version and result is not None:
            turn.kept_version_id = result
        return result


async def _settle_unfinished(
    store: ScopedStore,
    turn: RunningTurn,
    blocks: list[ContentBlock],
    *,
    interrupted: bool,
    note: str,
) -> None:
    """Settle a reply its turn ended without settling, with a note saying why.

    A turn the server's going away interrupted is ``interrupted``; anything else that
    ended one before it settled is an ``error``. The note is a text block, because a
    reply with nothing in it shows as nothing at all. The reply links the last
    version the turn kept, if it kept one, and the project's current version is
    left where it is: a turn makes only a build that succeeded current, so there is
    no failed one to undo, and moving it could only undo a version its user chose.
    Under the turn's write lock, so a build the thread was still keeping is counted
    and none is kept after it.
    """
    async with turn.writes:
        await store.update_message(
            turn.assistant_id,
            status="interrupted" if interrupted else "error",
            error=note,
            blocks=[*blocks, ContentBlock.of_text(note)],
            version_id=turn.kept_version_id,
        )
        turn.settled = True


async def _latest_version_id(last_failed: bool, store: ScopedStore, project_id: int) -> int | None:
    """Resolve the version the assistant turn settles on.

    On success the turn keeps its new version (the project's current). On a turn
    that ended on a failure the auto-revert policy guarantees current points at the
    last OK version, and the assistant turn is linked to that fallback."""
    if last_failed:
        return await _revert_to_last_ok(store, project_id)
    project = await store.get_project(project_id)
    return project.current_version_id if project else None
