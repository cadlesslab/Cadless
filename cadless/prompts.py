"""Prompt assembly + code extraction.

Turns a natural-language intent into an LLM request (system prompt + few-shot
+ the request) routed through the provider seam's ``stream_turn``, and extracts
the build123d code from the model's reply. Also builds the *repair* message
used by the pipeline's repair loop.
"""

from __future__ import annotations

import ast
import math
import re
from collections.abc import Callable, Sequence
from difflib import SequenceMatcher
from typing import TYPE_CHECKING

from cadless.api_subset import RESULT_VARIABLE
from cadless.api_subset_doc import RESULT_SHAPE
from cadless.config import settings
from cadless.few_shot import render_few_shot
from cadless.joint_sizes import (
    REACH_MOST_MM,
    RUN_LEAST,
    pieces_along,
    stated_band_mm,
    stated_spot_mm,
)
from cadless.llm.provider import ChatProvider, ImagesUnsupported
from cadless.llm.registry import build_provider
from cadless.llm.types import (
    ContentBlock,
    Message,
    StopReason,
    StreamEvent,
    TurnParams,
)
from cadless.params import extract_params
from cadless.print_fit import SLICER_REACH_MM, mm, mm_within, reach, room
from cadless.printer_profile import AssemblySpec, fmt, requested_phrase
from cadless.script_patch import (
    BLOCK_END,
    BLOCK_START,
    DIVIDER,
    MARKER_RUN,
    PatchError,
    apply_blocks,
    looks_like_blocks,
    parse_blocks,
)
from cadless.server_paths import told
from cadless.system_prompt import SYSTEM_PROMPT

if TYPE_CHECKING:
    from cadless.worker import RepairContext

_FENCE = re.compile(r"```(?:python)?\s*\n?(.*?)```", re.DOTALL)
# An opening fence on a line of its own: what a reply cut off mid-script leaves
# behind. Anchored to the line start so a fence inside a script's own text is
# not taken for one.
_OPEN_FENCE = re.compile(r"(?m)^```(?:python)?[ \t]*\n")


def extract_code(text: str) -> str:
    """Pull the Python out of a model reply.

    Prefers the first fenced ```python block. Without a closing fence, takes
    everything after the opening one -- a reply the provider cut off still opened
    with a fence, and keeping it made the cut read as a syntax error on line 1.
    Otherwise falls back to the whole reply with a leading 'Response:' label
    stripped.
    """
    match = _FENCE.search(text)
    if match:
        code = match.group(1)
    else:
        opened = _OPEN_FENCE.search(text)
        code = text[opened.end() :] if opened else text
    code = re.sub(r"^\s*Response:\s*", "", code)
    return code.strip() + "\n"


class CutOffScript(str):
    """A script the provider stopped writing at its output-token limit.

    A ``str`` so it flows through every path that carries code -- the attempt
    record, the repair prompt, the transcript -- without a signature change, and
    whatever judges a script before running it can ask what it is. A cut script
    usually fails to parse, but a syntax error is the symptom, and asking the
    model to fix the syntax asks it to write the same script again.

    ``limit`` is the cap this call asked for, or ``None`` where it left the cap
    to the provider's default, which this module cannot see.

    ``edit`` says the reply was an edit or a repair of a script it was shown
    rather than a script written from nothing. The advice differs: a fresh
    script can be made shorter, but an edit that drops what it was not asked to
    change has lost the user's model, so a cut edit is asked for the whole
    script again, under up to twice the cap this one stopped at. A cut at
    ``edit_max_tokens`` has no larger cap left to ask for, and asking for the
    same again would be cut at the same place, so it is asked to write the
    whole script more compactly instead.

    ``fixing`` is the fault a repair was asked to fix, where this reply was a
    repair cut while writing blocks. The script it carries is the one that
    repair was shown, which still has that fault, and the next repair is told
    only why this reply failed, so the reason names it too.
    """

    limit: int | None
    edit: bool
    fixing: str

    def __new__(
        cls, code: str, *, limit: int | None, edit: bool = False, fixing: str = ""
    ) -> CutOffScript:
        self = super().__new__(cls, code)
        self.limit = limit
        self.edit = edit
        self.fixing = fixing
        return self

    def __getnewargs_ex__(self) -> tuple[tuple[str], dict[str, int | None]]:
        # ``__new__`` requires ``limit``; ``edit`` and ``fixing`` have defaults
        # and come back with the instance's ``__dict__``, as copy and pickle
        # restore it.
        return (str(self),), {"limit": self.limit}

    @property
    def reason(self) -> str:
        """Why the script cannot be run, worded for the repair prompt."""
        where = f"the {self.limit}-token output limit" if self.limit else "its output-token limit"
        cut = f"the reply was cut off at {where} before the script ended; "
        if not self.edit:
            return cut + (
                "write a shorter script, with fewer helper functions and comments and no "
                "detail the request does not need"
            )
        if self.limit is not None and self.limit >= settings.edit_max_tokens:
            again = cut + (
                "that is the most an edit may ask for, so write the whole script again more "
                "compactly, with fewer helper functions and comments, keeping every part the "
                "request did not ask to change"
            )
        else:
            again = cut + (
                "write the whole script again, keeping every part the request did not ask to change"
            )
        if self.fixing:
            again += f"; the script still has the fault the reply was fixing: {self.fixing}"
        return again


class PatchFailed(str):
    """An edit whose search-and-replace blocks did not apply to the script shown.

    It *is* the script the blocks were written against, unchanged, so whatever
    carries code -- the attempt record, the next repair's prompt, a transcript --
    holds a whole script and never the reply's patch text. The pipeline fails it
    on ``reason`` before it can run, so it never becomes the current version.

    ``fixing`` is the fault a repair was asked to fix, where this reply was a
    repair whose blocks failed; the script still has it.
    """

    reason: str
    fixing: str

    def __new__(cls, script: str, *, reason: str, fixing: str = "") -> PatchFailed:
        self = super().__new__(cls, script)
        self.reason = reason
        self.fixing = fixing
        return self

    def __getnewargs_ex__(self) -> tuple[tuple[str], dict[str, str]]:
        # ``__new__`` requires ``reason``; ``fixing`` has a default and comes back
        # with the instance's ``__dict__``, as copy and pickle restore it.
        return (str(self),), {"reason": self.reason}


#: Asked for only on a turn that carries a picture, so a text-only codegen prompt
#: is byte-for-byte what it always was.
#:
#: The marker is a line-leading label rather than a fence, because ``extract_code``
#: takes the first ```python block and a second fence would be a coin toss. The
#: reading is what a later turn is given in place of the pixels, which is why it
#: asks for proportions rather than adjectives.
REFERENCE_IMAGE_INSTRUCTION = (
    "The user attached a reference image. Build the shape it shows, applying any "
    "change they asked for in words.\n"
    "Before the code, write one paragraph beginning `REFERENCE:` describing what "
    "the picture shows — the shape, its main features, and their rough proportions "
    "— in enough detail that a later request could be answered from that paragraph "
    "alone, without the picture. Then write the code as usual."
)

# Ends at a blank line, at a fence, at a search-and-replace block, or at the end
# of the reply, and each of them matters. A block, like the reading, sits outside
# any fence, so nothing else would end the reading before it.
# The fence terminator is not defensive: every few-shot exemplar is rendered as
# "Response:" then a fence on the next line with no blank line between them, so the
# model is conditioned into exactly the shape that would otherwise make the reading
# swallow the whole script. It would fail silently when it did — the code still
# extracts and the build still succeeds — and the flattened program would land in
# the stored reading, in every later turn's replay, in the synopsis, and in the
# alt text of the picture.
_READING = re.compile(
    r"^REFERENCE:[ \t]*(.*?)(?:\n[ \t]*\n|\n[ \t]*```|\n[ \t]*" + MARKER_RUN + r"|\Z)",
    re.MULTILINE | re.DOTALL,
)


def extract_reading(text: str) -> str | None:
    """Pull the model's written reading of the reference image out of a reply.

    Returns ``None`` when the reply carries none — a model that ignored the
    instruction still produced code, and losing the cache is not a reason to fail
    the build.
    """
    match = _READING.search(text)
    if not match:
        return None
    reading = " ".join(match.group(1).split())
    return reading or None


def extract_code_and_params(text: str) -> tuple[str, dict]:
    """Extract the build123d code and its declared ``params`` dict from a reply.

    Convenience wrapper over :func:`extract_code` + :func:`extract_params`.
    """
    code = extract_code(text)
    return code, extract_params(code)


def build_user_message(intent: str, grounding: str | None = None) -> str:
    """Few-shot examples followed by the user's request.

    ``grounding`` is the optional dynamic-RAG block: known-good KB
    examples retrieved for this request and framed as suggestions to adapt. It is
    purely additive — when empty or ``None`` the returned message is byte-for-byte
    the legacy no-retrieval prompt. When present it is inserted between the few-shot
    examples and the request so the model sees it as extra grounding.
    """
    base = f"{render_few_shot()}\n\nRequest: {intent}\nResponse:"
    if not grounding:
        return base
    return f"{render_few_shot()}\n\n{grounding}\n\nRequest: {intent}\nResponse:"


def build_refinement_message(
    intent: str,
    prior_code: str,
    assembly: AssemblySpec | None = None,
    *,
    patches: bool = False,
) -> str:
    """Message that asks the model to edit an existing script to satisfy a change.

    ``intent`` is the change request (the delta), e.g. "make the hole 8 mm".

    The instructions enforce a *surgical*, geometry-preserving edit: a
    small request must produce a small diff, not a from-scratch rewrite. The model
    is told to keep every other line of the existing script byte-for-byte identical
    and to change only what the request strictly requires — the earlier "smallest
    change" phrasing let the model replace a detailed multi-storey house with an
    over-simplified one on a small position tweak.

    ``assembly`` decides what the closing line asks ``result`` to be, exactly as it
    does in :func:`build_repair_message`. An edit to an assembly is closed by a
    line that keeps its joints and their clearance; any other edit by
    ``RESULT_SHAPE``, which leaves the split to the model.

    ``patches`` asks for the change as search-and-replace blocks, or the whole
    script where most of it changes; without it the message is the one this
    builder always sent.
    """
    keeps = (
        f"still assign the model to `result`: {RESULT_SHAPE}"
        if assembly is None
        else (
            "still assign the whole assembly to `result` as a Compound of separate "
            "solids, with its interlocking joints and their clearance intact"
        )
    )
    return (
        f"Here is an existing build123d script. It is the source of truth — treat it "
        f"as code you must EDIT in place, not redesign:\n\n"
        f"```python\n{prior_code.strip()}\n```\n\n"
        f"Apply ONLY this change request:\n{intent}\n\n"
        f"Make a MINIMAL, surgical edit:\n"
        f"- Change only the lines strictly necessary to satisfy the request.\n"
        f"- Keep ALL other geometry, structure, parameters, and values exactly as "
        f"they are — copy every unrelated line through byte-for-byte unchanged.\n"
        f"- Do NOT rewrite the script from scratch, do NOT simplify, summarise, or "
        f"drop existing parts/features, and do NOT reduce the level of detail. "
        f"Preserve the existing complexity.\n"
        f"- For a pure dimensional change, prefer editing the value in the existing "
        f"`params` block and keep that block in sync with the geometry.\n\n"
        + (
            _patch_instruction(f"The edited script must {keeps}.", "change")
            if patches
            else (
                f"Return the FULL updated script (code only) — the original with just "
                f"your targeted edit applied — and {keeps}. The "
                f"output should differ from the input by a small diff."
            )
        )
    )


def _patch_instruction(keeps: str, what: str) -> str:
    """The closing instruction that asks for search-and-replace blocks.

    The whole script stays an accepted answer, because a change that rewrites
    most of a script is shorter written out than quoted line by line. A reply
    cannot take a block back, so the instruction asks for the change to be
    settled before any block is written; a model that reconsiders anyway is
    still applied in order (see :mod:`cadless.script_patch`).
    """
    return (
        f"Return ONLY the lines your {what} touches, as one or more blocks in exactly "
        f"this form:\n\n"
        f"{BLOCK_START}\n"
        f"<lines copied from the script above, exactly, indentation included>\n"
        f"{DIVIDER}\n"
        f"<the lines that replace them>\n"
        f"{BLOCK_END}\n\n"
        f"Blocks are applied in the order written, each to the script as the blocks "
        f"before it left it, and each SEARCH part must match that script exactly "
        f"once, so include enough surrounding lines to make it unique. Settle the "
        f"whole {what} before "
        f"you write the first block: every block in your reply is applied, so never "
        f"write one you would revise later. {keeps} If the {what} touches most of "
        f"the script, return the FULL updated script in a ```python fence instead."
    )


def refine_diff_ratio(before: str, after: str) -> float:
    """Fraction of code that changed between ``before`` and ``after`` (0.0–1.0).

    The edit-similarity metric the refine guardrail/eval keys on: a
    surgical edit (a tweaked line or two) scores near 0, while a from-scratch
    rewrite or over-simplification (the 9244 -> 802 char collapse the bug
    describes) scores near 1. Computed as ``1 - SequenceMatcher.ratio`` over the
    two sources, so it is a normalized, length-aware measure of how much of the
    script the edit churned. Pure and deterministic — trivially unit-testable and
    safe to assert on in evals.
    """
    if before == after:
        return 0.0
    return 1.0 - SequenceMatcher(None, before, after).ratio()


def build_repair_message(
    intent: str,
    previous_code: str,
    error: str,
    context: RepairContext | None = None,
    assembly: AssemblySpec | None = None,
    *,
    patches: bool = False,
) -> str:
    """Message that asks the model to fix code that failed to validate/execute.

    When a structured :class:`~cadless.worker.RepairContext` is supplied
    (execution failures), the prompt is line-anchored: it names the
    exception type, the offending source line, and the full traceback so the
    model can target deep OCCT failures precisely. Otherwise it falls back to the
    flat ``error`` string (e.g. validation/critique failures).

    ``assembly`` decides what the closing line asks ``result`` to be. On an
    assembly turn it keeps the joints and their clearance, because a repair round
    is where a looser instruction lands hardest: the request it is repairing is
    the one hardest to get right in the first place.

    It settles the closing line and nothing else: the requirements themselves are
    framed around this message by the caller, the way every prompt in this module
    is framed. Applying them here as well would give the one builder that takes a
    spec two jobs the others do not have, and a caller that then framed it like
    its siblings -- the obvious change to make -- would send the rules twice.

    ``patches`` asks for the fix as search-and-replace blocks, as it does in
    :func:`build_refinement_message`.
    """
    failure = _format_failure(error, context)
    keeps = (
        f"assigns the model to `result`: {RESULT_SHAPE}"
        if assembly is None
        else (
            "assigns the whole assembly to `result` as a Compound of separate "
            "solids, with its interlocking joints and their clearance intact"
        )
    )
    message = (
        f"The following build123d script was generated for this request:\n"
        f"Request: {intent}\n\n"
        f"```python\n{previous_code.strip()}\n```\n\n"
        f"It failed with this error:\n{failure}\n\n"
        + (
            _patch_instruction(f"The fixed script must still {keeps}.", "fix")
            if patches
            else (
                f"Return a corrected full script (code only) that fixes the error and "
                f"still {keeps}."
            )
        )
    )
    return message


def _format_failure(error: str, context: RepairContext | None) -> str:
    """Render the failure block, preferring structured context when present."""
    if context is None:
        return error
    parts = [f"{context.error_type}: {told(context.message)}".rstrip(": ")]
    if context.offending_line:
        parts.append(f"Offending line: {context.offending_line}")
    if context.last_traceback:
        # Where the engine is installed is the server's, and what the model is
        # shown it can write into what a person reads, so the message above is
        # cut too. A script's own frames name no directory, so what a repair is
        # made from is all still here.
        parts.append(f"Traceback:\n{told(context.last_traceback.strip(), end=True)}")
    return "\n".join(parts)


def _with_reference_instruction(user: str, images: Sequence[ContentBlock]) -> str:
    """Prefix the reading instruction, but only when there is a picture to read.

    A turn with no attachment gets the message exactly as the builders produced
    it, which is what keeps the codegen contract unchanged for every existing
    caller — the eval harness and distillation included.
    """
    if not images:
        return user
    return f"{REFERENCE_IMAGE_INSTRUCTION}\n\n{user}"


def _fits(spec: AssemblySpec) -> str:
    """The build volume as every rule states it.

    One source because two builders interpolate it: rewording it in one and not the
    other would leave a fresh build and an edit describing different printers, and
    neither string would look wrong on its own.
    """
    volume = spec.volume
    return f"{fmt(volume.width)} x {fmt(volume.depth)} x {fmt(volume.height)} mm"


def _room(spec: AssemblySpec) -> str:
    """What a part can take of the build volume, as every rule states it.

    The size the fit is held to: the bed less room for the skirt the slicer draws
    round a part, and no taller than lets its last layer end within the build
    height. Each side is cut down rather than rounded, so a part built to it fits.
    Stated beside :func:`_fits` rather than in its place, so the printer is still
    named by its own size. Where the room reaches past
    :data:`~cadless.print_fit.SLICER_REACH_MM`, that reach is stated with it.
    """
    space = room(spec.volume)
    taken = f"{mm_within(space.width)} x {mm_within(space.depth)} x {mm_within(space.height)} mm"
    if reach(space.width, space.depth) <= SLICER_REACH_MM:
        return taken
    # Only a bed near the largest has a room past the reach, and told the room
    # alone a part is built to it and refused by the check.
    return f"{taken}, its corners no more than {mm(SLICER_REACH_MM)} mm from its middle,"


def _requested(spec: AssemblySpec) -> str:
    """The overall size the request gave, as both rules state it, or ``""``.

    One or two sides are named as sides, with the rest left to the design by
    :data:`_OPEN_SIDES`: read as a whole size, one length left the model to
    invent the others, and the build was then held to what it had invented.
    """
    return requested_phrase(spec.requested_mm) if spec.requested_mm else ""


#: What both rules add where the request left sides open.
_OPEN_SIDES = "; the sides it leaves open are the design's own"


def _open(spec: AssemblySpec) -> str:
    """:data:`_OPEN_SIDES` where the request gave fewer than three sides, else ``""``."""
    return _OPEN_SIDES if spec.requested_mm and len(spec.requested_mm) < 3 else ""


def _assembly_rules(spec: AssemblySpec) -> str:
    """What an assembly turn asks for, written against the printer it is for.

    The measurements are interpolated rather than described because the model has
    to size parts against numbers: "make it fit your printer" is not something a
    generator can act on. The per-axis rule and its worked example are there for
    the same reason: "fits" alone was answered with a cut along one axis, the
    other two left whole, and a smaller model once that was refused.

    The seam lines hand the joint to ``split_and_join``, which every script is
    given, because writing it by hand kept failing the same ways however the
    brief described it: a joint buried in a pocket closed at both ends, or swept
    across the axis a snap fit holding the same part lifts along, so the parts
    could not be put together in any order; a tab over a hole the part already
    had; a feature left straddling the seam as a loose sliver; an extrude read as
    centred. What the model still decides is what only it can: where each seam
    falls and the axis each part goes in along. The rod line stays because a rod
    shortened instead of cut was the other way a split missed the bed. The joint's
    reach and the solid material it needs are stated, in the sizes the helper
    builds to, because a split counted by the ratio alone left the half carrying
    the joint over the bed, and a shell cut through walls thinner than any joint
    left the helper no place to put one. The request
    for a short script is there because a split rewrite is the longest reply a
    round writes, and one cut off at the output limit fails whole.

    This is the whole brief -- the constraints AND the design decisions -- so it
    belongs to a round entitled to decide the split: a fresh generation and every
    repair beneath one, plus any repair the assembly check forced and every repair
    after it, which is repairing that redesign. An edit is not entitled to, nor is
    a repair beneath an edit before the check has forced one, and both take
    :func:`_assembly_edit_rules` instead.
    """
    fits = _fits(spec)
    taken = _room(spec)
    space = room(spec.volume)
    size = _requested(spec)
    band = stated_band_mm(spec.clearance_mm)
    spot = stated_spot_mm(spec.clearance_mm)
    # The worked example's panel, counted against the room as the size refusal
    # counts it, so the two never tell the model different numbers for one part.
    panel_wide = round(max(space.width, space.depth) * 1.25, 1)
    panel_tall = round(space.height * 2.5, 1)
    across = pieces_along(panel_wide, max(space.width, space.depth))
    up = pieces_along(panel_tall, space.height)
    return (
        f"This part is for a 3D printer whose build volume is {fits}, and it is "
        "too large to print in one piece. Build it as an ASSEMBLY of separate "
        "solids:\n"
        f"  * Split it into the FEWEST parts such that each one fits within {taken} "
        "on its own -- the room a part has on this printer: its build volume less "
        "space for the skirt the slicer draws round a part, and no taller than lets "
        "its last layer end within the build height. Every part counts, the thin "
        "ones too: a rod or a rail longer than the room is cut as well, never "
        "shortened.\n"
        "  * A part fits only when its width, depth and height each fit the room at "
        "once; turning it a quarter on the bed swaps width and depth but never "
        "helps its height. Along every axis the model is longer than the room, cut "
        "it into enough pieces that each fits with its joint: the half behind a "
        "seam's plane carries split_and_join's tabs or pegs, which stand up to "
        f"{fmt(REACH_MOST_MM)} mm past the cut, so n pieces along an axis span at most "
        f"n times the room less {fmt(REACH_MOST_MM)} mm for every seam between them, "
        f"and a seam between two halves goes {fmt(REACH_MOST_MM / 2)} mm off-centre, "
        "toward the half behind it, so both come out the same length. On this "
        f"printer a panel {fmt(panel_wide)} mm wide and {fmt(panel_tall)} mm tall is "
        f"cut into {across} along its width and {up} along its height, however thin "
        "it is.\n"
        "  * Keep every dimension the request gives"
        + (
            (
                f": it asks for the whole to measure {size}, so the assembled parts must "
                f"measure exactly that{_open(spec)}"
                if _open(spec)
                else f": it asks for {size} overall, so the assembled parts must measure "
                "exactly that"
            )
            if size
            else ""
        )
        + ". Never shrink the model to fit the bed; the split is what makes it fit.\n"
        "  * Put each seam where a cut does least harm: at a natural boundary, not "
        "through a feature and not across a face meant to be seen, on a plane where "
        "each side stays one piece.\n"
        "  * Make every seam with split_and_join(part, plane, insert_along, "
        f"clearance={fmt(spec.clearance_mm)}), which every script is given: call it "
        "without importing anything. Hand it one solid: overlap the pieces a part is "
        "built from so they fuse into one, since pieces that stand apart stay separate "
        "solids and it refuses them. It cuts the part at the plane -- for example "
        "Plane(origin=(x, 0, 0), z_dir=(1, 0, 0)) cuts at that x -- and returns "
        "(behind, ahead), the halves behind and ahead of the plane's normal, joined "
        "by dovetails swept along insert_along when that axis lies in the plane, or "
        "by pegs when it runs along the plane's normal, sized to the cut face and "
        "cut with this printer's clearance. Never write a seam's dovetail, tab or "
        "socket yourself. A seam made any other way -- a plain cut, a flat butt face, "
        "a joint written by hand -- is not acceptable.\n"
        "  * insert_along is the axis the whole part goes into the assembly along -- "
        "the same axis as every other fit that holds that part -- and the two halves "
        "come together along it as well. For a panel, a plate, a shell or a chassis "
        "cut across its width or depth, that axis lies in the cut plane, so the halves "
        "slide together on dovetails: Axis.Z for a part that sits or snaps down onto "
        "another. It is the plane's normal only when that is how the part goes in: a "
        "rod, an axle or a bar cut across its length, or a part cut through its height "
        "that sits down onto the piece below, joined by pegs. Cut a half still larger "
        "than the room again the same way.\n"
        "  * split_and_join needs solid material where it cuts: for a dovetail, a band "
        f"of the cut face at least {fmt(band)} mm wide that a line along insert_along "
        f"crosses in one unbroken run of at least {fmt(RUN_LEAST)} mm; for a peg, a "
        f"solid spot at least {fmt(spot)} mm across. A hollow part -- a shell, a body, a "
        f"hull -- gives a dovetail that band in a wall at least {fmt(band)} mm thick "
        "running along insert_along where the seam crosses it, or, open on one side, in "
        "the top or floor opposite the opening where a line along insert_along crosses "
        f"it through its thickness and nothing else, at least {fmt(RUN_LEAST)} mm thick "
        "and whole across the seam; closed on every side, it gives it in its walls "
        "only.\n"
        "  * If split_and_join refuses with a JoineryError, its message says what to "
        "change: move the "
        "plane to where each side stays one piece and the cut face is thicker, or "
        "insert along another axis.\n"
        f"  * Any other fit between separate parts keeps {fmt(spec.clearance_mm)} mm "
        "of clearance on every mating face -- a joint that is exact in CAD does not "
        "go together in plastic.\n"
        "  * Keep the script short enough to finish: no decorative comment lines, "
        "no docstrings. A reply that runs past the output limit is cut off and "
        "fails.\n"
        f"  * Assign the whole assembly to `{RESULT_VARIABLE}` as a Compound of the "
        "separate solids. Do NOT fuse the parts into one connected solid."
    )


def _assembly_edit_rules(spec: AssemblySpec) -> str:
    """The constraints a round that may not decide the split must respect, without
    the brief for choosing one.

    An edit acts on a model whose split already exists, so asking it again for the
    fewest parts and where the seams go argues with the same message's "EDIT in
    place, not redesign" and invites the rewrite that message exists to prevent.
    A repair beneath an edit takes these rules for the same reason -- it is that
    edit one round on, fixing what the edit produced. A repair forced by the
    assembly check does not, because there the split is what failed, and nor does
    any repair after it, which is fixing that redesign. What any such
    round must still respect is the arithmetic it cannot infer: the room each solid
    has to fit, along every axis at once, and the gap a joint needs to go together
    in plastic -- and that the room is met by cutting, never by shrinking, which a
    round asked only to fix a part would otherwise reach for. A request that
    itself resizes the model is the one exception, and it is named.

    The Compound requirement is deliberately absent. Both builders these rules are
    wrapped around -- :func:`build_refinement_message` and
    :func:`build_repair_message` -- already close an assembly turn by asking for
    it, so restating it here would be the same instruction arriving twice.

    Two things this must not do. It must not assert that the script in front of the
    model already is an assembly: a spec does not prove the current script is one,
    because asking on the turn is enough to produce it, so "ask for an assembly,
    then edit a single-solid model" reaches here and would be told something false
    about its own input. And having
    left the seam question open, it cannot then leave a seam the request *does* ask
    for unspecified -- nothing downstream measures joint shape, so a butt-jointed
    new seam would pass every check there is; it is sent to ``split_and_join``,
    the same as a seam the full brief asks for.
    """
    fits = _fits(spec)
    taken = _room(spec)
    size = _requested(spec)
    return (
        f"This turn is for a 3D printer whose build volume is {fits}. Every separate "
        f"solid in the result must fit within {taken} on its own -- the room a part "
        "has on this printer: its build volume less space for the skirt the slicer "
        "draws round a part, and no taller than lets its last layer end within the build "
        "height -- along all three axes "
        "at once, and any fit between separate parts other than a seam split_and_join "
        f"made must keep {fmt(spec.clearance_mm)} mm of clearance -- a joint that is "
        "exact in CAD does not go together in plastic. "
        "Keep the model's size: never shrink it to fit the bed, and change its size "
        "only where the change request asks. "
        + (
            f"The request gives the model's overall size as {size}, so the assembled "
            f"parts must measure exactly that{_open(spec)}. "
            if size
            else ""
        )
        + "Do not add, remove or move a seam "
        "unless the change request asks for it; where it does, make that seam with "
        "split_and_join(part, plane, insert_along, "
        f"clearance={fmt(spec.clearance_mm)}) -- given to every script, called "
        "without importing anything -- insert_along being the axis the whole part goes "
        "into the assembly along, the same as every other fit that holds that part "
        "(the plane's normal only when that is how the part goes in, as for a rod cut "
        "across its length), handing it one solid, the part's pieces overlapping so "
        "they fuse, and never write the seam's dovetail, tab or socket yourself; the "
        "half behind its plane carries the tabs or pegs, which stand up to "
        f"{fmt(REACH_MOST_MM)} mm past the cut, and must fit the room with them."
    )


def _with_assembly_instruction(user: str, spec: AssemblySpec | None) -> str:
    """Prefix the assembly requirements, but only when this turn asked for them.

    Shaped exactly like :func:`_with_reference_instruction` above and for the same
    reason: a turn that did not ask gets the message the builders produced, byte
    for byte, so every existing caller keeps the prompt it has always sent
    without having to know this exists.
    """
    if spec is None:
        return user
    return f"{_assembly_rules(spec)}\n\n{user}"


def _with_assembly_edit_instruction(user: str, spec: AssemblySpec | None) -> str:
    """Prefix the edit-path constraints. Shaped exactly like its sibling above.

    A second named wrapper rather than a flag on the first: the caller already
    knows whether it is generating or editing, so naming the wrapper keeps that
    decision where it is made, while a flag would carry the question to every call
    site and read as configuration rather than as which round this is.
    """
    if spec is None:
        return user
    return f"{_assembly_edit_rules(spec)}\n\n{user}"


def _emit_reading(
    text: str, images: Sequence[ContentBlock], on_reading: Callable[[str], None] | None
) -> None:
    """Hand the model's reading to ``on_reading``, if it wrote one and anyone asked.

    Silent on every other path. A missing reading is not an error: the code is the
    deliverable and the reading is what saves a later turn from paying for the
    pixels again.
    """
    if not images or on_reading is None:
        return
    reading = extract_reading(text)
    if reading:
        on_reading(reading)


class CodeGenerator:
    """Generates build123d code from intent (and repairs it) via the LLM seam.

    Routes every call through a :class:`~cadless.llm.provider.ChatProvider`'s
    ``stream_turn`` -- the wire-format layer the conversational agent uses --
    rather than the single-shot ``complete()``, because only the stream says why
    the reply stopped: a script cut off at the output-token limit comes back as a
    :class:`CutOffScript` instead of as something to validate. ``provider``
    defaults to the configured provider (``CADLESS_LLM_PROVIDER``); ``model`` is a
    slug (defaults to the codegen model ``settings.bedrock_model_slug``) that the
    adapter resolves to a runtime ID.
    """

    def __init__(self, provider: ChatProvider | None = None, model: str | None = None):
        self._provider = provider or build_provider()
        self._model = model or settings.bedrock_model_slug

    def generate(
        self,
        intent: str,
        grounding: str | None = None,
        temperature: float | None = None,
        on_token: Callable[[str], None] | None = None,
        images: Sequence[ContentBlock] = (),
        on_reading: Callable[[str], None] | None = None,
        assembly: AssemblySpec | None = None,
    ) -> str:
        """Generate build123d code from ``intent``.

        ``grounding`` is the optional dynamic-RAG block of retrieved
        known-good examples; it is forwarded to :func:`build_user_message` and is
        purely additive (empty/None => the legacy no-retrieval prompt).

        ``temperature`` overrides the provider default for this call —
        the best-of-N fan-out raises it for candidate diversity. ``None`` (the
        default) keeps the configured single-run temperature unchanged.

        ``on_token`` hears each text delta as the model writes the code, so the
        chat layer can show the codegen live. ``None`` (the default) sends the
        same request and only drops the deltas -- refine, repair and the non-chat
        callers (eval, distill) run this way.

        ``images`` are the turn's reference pictures, placed before the words; an
        empty sequence (the default) sends the message the builders produced.

        ``assembly`` is the printer this turn is building for, present only when
        the turn asked for a part-wise model. ``None`` (the default) is what every
        existing caller passes without knowing it, and produces the prompt they
        have always sent.
        """
        user = _with_assembly_instruction(
            _with_reference_instruction(build_user_message(intent, grounding), images),
            assembly,
        )
        text, cut_off, limit = self._complete(
            user, temperature, on_token, images, max_tokens=_turn_cap(assembly)
        )
        _emit_reading(text, images, on_reading)
        return _script(text, cut_off, limit)

    def _complete(
        self,
        user: str,
        temperature: float | None,
        on_token: Callable[[str], None] | None,
        images: Sequence[ContentBlock] = (),
        *,
        max_tokens: int | None,
    ) -> tuple[str, bool, int | None]:
        """One codegen turn over the message path.

        Returns the reply's text, whether the provider stopped it at its output
        limit, and the cap this call asked for (``None`` where it left the cap to
        the provider). The call streams whether or not ``on_token`` listens: the
        stop reason arrives only on the stream.

        The pictures go **before** the words. ``user`` ends on ``Response:``, the
        model's cue to start writing, so anything appended after it lands between
        the cue and the answer.

        ``max_tokens`` is the cap to ask for, ``None`` to leave it to the
        provider's default. It has no default here: each caller sizes it for
        what its reply must hold -- see :func:`_turn_cap` and :func:`_edit_cap`.
        """
        if images and not self._provider.capabilities(self._model).supports_images:
            # The backstop the request boundary makes unnecessary — for the callers
            # that are not it. Eval, distillation and anything composed beside the
            # engine reach this directly, and without the check the picture goes to
            # the vendor and comes back as whatever that API calls a malformed
            # request. Refuse in the seam's own vocabulary instead.
            # Named off the provider in hand, not the configured one: this generator
            # may have been given a provider directly, and reporting the setting
            # would name something that was never called.
            raise ImagesUnsupported(
                getattr(self._provider, "PROVIDER_NAME", type(self._provider).__name__)
            )

        parts: list[str] = []
        cut_off = False
        content = [*images, ContentBlock.of_text(user)]
        for chunk in self._provider.stream_turn(
            model=self._model,
            system=SYSTEM_PROMPT,
            messages=[Message(role="user", content=content)],
            tools=[],
            params=TurnParams(temperature=temperature, max_tokens=max_tokens),
        ):
            if chunk.event == StreamEvent.TEXT_DELTA:
                token = chunk.payload.get("text", "")
                if token:
                    parts.append(token)
                    if on_token is not None:
                        on_token(token)
            elif chunk.event == StreamEvent.TURN_DELTA:
                if chunk.payload.get("stop_reason") == StopReason.MAX_TOKENS:
                    cut_off = True
        return "".join(parts), cut_off, max_tokens

    def refine(
        self,
        intent: str,
        prior_code: str,
        images: Sequence[ContentBlock] = (),
        on_reading: Callable[[str], None] | None = None,
        assembly: AssemblySpec | None = None,
    ) -> str:
        """Edit existing code to satisfy a change request (the delta ``intent``).

        ``images`` are the turn's reference pictures, placed before the words as
        ``generate`` places them.

        ``assembly`` is here for the same reason it is on ``generate``: an edit to
        an assembly is still an assembly, and a round that lost the spec would be
        editing against the default closing rule, which leaves the split to the
        model. The wrapping order matches ``generate`` exactly; what differs is
        which rules go in. An edit is the one round not entitled to choose the
        split, so it is framed by the constraints alone -- see
        :func:`_assembly_edit_rules`.
        """
        patches = _asks_for_patches(prior_code)
        user = _with_assembly_edit_instruction(
            _with_reference_instruction(
                build_refinement_message(intent, prior_code, assembly, patches=patches),
                images,
            ),
            assembly,
        )
        text, cut_off, limit = self._complete(
            user, None, None, images, max_tokens=_edit_cap(prior_code, assembly)
        )
        _emit_reading(text, images, on_reading)
        return _edited(text, cut_off, limit, prior_code, patches)

    def repair(
        self,
        intent: str,
        previous_code: str,
        error: str,
        context: RepairContext | None = None,
        images: Sequence[ContentBlock] = (),
        assembly: AssemblySpec | None = None,
        *,
        may_resplit: bool = True,
    ) -> str:
        """Fix code that failed, with the turn's reference pictures still in view.

        A repair round that lost the picture would be trying to fix the shape
        against the words alone, which is the half of the request that was least
        able to describe it in the first place. ``assembly`` is here for the same
        reason: a round that lost it would be repairing without the bed and the
        clearance the split was made for.

        Both are framed in the same place and the same order as ``generate`` and
        ``refine`` frame them. Handing the blocks over is not the same as asking
        for them to be read, and this path used to do only the first -- the
        picture arrived with nothing saying what to do with it.

        ``may_resplit`` chooses between the two assembly framings, and the
        question it asks is entitlement rather than which round this is: a repair
        beneath an edit is not entitled to redesign the split, *except* where the
        assembly check is itself what failed, which is the one failure a redesign
        answers among the stages wired to carry a spec today, and every repair
        after that one in the same run, which is repairing the redesign. Only the
        caller knows which stage produced the error, so only the caller can
        answer it.
        The default is the framing every caller had before this parameter
        existed, so a caller that does not know keeps the prompt it has always
        sent -- a caller that does know is expected to say so rather than lean
        on it.
        """
        patches = _asks_for_patches(previous_code)
        frame = _with_assembly_instruction if may_resplit else _with_assembly_edit_instruction
        user = frame(
            _with_reference_instruction(
                build_repair_message(
                    intent, previous_code, error, context, assembly, patches=patches
                ),
                images,
            ),
            assembly,
        )
        text, cut_off, limit = self._complete(
            user, None, None, images, max_tokens=_edit_cap(previous_code, assembly)
        )
        return _edited(text, cut_off, limit, previous_code, patches, fixing=error)


def _turn_cap(assembly: AssemblySpec | None) -> int | None:
    """The cap a script written from nothing asks for.

    An assembly turn asks for ``assembly_max_tokens``, because the brief's
    joints do not fit the plain cap; any other call leaves the cap to the
    provider's default, so a plugin provider keeps whatever default it has.
    """
    return settings.assembly_max_tokens if assembly is not None else None


def _edit_cap(script: str, assembly: AssemblySpec | None) -> int | None:
    """The cap a refine or a repair of ``script`` asks for.

    The reply must hold the whole script again, so the cap follows the script:
    about three characters a token, a quarter more for the change and the
    words around it, and a fixed allowance for the reading and the fence. A
    reply that was itself cut is a fragment of the script it meant to be, so
    sizing from it would cut the next reply at the same place; twice the cap
    it stopped at is asked for instead.

    The raise stops at ``edit_max_tokens``, which is what stops a runaway
    reply, and the request is never less than today's: where the result is no
    larger than the cap the call asks for today, today's request is sent
    unchanged, ``None`` included. A plain call's cap is ``None``, the provider's
    default, which this module cannot see; ``bedrock_max_tokens``, the default
    the bundled adapters fill in, stands in for it when deciding whether an
    edit needs more. So a short edit sends exactly what it sends today whatever
    the provider, and a longer one names a cap sized from its script, which a
    provider whose own default is larger than that would not have needed.
    """
    today = _turn_cap(assembly)
    floor = today or settings.bedrock_max_tokens
    if isinstance(script, CutOffScript):
        need = 2 * (script.limit or floor)
    else:
        need = math.ceil(math.ceil(len(script) / 3) * 1.25) + 1024
    cap = min(need, settings.edit_max_tokens)
    return cap if cap > floor else today


def _asks_for_patches(shown: str) -> bool:
    """Whether an edit of ``shown`` asks for search-and-replace blocks.

    Never against a cut-off reply: a fragment is not a script to quote lines
    from, and a reply cut while writing blocks is retried as a whole script.
    """
    return settings.edit_patches_enabled and not isinstance(shown, CutOffScript)


def _edited(
    text: str, cut_off: bool, limit: int | None, shown: str, patches: bool, *, fixing: str = ""
) -> str:
    """The script an edit of ``shown`` produced.

    Blocks are applied here, so every caller still receives a whole script. A
    reply cut while writing blocks fails whole rather than half-applied, and
    blocks that do not apply, or a block left open, fail with their reason;
    both carry ``shown``. A reply that wrote the whole script out is taken as
    it always was, unless a line of it is shaped like a marker, or it does not
    parse and holds a line written like part of a block: that is blocks the
    parser cannot read, and taken for a script their patch text would become
    the code.

    ``fixing`` is the fault a repair was asked to fix. ``shown`` still has it,
    and the next repair is told only why this reply failed, so the reason
    carries it on; without it that repair would be handed a broken script and
    no word of what is broken. Where ``shown`` is itself a failed reply's
    script, what it carries is used instead: the fault still in it, or none
    after a failed refine, whose script is the user's own as it was. So a run of
    failed repairs names the fault once, rather than each reply's failure inside
    the next, and never one the script does not have.
    """
    fixing = getattr(shown, "fixing", fixing)
    if not patches:
        return _script(text, cut_off, limit, edit=True)
    if cut_off and BLOCK_START in text:
        return CutOffScript(shown, limit=limit, edit=True, fixing=fixing)
    try:
        blocks = parse_blocks(text)
        if blocks:
            return apply_blocks(shown, blocks).strip() + "\n"
    except PatchError as exc:
        return _patch_failed(shown, str(exc), fixing)
    code = _script(text, cut_off, limit, edit=True)
    if not cut_off and looks_like_blocks(code) and not _parses(code):
        return _patch_failed(
            shown,
            f"no block is written as {BLOCK_START}, {DIVIDER} and {BLOCK_END} say; write them "
            "exactly, or the whole script in one fenced block",
            fixing,
        )
    return code


def _patch_failed(shown: str, why: str, fixing: str) -> PatchFailed:
    reason = f"the reply's search-and-replace blocks could not be applied: {why}"
    if fixing:
        reason += f"; the script still has the fault they were meant to fix: {fixing}"
    return PatchFailed(shown, reason=reason, fixing=fixing)


def _parses(code: str) -> bool:
    try:
        ast.parse(code)
    except (SyntaxError, ValueError):
        return False
    return True


def _script(text: str, cut_off: bool, limit: int | None, *, edit: bool = False) -> str:
    """The code in a reply, marked as cut when the provider stopped it early."""
    code = extract_code(text)
    return CutOffScript(code, limit=limit, edit=edit) if cut_off else code
