"""VLM render-critique repair signal — on, wherever a critic is injected.

After a model executes successfully, render the part from several sides and ask
a vision model whether the shape matches the request. A "mismatch" verdict
becomes an extra repair signal in the pipeline: error-only repair catches code
that *crashes*, and this catches code that *runs but builds the wrong shape*.

The setting alone does not start it. A pipeline built with no critic never
reaches this module, which is what keeps callers that should not be paying for
vision — an eval measuring a baseline, an offline generation — off it.

One view is not enough to ask the question. An isometric render shows three
faces and hides the rest, so a missing back cut-out or a far-side hole reads as
a match — precisely the failures worth catching. The critic therefore asks for
a set, and how many is a setting rather than a constant, because every view is
another image on every turn.

The renderer stays **injected**. This module decides what to ask and how to read
the answer; it knows nothing about how a mesh becomes an image, and without a
renderer supplied it does nothing at all.
"""

from __future__ import annotations

import base64
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from cadless.catalog.thumbnail import VIEW_ORDER
from cadless.config import Settings, settings
from cadless.llm.provider import ChatProvider, ImagesUnsupported
from cadless.llm.registry import build_provider
from cadless.llm.types import ContentBlock, Message, StopReason, StreamEvent, TurnParams

# A renderer maps (what to draw, view names) to one PNG per view, in that order.
# What to draw is one mesh path, or the several a multi-part build wrote, which
# are drawn together as the one model they form. Widened rather than replaced:
# the count of pictures a critique sends is what it costs, and a caller handing
# over one path must still get exactly the frames it got before.
#
# `list[str]` and not `Sequence[str]`, because a `str` is itself a sequence of
# `str`: that union says nothing, and an implementor who branched on
# `isinstance(x, Sequence)` would iterate a path one character at a time. An
# implementor must test the single-path case first whatever the annotation says.
Renderer = Callable[[str | list[str], Sequence[str]], list[tuple[str, bytes]]]

_MEDIA_TYPE = "image/png"

# The verdict as the model is asked to write it: the token alone on its line,
# or MISMATCH followed by what is wrong. Anchored so that a sentence merely
# containing the word cannot pass for one.
_MATCH_LINE = re.compile(r"MATCH[.!]?")
# The token, then whatever separates it from the reason, then the reason. Split
# on the separator rather than on a colon: a model writes "MISMATCH - the
# counterbore is missing" as readily as it writes one with a colon, and taking
# only the colon form throws the reason away on a dash. The reason is the whole
# point of letting the model reason at all — it is what the repair round is
# given, and what the person reading the transcript sees.
_MISMATCH_LINE = re.compile(r"MISMATCH\b(?P<why>.*)")
# Punctuation that joined the token to the reason, and only that, split by
# whether the character could instead be the start of a value. A colon or comma
# never opens a number, so it goes unconditionally; a dash or a full stop can —
# "-3 mm too short", ".5 mm off" — so those come off only where nothing follows
# them but space or the end of the line. Removing them anyway would report the
# opposite value with the same confidence as the right one.
#
# The end-of-line arm is what stops a bare separator becoming the defect
# description when the reason is on the next line. A one-character string is
# truthy, so a leaked ":" walks past the fallback below *and* past the backend's
# own, into the repair prompt and into the sentence a person reads.
_JOINER = re.compile(r"^(?:[:,]+|[.\-–—]+(?=\s|$))\s*")
_NO_REASON = "model does not match the request"
_HAS_WORD = re.compile(r"\w")


def _described(why: str) -> str:
    """The reason, or the fallback where nothing survived that describes anything.

    Stated as a property of the result rather than as a list of separators the
    joiner should have known about. Punctuation is punctuation whatever it is,
    and the joiner can only remove characters it was given — so "MISMATCH!"
    leaked a bare "!" as the entire account of the defect, exactly as a bare ":"
    once did. A one-character string is truthy, so it walks past this fallback
    and past the backend's own, into the repair prompt and into what a person
    reads. Asking whether anything word-shaped is left closes every spelling at
    once, including the ones nobody has written down yet.
    """
    return why if _HAS_WORD.search(why) else _NO_REASON


# Wrappers a verdict arrives inside. Bold and headings were the obvious ones;
# backticks, block quotes and list markers are just as common and cost a whole
# review each when they are missed.
_WRAPPERS = "*#`\"'>"
_LIST_MARKER = re.compile(r"^[-+*•]\s+")


def _unwrap(line: str) -> tuple[str, str]:
    """Peel wrappers off a line, and report which characters opened it.

    A wrapper is balanced, so a *closing* delimiter only counts as one when the
    same character opened the line: stripping the end unconditionally turns
    "use `Cylinder`" into "use `Cylinder".

    The opening characters come back because the reason needs them. A wrapper
    sitting between the token and its reason is the closing half of whatever
    wrapped the token — ``**MISMATCH:** …`` — while the same character on a line
    that opened bare belongs to the reason itself: stripping it turns
    "> 5 mm too tall" into "5 mm too tall", a defect description naming the
    opposite value with the same confidence as the right one.
    """
    line, opened = line.strip(), ""
    while line and line[0] in _WRAPPERS:
        opener, line = line[0], line[1:].strip()
        opened += opener
        if line.endswith(opener):
            line = line[:-1].strip()
    return line, opened


# Room to reach the verdict. The question invites the model to work through the
# views before it commits, so the ceiling has to cover that reasoning as well as
# the answer — sized for the answer alone, replies were cut off mid-description
# and never reached a verdict at all. The reasoning is worth paying for: it is
# what makes the feedback name the defect instead of restating the request. The
# question asks for a line on every feature the request names, so a reply grows
# with the request; a ceiling costs nothing until a reply reaches it, so it sits
# well above the longest replies rather than near them.
_MAX_TOKENS = 2000

# "model" rather than "part": what is shown is one solid on most turns and a
# whole assembly on a turn that produced several, and calling the second one a
# part is the mistake this reviewer exists to catch, made in the prompt instead
# of in the picture. Which of the two it is belongs in the per-turn question
# below, where the count is known.
_SYSTEM = (
    "You are checking whether a CAD model matches what was asked for. "
    "You are shown the same model rendered from several sides at one scale. "
    "Judge the shape, not the rendering: colour, lighting and image quality "
    "are not part of the question."
)


@dataclass
class Critique:
    matches: bool
    feedback: str
    #: The ``(view, PNG bytes)`` the verdict was formed from. Carried out
    #: because what the reviewer saw is shown to the user beside what it said —
    #: a verdict with no picture asks the reader to take it on trust.
    captures: list[tuple[str, bytes]] = field(default_factory=list)


def _question(intent: str, views: Sequence[str], parts: int = 1) -> str:
    # The verdict is asked for on a line of its own, at the end. Observed
    # against a real vision model: asked for "exactly MATCH" it still reasons
    # through the views first and reaches the word several sentences in, so a
    # reply is far more reliably *ended* with the token than *started* with it.
    #
    # A build that came back in several pieces is named as one. Told it was
    # looking at a single part, a reviewer shown separated bodies has every
    # reason to call a perfectly good split wrong -- and a mismatch here forces
    # a repair round on code that built correctly, so the wrong-fail direction
    # costs a turn rather than merely reading oddly.
    #
    # Asked only whether the geometry matched, a reviewer listed the features
    # the request named and ticked each off on what merely appeared to be it --
    # a bore in a solid bridge, a chamfer read off the iso view's shading -- and
    # passed the build, so the repair that a mismatch forces never ran. It is
    # asked instead which view would show each feature and what that view shows
    # there: a feature is missing when the view that would show it shows
    # something else, such as a solid where the opening should be. A missing
    # feature is named, and that name is what the repair round is given.
    #
    # Told instead to count every feature it could not point to as missing, a
    # reviewer called correct builds wrong for what no view it was sent can
    # show -- a boss inside a closed box, a groove behind a face -- and each of
    # those forces a repair of a build with nothing to repair. So a feature no
    # sent view can show is not grounds for a mismatch.
    subject = (
        "one CAD part"
        if parts < 2
        else (
            f"a {parts}-part assembly, its parts shown together in the "
            f"positions they hold when assembled"
        )
    )
    several = len(views) > 1
    which = "which of these views would show it" if several else "whether this view would show it"
    cannot = "none of these views can show" if several else "this view cannot show"
    overrule = ", even if another view seems to suggest it" if several else ""
    shading = (
        "; the iso view's shading can draw lines that are not edges, so do not take a "
        "feature as present from the iso view alone"
        if "iso" in views
        else ""
    )
    return (
        f"These are renders of {subject}, viewed from {', '.join(views)}, "
        f"generated for the request:\n"
        f'"{intent}"\n\n'
        f"List every feature the request names. For each one, say {which} and what that "
        f"view shows there. A through hole or bore shows as an opening, and a chamfered or "
        f"rounded edge as a cut or rounded corner, in the outline of a view that looks "
        f"along it{shading}. Call a feature missing when a view that would show it shows "
        f"something else instead, such as a solid where an opening should be or a square "
        f"corner where a chamfer should be{overrule}. A "
        f"feature that {cannot}, such as one inside a closed part or on a face that is not "
        f"drawn, is not grounds for a mismatch.\n\n"
        f"Then end your reply with the verdict on a line of its own: either MATCH, if no "
        f"named feature is missing or wrong, or MISMATCH: <the features that are missing "
        f"or wrong>."
    )


class VlmCritic:
    """Asks a vision model whether a built solid is the shape that was asked for."""

    def __init__(
        self,
        renderer: Renderer,
        provider: ChatProvider | None = None,
        config: Settings | None = None,
    ):
        self._render = renderer
        self._cfg = config or settings
        self._provider = provider

    @property
    def provider(self) -> ChatProvider:
        """The configured provider, built on first use.

        Lazy so that constructing a critic cannot fail where no credential is
        resolvable — the wiring point builds one for every turn, including the
        turns that never reach a critique.
        """
        if self._provider is None:
            self._provider = build_provider(settings=self._cfg)
        return self._provider

    @property
    def views(self) -> tuple[str, ...]:
        """The views one critique carries, clamped to what the renderer names."""
        count = int(self._cfg.vlm_critique_view_count)
        return VIEW_ORDER[: max(1, min(count, len(VIEW_ORDER)))]

    def confirm_images(self) -> None:
        """Raise ``ImagesUnsupported`` unless the configured model takes images.

        Checked before rendering, and before anything is derived to be rendered:
        a blind model makes the pictures wasted work, and refusing in the seam's
        own vocabulary says which layer said no. Named off the provider in hand
        rather than the configured one, which may not be what this critic was
        given.
        """
        provider = self.provider
        if not provider.capabilities(self._cfg.vlm_model_slug).supports_images:
            raise ImagesUnsupported(getattr(provider, "PROVIDER_NAME", type(provider).__name__))

    def critique(self, intent: str, mesh_path: str | list[str]) -> Critique:
        provider = self.provider
        # The slug, not a resolved vendor id: every adapter resolves the slug
        # itself, and handing one a resolved id raises on every call. The
        # pipeline reads a critique failure as a repair signal, so that mistake
        # would take the rung out quietly instead of loudly.
        model = self._cfg.vlm_model_slug
        self.confirm_images()

        shots = self._render(mesh_path, self.views)
        content = [
            ContentBlock.of_image(
                data=base64.standard_b64encode(png).decode("ascii"),
                media_type=_MEDIA_TYPE,
                reading=f"{name} view of the generated part",
            )
            for name, png in shots
        ]
        # Pictures before words: the request ends on the question, so anything
        # appended after it lands between the cue and the answer.
        content.append(
            ContentBlock.of_text(
                _question(
                    intent,
                    [name for name, _ in shots],
                    1 if isinstance(mesh_path, str) else len(mesh_path),
                )
            )
        )

        parts: list[str] = []
        truncated = False
        for chunk in provider.stream_turn(
            model=model,
            system=_SYSTEM,
            messages=[Message(role="user", content=content)],
            tools=[],
            params=TurnParams(max_tokens=_MAX_TOKENS, temperature=0.0),
        ):
            if chunk.event == StreamEvent.TEXT_DELTA:
                parts.append(chunk.payload.get("text", ""))
            elif chunk.event == StreamEvent.TURN_DELTA:
                # Accumulated, never assigned. An adapter is free to emit more
                # than one terminal event — several of them do — and a later one
                # carrying a different reason would otherwise clear the flag an
                # earlier one set, handing the fragment back to the parser.
                truncated = truncated or chunk.payload.get("stop_reason") == StopReason.MAX_TOKENS
        if truncated:
            # A reply cut off mid-reasoning has no verdict at its end, and the
            # tail it does have is whatever sentence the ceiling landed in.
            # Closing this here means the parser never has to guess from a
            # fragment, which is where reading a pass out of nothing began.
            raise ValueError("the reply hit the token ceiling before reaching a verdict")

        verdict = parse_verdict("".join(parts))
        verdict.captures = shots
        return verdict


def parse_verdict(text: str) -> Critique:
    """Read one of the two answers the question asked for, or refuse.

    A reply that is neither raises rather than counting as a mismatch. Reading
    it as one is not a cosmetic error: a mismatch discards code that built
    successfully and spends a repair round regenerating it, so an empty stream,
    a response cut off at the token ceiling, or a chatty preamble would throw
    away a working part on the strength of a sentence nobody parsed. No verdict
    has to mean no signal, and the caller already treats a critique it cannot
    take as one it skips.
    """
    # Scanned by line, from the end. A real vision model reasons through the
    # views before it commits, so the verdict is the last thing it writes rather
    # than the first — and "MISMATCH" has to be tested before "MATCH", since one
    # contains the other.
    #
    # A MATCH line has to *be* the verdict, not merely begin with one. Accepting
    # a prefix there reads "Matches: outer diameter" and "Matching this against
    # the request, the profile is wrong" as a pass — and a pass is the dangerous
    # direction, because it suppresses the repair and ships the wrong shape
    # marked as reviewed. A verdict missed instead costs one skipped review,
    # which the caller already knows how to handle. MISMATCH is read by prefix
    # on purpose, because its reason follows it on the same line.
    for raw in reversed(text.strip().splitlines()):
        line, opened = _unwrap(raw)
        line, more = _unwrap(_LIST_MARKER.sub("", line))
        if found := _MISMATCH_LINE.match(line.upper()):
            # Sliced out of the original rather than the upper-cased copy, so
            # the reason keeps the case the model wrote it in. Only the
            # characters that wrapped this line are peeled off the front of the
            # reason — a wrapper the line never opened belongs to the reason.
            why = line[found.start("why") :].strip().lstrip(opened + more).strip()
            why = _JOINER.sub("", why).strip().lstrip(opened + more).strip()
            return Critique(matches=False, feedback=_described(why))
        if _MATCH_LINE.fullmatch(line.upper()):
            return Critique(matches=True, feedback="")
    raise ValueError(f"unreadable verdict: {text.strip()[:120]!r}")
