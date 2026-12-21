"""Best-of-N candidate selection — the judge ladder (C2).

C1 produces N fresh candidates via ``Pipeline.run_candidates``; this
module SELECTS the winner among them. The whole point is *cost discipline*: a
cheap-first, deterministic ladder where each rung only runs when the cheaper rungs
above it left a tie, so most selections cost nothing beyond running candidates we'd
run anyway.

The ladder, in priority order, short-circuiting upward::

  (a) HARD FILTER     drop candidates that did not validate + execute ok, and,
                      while another's parts pass, one whose parts were found
                      not to go together.
                      Exactly one survivor -> it wins, no lower rung runs.
                      No survivor -> mark ``no_winner`` and surface the
                      "least-bad" candidate (fewest repair attempts = it got
                      furthest before giving up) so callers always get *something*.
  (b) ASSERTIONS      among ok candidates, rank by Phase A geometry assertions: fewer failures is better. A unique best wins.
  (c) VLM CRITIQUE    only when a ``critic`` is enabled AND a tie remains: keep
                      the candidates the vision model says match the request.
  (d) CHEAP LLM JUDGE only when a tie still remains AND a ``provider`` is given:
                      score each remaining candidate against the spec via
                      ``provider.complete`` and keep the highest. A provider that
                      cannot be reached for any candidate does not count as having
                      decided, and falls through rather than claiming the rung.

If a tie survives every rung (or the deciding dependency for a rung is absent), the
judge falls back to deterministic input order — it never crashes and always names a
winner among the ok candidates.

Scope (C2): selection only. Persisting losers as ``script_versions`` is C3; wiring into the live agent/chat path and the user toggle is C4
. This module is the pure, injectable primitive those will call: pass in
candidates plus the optional assertion mapper / critic / provider and tests drive
each rung deterministically.
"""

from __future__ import annotations

import enum
import logging
from collections.abc import Callable
from dataclasses import dataclass, field

from cadless.assertions import (
    GeometryAssertions,
    GeometrySignature,
    evaluate_assertions,
)
from cadless.config import Settings, settings
from cadless.llm.provider import ImagesUnsupported
from cadless.pipeline import (
    UNAVAILABLE_STAGE,
    GenerationResult,
    confirm_sighted,
    critique_path,
    critique_subject,
)

logger = logging.getLogger(__name__)

# Maps an ok candidate to the cheap geometry metrics measured at build time, so the
# judge can reuse Phase A ``evaluate_assertions``. Injected (the live caller builds
# it from each result's geometry; tests pass a canned one) — keeps the ladder pure.
SignatureOf = Callable[[GenerationResult], GeometrySignature]

# System prompt for the cheap LLM tie-breaker. It scores how well one candidate's
# code satisfies the request on a 0-10 scale; we parse the leading integer.
_JUDGE_SYSTEM = (
    "You are a strict CAD code reviewer. Given a build123d generation request and "
    "ONE candidate's code, rate how well the code satisfies the request on an "
    "integer scale from 0 (wrong) to 10 (perfect). Reply with ONLY that integer."
)


class Rung(enum.Enum):
    """Which ladder rung decided the winner (for inspection/telemetry)."""

    FILTER = "filter"
    ASSERTIONS = "assertions"
    VLM = "vlm"
    LLM = "llm"


@dataclass
class JudgeResult:
    """Outcome of the ladder: the winner plus how it was chosen.

    ``no_winner`` is True only when NO candidate validated+executed ok; in that
    case ``winner`` is the least-bad candidate (or ``None`` for an empty list) so
    callers can still act, clearly flagged as a non-passing selection.
    """

    winner: GenerationResult | None
    rung: Rung
    ranking: list[GenerationResult] = field(default_factory=list)
    no_winner: bool = False
    # Whether a rung actually chose the winner, as opposed to input order choosing
    # it after every rung declined. ``rung`` alone cannot carry this: a rung that
    # narrows the field without settling it still sets ``rung``, so treating that
    # as "this rung decided" overstates how much of the ladder is alive.
    decided: bool = True


def _parts_failed(candidate: GenerationResult) -> bool:
    verdict = candidate.assembly
    return isinstance(verdict, dict) and verdict.get("ok") is False


def _shown_to_match(critic, intent: str, candidate: GenerationResult) -> bool:
    """Whether the critic, shown ``candidate``, finds that it matches.

    A critique that could not be taken -- a candidate the renderer refuses to
    draw, or a verdict that cannot be read -- is one candidate unjudged, not a
    race that failed: it is not taken for a match, the others are still judged,
    and the reason is logged so a critic that saw nothing does not read as one
    that disagreed. So is one whose provider fails, as the cheap judge's does;
    but a critic that cannot see stops the race, since it would see none of them.
    """
    try:
        confirm_sighted(critic)
        with critique_subject(critique_path(candidate), candidate.parts) as subject:
            return critic.critique(intent, subject).matches
    except ImagesUnsupported:
        raise
    except ValueError as untaken:
        logger.warning("forge critique: a candidate's critique could not be taken: %s", untaken)
        return False
    except Exception:
        logger.warning("forge critique: a candidate's critique failed", exc_info=True)
        return False


def select_winner(
    candidates: list[GenerationResult],
    *,
    intent: str,
    assertions: GeometryAssertions | None = None,
    signature_of: SignatureOf | None = None,
    critic=None,
    provider=None,
    config: Settings | None = None,
) -> JudgeResult:
    """Pick the best candidate via the cheap-first ladder (see module docstring).

    Each rung runs ONLY when the cheaper rungs above it left more than one
    contender, so expensive rungs (VLM, LLM) cost nothing on the common case where
    the filter or assertions already decided it.
    """
    cfg = config or settings

    # --- Rung (a): HARD FILTER -------------------------------------------------
    ok = [c for c in candidates if c.ok]
    if not ok:
        # Nobody validated+executed. Surface the least-bad (got furthest = fewest
        # repair attempts) but flag it: this is not a passing selection.
        least_bad = _least_bad(candidates)
        ranking = sorted(candidates, key=_failed_order)
        return JudgeResult(winner=least_bad, rung=Rung.FILTER, ranking=ranking, no_winner=True)
    # A build handed over with its parts found not to go together executed, but
    # one whose parts do is the better answer to the same request.
    sound = [c for c in ok if not _parts_failed(c)]
    if sound:
        ok = sound
    if len(ok) == 1:
        return JudgeResult(winner=ok[0], rung=Rung.FILTER, ranking=ok)

    # --- Rung (b): ASSERTIONS --------------------------------------------------
    contenders, rung = ok, Rung.FILTER
    if assertions is not None and not assertions.is_empty() and signature_of is not None:
        # Evaluate each candidate's assertions exactly once (cost discipline).
        fails = {id(c): _assertion_failures(c, assertions, signature_of) for c in contenders}
        scored = sorted(contenders, key=lambda c: fails[id(c)])
        best_score = fails[id(scored[0])]
        winners = [c for c in scored if fails[id(c)] == best_score]
        if len(winners) == 1:
            return JudgeResult(winner=winners[0], rung=Rung.ASSERTIONS, ranking=scored)
        contenders, rung = winners, Rung.ASSERTIONS

    # --- Rung (c): VLM CRITIQUE tie-breaker ------------------------------------
    if critic is not None and len(contenders) > 1:
        # The STL, not the GLB: the critic's renderer reads tessellated
        # triangles and has no GLB loader, so a candidate is only judgeable
        # here when it exported one. The guard and the call name the same
        # artifact on purpose — split, this rung stops firing with no error.
        #
        # The candidate's whole build is reviewed, not the scalar, which on a
        # multi-part candidate is its first piece: ranking several candidates on
        # one piece each compares fragments and calls the answer a choice between
        # models. Resolved by the pipeline's own rule rather than a second copy
        # of it, and it hands back the scalar unchanged for a candidate whose
        # parts are not on disk.
        matched = [c for c in contenders if critique_path(c) and _shown_to_match(critic, intent, c)]
        if len(matched) == 1:
            return JudgeResult(winner=matched[0], rung=Rung.VLM, ranking=contenders)
        if matched:  # narrow to the matching subset; a tie still falls through
            contenders, rung = matched, Rung.VLM

    # --- Rung (d): CHEAP LLM JUDGE ---------------------------------------------
    if provider is not None and len(contenders) > 1:
        # The SLUG, not a resolved vendor id. Every adapter resolves the slug
        # itself (that is what makes the seam provider-neutral), so handing one a
        # value it has already resolved raises for an unknown model and takes the
        # whole rung down with it.
        model_id = cfg.bedrock_fast_model_slug
        # Scored once per candidate and kept, so that "did this rung contribute
        # anything" can be asked afterwards without paying for a second pass.
        scores = {id(c): _llm_score(provider, model_id, intent, c) for c in contenders}
        if any(s is not None for s in scores.values()):
            # Unscorable candidates sort strictly last rather than tying with a
            # genuine 0: the model rated one of them worthless and could not see
            # the other at all, which is not the same judgement.
            scored = sorted(
                contenders, key=lambda c: (scores[id(c)] is None, -(scores[id(c)] or 0))
            )
            return JudgeResult(winner=scored[0], rung=Rung.LLM, ranking=scored)
        # Every call failed, so this rung decided nothing. Reporting LLM here would
        # be worse than falling through: the rung a selection is attributed to is
        # read as evidence that the rung is alive, and an unreachable provider
        # would then look exactly like a working one that scored everything equal.

    # --- Fallback: deterministic input order -----------------------------------
    # Nothing picked a unique winner, so input order did. ``rung`` still names the
    # last rung that narrowed the field (useful for inspection), but ``decided`` is
    # what says whether any rung actually chose — reporting a narrowing rung as the
    # decider is the same dishonesty rung (d) refuses above, one rung up.
    return JudgeResult(winner=contenders[0], rung=rung, ranking=contenders, decided=False)


def _repair_attempts(c: GenerationResult) -> int:
    """How many tries the candidate burned; fewer == it got furthest fastest."""
    return c.attempt_count


def _failed_order(c: GenerationResult) -> tuple[bool, int]:
    """How failed candidates rank: those that ran first, then fewest repair attempts.

    One that got no result back from the build service stopped where the service
    returned nothing, often on its first attempt and through no fault of its own,
    so it comes after every candidate that ran: counted by attempts alone it could
    beat them all.
    """
    return (c.last_stage == UNAVAILABLE_STAGE, _repair_attempts(c))


def _least_bad(candidates: list[GenerationResult]) -> GenerationResult | None:
    """The failed candidate that got furthest, by :func:`_failed_order`; None if empty."""
    if not candidates:
        return None
    return min(candidates, key=_failed_order)


def _assertion_failures(
    c: GenerationResult, assertions: GeometryAssertions, signature_of: SignatureOf
) -> int:
    """Number of failed Phase A assertions for a candidate (fewer is better)."""
    report = evaluate_assertions(signature_of(c), assertions)
    return len(report.failures)


def _llm_score(provider, model_id: str, intent: str, c: GenerationResult) -> int | None:
    """Cheap LLM score of a candidate against the spec.

    ``None`` means the provider could not be reached at all, which is deliberately
    distinct from a score of 0: a model that answers "0" has judged the candidate
    worthless, while an unreachable one has judged nothing. Collapsing the two would
    let a dead provider report itself as a working rung — see the caller.

    An unparseable reply is still a 0 rather than ``None``: the provider answered,
    so the rung did run; it just said nothing usable about this candidate.
    """
    user = f"Request:\n{intent}\n\nCandidate code:\n{c.code or ''}"
    try:
        text = provider.complete(model=model_id, system=_JUDGE_SYSTEM, user=user)
    except Exception:
        # Logged rather than swallowed outright. The failure is deliberately not
        # fatal — one unreachable judge must not sink a turn that generated fine —
        # but an operator reading a race that decided nothing needs to be able to
        # tell a missing provider from a misconfigured one, and silence made a
        # model-id mistake here indistinguishable from having no provider at all.
        logger.warning("cheap-LLM judge could not score a candidate", exc_info=True)
        return None
    return _parse_score(text)


def _parse_score(text: str) -> int:
    """Parse the leading integer from the judge reply; 0 when none is present."""
    digits = ""
    for ch in text.strip():
        if ch.isdigit():
            digits += ch
        elif digits:
            break
    return int(digits) if digits else 0
