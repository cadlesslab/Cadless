"""Judge ladder tests (C2).

The judge SELECTS one winning candidate from a best-of-N list via a cheap-first,
deterministic ladder: (a) hard filter -> (b) Phase A assertions -> (c) VLM
critique tie-breaker -> (d) cheap LLM judge. Each rung runs ONLY when the cheaper
rungs left a tie; spies prove that cost discipline. No real OCCT/Bedrock — canned
GenerationResults, an injected signature mapper, a stub critic, and the fake
provider drive every rung deterministically.
"""

from __future__ import annotations

import pytest

from cadless.assertions import GeometryAssertions, GeometrySignature
from cadless.judge import Rung, select_winner
from cadless.pipeline import Attempt, GenerationResult


def _ok(intent="a bracket", code="result = Box(1,1,1)", **kw):
    return GenerationResult(ok=True, intent=intent, code=code, **kw)


def _bad(intent="a bracket", attempts=None, **kw):
    return GenerationResult(ok=False, intent=intent, attempts=attempts or [], **kw)


class _SpyCritic:
    """Stub VlmCritic: a canned matches verdict per mesh path, records calls."""

    def __init__(self, verdicts: dict[str, bool]):
        self._verdicts = verdicts
        self.calls: list[str] = []

    def critique(self, intent, mesh_path):
        self.calls.append(mesh_path)
        from cadless.vlm_critique import Critique

        return Critique(matches=self._verdicts.get(mesh_path, False), feedback="x")


class _SubjectCritic:
    """Records the subject it was handed; only the first candidate matches.

    Separate from :class:`_SpyCritic`, which keys its verdicts by the subject and
    so cannot be handed the several paths a multi-part candidate resolves to.
    """

    def __init__(self):
        self.subjects: list = []

    def critique(self, intent, mesh_path):
        from cadless.vlm_critique import Critique

        self.subjects.append(mesh_path)
        return Critique(matches=len(self.subjects) == 1, feedback="x")


class _SpyProvider:
    """Fake provider scoring a candidate; records every complete() call."""

    def __init__(self, scores: dict[str, str]):
        # map a fingerprint substring -> score text the judge will parse
        self._scores = scores
        self.calls: list[dict] = []

    def complete(self, *, model, system, user, temperature=None):
        self.calls.append({"system": system, "user": user, "temperature": temperature})
        for key, score in self._scores.items():
            if key in user:
                return score
        return "0"


class _NeverProvider:
    def complete(self, *, model, system, user, temperature=None):
        raise AssertionError("LLM judge must not be called")


class _NeverCritic:
    def critique(self, intent, mesh_path):
        raise AssertionError("critic must not be called")


# ---------------------------------------------------------------------------
# Rung (a): HARD FILTER
# ---------------------------------------------------------------------------


def test_hard_filter_drops_non_ok_and_lone_survivor_wins_without_lower_rungs():
    """A single ok candidate among failures wins on the filter rung alone, with
    NO assertion eval, NO critic call, NO LLM call."""
    winner = _ok(code="A")

    def _never_sig(_):
        raise AssertionError("assertions must not be evaluated for a lone survivor")

    result = select_winner(
        [_bad(), winner, _bad()],
        intent="a bracket",
        assertions=GeometryAssertions(expected_part_count=1),
        signature_of=_never_sig,
        critic=_NeverCritic(),
        provider=_NeverProvider(),
    )
    assert result.winner is winner
    assert result.rung is Rung.FILTER
    assert result.no_winner is False


def test_all_fail_returns_least_bad_marked_no_winner():
    """When NO candidate validated+executed, the judge marks no_winner but still
    returns the least-bad candidate (fewest repair attempts = got furthest)."""
    few = _bad(attempts=[Attempt(1, "x", "validate", "e")])
    many = _bad(attempts=[Attempt(i, "x", "validate", "e") for i in range(1, 4)])
    result = select_winner([many, few], intent="a bracket")
    assert result.no_winner is True
    assert result.winner is few  # fewest repair attempts
    assert result.rung is Rung.FILTER


def test_a_candidate_that_got_no_result_back_is_never_the_least_bad():
    # It stopped after one attempt through no fault of its own; counted by
    # attempts alone it would beat every candidate that ran.
    ran = _bad(attempts=[Attempt(i, "x", "execute", "e") for i in range(1, 4)])
    busy = _bad(attempts=[Attempt(1, "x", "unavailable", "e")])
    for order in ([busy, ran], [ran, busy]):
        result = select_winner(order, intent="a bracket")
        assert result.winner is ran
        assert result.ranking == [ran, busy]


def test_empty_candidate_list_is_no_winner():
    result = select_winner([], intent="a bracket")
    assert result.no_winner is True
    assert result.winner is None


# ---------------------------------------------------------------------------
# Rung (b): ASSERTIONS
# ---------------------------------------------------------------------------


def _sig(part_count):
    return GeometrySignature(volume=1.0, bbox=(1, 1, 1), part_count=part_count)


def test_assertions_break_tie_among_ok_candidates_without_critic_or_llm():
    """Two ok candidates -> assertion pass-rate picks the one with no failures;
    critic and LLM are never consulted."""
    good = _ok(code="GOOD")
    bad = _ok(code="BAD")
    sigs = {"GOOD": _sig(1), "BAD": _sig(5)}

    result = select_winner(
        [good, bad],
        intent="a bracket",
        assertions=GeometryAssertions(expected_part_count=1),
        signature_of=lambda c: sigs[c.code],
        critic=_NeverCritic(),
        provider=_NeverProvider(),
    )
    assert result.winner is good
    assert result.rung is Rung.ASSERTIONS


def test_assertions_skipped_when_no_assertions_given():
    """No assertion spec -> the assertions rung is a no-op tie, control falls
    through to the next available rung (here the LLM judge)."""
    a = _ok(code="A")
    b = _ok(code="B")
    provider = _SpyProvider({"A": "9", "B": "2"})
    result = select_winner(
        [a, b],
        intent="a bracket",
        assertions=None,
        provider=provider,
    )
    assert result.winner is a
    assert result.rung is Rung.LLM


# ---------------------------------------------------------------------------
# Rung (c): VLM CRITIQUE tie-breaker
# ---------------------------------------------------------------------------


def test_vlm_breaks_tie_only_when_critic_enabled_and_still_tied():
    """Two ok candidates with equal assertion results -> the critic breaks the
    tie. The LLM judge is never reached."""
    a = _ok(code="A", glb_path="/a.glb", stl_path="/a.stl")
    b = _ok(code="B", glb_path="/b.glb", stl_path="/b.stl")
    critic = _SpyCritic({"/a.stl": True, "/b.stl": False})
    result = select_winner(
        [a, b],
        intent="a bracket",
        critic=critic,
        provider=_NeverProvider(),
    )
    assert result.winner is a
    assert result.rung is Rung.VLM
    assert critic.calls == ["/a.stl", "/b.stl"]


def test_a_candidate_the_critic_cannot_be_shown_is_not_a_match(caplog):
    """That is one candidate the critic did not see, not a race that failed."""

    class _Refusing(_SpyCritic):
        def critique(self, intent, mesh_path):
            if mesh_path == "/a.stl":
                self.calls.append(mesh_path)
                raise ValueError("3 meshes of 30000000 bytes, past 10000084")
            return super().critique(intent, mesh_path)

    a = _ok(code="A", glb_path="/a.glb", stl_path="/a.stl")
    b = _ok(code="B", glb_path="/b.glb", stl_path="/b.stl")
    critic = _Refusing({"/b.stl": True})

    result = select_winner([a, b], intent="a bracket", critic=critic, provider=_NeverProvider())

    assert (result.winner, result.rung) == (b, Rung.VLM)
    assert "past 10000084" in caplog.text


def test_a_critic_whose_provider_fails_on_one_candidate_still_judges_the_rest(caplog):
    """A provider failing once is one candidate unjudged, as for the cheap judge."""

    class _Failing(_SpyCritic):
        def critique(self, intent, mesh_path):
            if mesh_path == "/a.stl":
                raise ConnectionError("the provider dropped the connection")
            return super().critique(intent, mesh_path)

    a = _ok(code="A", glb_path="/a.glb", stl_path="/a.stl")
    b = _ok(code="B", glb_path="/b.glb", stl_path="/b.stl")

    result = select_winner(
        [a, b], intent="a bracket", critic=_Failing({"/b.stl": True}), provider=_NeverProvider()
    )

    assert (result.winner, result.rung) == (b, Rung.VLM)
    assert "dropped the connection" in caplog.text


def test_a_critic_that_cannot_see_still_stops_the_race():
    """A blind critic's refusal stops the race rather than reading as one
    candidate unjudged, which would judge it on pictures no model saw: caught
    and logged as another failure is, it goes red."""
    from cadless.llm.provider import ImagesUnsupported

    class _Blind(_SpyCritic):
        def critique(self, intent, mesh_path):
            raise ImagesUnsupported("text-only")

    a = _ok(code="A", glb_path="/a.glb", stl_path="/a.stl")

    with pytest.raises(ImagesUnsupported):
        select_winner([a, a], intent="a bracket", critic=_Blind({}), provider=_NeverProvider())


def test_vlm_rung_reads_the_artifact_the_renderer_can_load():
    """The guard and the call must both name the mesh the renderer reads.

    Both said ``glb_path`` while the renderer could only load STL and OBJ.
    Leaving either behind raises nothing: the comprehension's guard simply goes
    false, the rung stops firing, and the ladder falls through to whatever
    comes next — a quietly weaker judge with no error anywhere. Both artifacts
    are set here so the assertion pins *which* one is used rather than merely
    that one exists.
    """
    a = _ok(code="A", glb_path="/a.glb", stl_path="/a.stl")
    b = _ok(code="B", glb_path="/b.glb", stl_path="/b.stl")
    critic = _SpyCritic({"/a.stl": True, "/b.stl": False})

    select_winner([a, b], intent="a bracket", critic=critic, provider=_NeverProvider())

    assert critic.calls == ["/a.stl", "/b.stl"]


def test_a_multi_part_candidate_is_judged_on_all_of_its_parts(tmp_path):
    """Ranking on one piece each compares fragments and calls it a choice of models.

    The second candidate is a one-solid build, so the same resolution hands its
    single path back unchanged -- which is what keeps the rungs above working on
    paths that name nothing on disk, and a candidate whose parts were never
    written judgeable at all rather than skipped.
    """
    split = tmp_path / "split"
    split.mkdir()
    for name in ("model_p0.stl", "model_p1.stl"):
        (split / name).write_bytes(b"x")
    whole = tmp_path / "whole"
    whole.mkdir()
    (whole / "model.stl").write_bytes(b"x")

    a = _ok(code="A", stl_path=str(split / "model_p0.stl"))
    b = _ok(code="B", stl_path=str(whole / "model.stl"))
    critic = _SubjectCritic()

    select_winner([a, b], intent="a bracket", critic=critic, provider=_NeverProvider())

    assert critic.subjects == [
        [str(split / "model_p0.stl"), str(split / "model_p1.stl")],
        str(whole / "model.stl"),
    ]


def test_vlm_rung_skips_a_candidate_with_no_loadable_mesh():
    """A GLB alone is not something the critic's renderer can read."""
    a = _ok(code="A", glb_path="/a.glb")  # no stl_path
    b = _ok(code="B", glb_path="/b.glb")
    critic = _SpyCritic({})

    select_winner([a, b], intent="a bracket", critic=critic, provider=_SpyProvider({"A": "9"}))

    assert critic.calls == []


def test_vlm_skipped_when_no_critic_falls_through_to_llm():
    a = _ok(code="A")
    b = _ok(code="B")
    provider = _SpyProvider({"A": "1", "B": "8"})
    result = select_winner([a, b], intent="a bracket", provider=provider)
    assert result.winner is b
    assert result.rung is Rung.LLM


# ---------------------------------------------------------------------------
# Rung (d): CHEAP LLM JUDGE
# ---------------------------------------------------------------------------


def test_llm_judge_only_runs_when_still_tied_after_vlm():
    """Critic matches BOTH (still tied) -> LLM judge breaks it. The critic ran
    (it's enabled) and then the LLM ran exactly once per remaining candidate."""
    a = _ok(code="A", glb_path="/a.glb", stl_path="/a.stl")
    b = _ok(code="B", glb_path="/b.glb", stl_path="/b.stl")
    critic = _SpyCritic({"/a.stl": True, "/b.stl": True})  # both match -> tie
    provider = _SpyProvider({"A": "3", "B": "7"})
    result = select_winner([a, b], intent="a bracket", critic=critic, provider=provider)
    assert result.winner is b
    assert result.rung is Rung.LLM
    assert len(critic.calls) == 2
    assert len(provider.calls) == 2  # one score per remaining candidate


def test_llm_judge_not_called_when_no_provider():
    """No provider and still tied after cheaper rungs -> the judge falls back to
    a deterministic order rather than crashing; no LLM call happens."""
    a = _ok(code="A")
    b = _ok(code="B")
    result = select_winner([a, b], intent="a bracket")  # no critic, no provider
    assert result.winner is a  # deterministic fallback: first candidate
    assert result.no_winner is False


def test_the_rung_hands_the_adapter_a_slug_it_can_resolve():
    """The contract every stub in this suite hides.

    Each other rung-(d) test replaces ``complete()`` wholesale and never looks at
    ``model``, so the ladder stayed green while production could not run the rung
    at all: the judge was resolving the slug to a vendor id and handing the adapter
    a value it resolves itself, which raises for an unknown model. This drives a
    REAL adapter and stops at its model-resolution step, so a regression here fails
    the suite rather than the next paid eval run.
    """
    from cadless.config import settings as live_settings
    from cadless.llm.providers import anthropic as anthropic_adapter

    seen: list[str] = []

    class TransportlessAnthropic(anthropic_adapter.AnthropicChatProvider):
        """The real adapter, stopped just before the network."""

        def complete(self, *, model, system, user, temperature=None) -> str:
            # Raises exactly as the adapter would on a model it cannot map.
            anthropic_adapter._resolve_api_model(model)
            seen.append(model)
            return "5"

    a, b = _ok(code="A"), _ok(code="B")

    result = select_winner([a, b], intent="a bracket", provider=TransportlessAnthropic())

    assert seen == [live_settings.bedrock_fast_model_slug] * 2
    assert result.rung is Rung.LLM
    assert result.decided is True


def test_an_unreachable_provider_does_not_claim_the_llm_rung():
    """A rung that decided nothing must not be reported as having decided.

    The rung a selection carries is read as evidence that the rung is alive, so a
    provider that raises on every candidate has to fall through rather than
    reporting LLM — otherwise a dead provider is indistinguishable from a working
    one that happened to score every candidate equally.
    """

    class DeadProvider:
        def __init__(self):
            self.calls = 0

        def complete(self, **kw):
            self.calls += 1
            raise RuntimeError("judge model unreachable")

    a, b = _ok(code="A"), _ok(code="B")
    provider = DeadProvider()

    result = select_winner([a, b], intent="a bracket", provider=provider)

    assert provider.calls == 2  # it was genuinely tried, once per candidate
    assert result.decided is False  # ...and did not get to claim the decision
    assert result.winner is a  # deterministic fallback, as with no provider at all


def test_a_provider_that_answers_keeps_the_llm_rung_even_when_it_scores_zero():
    """Answering "0" is a judgement; failing to answer is not. Only the second falls
    through, so a model that genuinely rates everything worthless still counts."""
    a, b = _ok(code="A"), _ok(code="B")
    provider = _SpyProvider({"A": "0", "B": "0"})

    result = select_winner([a, b], intent="a bracket", provider=provider)

    assert result.rung is Rung.LLM
    assert len(provider.calls) == 2


def test_one_reachable_score_is_enough_to_decide():
    """A partial outage still yields a real comparison: the candidates that scored
    are ranked above the ones the provider could not answer for."""

    class FlakyProvider:
        def complete(self, *, model, system, user, temperature=None) -> str:
            if "B" in user:
                return "9"
            raise RuntimeError("transient")

    a, b = _ok(code="A"), _ok(code="B")

    result = select_winner([a, b], intent="a bracket", provider=FlakyProvider())

    assert result.rung is Rung.LLM
    assert result.winner is b


def test_a_scored_zero_still_beats_a_candidate_that_could_not_be_scored():
    """The boundary the previous test's score of 9 never reaches.

    "The model rated this worthless" and "the model never saw this" are different
    judgements, so they must not share a sort key — otherwise the unscorable
    candidate wins any tie against a genuine 0, which is the opposite of what the
    ladder claims to do.
    """

    class HalfDeadProvider:
        def complete(self, *, model, system, user, temperature=None) -> str:
            if "A" in user:
                raise RuntimeError("unreachable for this one")
            return "0"

    a, b = _ok(code="A"), _ok(code="B")  # a is unscorable, b genuinely scores 0

    result = select_winner([a, b], intent="a bracket", provider=HalfDeadProvider())

    assert result.rung is Rung.LLM
    assert result.winner is b
    assert result.ranking == [b, a]


def test_a_rung_that_only_narrowed_is_not_reported_as_having_decided():
    """The same dishonesty rung (d) refuses, one rung up.

    An assertions tie narrows the field without settling it, so input order picks
    the winner. Attributing that selection to the assertions rung would inflate a
    reported distribution with choices no rung actually made.
    """
    a, b = _ok(code="A"), _ok(code="B")
    # Both candidates fail the same assertion, so the rung narrows to two and ties.
    same_signature = GeometrySignature(volume=1.0, bbox=(1, 1, 1), part_count=9)

    result = select_winner(
        [a, b],
        intent="a bracket",
        assertions=GeometryAssertions(expected_part_count=1),
        signature_of=lambda c: same_signature,
    )

    assert result.rung is Rung.ASSERTIONS  # it did narrow, and that stays inspectable
    assert result.decided is False  # ...but it did not choose
    assert result.winner is a


def test_ranking_is_returned_for_inspection():
    winner = _ok(code="W")
    result = select_winner([_bad(), winner], intent="a bracket")
    assert result.winner is winner
    assert winner in result.ranking
    assert result.ranking[0] is winner  # winner ranked first


def test_a_build_whose_parts_were_found_wanting_ranks_below_one_whose_do_not():
    """Handed over with its verdict, it executed; a sound one is the better answer."""
    wanting = _ok(code="A", assembly={"ok": False, "failures": ["share"], "measured": True})
    sound = _ok(code="B", assembly={"ok": True, "measured": True})

    result = select_winner(
        [wanting, sound], intent="a bracket", critic=_NeverCritic(), provider=_NeverProvider()
    )

    assert result.winner is sound
    assert result.rung is Rung.FILTER


def test_a_candidate_kept_in_its_solids_is_shown_to_the_critic(monkeypatch):
    import contextlib

    from cadless import judge

    at = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    parts = [
        {"index": n, "name": f"p{n}", "path": [], "color": None, "solid": 0, "location": at}
        for n in range(2)
    ]
    shown = []
    monkeypatch.setattr(
        judge, "critique_subject", lambda path, _parts: contextlib.nullcontext(path)
    )
    a = _ok(code="A", assembly_glb_path="/a/assembly.glb", parts=parts)
    b = _ok(code="B", assembly_glb_path="/b/assembly.glb", parts=parts)
    critic = _SpyCritic({"/a/assembly.glb": True, "/b/assembly.glb": False})
    shown = critic.calls

    result = select_winner([a, b], intent="a bracket", critic=critic, provider=_NeverProvider())

    assert shown == ["/a/assembly.glb", "/b/assembly.glb"]
    assert result.winner is a
