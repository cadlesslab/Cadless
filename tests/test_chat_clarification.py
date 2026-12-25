"""A clarification answered as one form: the answers on the chat request, the
question and its answer in the replayed history, and the asking turn's flags kept."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import backend.routers.chat as chat
from backend.app import create_app
from cadless.agent import _normalize_questions
from cadless.store import Store
from tests.chat_api_helpers import (
    ScriptedProvider,
    StubPipeline,
    _clarify_turn,
    _events,
    _install,
    _messages,
    _text_turn,
    _tool_turn,
)


@pytest.fixture
def store(tmp_path):
    return Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "artifacts")


@pytest.fixture
def client(store):
    with TestClient(create_app(store=store)) as c:
        yield c


_THREE = [
    {"text": "Metric or imperial?", "options": ["mm", "in"], "recommended": "mm"},
    {"text": "Through-hole or blind?", "options": ["through", "blind"]},
    {"text": "What is it for?"},
]

_BUILD = _tool_turn(tool_use_id="tu-2", name="generate_model", tool_input={"spec": "a bolt"})


def _post(client, pid, **body):
    with client.stream("POST", f"/projects/{pid}/chat", json=body) as r:
        assert r.status_code == 200, r.read()
        return _events("".join(r.iter_text()))


def _asked(client, monkeypatch, questions=_THREE, *, after=(), **first):
    """A project whose last reply asked ``questions``; the provider and the pipeline."""
    provider = ScriptedProvider(
        [_clarify_turn(tool_use_id="tu-1", questions=questions), *after, _text_turn("Done.")]
    )
    pipeline = StubPipeline()
    _install(monkeypatch, provider, pipeline=pipeline)
    pid = client.post("/projects", json={"name": "P"}).json()["id"]
    _post(client, pid, **{"message": "make a bolt", **first})
    return pid, provider, pipeline


def _said(message) -> str:
    return "\n".join(block.text or "" for block in message.content)


def _answers(*pairs):
    return [{"question": question, "answer": answer} for question, answer in pairs]


def test_three_questions_are_answered_in_one_turn(client, store, monkeypatch):
    pid, provider, _ = _asked(client, monkeypatch)
    answers = _answers(
        ("Metric or imperial?", "mm"),
        ("Through-hole or blind?", "blind"),
        ("What is it for?", "a shelf bracket"),
    )

    events = _post(client, pid, answers=answers)

    assert [e["event"] for e in events][-1] == "turn_end"
    # One user turn holds all three, numbered as the questions were.
    rows = _messages(store, pid)
    assert [row.role for row in rows] == ["user", "assistant", "user", "assistant"]
    assert rows[2].content == "1. mm\n2. blind\n3. a shelf bracket"
    assert len(provider.calls) == 2


def test_the_next_turn_s_history_holds_each_question_with_its_answer(client, monkeypatch):
    pid, provider, _ = _asked(client, monkeypatch)
    _post(
        client,
        pid,
        message="and make it stainless",
        answers=_answers(("Through-hole or blind?", "blind"), ("Metric or imperial?", "mm")),
    )

    sent = provider.calls[-1]["messages"]
    assert [message.role for message in sent] == ["user", "assistant", "user"]
    assert _said(sent[1]) == (
        "I asked:\n"
        "1. Metric or imperial? (options: mm / in; recommended: mm)\n"
        "2. Through-hole or blind? (options: through / blind)\n"
        "3. What is it for?"
    )
    # By the question's number whatever order they were sent in, a question
    # left unanswered keeping its number, and what was typed beside them last.
    assert _said(sent[2]) == "1. mm\n2. blind\n\nand make it stainless"


def test_one_answer_to_one_question_reads_as_the_reply_it_is(client, store, monkeypatch):
    pid, _, _ = _asked(client, monkeypatch, [{"text": "PLA or PETG?", "options": ["PLA", "PETG"]}])
    _post(client, pid, answers=_answers(("PLA or PETG?", "PETG")))
    assert _messages(store, pid)[2].content == "PETG"


def test_a_client_that_posts_a_bare_option_text_keeps_working(client, store, monkeypatch):
    pid, provider, _ = _asked(client, monkeypatch)
    events = _post(client, pid, message="mm")
    assert [e["event"] for e in events][-1] == "turn_end"
    assert _messages(store, pid)[2].content == "mm"
    assert _said(provider.calls[-1]["messages"][2]) == "mm"


@pytest.mark.parametrize("answered", [{"answers": None}, {"message": "PLA"}])
def test_an_answer_keeps_the_assembly_flag_of_the_message_it_answers(client, monkeypatch, answered):
    monkeypatch.setattr(chat.settings, "assembly_enabled", True)
    one = [{"text": "PLA or PETG?"}]
    pid, _, pipeline = _asked(client, monkeypatch, one, after=[_BUILD], assembly=True)
    if "answers" in answered:
        answered = {"answers": _answers(("PLA or PETG?", "PLA"))}

    # Sent with the toggle off, as a tapped chip or a form of another client is.
    _post(client, pid, assembly=False, **answered)

    assert pipeline.assemblies and pipeline.assemblies[-1] is not None


def test_a_turn_that_did_not_ask_for_an_assembly_is_not_made_one_by_its_answer(client, monkeypatch):
    monkeypatch.setattr(chat.settings, "assembly_enabled", True)
    one = [{"text": "PLA or PETG?"}]
    pid, _, pipeline = _asked(client, monkeypatch, one, after=[_BUILD])
    _post(client, pid, answers=_answers(("PLA or PETG?", "PLA")))
    assert pipeline.assemblies == [None]


def test_the_flags_of_the_asking_turn_are_kept_with_its_questions(client, store, monkeypatch):
    monkeypatch.setattr(chat.settings, "assembly_enabled", True)
    pid, _, _ = _asked(client, monkeypatch, assembly=True, forge=True)
    (asked,) = [b for b in _messages(store, pid)[1].blocks if b.kind == "clarification"]
    assert asked.input["turn"] == {"assembly": True, "forge": True}
    # and through a second question asked of the answer, sent with both off
    flags = chat._kept_flags(
        chat.ChatRequest(message="mm"), {"turn": {"assembly": True, "forge": True}}
    )
    assert (flags.assembly, flags.forge) == (True, True)
    plain = chat._kept_flags(chat.ChatRequest(message="mm", forge=True), {"turn": "yes"})
    assert (plain.assembly, plain.forge) == (False, True)


@pytest.mark.parametrize(
    ("answers", "said"),
    [
        (_answers(("Which colour?", "red")), "did not ask"),
        (
            _answers(("Metric or imperial?", "mm"), ("Metric or imperial?", "in")),
            "did not ask",
        ),
    ],
)
def test_answers_to_questions_that_were_not_asked_are_refused_before_the_turn_starts(
    client, store, monkeypatch, answers, said
):
    pid, provider, _ = _asked(client, monkeypatch)
    events = _post(client, pid, answers=answers)
    assert [e["event"] for e in events] == ["error"]
    assert said in events[0]["detail"]
    assert len(_messages(store, pid)) == 2
    assert len(provider.calls) == 1


def test_answers_with_no_question_pending_are_refused(client, monkeypatch):
    provider = ScriptedProvider([_text_turn("Done.")])
    _install(monkeypatch, provider, pipeline=StubPipeline())
    pid = client.post("/projects", json={"name": "P"}).json()["id"]
    events = _post(client, pid, answers=_answers(("Metric or imperial?", "mm")))
    assert [e["event"] for e in events] == ["error"]
    assert provider.calls == []


@pytest.mark.parametrize(
    "body",
    [
        {"answers": _answers(*[("Q?", "a")] * 4)},
        {"answers": [{"question": "Q?", "answer": ""}]},
        {"answers": [{"question": "Q?", "answer": "a", "extra": 1}]},
        {"answers": [{"question": "Q?", "answer": "a" * 2001}]},
        {"answers": []},
    ],
)
def test_answers_no_form_sends_are_refused_at_the_boundary(client, body):
    pid = client.post("/projects", json={"name": "P"}).json()["id"]
    assert client.post(f"/projects/{pid}/chat", json=body).status_code == 422


def test_a_recommended_option_is_kept_only_where_it_is_one_of_the_options():
    asked = _normalize_questions(
        [
            {"text": "A?", "options": ["x", "y"], "recommended": "y"},
            {"text": "B?", "options": ["x", "y"], "recommended": "z"},
            {"text": "C?", "recommended": "x"},
            {"text": "D?", "options": ["x"], "recommended": 3},
        ]
    )
    assert asked == [
        {"text": "A?", "options": ["x", "y"], "recommended": "y"},
        {"text": "B?", "options": ["x", "y"]},
        {"text": "C?"},
    ]
