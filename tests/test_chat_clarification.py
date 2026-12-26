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


_ONE = [{"text": "PLA or PETG?"}]
_PLA = {"answers": [{"question": "PLA or PETG?", "answer": "PLA"}]}


@pytest.mark.parametrize("answered", [_PLA, {"message": "PLA"}])
def test_an_answer_that_names_no_flag_keeps_the_asking_turn_s(client, monkeypatch, answered):
    monkeypatch.setattr(chat.settings, "assembly_enabled", True)
    pid, _, pipeline = _asked(client, monkeypatch, _ONE, after=[_BUILD], assembly=True)

    # Sent with no flag at all, as a tapped chip or a form of another client is.
    _post(client, pid, **answered)

    assert pipeline.assemblies and pipeline.assemblies[-1] is not None


@pytest.mark.parametrize("answered", [_PLA, {"message": "never mind, make a cube"}])
def test_a_flag_the_turn_sends_switched_off_stays_off(client, monkeypatch, answered):
    # A client that sends its toggles says what this turn asks: a message typed
    # with the toggle off is not made an assembly by the question before it.
    monkeypatch.setattr(chat.settings, "assembly_enabled", True)
    pid, _, pipeline = _asked(client, monkeypatch, _ONE, after=[_BUILD], assembly=True)

    _post(client, pid, assembly=False, forge=False, **answered)

    assert pipeline.assemblies == [None]


class _FailsOnce(ScriptedProvider):
    """A scripted provider whose ``failing`` call raises, as a provider outage does."""

    def __init__(self, turns, *, failing: int | tuple[int, ...]) -> None:
        super().__init__(turns)
        self._failing = (failing,) if isinstance(failing, int) else failing

    def stream_turn(self, **kwargs):
        if len(self.calls) in self._failing:
            self.calls.append(kwargs)
            raise RuntimeError("the provider is away")
        yield from super().stream_turn(**kwargs)


def _answered_and_failed(client, monkeypatch):
    """A project whose form was answered on a turn that then failed, stored rows and all."""
    monkeypatch.setattr(chat.settings, "assembly_enabled", True)
    provider = _FailsOnce(
        [_clarify_turn(tool_use_id="tu-1", questions=_ONE), _BUILD, _text_turn("Done.")],
        failing=1,
    )
    pipeline = StubPipeline()
    _install(monkeypatch, provider, pipeline=pipeline)
    pid = client.post("/projects", json={"name": "P"}).json()["id"]
    _post(client, pid, message="make a bolt", assembly=True)
    failed = _post(client, pid, **_PLA)
    assert [e["event"] for e in failed][-1] == "error"
    return pid, pipeline


def test_a_form_whose_turn_failed_can_be_sent_again(client, store, monkeypatch):
    pid, pipeline = _answered_and_failed(client, monkeypatch)
    assert [row.role for row in _messages(store, pid)] == ["user", "assistant"] * 2

    events = _post(client, pid, **_PLA)

    assert [e["event"] for e in events][-1] == "turn_end"
    assert _messages(store, pid)[4].content == "PLA"
    # and still as the assembly the asking turn was
    assert pipeline.assemblies and pipeline.assemblies[-1] is not None


def test_a_form_is_not_answered_past_a_typed_turn(client, store, monkeypatch):
    pid, _ = _answered_and_failed(client, monkeypatch)
    _post(client, pid, message="never mind, make a cube")

    events = _post(client, pid, **_PLA)

    assert [e["event"] for e in events] == ["error"]
    assert "no question waiting" in events[0]["detail"]


def test_a_form_is_not_answered_again_once_its_turn_ran(client, store, monkeypatch):
    # Answered, and the turn ran to its end: the same form sent again is a
    # reply to a question nobody is waiting on.
    pid, provider, _ = _asked(client, monkeypatch, _ONE)
    assert [e["event"] for e in _post(client, pid, **_PLA)][-1] == "turn_end"
    assert _messages(store, pid)[3].status == "ok"

    events = _post(client, pid, **_PLA)

    assert [e["event"] for e in events] == ["error"]
    assert "no question waiting" in events[0]["detail"]
    assert len(provider.calls) == 2


def test_a_form_whose_turn_failed_twice_can_still_be_sent_again(client, store, monkeypatch):
    provider = _FailsOnce(
        [_clarify_turn(tool_use_id="tu-1", questions=_ONE), _text_turn("Done.")], failing=(1, 2)
    )
    _install(monkeypatch, provider, pipeline=StubPipeline())
    pid = client.post("/projects", json={"name": "P"}).json()["id"]
    _post(client, pid, message="make a bolt")
    for _ in range(2):
        assert [e["event"] for e in _post(client, pid, **_PLA)][-1] == "error"

    assert [e["event"] for e in _post(client, pid, **_PLA)][-1] == "turn_end"


def test_a_question_is_not_answerable_past_typed_turns_that_failed(client, store, monkeypatch):
    # Only a turn filed from the form's own answers is the same reply sent
    # again; a message typed since has moved the conversation on, failed or not.
    provider = _FailsOnce(
        [_clarify_turn(tool_use_id="tu-1", questions=_ONE), _text_turn("Done.")],
        failing=(1, 2, 3),
    )
    _install(monkeypatch, provider, pipeline=StubPipeline())
    pid = client.post("/projects", json={"name": "P"}).json()["id"]
    _post(client, pid, message="make a bolt")
    for typed in ("a cube instead", "a sphere then", "anything at all"):
        assert [e["event"] for e in _post(client, pid, message=typed)][-1] == "error"

    events = _post(client, pid, **_PLA)

    assert [e["event"] for e in events] == ["error"]
    assert "no question waiting" in events[0]["detail"]
    assert len(provider.calls) == 4


def test_a_question_asked_by_a_turn_that_ended_on_a_failure_is_the_one_answered(
    client, store, monkeypatch
):
    # The answer's turn built, failed, and asked again: its reply is stored as
    # failed and holds the new question, which is the one on screen.
    again = [{"text": "Hex or socket head?", "options": ["hex", "socket"]}]
    provider = ScriptedProvider(
        [
            _clarify_turn(tool_use_id="tu-1", questions=_ONE),
            _BUILD,
            _clarify_turn(tool_use_id="tu-3", questions=again),
            _text_turn("Done."),
        ]
    )
    _install(monkeypatch, provider, pipeline=StubPipeline(ok=False, error="it did not build"))
    pid = client.post("/projects", json={"name": "P"}).json()["id"]
    _post(client, pid, message="make a bolt")
    _post(client, pid, **_PLA)
    reply = _messages(store, pid)[3]
    assert reply.status == "error"
    assert [b.input["questions"][0]["text"] for b in reply.blocks if b.kind == "clarification"] == [
        "Hex or socket head?"
    ]

    older = _post(client, pid, **_PLA)
    assert [e["event"] for e in older] == ["error"]
    assert "did not ask" in older[0]["detail"]

    newer = _post(client, pid, answers=_answers(("Hex or socket head?", "hex")))
    assert [e["event"] for e in newer][-1] == "turn_end"
    assert _messages(store, pid)[4].content == "hex"


def test_a_turn_filed_from_a_form_is_marked_as_one_and_reads_as_its_words(
    client, store, monkeypatch
):
    pid, provider, _ = _asked(client, monkeypatch, _ONE)
    _post(client, pid, **_PLA)
    _post(client, pid, message="thanks")

    filed = _messages(store, pid)[2]
    assert [b.input for b in filed.blocks if b.kind == "clarification"] == [
        {"answers": [{"question": "PLA or PETG?", "answer": "PLA"}]}
    ]
    # What a later turn and a reloaded transcript read is the words alone.
    assert _said(provider.calls[-1]["messages"][2]) == "PLA"
    shown = client.get(f"/projects/{pid}/messages").json()[2]
    assert [b["text"] for b in shown["blocks"] if b["kind"] == "text"] == ["PLA"]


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
    asking = {"turn": {"assembly": True, "forge": True}}
    flags = chat._kept_flags(chat.ChatRequest(message="mm"), asking)
    assert (flags.assembly, flags.forge) == (True, True)
    # each flag on its own: the one the turn names is the turn's
    mixed = chat._kept_flags(chat.ChatRequest(message="mm", forge=False), asking)
    assert (mixed.assembly, mixed.forge) == (True, False)
    plain = chat._kept_flags(chat.ChatRequest(message="mm", forge=True), {"turn": "yes"})
    assert (plain.assembly, plain.forge) == (False, True)


# --- the lengths the user is taken to have given ------------------------------

_SIZED = _tool_turn(
    tool_use_id="tu-2",
    name="generate_model",
    tool_input={"spec": "a plate", "requested_mm": [60, 40, 2.5]},
)
_PLATE = _answers(
    ("Metric or imperial?", "mm"),
    ("Through-hole or blind?", "60 x 40 mm"),
    ("What is it for?", "Decide for me"),
)


def test_a_form_s_numbering_backs_no_side_of_the_build_it_answers(client, monkeypatch):
    # The message is filed "1. mm / 2. 60 x 40 mm / 3. Decide for me". Read as
    # lengths, its 1, 2 and 3 would back a 2.5 mm thickness nobody gave, and a
    # build away from it would be refused.
    monkeypatch.setattr(chat.settings, "assembly_enabled", True)
    pid, _, pipeline = _asked(client, monkeypatch, after=[_SIZED], assembly=True)

    _post(client, pid, answers=_PLATE)

    assert pipeline.assemblies[-1].requested_mm == (60.0, 40.0)


def test_a_form_s_numbering_backs_no_side_of_a_later_turn_s_build(client, monkeypatch):
    monkeypatch.setattr(chat.settings, "assembly_enabled", True)
    pid, _, pipeline = _asked(
        client, monkeypatch, after=[_text_turn("Noted."), _SIZED], assembly=True
    )
    _post(client, pid, answers=_PLATE, message="rounded corners")

    _post(client, pid, message="go ahead", assembly=True)

    assert pipeline.assemblies[-1].requested_mm == (60.0, 40.0)


class _Row:
    def __init__(self, content, mark=None, role="user"):
        self.role, self.content, self.version_id = role, content, None
        self.blocks = (
            [chat.ContentBlock(kind="clarification", input=mark)] if mark is not None else []
        )


@pytest.mark.parametrize(
    ("row", "heard"),
    [
        # typed: every number is the user's
        (_Row("1. a plate 60 x 40 mm\n2. make it 3 thick"), [1.0, 60.0, 40.0, 2.0, 3.0]),
        # a form: the answers, and what was typed beside them, without the numbering
        (
            _Row(
                "1. PETG\n2. 60 x 40 mm\n\n5 mm corners",
                {
                    "answers": [
                        {"question": "A?", "answer": "PETG"},
                        {"question": "B?", "answer": "60 x 40 mm"},
                    ],
                    "typed": "5 mm corners",
                },
            ),
            [60.0, 40.0, 5.0],
        ),
        # an answer that is itself a numbered line keeps its own number
        (
            _Row("3 holes", {"answers": [{"question": "How many?", "answer": "3 holes"}]}),
            [3.0],
        ),
        # a mark of another shape says nothing the user gave
        (_Row("1. x\n2. y", {"answers": [{"question": "A?"}, "b", {"answer": 7}]}), []),
    ],
    ids=["typed", "a form", "one answer", "an unreadable mark"],
)
def test_the_lengths_a_row_gives_are_read_from_its_answers_not_their_numbers(row, heard):
    assert chat._earlier_lengths([row], None) == heard


def test_what_is_heard_of_a_form_is_its_answers_and_what_was_typed_beside_them():
    body = chat.ChatRequest(
        message=" 5 mm corners ",
        answers=[
            {"question": "A?", "answer": "PETG"},
            {"question": "B?", "answer": "60 x 40 mm"},
        ],
    )
    assert chat._heard_text(body) == "PETG\n60 x 40 mm\n\n5 mm corners"
    assert chat.heard_lengths([], chat._heard_text(body)) == [60.0, 40.0, 5.0]
    typed = chat.ChatRequest(message="1. a 60 mm cube")
    assert chat._heard_text(typed) == "1. a 60 mm cube"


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
        {"answers": [{"question": "Q?", "answer": " \t\n "}]},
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


def test_every_question_asked_can_be_answered_through_the_form():
    # An answer is refused past 2,000 characters and where it is blank, so a
    # question or an option of either kind would be one no form could send.
    asked = _normalize_questions(
        [
            {"text": "Q" * 2500, "options": ["  ", "", "ok", " padded ", "o" * 2500, 7]},
            {"text": "Only blanks?", "options": [" ", "\t"], "recommended": " "},
        ]
    )
    assert asked == [
        {"text": "Q" * 2000, "options": ["ok", "padded", "o" * 2000, "7"]},
        {"text": "Only blanks?"},
    ]
    for question in asked:
        for option in question.get("options", ["free text"]):
            chat.ClarificationAnswer(question=question["text"], answer=option)


def test_a_recommended_option_is_matched_as_it_is_kept():
    asked = _normalize_questions([{"text": "A?", "options": [" x ", "y"], "recommended": " x "}])
    assert asked == [{"text": "A?", "options": ["x", "y"], "recommended": "x"}]
