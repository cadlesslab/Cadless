"""A kit's leaves built side by side on the worker, and stored solids measured side by side.

What the worker plans is held here: never more together than its memory has
room for; a leaf that failed in company, for a reason its company could have
caused, named to be built again alone; and a leaf built alone answered for good.
"""

from __future__ import annotations

import base64
import os
import threading
import time

import pytest
from build123d import Box
from fastapi.testclient import TestClient

from cadless import worker
from cadless.assembly_tree import bake
from cadless.config import Settings
from cadless.solid_bytes import encode
from cadless.solid_store import kit_of
from cadless.worker import build_leaves_locally, measure_each_locally
from tests.measuring import measures
from tests.test_worker_items import _GIB, _MIB, _cgroup, _slot
from worker import service

_RECIPE = "from build123d import Box\nparams = {'w': 3.0}\nresult = Box(params['w'], 1, 1)\n"


def _leaves(count: int) -> list[dict]:
    return [
        {"key": f"{n:064x}", "recipe": _RECIPE, "params": {"w": float(n)}} for n in range(count)
    ]


def _children(monkeypatch, outcome=None, *, takes=0.0):
    """Each leaf's child stood in for: ``outcome(w, budget)`` is what it leaves, as
    ``(solid or why not, timed out, what was seen)``; a solid where there is none.
    What ran is recorded as ``(w, budget)``, with the most that ran at once."""
    ran = {"asked": [], "most": 0, "now": 0}
    lock = threading.Lock()

    def built(recipe, params, *, budget, seen, **_):
        with lock:
            ran["asked"].append((params["w"], budget))
            ran["now"] += 1
            ran["most"] = max(ran["most"], ran["now"])
        try:
            time.sleep(takes)
            made, timed_out, saw = (
                (b"solid %d" % params["w"], False, {"peak": 400 * _MIB})
                if outcome is None
                else outcome(params["w"], budget)
            )
            seen.update(saw)
            return made, timed_out
        finally:
            with lock:
                ran["now"] -= 1

    monkeypatch.setattr(worker, "_build_leaf", built)
    return ran


def _plan(monkeypatch, slots: int, budget: int) -> None:
    monkeypatch.setattr(worker, "_leaf_shares", lambda config, wanted: (min(slots, wanted), budget))


def _built(tmp_path, leaves, **given):
    config = Settings(worker_url="", worker_leaf_memory_bytes=2 * _GIB, exec_timeout_secs=60)
    tmp_path.mkdir(exist_ok=True)
    return build_leaves_locally(leaves, export_dir=str(tmp_path), config=config, **given)


def test_leaves_are_built_side_by_side_as_planned_and_each_written_for_the_api(
    tmp_path, monkeypatch
):
    _plan(monkeypatch, 2, 2 * _GIB)
    ran = _children(monkeypatch, takes=0.05)

    result = _built(tmp_path, _leaves(5))

    assert result.ok and ran["most"] == 2
    assert [(s["hit"], s["error"], s["again"]) for s in result.solids] == [(False, None, None)] * 5
    assert sorted(os.listdir(tmp_path)) == [f"leaf_{n}.brep" for n in range(5)]
    assert (tmp_path / "leaf_3.brep").read_bytes() == b"solid 3"
    assert all(s["toolchain"] for s in result.solids)


def test_a_leaf_at_its_memory_beside_others_is_named_to_be_built_again_and_alone_is_not(
    tmp_path, monkeypatch
):
    _plan(monkeypatch, 2, 2 * _GIB)
    out_of_memory = lambda w, budget: (  # noqa: E731
        ("SIGSEGV: a crash, or past its memory limit", False, {"memory": True, "peak": _GIB})
        if w == 1.0
        else (b"solid", False, {"peak": 400 * _MIB})
    )
    _children(monkeypatch, out_of_memory)

    beside = _built(tmp_path / "a", _leaves(3))
    alone = _built(tmp_path / "b", _leaves(3)[1:2])
    one_at_a_time = _built(tmp_path / "c", _leaves(3), alone=True)

    assert not beside.ok
    assert [s["again"] for s in beside.solids] == [None, "memory", None]
    assert beside.solids[1]["peak"] == _GIB
    assert sorted(os.listdir(tmp_path / "a")) == ["leaf_0.brep", "leaf_2.brep"]
    # Alone it had a leaf's whole budget and no company: what it did is final.
    assert [s["again"] for s in alone.solids] == [None]
    assert "past its memory limit" in alone.solids[0]["error"]
    assert [s["again"] for s in one_at_a_time.solids] == [None, None, None]


def test_leaves_sharing_a_budget_hold_themselves_to_the_share_and_alone_to_the_whole(
    tmp_path, monkeypatch
):
    _plan(monkeypatch, 2, _GIB)
    ran = _children(monkeypatch)

    _built(tmp_path / "a", _leaves(3))
    shared = sorted(ran["asked"])
    ran["asked"].clear()
    _built(tmp_path / "b", _leaves(3), alone=True)
    _built(tmp_path / "c", _leaves(1))

    assert shared == [(0.0, _GIB), (1.0, _GIB), (2.0, _GIB)]
    assert sorted(ran["asked"]) == [(0.0, 2 * _GIB)] * 2 + [(1.0, 2 * _GIB), (2.0, 2 * _GIB)]


@pytest.mark.parametrize(
    ("peak", "kept"),
    [
        (worker._KERNEL_BYTES + 767 * _MIB, True),
        (worker._KERNEL_BYTES + 768 * _MIB, False),
        (None, False),
    ],
    ids=["well inside its share", "close to its share", "no peak said"],
)
def test_a_leaf_built_on_a_share_of_the_budget_is_kept_only_well_inside_it(
    tmp_path, monkeypatch, peak, kept
):
    # A recipe can meet its limit and go on to another solid than it builds
    # with a leaf's whole budget: one that came close is built again alone.
    _plan(monkeypatch, 2, _GIB)
    _children(monkeypatch, lambda w, budget: (b"solid", False, {"peak": peak}))

    result = _built(tmp_path, _leaves(2))

    assert [s["again"] for s in result.solids] == [None if kept else "memory"] * 2
    assert len(os.listdir(tmp_path)) == (2 if kept else 0)
    assert result.ok is kept


def test_a_leaf_close_to_a_whole_budget_is_kept(tmp_path, monkeypatch):
    _plan(monkeypatch, 2, 2 * _GIB)
    _children(monkeypatch, lambda w, budget: (b"solid", False, {"peak": 3 * _GIB}))

    assert _built(tmp_path, _leaves(2)).ok


def test_past_its_seconds_a_request_starts_no_further_leaf_but_always_starts_its_slots(
    tmp_path, monkeypatch
):
    _plan(monkeypatch, 2, 2 * _GIB)
    ran = _children(monkeypatch, takes=0.3)

    result = _built(tmp_path, _leaves(6), lasting=0.0001)

    assert sorted(w for w, _ in ran["asked"]) == [0.0, 1.0]
    assert [s["again"] for s in result.solids] == [None, None, "later", "later", "later", "later"]
    assert sorted(os.listdir(tmp_path)) == ["leaf_0.brep", "leaf_1.brep"]


@pytest.mark.parametrize(
    ("saw", "timed_out", "again"),
    [({}, True, "clock"), ({"room": True}, False, "room"), ({}, False, None)],
    ids=["cut by the clock they share", "past the bytes they share", "its own failure"],
)
def test_what_company_could_have_caused_is_tried_again_and_a_leaf_s_own_failure_is_not(
    tmp_path, monkeypatch, saw, timed_out, again
):
    _plan(monkeypatch, 1, 2 * _GIB)
    _children(monkeypatch, lambda w, budget: ("not built", timed_out, saw))

    several = _built(tmp_path / "a", _leaves(2))
    one = _built(tmp_path / "b", _leaves(1))

    assert [s["again"] for s in several.solids] == [again, again]
    assert [s["again"] for s in one.solids] == [None]
    assert one.timed_out is timed_out and several.timed_out is (timed_out and again is None)


@pytest.mark.parametrize(
    ("budget", "room", "planned"),
    [
        (_GIB, 2 * _slot(8), (2, _GIB)),
        (3 * _GIB, 2 * (_slot(8) - _GIB) + 2 * _GIB, (2, _GIB)),
        (3 * _GIB, 2 * (_slot(8) - _GIB) + _GIB, (2, 512 * _MIB)),
        (3 * _GIB, 2 * (_slot(8) - _GIB) + _GIB - 2, (1, 3 * _GIB)),
        (3 * _GIB, 2 * (_slot(8) + 2 * _GIB), (2, 3 * _GIB)),
    ],
    ids=[
        "two at the whole budget",
        "room for two at a third of it",
        "the least a share may be",
        "under the least: one at the whole budget",
        "what fits at the whole budget is not cut",
    ],
)
def test_leaves_share_the_budget_only_where_no_two_fit_at_the_whole_of_it(
    tmp_path, monkeypatch, budget, room, planned
):
    monkeypatch.setattr(worker, "_HOLDS", True)
    monkeypatch.setattr(worker, "_processors", lambda quota_file: 8)
    config = Settings(worker_leaf_memory_bytes=budget, worker_file_max_bytes=64 * _MIB)
    files = _cgroup(tmp_path, memory_max=str(room))

    assert worker._leaf_shares(config, 2, **files) == planned
    # Never more together than fits: the slots at their budget are within the room.
    slots, share = planned
    assert slots == 1 or slots * (_slot(8) - _GIB + share) <= room
    # A plan that is to change nothing of what a leaf is built with never shares.
    assert worker._leaf_shares(config, 2, **files, whole=True)[1] == budget


def test_the_routes_refuse_what_is_no_leaf_to_build(monkeypatch, tmp_path):
    monkeypatch.setenv("CADLESS_WORKER_STAGING_DIR", str(tmp_path))
    monkeypatch.setattr(service, "_stopped", None)
    client = TestClient(service.app)
    stored = {"key": "a" * 64, "brep": "AAAA"}

    assert client.post("/leaves", json={"leaves": [stored]}).status_code == 422
    assert client.post("/leaves", json={"leaves": []}).status_code == 422
    assert client.post("/leaves", json={"leaves": _leaves(1), "lasting": 0}).status_code == 422
    assert client.post("/measures", json={"solids": ["AAAA"]}).status_code == 422


@measures
def test_solids_are_measured_apart_each_into_a_directory_of_its_own(tmp_path):
    sent = [
        base64.b64encode(encode(bake(Box(w, 2, 2).solid(), 1.0))).decode("ascii") for w in (3, 5)
    ]
    part = kit_of(b"")["parts"][0]
    config = Settings(worker_url="", exec_timeout_secs=120)

    result = measure_each_locally(
        sent, part, export_dir=str(tmp_path), scale=1.0, levels=True, config=config
    )

    assert result.ok, result.error
    assert [one["volume"] for one in result.measured] == pytest.approx([12.0, 20.0])
    for n in (0, 1):
        assert sorted(os.listdir(tmp_path / str(n))) == [
            "lod1.glb",
            "lod2.glb",
            "model.glb",
            "model.step",
        ]
        assert len(result.measured[n]["levels"]) == 3
    boxes = [one["assembly"]["placed_boxes"][0] for one in result.measured]
    assert boxes == [[-1.5, -1.0, -1.0, 1.5, 1.0, 1.0], [-2.5, -1.0, -1.0, 2.5, 1.0, 1.0]]
