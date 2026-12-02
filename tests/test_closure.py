"""A closure of items: keyed and flattened in the API, its leaves read from the store or built."""

import asyncio
import math

import pytest
from build123d import Box
from fastapi import FastAPI
from pydantic import BaseModel

from cadless import closure, worker
from cadless.assembly_tree import bake
from cadless.closure import ClosureRefused, Leaf, Members, Placement, build_closure, resolve
from cadless.config import Settings
from cadless.item_key import helpers_called, leaf_key, toolchain_identity
from cadless.solid_bytes import decode_kit, encode
from cadless.solid_store import Measured, SolidStore, Stored
from cadless.store import Store
from tests.live_server import LiveServer
from worker import reaper, service

#: A leaf: a box as wide as its one param.
BOX = "from build123d import Box\nparams = {'w': 3.0}\nresult = Box(params['w'], 1, 1)\n"

#: No turn, and a turn of a quarter about z as a pose's quaternion rounds it.
_HERE_Q = (0.0, 0.0, 0.0, 1.0)
_QUARTER = (0.0, 0.0, 0.707107, 0.707107)


def _key_of(recipe, params, types):
    toolchain = toolchain_identity(helpers_called(recipe))
    return leaf_key(recipe, params, types, toolchain), toolchain


def _resolve(items, root="root"):
    return resolve(items, root, _key_of)


def _placed(*placements):
    return Members(tuple(placements))


# --- keyed and flattened -----------------------------------------------------


def test_a_leaf_placed_twice_is_sent_once_and_placed_twice():
    resolved = _resolve(
        {
            "root": _placed(
                Placement("left", "box"), Placement("right", "box", (5, 0, 0, *_HERE_Q))
            ),
            "box": Leaf(BOX),
        }
    )

    assert len(resolved.leaves) == 1
    assert [part["solid"] for part in resolved.parts] == [0, 0]
    assert {i["solid"] for i in resolved.instances} == {resolved.leaves[0].key}


def test_two_labels_of_one_leaf_are_one_solid_and_other_params_another():
    resolved = _resolve(
        {
            "root": _placed(Placement("a", "box"), Placement("b", "same"), Placement("c", "wider")),
            "box": Leaf(BOX),
            "same": Leaf(BOX, {"w": 3}),
            "wider": Leaf(BOX, {"w": 4.0}),
        }
    )

    assert [part["solid"] for part in resolved.parts] == [0, 0, 1]
    assert [leaf.params for leaf in resolved.leaves] == [{"w": 3.0}, {"w": 4.0}]


def test_a_closure_is_flattened_to_a_kit_that_reads_back_at_its_world_placements():
    red = (1, 0, 0, 1)
    resolved = _resolve(
        {
            "root": _placed(
                Placement("body", "box"),
                Placement("axle", "axle", (10, 0, 0, *_QUARTER), red),
            ),
            "axle": _placed(Placement("wheel", "box", (5, 0, 0, *_HERE_Q))),
            "box": Leaf(BOX),
        }
    )
    stored = encode(bake(Box(3, 1, 1).solids()[0], 1.0))

    whole = decode_kit({"name": "", "solids": [stored], "parts": list(resolved.parts)})

    body, wheel = resolved.instances
    assert (body["path"], wheel["path"]) == ([], ["axle"])
    # Five along x, turned a quarter about z, is five along y.
    assert wheel["pose"] == pytest.approx([10, 5, 0, *_QUARTER], abs=1e-6)
    # Coloured where the members it sits in are placed.
    assert [part["color"] for part in resolved.parts] == [None, [1.0, 0.0, 0.0, 1.0]]
    centres = sorted((round(s.center().X, 6), round(s.center().Y, 6)) for s in whole.solids())
    assert centres == [(0.0, 0.0), (10.0, 5.0)]


def test_a_pose_rounded_off_unit_length_still_places_by_a_turn():
    # 0.707107 squared twice is a millionth past one: placed as it is, the
    # worker would refuse it as a scale.
    resolved = _resolve(
        {"root": _placed(Placement("a", "box", (0, 0, 0, *_QUARTER))), "box": Leaf(BOX)}
    )
    rows = [resolved.parts[0]["location"][at : at + 3] for at in (0, 4, 8)]

    for i, row in enumerate(rows):
        for j, other in enumerate(rows):
            assert math.fsum(a * b for a, b in zip(row, other, strict=True)) == pytest.approx(
                float(i == j), abs=1e-12
            )


@pytest.mark.parametrize(
    "items, root, said",
    [
        ({"box": Leaf(BOX)}, "root", "the root 'root' is no item"),
        ({"root": _placed(Placement("a", "gone"))}, "root", "'a' in 'root' places no item"),
        (
            {"root": _placed(Placement("a", "inner")), "inner": _placed(Placement("b", "root"))},
            "root",
            "'root' holds itself, through 'inner'",
        ),
        (
            {"root": _placed(Placement("a", "box")), "box": Leaf(BOX), "spare": Leaf(BOX)},
            "root",
            "the root does not reach 'spare'",
        ),
        (
            {"root": _placed(Placement("a", "empty")), "empty": Members(())},
            "root",
            "places nothing",
        ),
        (
            {"root": _placed(Placement("a", "box"), Placement("a", "box")), "box": Leaf(BOX)},
            "root",
            "more than one member named 'a'",
        ),
        (
            {"root": _placed(Placement("", "box")), "box": Leaf(BOX)},
            "root",
            "whose name is not 1 to",
        ),
        (
            {"root": _placed(Placement("a", "box", (0, 0, 0, 0, 0, 0, 0))), "box": Leaf(BOX)},
            "root",
            "'a' in 'root': ",
        ),
        (
            {"root": _placed(Placement("a", "box")), "box": Leaf(BOX, {"depth": 1.0})},
            "root",
            "the leaf 'box' cannot be keyed",
        ),
        (
            {"root": _placed(Placement("a", "box")), "box": Leaf("result = 1\n")},
            "root",
            "the leaf 'box' cannot be keyed",
        ),
    ],
    ids=[
        "no-root",
        "no-item",
        "cycle",
        "unreached",
        "empty",
        "two-of-one-name",
        "no-name",
        "pose",
        "params-not-in-the-literal",
        "no-params-literal",
    ],
)
def test_a_closure_that_cannot_be_built_as_given_is_refused(items, root, said):
    with pytest.raises(ClosureRefused) as refused:
        resolve(items, root, _key_of)
    assert said in str(refused.value)


def test_more_parts_than_a_build_may_have_are_refused(monkeypatch):
    monkeypatch.setattr(closure, "MAX_PARTS", 1)
    items = {"root": _placed(Placement("a", "box"), Placement("b", "box")), "box": Leaf(BOX)}

    with pytest.raises(ClosureRefused, match="more than 1 parts"):
        _resolve(items)


def test_members_deeper_than_a_build_may_nest_are_refused(monkeypatch):
    monkeypatch.setattr(closure, "MAX_DEPTH", 1)
    items = {
        "root": _placed(Placement("a", "outer")),
        "outer": _placed(Placement("b", "inner")),
        "inner": _placed(Placement("c", "box")),
        "box": Leaf(BOX),
    }

    with pytest.raises(ClosureRefused, match="more than 1 members deep"):
        _resolve(items)


# --- built, against the worker service ---------------------------------------


@pytest.fixture
def unreaped(monkeypatch):
    """The worker's reaper stood in for: it would stop what this test process started."""
    monkeypatch.setattr(reaper, "take_charge", lambda: None)
    monkeypatch.setattr(reaper, "running", frozenset)
    monkeypatch.setattr(reaper, "stop_all_since", lambda before: None)
    monkeypatch.setattr(service, "_stopped", None)


@pytest.fixture
def data(tmp_path, monkeypatch):
    """The data root, with staging and a clock long enough for the kernel to load."""
    root = tmp_path / "data"
    monkeypatch.setenv("CADLESS_WORKER_STAGING_DIR", str(root / "worker-staging"))
    monkeypatch.setenv("CADLESS_EXEC_TIMEOUT_SECS", "120")
    return root


def _serving(app):
    return LiveServer(app).start()


@pytest.fixture
def worker_up(unreaped, data):
    """The worker service, served on loopback in this process; the API's settings that reach it."""
    live = _serving(service.app)
    try:
        yield Settings(
            worker_url=f"http://127.0.0.1:{live.port}",
            data_dir=data,
            worker_staging_dir=data / "worker-staging",
            exec_timeout_secs=120,
        )
    finally:
        live.stop()


@pytest.fixture
def store(data):
    made = Store(db_path=data / "db.sqlite", artifacts_dir=data / "artifacts")
    asyncio.run(made.init())
    return made


def _build(items, cfg, store, tmp_path, root="root"):
    return asyncio.run(
        build_closure(
            items,
            root,
            store=store,
            solids=SolidStore.for_settings(cfg),
            export_dir=str(tmp_path / "out"),
            kinds=["stl"],
            timeout=120,
            config=cfg,
        )
    )


_TWO_BOXES = {
    "root": _placed(Placement("left", "box"), Placement("right", "box", (5, 0, 0, *_HERE_Q))),
    "box": Leaf(BOX, {"w": 2.0}),
}


def test_a_missing_leaf_is_built_stored_measured_and_then_read_not_run(
    worker_up, store, tmp_path, monkeypatch
):
    first = _build(_TWO_BOXES, worker_up, store, tmp_path)

    assert first.ok, first.error
    [built] = first.solids
    assert (built["hit"], built["error"]) == (False, None)
    assert built["volume"] == pytest.approx(2.0)
    assert SolidStore.for_settings(worker_up).entry(built["key"]) is not None
    assert [i["name"] for i in first.instances] == ["left", "right"]
    assert not list((tmp_path / "out").glob("leaf_*"))

    def runs_nothing(*args, **kwargs):
        raise AssertionError("a leaf the store holds was built")

    monkeypatch.setattr(worker, "_build_leaf", runs_nothing)
    second = _build(_TWO_BOXES, worker_up, store, tmp_path)

    assert second.ok, second.error
    assert second.solids == [{**built, "hit": True}]
    assert second.volume == pytest.approx(first.volume)


def test_a_failing_leaf_is_named_by_key_and_every_other_built_is_stored(worker_up, store, tmp_path):
    items = {
        "root": _placed(Placement("good", "box"), Placement("bad", "unclosed")),
        "box": Leaf(BOX),
        "unclosed": Leaf(BOX + "kept = {1, 2}\n"),
    }

    result = _build(items, worker_up, store, tmp_path)

    assert not result.ok
    good, bad = result.solids
    assert (good["error"], good["volume"]) == (None, pytest.approx(3.0))
    assert SolidStore.for_settings(worker_up).entry(good["key"]) is not None
    assert bad["error"].startswith("the recipe is refused: sets are not allowed")
    assert SolidStore.for_settings(worker_up).entry(bad["key"]) is None


def test_an_entry_that_cannot_be_read_is_built_again(worker_up, store, tmp_path):
    first = _build(_TWO_BOXES, worker_up, store, tmp_path)
    entry = SolidStore.for_settings(worker_up).entry(first.solids[0]["key"])
    (entry / "solid.brep").write_bytes(b"not the solid its record names")

    again = _build(_TWO_BOXES, worker_up, store, tmp_path)

    assert again.ok, again.error
    assert again.solids[0]["hit"] is False


def test_with_no_worker_a_closure_is_unavailable_and_nothing_is_read(data, store, tmp_path):
    cfg = Settings(worker_url="", data_dir=data)
    solids = SolidStore.for_settings(cfg)

    def read(*args):
        raise AssertionError("the store was read with no worker to build")

    solids.held = read
    result = asyncio.run(
        build_closure(
            _TWO_BOXES, "root", store=store, solids=solids, export_dir=str(tmp_path), config=cfg
        )
    )

    assert result.unavailable and not result.ok


class _Code(BaseModel):
    code: str


_EARLIER = FastAPI()


@_EARLIER.post("/run")
def _earlier_run(req: _Code) -> dict:
    raise AssertionError("an earlier worker took an items request")


def test_a_worker_that_does_not_build_items_is_unavailable(data, store, tmp_path):
    live = _serving(_EARLIER)
    try:
        cfg = Settings(
            worker_url=f"http://127.0.0.1:{live.port}",
            data_dir=data,
            worker_staging_dir=data / "worker-staging",
        )
        result = _build(_TWO_BOXES, cfg, store, tmp_path)
    finally:
        live.stop()

    assert result.unavailable
    assert result.error.startswith("the worker does not build items")


def test_stored_solids_past_the_cap_are_refused_with_nothing_sent(
    worker_up, store, tmp_path, monkeypatch
):
    first = _build(_TWO_BOXES, worker_up, store, tmp_path)
    size = (SolidStore.for_settings(worker_up).entry(first.solids[0]["key"]) / "solid.brep").stat()

    def sent(*args, **kwargs):
        raise AssertionError("a closure past the cap was sent")

    monkeypatch.setattr(closure, "run_items", sent)
    cfg = worker_up.model_copy(update={"worker_measure_max_bytes": size.st_size - 1})
    result = _build(_TWO_BOXES, cfg, store, tmp_path)

    assert not result.ok and not result.unavailable
    assert "past the cap" in result.error


def test_recipes_that_take_a_closure_past_the_cap_are_refused_with_nothing_sent(
    worker_up, store, tmp_path, monkeypatch
):
    first = _build(_TWO_BOXES, worker_up, store, tmp_path)
    stored = SolidStore.for_settings(worker_up).entry(first.solids[0]["key"]) / "solid.brep"
    items = {
        "root": _placed(Placement("old", "box"), Placement("new", "wider")),
        "box": Leaf(BOX, {"w": 2.0}),
        "wider": Leaf(BOX, {"w": 5.0}),
    }

    def sent(*args, **kwargs):
        raise AssertionError("a closure past the cap was sent")

    monkeypatch.setattr(closure, "run_items", sent)
    room = stored.stat().st_size + len(BOX.encode()) - 1
    result = _build(
        items, worker_up.model_copy(update={"worker_measure_max_bytes": room}), store, tmp_path
    )

    assert not result.ok and "past the cap" in result.error


# --- what the worker reports, and what the store does with it ---------------------


def _worker_reports(monkeypatch, said, *, writes=True):
    """``run_items`` stood in for: it writes leaf 0 and says ``said`` of the leaves."""

    def run_items(build, *, export_dir, **_):
        if writes:
            out = closure.Path(export_dir)
            out.mkdir(parents=True, exist_ok=True)
            (out / "leaf_0.brep").write_bytes(b"its solid")
        return worker.ExecResult(ok=True, volume=1.0, bbox=(1, 1, 1), solids=said(build))

    monkeypatch.setattr(closure, "run_items", run_items)


def _one_box(data, store, tmp_path):
    cfg = Settings(worker_url="http://worker:9000", data_dir=data)
    items = {"root": _placed(Placement("a", "box")), "box": Leaf(BOX)}
    return asyncio.run(
        build_closure(
            items,
            "root",
            store=store,
            solids=SolidStore.for_settings(cfg),
            export_dir=str(tmp_path / "out"),
            config=cfg,
        )
    )


def _built(build):
    return [{"key": build["solids"][0]["key"], "hit": False, "error": None}]


def test_a_report_that_is_not_of_the_leaves_sent_is_not_taken_as_said(
    data, store, tmp_path, monkeypatch
):
    _worker_reports(monkeypatch, lambda build: [{"key": "c" * 64, "hit": False, "error": None}])
    monkeypatch.setattr(closure, "store_solid", pytest.fail)

    result = _one_box(data, store, tmp_path)

    assert result.solids[0]["error"] == "the worker did not say"
    assert not list((tmp_path / "out").glob("leaf_*"))


def test_a_leaf_built_but_not_stored_is_named_and_the_build_stands(
    data, store, tmp_path, monkeypatch
):
    _worker_reports(monkeypatch, _built)

    async def refused(*args, **kwargs):
        raise closure.SolidRefused("the store was busy")

    monkeypatch.setattr(closure, "store_solid", refused)

    result = _one_box(data, store, tmp_path)

    assert result.ok
    assert result.solids[0]["error"] == "built, but not stored: the store was busy"
    assert not list((tmp_path / "out").iterdir())


def test_a_leaf_the_worker_says_it_built_but_left_in_staging_is_named(
    data, store, tmp_path, monkeypatch
):
    _worker_reports(monkeypatch, _built, writes=False)
    monkeypatch.setattr(closure, "store_solid", pytest.fail)

    result = _one_box(data, store, tmp_path)

    assert result.solids[0]["error"] == "built, but not taken out of staging"


def test_a_leaf_stored_under_another_key_is_named(data, store, tmp_path, monkeypatch):
    _worker_reports(monkeypatch, _built)

    async def elsewhere(*args, **kwargs):
        return Stored("d" * 64, True, (), Measured(3.0, (3.0, 1.0, 1.0), True))

    monkeypatch.setattr(closure, "store_solid", elsewhere)

    result = _one_box(data, store, tmp_path)

    assert result.solids[0]["error"] == f"built, but stored under another key: {'d' * 64}"


def test_run_items_with_no_worker_is_unavailable(tmp_path):
    result = worker.run_items({}, export_dir=str(tmp_path), config=Settings(worker_url=""))

    assert result.unavailable and not result.ok
