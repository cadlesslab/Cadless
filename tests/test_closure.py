"""A closure of items: keyed and flattened in the API, its leaves read from the store or built."""

import asyncio
import math
import sqlite3
import threading
import time

import pytest
from build123d import Box, Location, Pos
from fastapi import FastAPI
from pydantic import BaseModel

from cadless import closure, reaper, solid_store, worker
from cadless.assembly_tree import bake
from cadless.closure import ClosureRefused, Leaf, Members, Placement, build_closure, resolve
from cadless.config import Settings
from cadless.item_key import canonical_pose, helpers_called, leaf_key, toolchain_identity
from cadless.solid_bytes import decode_kit, encode
from cadless.solid_store import LEVELS, Measured, SolidStore, Stored
from cadless.store import Store
from tests.live_server import LiveServer
from tests.measuring import measures
from worker import service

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


def test_a_closure_is_flattened_to_a_kit_that_reads_back_placed_and_coloured():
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


#: Half the square root of two, as a pose's quaternion rounds it.
_S = 0.707107


def test_turns_down_the_tree_compose_in_order_for_a_leaf_off_its_centre():
    # A quarter about z at the root, then a quarter about x beneath it: in the
    # other order, or with a turn's rows read as columns, the leaf lands and
    # lies otherwise.
    resolved = _resolve(
        {
            "root": _placed(Placement("arm", "arm", (10, 0, 0, 0, 0, _S, _S))),
            "arm": _placed(Placement("hand", "hand", (0, 5, 0, _S, 0, 0, _S))),
            "hand": _placed(Placement("tip", "box", (0, 0, 2, *_HERE_Q))),
            "box": Leaf(BOX),
        }
    )
    off_centre = bake((Pos(1, 0, 0) * Box(3, 1, 2)).solids()[0], 1.0)
    whole = decode_kit({"name": "", "solids": [encode(off_centre)], "parts": list(resolved.parts)})
    world = Location((10, 0, 0), (0, 0, 90)) * Location((0, 5, 0), (90, 0, 0)) * Location((0, 0, 2))
    expected = world * off_centre
    turn = world.wrapped.Transformation().GetRotation()

    [placed] = whole.solids()
    assert tuple(placed.center()) == pytest.approx(tuple(expected.center()), abs=1e-4)
    assert tuple(placed.bounding_box().size) == pytest.approx(
        tuple(expected.bounding_box().size), abs=1e-4
    )
    assert resolved.instances[0]["pose"] == pytest.approx(
        list(canonical_pose((*world.position, turn.X(), turn.Y(), turn.Z(), turn.W()))), abs=1e-5
    )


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
            "a member of 'root' is named '', which no part reads back under",
        ),
        (
            {"root": _placed(Placement("a  b", "box")), "box": Leaf(BOX)},
            "root",
            "is named 'a  b', which no part reads back under",
        ),
        (
            {"root": _placed(Placement(" a", "box")), "box": Leaf(BOX)},
            "root",
            "is named ' a', which no part reads back under",
        ),
        (
            {"root": _placed(Placement("\u200b", "box")), "box": Leaf(BOX)},
            "root",
            # The repr the message prints escapes a character no one sees.
            "is named '\\u200b', which no part reads back under",
        ),
        ({"x" * 129: Leaf(BOX)}, "x" * 129, "the root is named"),
        (
            {"root": _placed(Placement("a", "box", color=(1, 0, 0))), "box": Leaf(BOX)},
            "root",
            "'a' in 'root': a colour is four numbers from 0 to 1",
        ),
        (
            {"root": _placed(Placement("a", "box", color=(1.5, 0, 0, 1))), "box": Leaf(BOX)},
            "root",
            "'a' in 'root': a colour is four numbers from 0 to 1",
        ),
        (
            {"root": _placed(Placement("a", "box", color="red")), "box": Leaf(BOX)},
            "root",
            "'a' in 'root': a colour is four numbers from 0 to 1",
        ),
        (
            {"root": _placed(Placement("a", "box", (2e6, 0, 0, *_HERE_Q))), "box": Leaf(BOX)},
            "root",
            "'a' in 'root' is placed past 1e+06 mm from the origin",
        ),
        (
            {
                # Turned an eighth, a move each float holds sums past any.
                "root": _placed(Placement("arm", "arm", (0, 0, 0, 0, 0, 0.382683, 0.92388))),
                "arm": _placed(Placement("a", "box", (1.5e308, 1.5e308, 0, *_HERE_Q))),
                "box": Leaf(BOX),
            },
            "root",
            "'a' in 'arm' is placed past 1e+06 mm from the origin",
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
        (
            {"root": _placed(Placement("a", "box")), "box": Leaf("params = {[1]: 2}\n")},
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
        "two-spaces",
        "a-leading-space",
        "only-a-zero-width-space",
        "root-name-too-long",
        "three-numbers-of-colour",
        "colour-past-one",
        "colour-not-numbers",
        "too-far",
        "too-far-for-a-float",
        "pose",
        "params-not-in-the-literal",
        "no-params-literal",
        "a-params-literal-no-recipe-holds",
    ],
)
def test_a_closure_that_cannot_be_built_as_given_is_refused(items, root, said):
    with pytest.raises(ClosureRefused) as refused:
        resolve(items, root, _key_of)
    assert said in str(refused.value)


def test_a_members_item_of_more_placements_than_a_build_has_parts_is_refused_unread(monkeypatch):
    # Refused before any placement is read: each would otherwise be, names and all.
    monkeypatch.setattr(closure, "MAX_PARTS", 1)
    items = {"root": _placed(Placement("a", "gone"), Placement("b", "gone"))}

    with pytest.raises(ClosureRefused, match="more than 1 parts"):
        _resolve(items)


def test_more_parts_down_the_tree_than_a_build_may_have_are_refused(monkeypatch):
    monkeypatch.setattr(closure, "MAX_PARTS", 3)
    pair = _placed(Placement("a", "box"), Placement("b", "box"))
    items = {"root": _placed(Placement("x", "pair"), Placement("y", "pair")), "pair": pair}

    with pytest.raises(ClosureRefused, match="more than 3 parts"):
        _resolve(items | {"box": Leaf(BOX)})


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


def test_labels_of_one_leaf_are_keyed_once():
    keyed = []

    def key_of(recipe, params, types):
        keyed.append(params)
        return _key_of(recipe, params, types)

    # Its literal's value, the same as an int and as a float: one leaf each time.
    labels = {"a": Leaf(BOX), "b": Leaf(BOX, {"w": 3}), "c": Leaf(BOX, {"w": 3.0})}
    items = {"root": _placed(*(Placement(name, name) for name in labels)), **labels}

    resolved = resolve(items, "root", key_of)

    assert keyed == [{"w": 3.0}]
    assert len(resolved.leaves) == 1


def test_one_value_declared_as_two_types_is_two_leaves():
    # As Python compares them, 1 and 1.0 are one value; a key takes each beside its type.
    items = {
        "root": _placed(Placement("i", "as_int"), Placement("f", "as_float")),
        "as_int": Leaf(BOX, {"w": 1}, {"w": "int"}),
        "as_float": Leaf(BOX, {"w": 1}, {"w": "float"}),
    }

    resolved = _resolve(items)

    assert [leaf.key for leaf in resolved.leaves] == [
        _key_of(BOX, {"w": 1}, {"w": "int"})[0],
        _key_of(BOX, {"w": 1.0}, {"w": "float"})[0],
    ]


def test_a_closure_still_being_keyed_past_its_clock_is_given_up():
    with pytest.raises(TimeoutError):
        resolve(
            {"root": _placed(Placement("a", "box")), "box": Leaf(BOX)},
            "root",
            _key_of,
            deadline=time.monotonic() - 1,
        )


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


@measures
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


@measures
def test_a_leaf_built_by_a_worker_of_another_release_is_not_stored(
    worker_up, store, tmp_path, monkeypatch
):
    # The worker names this API's toolchain and release when asked, then builds
    # and replies as another release: no key holds how it carried the leaves.
    real = worker.engine_release()
    named = []

    def first_this_release_then_another():
        named.append(1)
        return real if len(named) == 1 else "0.0.0+another"

    monkeypatch.setattr(service, "engine_release", first_this_release_then_another)

    result = _build(_TWO_BOXES, worker_up, store, tmp_path)

    assert len(named) == 2  # asked once, at /toolchain, and named once, in the reply
    [leaf] = result.solids
    assert leaf["error"].startswith("built, but not stored")
    assert SolidStore.for_settings(worker_up).entry(leaf["key"]) is None


@measures
def test_a_leaf_a_closure_reads_from_the_store_is_marked_used(
    worker_up, store, tmp_path, monkeypatch
):
    # The store keeps the solids no one holds by when they were last used, and
    # a closure holds none of them: reading one is its use.
    key = _build(_TWO_BOXES, worker_up, store, tmp_path).solids[0]["key"]
    with sqlite3.connect(store.db_path) as db:
        db.execute("UPDATE nodes SET used_at = '2000-01-01T00:00:00+00:00' WHERE key = ?", (key,))
    monkeypatch.setattr(closure, "run_items", lambda *a, **k: worker.ExecResult(False, "unsent"))

    _build(_TWO_BOXES, worker_up, store, tmp_path)

    assert asyncio.run(store.get_node(key)).used_at > "2000-01-01T00:00:00+00:00"


def test_a_closure_whose_use_cannot_be_recorded_is_still_sent(
    worker_up, store, tmp_path, monkeypatch
):
    _build(_TWO_BOXES, worker_up, store, tmp_path)

    async def locked(keys):
        raise sqlite3.OperationalError("database is locked")

    sent = []

    def run_items(*args, **kwargs):
        sent.append(args)
        return worker.ExecResult(False, "unsent")

    monkeypatch.setattr(store, "touch_nodes", locked)
    monkeypatch.setattr(closure, "run_items", run_items)

    assert _build(_TWO_BOXES, worker_up, store, tmp_path).error == "unsent"
    assert sent


@measures
def test_a_leaf_stored_over_the_worker_holds_a_mesh_at_every_level(worker_up, store, tmp_path):
    first = _build(_TWO_BOXES, worker_up, store, tmp_path)

    key = first.solids[0]["key"]
    entry = SolidStore.for_settings(worker_up).entry(key)
    assert all((entry / name).stat().st_size > 0 for name in LEVELS)
    rows = asyncio.run(store.get_node(key)).blobs
    assert sorted(b.lod.split(";")[0] for b in rows if b.kind == "glb") == [
        "lod=0",
        "lod=1",
        "lod=2",
    ]


@measures
def test_a_closure_asks_the_worker_its_toolchain_once_to_key_and_store_its_leaves(
    worker_up, store, tmp_path, monkeypatch
):
    # Each ask is a round trip and a hash of the engine's files: storing reads the
    # toolchain the closure keyed its leaves with.
    asked = []

    def counted(helpers, cfg):
        asked.append(helpers)
        return worker.named_toolchain(helpers, cfg)

    monkeypatch.setattr(solid_store, "named_toolchain", counted)
    items = {
        "root": _placed(Placement("small", "small"), Placement("large", "large")),
        "small": Leaf(BOX, {"w": 2.0}),
        "large": Leaf(BOX, {"w": 3.0}),
    }

    result = _build(items, worker_up, store, tmp_path)

    assert result.ok, result.error
    assert [s["error"] for s in result.solids] == [None, None]
    assert len(asked) == 1


@measures
def test_a_failing_leaf_is_named_by_key_and_every_other_built_is_stored(worker_up, store, tmp_path):
    items = {
        "root": _placed(Placement("good", "box"), Placement("bad", "with_a_set")),
        "box": Leaf(BOX),
        "with_a_set": Leaf(BOX + "kept = {1, 2}\n"),
    }

    result = _build(items, worker_up, store, tmp_path)

    assert not result.ok
    good, bad = result.solids
    assert (good["error"], good["volume"]) == (None, pytest.approx(3.0))
    assert SolidStore.for_settings(worker_up).entry(good["key"]) is not None
    assert bad["error"].startswith("the recipe is refused: sets are not allowed")
    assert SolidStore.for_settings(worker_up).entry(bad["key"]) is None


@measures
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


def _earlier_worker(data):
    live = _serving(_EARLIER)
    cfg = Settings(
        worker_url=f"http://127.0.0.1:{live.port}",
        data_dir=data,
        worker_staging_dir=data / "worker-staging",
    )
    return live, cfg


def test_a_closure_whose_worker_names_no_toolchain_is_unavailable_with_nothing_sent(
    data, store, tmp_path
):
    live, cfg = _earlier_worker(data)
    try:
        result = _build(_TWO_BOXES, cfg, store, tmp_path)
    finally:
        live.stop()

    assert result.unavailable
    assert result.error.startswith("the closure cannot be keyed")
    assert "the worker is of a release that cannot do this" in result.error


_ANOTHER_TREE = FastAPI()


@_ANOTHER_TREE.post("/toolchain")
def _another_toolchain() -> dict:
    # Another build123d on this Python, in the form the key library writes.
    return {
        "toolchain": ";".join(["build123d=build123d==0.0.1", *toolchain_identity().split(";")[1:]]),
        "release": worker.engine_release(),
    }


@_ANOTHER_TREE.post("/items")
def _another_tree_items() -> dict:
    raise AssertionError("a closure keyed with another toolchain was sent")


def test_a_closure_whose_worker_names_another_toolchain_is_unavailable_with_nothing_sent(
    data, store, tmp_path
):
    # So no worker chooses a leaf's key: the closure is unavailable before anything is sent.
    live = _serving(_ANOTHER_TREE)
    cfg = Settings(
        worker_url=f"http://127.0.0.1:{live.port}",
        data_dir=data,
        worker_staging_dir=data / "worker-staging",
    )
    try:
        result = _build(_TWO_BOXES, cfg, store, tmp_path)
    finally:
        live.stop()

    assert result.unavailable
    assert result.error.startswith("the closure cannot be keyed")
    assert result.error.endswith("another toolchain than this API's: build123d differs")


def test_a_worker_that_does_not_build_items_is_unavailable(data, store, tmp_path):
    live, cfg = _earlier_worker(data)
    try:
        result = asyncio.run(
            build_closure(
                _TWO_BOXES,
                "root",
                store=store,
                solids=_stood_in_for(cfg),
                export_dir=str(tmp_path / "out"),
                kinds=["stl"],
                timeout=120,
                config=cfg,
            )
        )
    finally:
        live.stop()

    assert result.unavailable
    assert result.error.startswith("the worker is of a release that cannot do this")


@measures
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


#: A leaf with a param of text, which a closure can send any length of.
NOTED = (
    "from build123d import Box\nparams = {'w': 3.0, 'note': ''}\nresult = Box(params['w'], 1, 1)\n"
)


def test_a_closure_whose_request_is_past_what_the_worker_reads_is_refused_unsent(
    data, store, tmp_path, monkeypatch
):
    # No stored solid at all: what takes it past is a param.
    def sent(*args, **kwargs):
        raise AssertionError("a request past the cap was sent")

    monkeypatch.setattr(worker, "_send", sent)
    cfg = Settings(worker_url="http://worker:9000", data_dir=data, worker_measure_max_bytes=1000)
    items = {
        "root": _placed(Placement("a", "noted")),
        "noted": Leaf(NOTED, {"note": "x" * 3_000_000}),
    }

    result = asyncio.run(
        build_closure(
            items,
            "root",
            store=store,
            solids=_stood_in_for(cfg),
            export_dir=str(tmp_path / "out"),
            config=cfg,
        )
    )

    assert not result.ok and not result.unavailable
    assert result.error.startswith("the request is ") and "past the" in result.error
    assert result.solids[0]["error"] == result.error


def test_a_closure_reads_the_toolchain_once_for_its_leaves(data, store, tmp_path, monkeypatch):
    read = []
    toolchain = solid_store.toolchain_identity

    def reading(helpers=()):
        read.append(frozenset(helpers))
        return toolchain(helpers)

    monkeypatch.setattr(solid_store, "toolchain_identity", reading)
    widths = {f"w{n}": Leaf(BOX, {"w": float(n + 1)}) for n in range(4)}
    items = {"root": _placed(*(Placement(name, name) for name in widths)), **widths}
    cfg = Settings(worker_url="", data_dir=data)

    result = asyncio.run(
        build_closure(
            items,
            "root",
            store=store,
            solids=SolidStore.for_settings(cfg),
            export_dir=str(tmp_path),
            config=cfg,
        )
    )

    assert result.unavailable
    assert read == [frozenset()]


# --- what the worker reports, and what the store does with it ---------------------


def _worker_reports(monkeypatch, said, *, writes=True):
    """``run_items`` stood in for: it writes a leaf for each solid sent and says ``said`` of them.

    And one numbered past them, as nothing but a build that took staging would.
    """

    def run_items(build, *, export_dir, **_):
        if writes:
            out = closure.Path(export_dir)
            out.mkdir(parents=True, exist_ok=True)
            for n in [*range(len(build["solids"])), 9999]:
                (out / f"leaf_{n}.brep").write_bytes(b"its solid")
        return worker.ExecResult(ok=True, volume=1.0, bbox=(1, 1, 1), solids=said(build))

    monkeypatch.setattr(closure, "run_items", run_items)


def _stood_in_for(cfg):
    """The store ``cfg`` sets up, keying with this process's toolchain: the one the
    worker stood in for here reports its leaves built on."""
    solids = SolidStore.for_settings(cfg)
    solids.toolchain = toolchain_identity
    return solids


def _one_box(data, store, tmp_path, items=None, timeout=None):
    cfg = Settings(worker_url="http://worker:9000", data_dir=data)
    items = items or {"root": _placed(Placement("a", "box")), "box": Leaf(BOX)}
    return asyncio.run(
        build_closure(
            items,
            "root",
            store=store,
            solids=_stood_in_for(cfg),
            export_dir=str(tmp_path / "out"),
            config=cfg,
            timeout=timeout,
        )
    )


def _built(build):
    return [
        {
            "key": solid["key"],
            "hit": False,
            "error": None,
            "toolchain": toolchain_identity(helpers_called(solid["recipe"])),
        }
        for solid in build["solids"]
    ]


def _sends_nothing(*args, **kwargs):
    raise AssertionError("a closure past its clock was sent")


def test_a_closure_keyed_past_its_clock_is_timed_out_with_nothing_read(
    data, store, tmp_path, monkeypatch
):
    monkeypatch.setattr(closure, "run_items", _sends_nothing)
    monkeypatch.setattr(SolidStore, "held", _sends_nothing)

    result = _one_box(data, store, tmp_path, timeout=0)

    assert result.timed_out and not result.ok
    assert result.error == "the closure's clock ran out before its leaves were keyed"


def test_a_closure_whose_store_reads_pass_its_clock_is_timed_out_with_nothing_sent(
    data, store, tmp_path, monkeypatch
):
    def slow(self, key, cap):
        time.sleep(1.1)

    monkeypatch.setattr(closure, "run_items", _sends_nothing)
    monkeypatch.setattr(SolidStore, "held", slow)

    result = _one_box(data, store, tmp_path, timeout=1.0)

    assert result.timed_out and not result.ok
    assert result.error == "the closure's clock ran out before it was sent"


def test_the_build_is_given_what_is_left_of_the_closure_s_clock(data, store, tmp_path, monkeypatch):
    given = []

    def run_items(build, *, wall, **_):
        given.append(wall)
        return worker.ExecResult(ok=False, error="not built")

    monkeypatch.setattr(closure, "run_items", run_items)

    _one_box(data, store, tmp_path, timeout=60)

    assert 0 < given[0] < 60


def test_leaves_left_in_the_export_directory_are_removed_off_the_loop(
    data, store, tmp_path, monkeypatch
):
    _worker_reports(monkeypatch, lambda build: None)
    on_the_loop = []
    looked = closure.earlier_leaf

    def looking(name):
        on_the_loop.append(threading.current_thread() is threading.main_thread())
        return looked(name)

    monkeypatch.setattr(closure, "earlier_leaf", looking)

    _one_box(data, store, tmp_path)

    assert on_the_loop and not any(on_the_loop)
    assert not list((tmp_path / "out").glob("leaf_*"))


def test_a_built_leaf_is_looked_at_off_the_loop(data, store, tmp_path, monkeypatch):
    _worker_reports(monkeypatch, _built)

    async def refused(*args, **kwargs):
        raise closure.SolidRefused("the store was busy")

    monkeypatch.setattr(closure, "store_solid", refused)
    on_the_loop = []
    for name in ("is_file", "is_symlink"):

        def looking(path, *args, _looked=getattr(closure.Path, name), **kwargs):
            if path.name.startswith("leaf_"):
                on_the_loop.append(threading.current_thread() is threading.main_thread())
            return _looked(path, *args, **kwargs)

        monkeypatch.setattr(closure.Path, name, looking)

    result = _one_box(data, store, tmp_path)

    assert result.solids[0]["error"] == "built, but not stored: the store was busy"
    assert on_the_loop and not any(on_the_loop)


def test_a_report_that_says_a_leaf_sent_as_a_recipe_was_held_is_not_taken_as_said(
    data, store, tmp_path, monkeypatch
):
    _worker_reports(monkeypatch, lambda build: [{**_built(build)[0], "hit": True}])
    monkeypatch.setattr(closure, "store_solid", pytest.fail)

    result = _one_box(data, store, tmp_path)

    assert result.solids[0]["error"] == "the worker did not say"


def test_leaves_built_past_the_clock_for_storing_them_are_named_not_stored(
    data, store, tmp_path, monkeypatch
):
    _worker_reports(monkeypatch, _built)
    stored = []

    async def slow(store, solids, alone, *, recipe, params, types, built_on, toolchains):
        await asyncio.sleep(1.2)
        stored.append(params["w"])
        return Stored(_key_of(recipe, params, types)[0], True, (), Measured(1.0, (1, 1, 1), True))

    monkeypatch.setattr(closure, "store_solid", slow)
    items = {
        "root": _placed(Placement("a", "box"), Placement("b", "wider")),
        "box": Leaf(BOX),
        "wider": Leaf(BOX, {"w": 4.0}),
    }

    # The clock covers keying and reading the store too: room enough for them,
    # and less than one store takes.
    result = _one_box(data, store, tmp_path, items, timeout=1.0)

    assert stored == [3.0]
    assert [entry["error"] for entry in result.solids] == [
        None,
        "built, but the closure's clock ran out before it was stored",
    ]


def test_a_leaf_the_worker_built_on_another_toolchain_is_named_not_stored(
    data, store, tmp_path, monkeypatch
):
    elsewhere = ";".join(["build123d=build123d==0.0.1", *toolchain_identity().split(";")[1:]])
    _worker_reports(
        monkeypatch, lambda build: [{**leaf, "toolchain": elsewhere} for leaf in _built(build)]
    )

    result = _one_box(data, store, tmp_path)

    assert result.ok
    [leaf] = result.solids
    assert leaf["error"].startswith(f"built, but not stored: the build ran on {elsewhere}, not on")
    assert SolidStore.for_settings(Settings(data_dir=data)).entry(leaf["key"]) is None


def test_a_leaf_that_cannot_be_set_apart_to_store_is_named(data, store, tmp_path, monkeypatch):
    _worker_reports(monkeypatch, _built)
    monkeypatch.setattr(closure, "store_solid", pytest.fail)

    def disk_full(built):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(closure, "_set_apart", disk_full)

    result = _one_box(data, store, tmp_path)

    assert result.ok
    assert result.solids[0]["error"].startswith("built, but not stored: [Errno 28]")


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
