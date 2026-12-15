"""The worker's items mode: a closure's kit, its leaves built one by one, then put together."""

import base64
import shutil
import time
from pathlib import Path

import pytest
from build123d import Box
from fastapi.testclient import TestClient

from cadless import worker
from cadless.assembly_tree import bake
from cadless.config import Settings
from cadless.item_key import helpers_called, toolchain_identity
from cadless.solid_bytes import decode, encode
from cadless.staging import open_run
from cadless.worker import build_items_locally
from tests.measuring import measures
from worker import service

#: Two leaf keys; the worker only names leaves by them.
_STORED, _BUILT = "a" * 64, "b" * 64

#: A leaf's recipe: a box as wide as its one param.
_RECIPE = "from build123d import Box\nparams = {'w': 3.0}\nresult = Box(params['w'], 1, 1)\n"
#: The toolchain a built leaf is reported as built on: this process's, as the worker's.
_BUILT_ON = toolchain_identity(helpers_called(_RECIPE))

#: Where a part places its solid when it places it where it is.
_HERE = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]


@pytest.fixture
def staging(monkeypatch, tmp_path):
    """The worker's staging root, with a clock long enough for the kernel to load."""
    root = tmp_path / "staging"
    monkeypatch.setenv("CADLESS_WORKER_STAGING_DIR", str(root))
    monkeypatch.setenv("CADLESS_EXEC_TIMEOUT_SECS", "120")
    monkeypatch.setattr(service, "_stopped", None)
    return root


def _stored(key: str = _STORED) -> dict:
    """A leaf as the store holds one: baked, as a build leaves its solid."""
    solid = bake(Box(2, 2, 2).solids()[0], 1.0)
    return {"key": key, "brep": base64.b64encode(encode(solid)).decode()}


def _to_build(key: str = _BUILT, recipe: str = _RECIPE, params=None) -> dict:
    return {"key": key, "recipe": recipe, "params": {"w": 4.0} if params is None else params}


def _parts(count: int) -> list[dict]:
    """One part placing each solid, a little apart, under no group."""
    parts = []
    for n in range(count):
        at = list(_HERE)
        at[3] = 10.0 * n
        parts.append({"name": f"p{n}", "path": [], "group_ids": [], "solid": n, "location": at})
    return parts


def _run(staging, solids, **body):
    run_dir = open_run(staging)
    items = {"name": "", "solids": solids, "parts": _parts(len(solids))}
    with TestClient(service.app) as client:
        reply = client.post("/items", json={**items, "export_dir": str(run_dir), **body})
    return reply, run_dir


@measures
def test_a_stored_leaf_and_one_to_build_are_put_together(staging):
    reply, run_dir = _run(staging, [_stored(), _to_build()])

    assert reply.status_code == 200
    result = reply.json()
    assert result["ok"], result["error"]
    assert result["solids"] == [
        {"key": _STORED, "hit": True, "error": None, "toolchain": None},
        {"key": _BUILT, "hit": False, "error": None, "toolchain": _BUILT_ON},
    ]
    assert [part["name"] for part in result["parts"]] == ["p0", "p1"]
    # Only the leaf built comes back for the store, as its params made it.
    assert sorted(path.name for path in run_dir.glob("leaf_*")) == ["leaf_1.brep"]
    assert decode((run_dir / "leaf_1.brep").read_bytes()).volume == pytest.approx(4.0)


#: A leaf calling an engine helper, which the toolchain it is built on names.
_JOINED = (
    "from build123d import *\nparams = {'w': 30.0}\n"
    "a, b = split_and_join(Box(params['w'], 10, 10), Plane.YZ, Axis.Z, 0.2)\nresult = a\n"
)


@measures
def test_a_leaf_calling_a_helper_is_reported_built_on_the_toolchain_naming_it(staging):
    reply, _ = _run(staging, [_to_build(recipe=_JOINED, params={"w": 30.0})])

    result = reply.json()
    assert result["ok"], result["error"]
    [leaf] = result["solids"]
    assert leaf["toolchain"] == toolchain_identity(helpers_called(_JOINED))
    assert leaf["toolchain"] != _BUILT_ON


@measures
def test_a_closure_whose_leaves_are_all_stored_starts_no_leaf_child(staging, monkeypatch):
    def refused(*args, **kwargs):
        raise AssertionError("a leaf was built for a closure the store holds whole")

    monkeypatch.setattr(worker, "_build_leaf", refused)

    reply, run_dir = _run(staging, [_stored(), _stored("c" * 64)])

    result = reply.json()
    assert result["ok"], result["error"]
    assert [entry["hit"] for entry in result["solids"]] == [True, True]
    assert not list(run_dir.glob("leaf_*"))


def test_a_recipe_the_closed_recipe_rules_refuse_fails_its_leaf_alone(staging):
    # A set, which the code gate lets a script make: only a recipe may not.
    with_a_set = _RECIPE + "kept = {1, 2}\n"
    reply, run_dir = _run(staging, [_to_build("c" * 64, with_a_set), _to_build()])

    result = reply.json()
    assert not result["ok"]
    assert result["error"].startswith("1 of the closure's leaves were not built: cccccccccccc:")
    refused, built = result["solids"]
    assert refused["error"].startswith("the recipe is refused: sets are not allowed")
    assert built == {"key": _BUILT, "hit": False, "error": None, "toolchain": _BUILT_ON}
    # The leaf that built still comes back for the store; nothing was put together.
    assert sorted(path.name for path in run_dir.iterdir()) == ["leaf_1.brep"]


def test_a_recipe_that_leaves_two_solids_is_no_leaf(staging):
    two = "from build123d import *\nparams = {'w': 1.0}\nresult = Compound(children=[Box(1, 1, 1), Pos(5, 0, 0) * Box(params['w'], 1, 1)])\n"
    reply, run_dir = _run(staging, [_to_build(recipe=two)])

    result = reply.json()
    assert not result["ok"]
    assert result["solids"][0]["error"] == "a leaf leaves exactly one solid; this one left 2"
    assert not list(run_dir.iterdir())


def test_params_its_literal_does_not_hold_fail_the_leaf_before_it_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(worker, "_run_child", lambda *a, **k: pytest.fail("the leaf was run"))
    build = {"name": "", "solids": [_to_build(params={"depth": 1.0})], "parts": _parts(1)}

    result = build_items_locally(
        build, export_dir=str(tmp_path), check=None, kinds=None, config=Settings(worker_url="")
    )

    assert result.solids[0]["error"].startswith("its params cannot be written into it")


def test_a_leaf_is_gated_as_its_params_write_it_not_as_its_literal_did(tmp_path, monkeypatch):
    # Its literal formats by %s; the params sent make it a %r, which the child would run.
    recipe = (
        "from build123d import Box\nparams = {'w': 3.0, 'form': '%s'}\n"
        "result = Box(params['w'], 1, 1)\ntag = params['form'] % (result,)\n"
    )
    monkeypatch.setattr(worker, "_run_child", lambda *a, **k: pytest.fail("the leaf was run"))
    sent = _to_build(recipe=recipe, params={"w": 4.0, "form": "%r"})

    result = _build(tmp_path, [sent])

    assert result.solids[0]["error"].startswith("the recipe is refused: an object's repr")


def _fake_leaves(monkeypatch, seen, *, takes=0.0):
    def built(recipe, params, *, wall, **_):
        seen.append(("built", params["w"]))
        time.sleep(takes)
        return b"its solid", False

    monkeypatch.setattr(worker, "_build_leaf", built)
    monkeypatch.setattr(worker, "measure_locally", lambda *a, **k: pytest.fail("put together"))


def _children_leaving(monkeypatch, seen, solid=b"as the child left it"):
    """Each leaf's child stood in for: it leaves ``solid`` where the child leaves its solid."""

    def child(args, **_):
        seen.append("child")
        out = Path(args[1])
        if isinstance(solid, Path):
            (out / "solid.brep").symlink_to(solid)
        else:
            (out / "solid.brep").write_bytes(solid)
        seen.append(out)
        return worker.ExecResult(ok=True, volume=1.0, bbox=(1, 1, 1), part_count=1)

    monkeypatch.setattr(worker, "_run_child", child)
    monkeypatch.setattr(worker, "measure_locally", lambda *a, **k: worker.ExecResult(ok=True))


def _build(tmp_path, solids, settle=None, **config):
    return build_items_locally(
        {"name": "", "solids": solids, "parts": _parts(len(solids))},
        export_dir=str(tmp_path),
        check=None,
        kinds=None,
        config=Settings(worker_url="", **config),
        settle=settle,
    )


def test_each_leaf_child_is_settled_before_the_next_starts(tmp_path, monkeypatch):
    seen = []
    _children_leaving(monkeypatch, seen)
    solids = [_to_build(params={"w": 1.0}), _stored(), _to_build("c" * 64, params={"w": 2.0})]

    _build(tmp_path, solids, settle=lambda: seen.append("settled"))

    assert [step for step in seen if isinstance(step, str)] == [
        "child",
        "settled",
        "child",
        "settled",
    ]


def test_a_leaf_s_solid_is_read_once_its_child_is_settled(tmp_path, monkeypatch):
    # Whatever the child left running can change the file until it is stopped.
    seen = []
    _children_leaving(monkeypatch, seen)

    def settle():
        (seen[-1] / "solid.brep").write_bytes(b"as it stood once settled")

    _build(tmp_path, [_to_build()], settle=settle)

    assert (tmp_path / "leaf_0.brep").read_bytes() == b"as it stood once settled"


def test_leaves_past_what_the_closure_may_send_are_refused(tmp_path, monkeypatch):
    # Room for the stored solid and one built leaf of nine bytes, and no more.
    stored = _stored()
    room = len(stored["brep"]) * 3 // 4 + len(b"nine byte")
    _children_leaving(monkeypatch, [], solid=b"nine byte")

    result = _build(
        tmp_path,
        [stored, _to_build(), _to_build("c" * 64, params={"w": 5.0})],
        worker_measure_max_bytes=room,
    )

    assert [entry["error"] is None for entry in result.solids] == [True, True, False]
    assert result.solids[2]["error"].startswith("its solid cannot be sent with the closure")


def test_what_is_said_of_a_leaf_is_cut_before_the_worker_replies(tmp_path, monkeypatch):
    # Uncut, one leaf's fault could take the reply past what the API reads, and
    # every leaf built beside it with it.
    said = worker.ExecResult(ok=False, error="x" * 100_000)
    monkeypatch.setattr(worker, "_run_child", lambda *a, **k: said)

    result = _build(tmp_path, [_to_build(), _to_build("c" * 64, params={"w": 2.0})])

    assert all(0 < len(entry["error"]) <= 1000 for entry in result.solids)
    assert len(result.error) <= 3000


def test_a_leaf_whose_child_took_its_output_away_fails_alone(tmp_path, monkeypatch):
    def child(args, **_):
        shutil.rmtree(args[1])
        return worker.ExecResult(ok=True, volume=1.0, bbox=(1, 1, 1), part_count=1)

    monkeypatch.setattr(worker, "_run_child", child)
    monkeypatch.setattr(worker, "measure_locally", lambda *a, **k: pytest.fail("put together"))

    result = _build(tmp_path, [_to_build(), _stored()])

    assert result.solids[0]["error"].startswith("its solid cannot be sent with the closure")
    assert result.solids[1] == {"key": _STORED, "hit": True, "error": None, "toolchain": None}


def test_a_leaf_s_solid_left_as_a_link_is_not_followed(tmp_path, monkeypatch):
    elsewhere = tmp_path / "elsewhere.brep"
    elsewhere.write_bytes(b"not the leaf's")
    _children_leaving(monkeypatch, [], solid=elsewhere)

    result = _build(tmp_path / "out", [_to_build()])

    assert result.solids[0]["error"].startswith("its solid cannot be sent with the closure")


def test_leaves_the_clock_does_not_reach_are_named_and_the_build_timed_out(tmp_path, monkeypatch):
    seen = []
    _fake_leaves(monkeypatch, seen, takes=0.2)
    solids = [_to_build(params={"w": 1.0}), _to_build("c" * 64, params={"w": 2.0})]
    build = {"name": "", "solids": solids, "parts": _parts(2)}

    result = build_items_locally(
        build,
        export_dir=str(tmp_path),
        check=None,
        kinds=None,
        config=Settings(worker_url="", exec_timeout_secs=0.1),
    )

    assert seen == [("built", 1.0)]
    assert not result.ok and result.timed_out
    assert result.solids[1]["error"] == "the build's clock ran out before this leaf was reached"
    # What was built before the clock ran out still comes back for the store.
    assert (tmp_path / "leaf_0.brep").read_bytes() == b"its solid"


def test_a_leaf_file_already_there_is_not_written_over(tmp_path, monkeypatch):
    _fake_leaves(monkeypatch, [])
    monkeypatch.setattr(worker, "measure_locally", lambda *a, **k: worker.ExecResult(ok=True))
    (tmp_path / "leaf_0.brep").write_bytes(b"planted")
    build = {"name": "", "solids": [_to_build()], "parts": _parts(1)}

    result = build_items_locally(
        build, export_dir=str(tmp_path), check=None, kinds=None, config=Settings(worker_url="")
    )

    assert result.solids[0]["error"].startswith("built, but not written for the api")
    assert (tmp_path / "leaf_0.brep").read_bytes() == b"planted"


def test_a_run_directory_that_is_a_link_is_not_written_through(tmp_path, monkeypatch):
    """Built leaves are written into the directory the api made, not wherever a
    link in its place points."""
    _fake_leaves(monkeypatch, [])
    monkeypatch.setattr(worker, "measure_locally", lambda *a, **k: worker.ExecResult(ok=True))
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    run_dir = tmp_path / "run"
    run_dir.symlink_to(elsewhere)
    build = {"name": "", "solids": [_to_build()], "parts": _parts(1)}

    result = build_items_locally(
        build, export_dir=str(run_dir), check=None, kinds=None, config=Settings(worker_url="")
    )

    assert result.solids[0]["error"].startswith("built, but not written for the api")
    assert list(elsewhere.iterdir()) == []


@pytest.mark.parametrize(
    "body",
    [
        {"solids": [], "parts": _parts(1)},
        {"solids": [{**_stored(), "recipe": _RECIPE}], "parts": _parts(1)},
        {"solids": [{"key": "a" * 64}], "parts": _parts(1)},
        {"solids": [{**_stored(), "key": "A" * 64}], "parts": _parts(1)},
    ],
    ids=[
        "no solids",
        "bytes and a recipe",
        "neither bytes nor a recipe",
        "a key not lowercase hex",
    ],
)
def test_a_closure_request_that_does_not_read_is_refused_before_it_starts(staging, body):
    with TestClient(service.app) as client:
        reply = client.post("/items", json=body)
    assert reply.status_code == 422


def test_a_closure_request_past_the_cap_on_solids_is_refused(staging, monkeypatch):
    monkeypatch.setenv("CADLESS_WORKER_MEASURE_MAX_BYTES", "3")
    cap = worker.solids_request_cap(Settings(worker_measure_max_bytes=3))
    with TestClient(service.app) as client:
        reply = client.post("/items", json={"name": "x" * cap})
    assert reply.status_code == 413


def test_the_service_settles_each_leaf_child_and_the_build(staging, monkeypatch):
    from cadless import reaper

    stops = []
    monkeypatch.setattr(reaper, "take_charge", lambda: None)
    monkeypatch.setattr(reaper, "running", frozenset)
    monkeypatch.setattr(reaper, "stop_all_since", lambda before: stops.append(before))
    _children_leaving(monkeypatch, [])

    reply, _ = _run(staging, [_to_build(), _stored(), _to_build("c" * 64)])

    assert reply.status_code == 200
    # One stop after each leaf built, and the one after every build.
    assert len(stops) == 3


def test_the_parts_are_put_together_on_what_the_leaves_left_of_the_clock(tmp_path, monkeypatch):
    _fake_leaves(monkeypatch, [], takes=0.3)
    clocks = []

    def put_together(*args, config, **kwargs):
        clocks.append(config.exec_timeout_secs)
        return worker.ExecResult(ok=True)

    monkeypatch.setattr(worker, "measure_locally", put_together)
    build = {"name": "", "solids": [_to_build()], "parts": _parts(1)}

    build_items_locally(
        build,
        export_dir=str(tmp_path),
        check=None,
        kinds=None,
        config=Settings(worker_url="", exec_timeout_secs=10),
    )

    assert 0 < clocks[0] <= 10 - 0.3


def test_a_leaf_whose_child_ran_out_of_time_times_the_build_out(tmp_path, monkeypatch):
    ran_out = worker.ExecResult(ok=False, error="exceeded 1s", timed_out=True)
    monkeypatch.setattr(worker, "_run_child", lambda *a, **k: ran_out)
    build = {"name": "", "solids": [_to_build()], "parts": _parts(1)}

    result = build_items_locally(
        build, export_dir=str(tmp_path), check=None, kinds=None, config=Settings(worker_url="")
    )

    assert not result.ok and result.timed_out
    assert result.solids[0]["error"] == "exceeded 1s"


def test_a_closure_is_never_built_in_a_process_that_names_a_worker(tmp_path):
    build = {"name": "", "solids": [_to_build()], "parts": _parts(1)}
    with pytest.raises(RuntimeError, match="never in the API's process"):
        build_items_locally(
            build,
            export_dir=str(tmp_path),
            check=None,
            kinds=None,
            config=Settings(worker_url="http://worker:9000"),
        )
