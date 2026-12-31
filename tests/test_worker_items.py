"""The worker's items mode: a closure's kit, its leaves built side by side, then put together."""

import base64
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from build123d import Box
from fastapi.testclient import TestClient

from cadless import _worker_child, child_launch, worker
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


_GIB = 1024**3


@pytest.fixture
def one_slot(monkeypatch):
    """A worker with one slot for leaves, which builds them one at a time."""
    monkeypatch.setattr(worker, "_leaf_plan", lambda config, wanted: 1)


@pytest.fixture
def unheld(monkeypatch):
    """A host where no holder runs a build's child, as off Linux."""
    monkeypatch.setattr(worker, "_HOLDS", False)


def _leave(channel, solid: bytes, *, sealed: bool = True) -> None:
    """Send ``solid`` on a leaf's ``channel`` as its holder and child would, this
    process standing in for both."""
    import fcntl

    theirs = socket.socket(fileno=os.dup(channel.passed()[1]))
    with theirs:
        theirs.send(b"child %d" % os.getpid())
        held = os.memfd_create("solid", os.MFD_ALLOW_SEALING)
        try:
            os.write(held, solid)
            if sealed:
                fcntl.fcntl(held, fcntl.F_ADD_SEALS, worker.SEALED)
            socket.send_fds(theirs, [b"solid"], [held])
        finally:
            os.close(held)
        theirs.send(b"ended")
    channel.started(os.getpid())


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
    def built(recipe, params, **_):
        seen.append(("built", params["w"]))
        time.sleep(takes)
        return b"its solid", False

    monkeypatch.setattr(worker, "_build_leaf", built)
    monkeypatch.setattr(worker, "measure_locally", lambda *a, **k: pytest.fail("put together"))


def _children_leaving(monkeypatch, seen, solid=b"as the child left it"):
    """Each leaf's child stood in for: it leaves ``solid`` where the child leaves its solid."""

    def child(args, *, channel=None, **_):
        seen.append("child")
        out = Path(args[1])
        if channel is not None:
            _leave(channel, solid)
        elif isinstance(solid, Path):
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


def test_each_leaf_child_is_settled_before_the_next_starts(tmp_path, monkeypatch, one_slot):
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


def test_a_leaf_s_solid_is_read_once_its_child_is_settled(tmp_path, monkeypatch, unheld):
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

    # Built side by side, either may be the one past the room; never both kept.
    assert result.solids[0]["error"] is None
    refused = [entry["error"] for entry in result.solids[1:] if entry["error"] is not None]
    assert len(refused) == 1
    assert refused[0].startswith("its solid cannot be sent with the closure")


def test_what_is_said_of_a_leaf_is_cut_before_the_worker_replies(tmp_path, monkeypatch):
    # Uncut, one leaf's fault could take the reply past what the API reads, and
    # every leaf built beside it with it.
    said = worker.ExecResult(ok=False, error="x" * 100_000)
    monkeypatch.setattr(worker, "_run_child", lambda *a, **k: said)

    result = _build(tmp_path, [_to_build(), _to_build("c" * 64, params={"w": 2.0})])

    assert all(0 < len(entry["error"]) <= 1000 for entry in result.solids)
    assert len(result.error) <= 3000


def test_a_leaf_whose_child_took_its_output_away_fails_alone(tmp_path, monkeypatch, unheld):
    def child(args, **_):
        shutil.rmtree(args[1])
        return worker.ExecResult(ok=True, volume=1.0, bbox=(1, 1, 1), part_count=1)

    monkeypatch.setattr(worker, "_run_child", child)
    monkeypatch.setattr(worker, "measure_locally", lambda *a, **k: pytest.fail("put together"))

    result = _build(tmp_path, [_to_build(), _stored()])

    assert result.solids[0]["error"].startswith("its solid cannot be sent with the closure")
    assert result.solids[1] == {"key": _STORED, "hit": True, "error": None, "toolchain": None}


def test_a_leaf_s_solid_left_as_a_link_is_not_followed(tmp_path, monkeypatch, unheld):
    elsewhere = tmp_path / "elsewhere.brep"
    elsewhere.write_bytes(b"not the leaf's")
    _children_leaving(monkeypatch, [], solid=elsewhere)

    result = _build(tmp_path / "out", [_to_build()])

    assert result.solids[0]["error"].startswith("its solid cannot be sent with the closure")


def test_leaves_the_clock_does_not_reach_are_named_and_the_build_timed_out(
    tmp_path, monkeypatch, one_slot
):
    seen = []
    _children_leaving(monkeypatch, seen, solid=b"its solid")
    leave = worker._run_child

    def slow(args, **kwargs):
        time.sleep(0.2)
        return leave(args, **kwargs)

    monkeypatch.setattr(worker, "_run_child", slow)
    monkeypatch.setattr(worker, "measure_locally", lambda *a, **k: pytest.fail("put together"))
    solids = [_to_build(params={"w": 1.0}), _to_build("c" * 64, params={"w": 2.0})]

    result = _build(tmp_path, solids, exec_timeout_secs=0.1)

    assert seen.count("child") == 1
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


def test_the_service_settles_each_leaf_child_and_the_build(staging, monkeypatch, one_slot):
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


def _side_by_side(monkeypatch, slots, *, killed=None):
    """Leaves' children stood in for, ``slots`` of them let through together.

    Each waits until ``slots`` are inside at once, so leaves built one at a
    time never get through; how many were inside at most is recorded. The
    leaf whose ``w`` is ``killed`` is ended as a kill ends one.
    """
    monkeypatch.setattr(worker, "_leaf_plan", lambda config, wanted: slots)
    together = threading.Barrier(slots, timeout=10)
    lock, inside = threading.Lock(), {"now": 0, "most": 0}

    def child(args, *, wall, channel=None, **_):
        with lock:
            inside["now"] += 1
            inside["most"] = max(inside["most"], inside["now"])
            inside.setdefault("walls", []).append(wall)
        try:
            together.wait()
            code = Path(args[0]).read_text()
            if killed is not None and f"'w': {killed}" in code:
                return worker.ExecResult(ok=False, error="killed, past its memory limit")
            if channel is not None:
                _leave(channel, b"its solid")
            else:
                (Path(args[1]) / "solid.brep").write_bytes(b"its solid")
            return worker.ExecResult(ok=True, volume=1.0, bbox=(1, 1, 1), part_count=1)
        finally:
            with lock:
                inside["now"] -= 1

    monkeypatch.setattr(worker, "_run_child", child)
    monkeypatch.setattr(worker, "measure_locally", lambda *a, **k: worker.ExecResult(ok=True))
    return inside


def _leaves(count: int) -> list[dict]:
    return [_to_build(f"{n:x}" * 64, params={"w": float(n + 1)}) for n in range(count)]


def test_leaves_are_built_side_by_side_as_many_at_once_as_the_worker_has_slots(
    tmp_path, monkeypatch
):
    inside = _side_by_side(monkeypatch, 2)

    result = _build(tmp_path, [_stored(), *_leaves(4)])

    assert result.ok, result.error
    assert inside["most"] == 2
    assert sorted(path.name for path in tmp_path.glob("leaf_*")) == [
        f"leaf_{n}.brep" for n in range(1, 5)
    ]


def test_a_leaf_killed_beside_others_fails_alone(tmp_path, monkeypatch):
    _side_by_side(monkeypatch, 2, killed=2.0)

    result = _build(tmp_path, _leaves(4))

    assert not result.ok
    assert [entry["error"] for entry in result.solids] == [
        None,
        "killed, past its memory limit",
        None,
        None,
    ]
    assert sorted(path.name for path in tmp_path.glob("leaf_*")) == [
        "leaf_0.brep",
        "leaf_2.brep",
        "leaf_3.brep",
    ]


def test_the_build_is_settled_only_while_no_leaf_child_runs(tmp_path, monkeypatch):
    # The settle stops everything the build started: run beside a leaf's
    # child, it would end that child too.
    inside = _side_by_side(monkeypatch, 2)
    seen = []

    _build(tmp_path, _leaves(4), settle=lambda: seen.append(inside["now"]))

    assert seen and set(seen) == {0}


def _cgroup(
    tmp_path,
    *,
    memory_max: str | None,
    memory_current: int | None = 0,
    pids_max: str = "max",
    ptrace_scope: str | None = "1",
    available: int | None = 16 * 1024**3,
    pod_max: str | None = None,
) -> dict:
    """A cgroup's files as the worker reads its own, under a pod's cgroup capped
    at ``pod_max`` where given, the kernel's tracing scope, absent where
    ``None``, and the host's available memory."""
    root = tmp_path / "cgroup"
    (root / "pod" / "worker").mkdir(parents=True)
    own = tmp_path / "own"
    own.write_text("0::/pod/worker\n")
    files = {"memory.max": memory_max, "pids.max": pids_max, "cpu.max": "max 100000"}
    if memory_current is not None:
        files["memory.current"] = str(memory_current)
    for name, text in files.items():
        if text is not None:
            (root / "pod" / "worker" / name).write_text(text + "\n")
    if pod_max is not None:
        (root / "pod" / "memory.max").write_text(pod_max + "\n")
        (root / "pod" / "memory.current").write_text("0\n")
    scope = tmp_path / "ptrace_scope"
    if ptrace_scope is not None:
        scope.write_text(ptrace_scope + "\n")
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(
        "MemTotal: 1 kB\n"
        + ("" if available is None else f"MemAvailable: {available // 1024} kB\n")
    )
    return {"root": str(root), "own": str(own), "ptrace_scope": str(scope), "meminfo": str(meminfo)}


_MIB = 1024**2


def _slot(processors: int) -> int:
    """What a slot takes, as the settings below give it, on ``processors``: the
    leaf's kernel, its budget, two of its largest file, and its holder."""
    kernel = worker._KERNEL_BYTES + worker._KERNEL_BYTES_PER_PROCESSOR * processors
    return kernel + _GIB + 2 * 64 * _MIB + 64 * _MIB


@pytest.mark.parametrize(
    ("files", "wanted", "slots"),
    [
        ({"memory_max": "max"}, 8, 8),
        ({"memory_max": "max", "available": 2 * _slot(8)}, 8, 2),
        ({"memory_max": "max", "available": None}, 8, 1),
        ({"memory_max": str(3 * _slot(8) + _GIB), "memory_current": _GIB}, 8, 3),
        ({"memory_max": str(2 * _slot(8)), "memory_current": _GIB}, 8, 1),
        ({"memory_max": str(_GIB)}, 8, 1),
        ({"memory_max": str(4 * _slot(8)), "memory_current": None}, 8, 4),
        ({"memory_max": None}, 8, 1),
        ({"memory_max": "a lot"}, 8, 1),
        ({"memory_max": "max", "pids_max": "24"}, 8, 2),
        ({"memory_max": "max", "ptrace_scope": "0"}, 8, 1),
        ({"memory_max": "max", "ptrace_scope": None}, 8, 1),
        ({"memory_max": "max"}, 1, 1),
        ({"memory_max": str(3 * _GIB), "memory_current": _GIB}, 1, 1),
        ({"memory_max": "max"}, 3, 3),
        ({"memory_max": str(2 * _slot(8) - 1)}, 8, 1),
        ({"memory_max": "max", "pod_max": str(2 * _slot(8))}, 8, 2),
        ({"memory_max": str(8 * _slot(8)), "pod_max": str(3 * _slot(8))}, 8, 3),
    ],
    ids=[
        "no memory cap",
        "no memory cap, little available",
        "no memory cap, nothing available read",
        "room for three",
        "what is held comes off",
        "room for one alone",
        "what is held unread",
        "no memory cap read",
        "a memory cap of no number",
        "room for two in the processes",
        "a leaf may trace another",
        "no tracing scope to read",
        "a lone leaf with no cap",
        "a lone leaf under a cap",
        "no more slots than leaves",
        "a slot holds two of a leaf's files",
        "a pod's cap over no cap of its own",
        "a pod's cap under its own",
    ],
)
def test_the_worker_builds_no_more_leaves_at_once_than_it_has_room_for(
    tmp_path, monkeypatch, files, wanted, slots
):
    monkeypatch.setattr(worker, "_HOLDS", True)
    monkeypatch.setattr(worker, "_processors", lambda quota_file: 8)
    config = Settings(worker_leaf_memory_bytes=_GIB, worker_file_max_bytes=64 * _MIB)

    planned = worker._leaf_plan(config, wanted, **_cgroup(tmp_path, **files))

    assert planned == slots


def test_a_slot_counts_a_kernel_as_large_as_its_processors_make_it(tmp_path, monkeypatch):
    monkeypatch.setattr(worker, "_HOLDS", True)
    monkeypatch.setattr(worker, "_processors", lambda quota_file: 64)
    config = Settings(worker_leaf_memory_bytes=_GIB, worker_file_max_bytes=64 * _MIB)
    # Room for three slots of a kernel of eight processors' threads, two of sixty-four's.
    files = _cgroup(tmp_path, memory_max=str(3 * _slot(8)))

    assert worker._leaf_plan(config, 64, **files) == 3 * _slot(8) // _slot(64) == 2


def test_with_no_holder_leaves_are_built_one_at_a_time(tmp_path, monkeypatch, unheld):
    monkeypatch.setattr(worker, "_processors", lambda quota_file: 8)

    planned = worker._leaf_plan(Settings(), 8, **_cgroup(tmp_path, memory_max="max"))

    assert planned == 1


#: A leaf that takes far more memory than a leaf's share, then builds.
_LARGE = (
    "from build123d import Box\nparams = {'w': 3.0}\n"
    "held = [0] * 200_000_000\nresult = Box(params['w'], 1, 1)\n"
)


@pytest.mark.skipif(not worker._HOLDS, reason="a leaf holds itself to a budget where held")
def test_a_leaf_past_its_share_of_the_worker_s_memory_fails_alone(tmp_path, monkeypatch):
    monkeypatch.setattr(worker, "_leaf_plan", lambda config, wanted: 2)
    leaves = [_to_build(recipe=_LARGE), _to_build("c" * 64)]

    result = _build(tmp_path, leaves, exec_timeout_secs=120)

    large, small = result.solids
    assert "MemoryError" in large["error"]
    assert small["error"] is None
    assert decode((tmp_path / "leaf_1.brep").read_bytes()).volume == pytest.approx(4.0)


#: A leaf that builds a larger box where it is given the memory it asks for.
_ASKS_MEMORY = (
    "from build123d import Box\nparams = {'w': 3.0}\n"
    "try:\n    held = [0] * 50_000_000\n    w = 4.0\n"
    "except Exception:\n    w = 1.0\n"
    "held = None\nresult = Box(w, 1, 1)\n"
)


@pytest.mark.skipif(not worker._HOLDS, reason="a leaf holds itself to a budget where held")
@pytest.mark.parametrize("slots", [1, 2], ids=["alone", "beside another"])
def test_a_leaf_builds_the_same_solid_alone_and_beside_others(tmp_path, monkeypatch, slots):
    monkeypatch.setattr(worker, "_leaf_plan", lambda config, wanted: slots)
    leaves = [_to_build(recipe=_ASKS_MEMORY), _to_build("c" * 64)]

    # A budget the recipe's ask is past: it builds its fallback either way.
    result = _build(tmp_path, leaves, exec_timeout_secs=120, worker_leaf_memory_bytes=256 * _MIB)

    assert [entry["error"] for entry in result.solids] == [None, None]
    assert decode((tmp_path / "leaf_0.brep").read_bytes()).volume == pytest.approx(1.0)


@pytest.mark.skipif(sys.platform != "linux", reason="the data limit is read from /proc")
def test_a_leaf_holds_itself_to_its_budget_on_a_worker_of_many_processors():
    """A kernel of a thread for each of many processors holds more than a leaf's
    budget; the budget is past it, so the leaf is still held, and still has it."""
    probe = (
        "from cadless import _worker_child\nfrom cadless.config import Settings\n"
        "_worker_child._processors = lambda *a, **k: 64\n"
        "_worker_child._hold_leaf(Settings().worker_leaf_memory_bytes)\n"
        "held = bytearray(256 * 1024 * 1024)\nprint('held')\n"
    )
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1"}
    done = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, env=env)

    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip() == "held"


#: A recipe a sibling would swap in for a leaf's: a box of another size.
_SWAPPED = "from build123d import Box\nparams = {'w': 3.0}\nresult = Box(9, 9, 9)\n"


@pytest.mark.skipif(not worker._HOLDS, reason="leaves are built side by side only where held")
def test_a_sibling_writing_over_a_leaf_s_recipe_or_solid_by_path_changes_nothing(
    tmp_path, monkeypatch
):
    """What a leaf is built from and leaves is carried by nothing another leaf's
    child can name: written over by path, both as it starts and once it ends,
    the leaf is still the one its recipe builds."""
    real = worker._run_child
    tried = []

    def sibling_meddling(args, **kwargs):
        if kwargs.get("kinds") != worker.LEAF_KINDS:
            return real(args, **kwargs)  # the parts put together: no leaf's
        try:
            with open(args[0], "r+b") as fh:
                fh.truncate(0)
                fh.write(_SWAPPED.encode())
            tried.append("recipe written")
        except OSError:
            tried.append("recipe refused")
        ran = real(args, **kwargs)
        (Path(args[1]) / "solid.brep").write_bytes(encode(Box(9, 9, 9).solids()[0]))
        return ran

    monkeypatch.setattr(worker, "_run_child", sibling_meddling)
    monkeypatch.setattr(worker, "_leaf_plan", lambda config, wanted: 2)

    result = _build(tmp_path, [_to_build(), _to_build("c" * 64)], exec_timeout_secs=120)

    assert [entry["error"] for entry in result.solids] == [None, None]
    assert set(tried) == {"recipe refused"}
    for n in range(2):
        assert decode((tmp_path / f"leaf_{n}.brep").read_bytes()).volume == pytest.approx(4.0)


def _channel(code: str = _RECIPE):
    channel = worker._LeafChannel(code)
    return channel, socket.socket(fileno=os.dup(channel.passed()[1]))


def _sealed(data: bytes) -> int:
    import fcntl

    held = os.memfd_create("solid", os.MFD_ALLOW_SEALING)
    os.write(held, data)
    fcntl.fcntl(held, fcntl.F_ADD_SEALS, worker.SEALED)
    return held


def _send_solid(sock, data: bytes) -> None:
    held = _sealed(data)
    try:
        socket.send_fds(sock, [b"solid"], [held])
    finally:
        os.close(held)


@pytest.mark.skipif(not worker._HOLDS, reason="the channel is a held leaf's")
@pytest.mark.parametrize(
    ("said", "taken"),
    [
        (["child", "solid", "ended"], True),
        (["child 1", "solid", "ended"], False),
        (["child", "ended", "solid"], False),
        (["solid", "child", "ended"], False),
    ],
    ids=[
        "from the child the holder named",
        "from a process not the child",
        "after it ended",
        "before the holder named it",
    ],
)
def test_only_a_solid_the_child_sent_while_it_ran_is_taken(said, taken):
    # This process stands in for the holder and, where named so, the child.
    channel, theirs = _channel()
    with theirs:
        for message in said:
            if message == "solid":
                _send_solid(theirs, b"the solid")
            elif message == "child":
                theirs.send(b"child %d" % os.getpid())
            else:
                theirs.send(message.encode())
    channel.started(os.getpid())
    try:
        held = channel.solid()
        assert (held is not None) == taken
        if held is not None:
            assert worker._read_sealed(held, 100) == b"the solid"
            os.close(held)
    finally:
        channel.close()


@pytest.mark.skipif(not worker._HOLDS, reason="the channel is a held leaf's")
def test_a_message_not_from_the_holder_names_no_child(monkeypatch):
    channel, theirs = _channel()
    with theirs:
        theirs.send(b"child %d" % os.getpid())
        _send_solid(theirs, b"the solid")
    # The holder is another process: what this one said of a child is not believed.
    channel.started(os.getpid() + 1)
    try:
        assert channel.solid() is None
    finally:
        channel.close()


@pytest.mark.skipif(not worker._HOLDS, reason="the channel is a held leaf's")
def test_a_solid_sent_unsealed_cannot_be_sent_with_the_closure(tmp_path, monkeypatch, one_slot):
    def child(args, *, channel, **_):
        _leave(channel, b"its solid", sealed=False)
        return worker.ExecResult(ok=True, volume=1.0, bbox=(1, 1, 1), part_count=1)

    monkeypatch.setattr(worker, "_run_child", child)
    monkeypatch.setattr(worker, "measure_locally", lambda *a, **k: pytest.fail("put together"))

    result = _build(tmp_path, [_to_build()])

    assert result.solids[0]["error"] == (
        "its solid cannot be sent with the closure: the solid sent was not sealed"
    )


@pytest.mark.skipif(not worker._HOLDS, reason="the channel is a held leaf's")
def test_a_leaf_s_recipe_is_sealed_before_its_child_starts():
    channel = worker._LeafChannel(_RECIPE)
    try:
        assert Path(channel.recipe).read_text() == _RECIPE
        with pytest.raises(PermissionError), open(channel.recipe, "r+b") as fh:
            fh.write(b"x")
    finally:
        channel.close()


def test_a_leaf_holds_itself_to_its_budget_only_once_its_kernel_is_loaded(monkeypatch):
    from cadless import _worker_child

    seen = []
    monkeypatch.setattr(_worker_child, "_load_kernel", lambda: seen.append("loaded"))
    monkeypatch.setattr(
        _worker_child, "_limit_memory", lambda budget, **kw: seen.append((budget, kw))
    )

    _worker_child._hold_leaf(1000)

    assert seen == ["loaded", (1000, {"fixed": True})]


@pytest.mark.skipif(sys.platform != "linux", reason="the data limit is read from /proc")
def test_a_leaf_s_memory_limit_cannot_be_raised_again():
    probe = (
        "import resource\nfrom cadless import _worker_child\n"
        "_worker_child._limit_memory(64 * 1024 * 1024, fixed=True)\n"
        "soft, hard = resource.getrlimit(resource.RLIMIT_DATA)\n"
        "assert soft == hard, (soft, hard)\n"
        "try:\n    resource.setrlimit(resource.RLIMIT_DATA, (soft, soft + 1))\n"
        "except ValueError:\n    print('refused')\n"
    )
    done = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)

    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "refused"


def test_what_names_a_leaf_s_share_and_socket_is_never_inherited(monkeypatch):
    from cadless import _held

    for name in (
        _worker_child.LEAF_MEMORY,
        worker.LEAF_SOLID,
        _held.LIMITS,
        _held.PASSED,
        _held.REPORT,
    ):
        monkeypatch.setenv(name, "7")

    env = child_launch.child_environment()

    assert not {_worker_child.LEAF_MEMORY, worker.LEAF_SOLID, _held.LIMITS} & set(env)
    assert not {_held.PASSED, _held.REPORT} & set(env)
    assert child_launch.child_environment(leaf_memory=5)[_worker_child.LEAF_MEMORY] == "5"


def test_a_leaf_ended_on_a_crash_may_have_been_past_its_memory(monkeypatch, tmp_path):
    def run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, -11, stdout="", stderr="")

    monkeypatch.setattr(
        worker, "subprocess", type("S", (), {"run": staticmethod(run), "TimeoutExpired": OSError})
    )

    ran = worker._run_child(
        ["x"], wall=5, check=None, kinds=None, tmp=str(tmp_path), leaf_memory=_GIB
    )

    assert ran.error == "ended on SIGSEGV: a crash, or past its memory limit"


def test_a_leaf_that_raises_stops_the_leaves_not_yet_started(tmp_path, monkeypatch, one_slot):
    started = []

    def built(recipe, params, **_):
        started.append(params["w"])
        raise RuntimeError("the worker could not settle")

    monkeypatch.setattr(worker, "_build_leaf", built)

    with pytest.raises(RuntimeError):
        _build(tmp_path, _leaves(3))

    assert started == [1.0]


def test_a_leaf_s_clock_is_read_once_its_turn_comes(tmp_path, monkeypatch):
    # The settle that stops a turn coming takes a while; a clock read before it
    # would give the leaf time the closure no longer has.
    inside = _side_by_side(monkeypatch, 1)
    monkeypatch.setattr(worker, "_leaf_plan", lambda config, wanted: 2)
    settling = threading.Event()
    from cadless import validation

    gate = validation.validate_recipe

    def gated(code):
        if "'w': 2.0" in code:
            settling.wait(10)
        return gate(code)

    monkeypatch.setattr(validation, "validate_recipe", gated)

    def settle():
        if not settling.is_set():
            settling.set()
            time.sleep(1.0)

    _build(tmp_path, _leaves(2), settle=settle, exec_timeout_secs=30)

    first, second = inside["walls"]
    assert second <= first - 1.0


def test_a_leaf_whose_directory_cannot_be_removed_fails_alone(tmp_path, monkeypatch):
    _children_leaving(monkeypatch, [])
    monkeypatch.setattr(worker, "measure_locally", lambda *a, **k: pytest.fail("put together"))

    removed = shutil.rmtree

    def refused(path):
        removed(path)
        raise OSError("busy")

    monkeypatch.setattr(worker.shutil, "rmtree", refused)

    result = _build(tmp_path, [_to_build(), _stored()])

    assert result.solids[0]["error"] == "its directory could not be removed: busy"
    assert result.solids[1]["error"] is None


@pytest.mark.skipif(sys.platform != "linux", reason="a process is made undumpable on Linux")
def test_a_leaf_s_child_makes_itself_undumpable_before_it_reads_its_recipe(tmp_path):
    probe = (
        "import contextlib, ctypes, io, os, sys\n"
        f"os.environ[{worker.LEAF_SOLID!r}] = '-1'\n"
        "from cadless import _worker_child\n"
        "with contextlib.redirect_stdout(io.StringIO()):\n"
        "    with contextlib.suppress(Exception):\n"
        f"        _worker_child.main(['child', {str(tmp_path / 'none.py')!r}])\n"
        "print(ctypes.CDLL(None).prctl(3, 0, 0, 0, 0))\n"
    )
    done = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)

    assert done.stdout.strip() == "0", done.stderr


@pytest.mark.skipif(not worker._HOLDS, reason="the channel is a held leaf's")
def test_a_leaf_whose_leftovers_hold_its_output_open_still_ends_on_its_clock():
    """Whatever the build left holding its pipes past its clock -- a process it
    detached, its holder killed -- would hold the worker's one build as long as
    it liked, were they drained."""
    leaving = (
        "import subprocess, sys, time\n"
        "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(8)'], "
        "start_new_session=True)\n"
        "time.sleep(30)\n"
    )
    channel = worker._LeafChannel("x = 1\n")
    started = time.monotonic()
    try:
        with pytest.raises(subprocess.TimeoutExpired):
            worker._ran(
                [sys.executable, "-c", leaving],
                env=dict(os.environ),
                timeout=1,
                preexec=None,
                channel=channel,
            )
    finally:
        channel.close()

    assert time.monotonic() - started < 4


@pytest.mark.skipif(not worker._HOLDS, reason="the channel is a held leaf's")
def test_a_leaf_whose_output_another_process_holds_is_read_once_it_ends():
    """A process holding the leaf's output -- what it left, or a sibling that
    opened it -- puts off nothing: the leaf's run is over when it is."""
    leaving = (
        "import subprocess, sys\n"
        "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(6)'], "
        "start_new_session=True)\n"
        "print('done')\n"
    )
    channel = worker._LeafChannel("x = 1\n")
    started = time.monotonic()
    try:
        ran = worker._ran(
            [sys.executable, "-c", leaving],
            env=dict(os.environ),
            timeout=4,
            preexec=None,
            channel=channel,
        )
    finally:
        channel.close()

    assert (ran.returncode, ran.stdout.strip()) == (0, "done")
    assert time.monotonic() - started < 3


@pytest.mark.skipif(not worker._HOLDS, reason="a leaf's result goes on a socket where held")
def test_a_leaf_s_failure_too_long_for_one_message_is_still_sent(monkeypatch):
    from cadless import _worker_child

    ours, theirs = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    with ours, theirs:
        monkeypatch.setattr(_worker_child, "_solid_socket", theirs.fileno())
        monkeypatch.setattr(_worker_child, "_result_stream", io.StringIO())
        _worker_child._emit({"ok": False, "error": "past it " * 40_000})
        ours.setblocking(False)
        said = ours.recv(1 << 20)

    assert said.startswith(b"result ")
    sent = json.loads(said[len(b"result ") :])
    assert sent["ok"] is False and sent["error"].startswith("past it past it")


@pytest.mark.skipif(not worker._HOLDS, reason="the channel is a held leaf's")
def test_a_channel_that_cannot_be_made_leaves_no_descriptor_open(monkeypatch):
    def refused(self, *args):
        raise OSError("refused")

    before = len(os.listdir("/proc/self/fd"))
    monkeypatch.setattr(socket.socket, "setsockopt", refused)
    # Counted while the failure is still held, as a caller handling it holds it.
    with pytest.raises(OSError, match="refused") as raised:
        worker._LeafChannel("x = 1\n")
    after = len(os.listdir("/proc/self/fd"))

    assert raised.value is not None and after == before


@pytest.mark.skipif(not worker._HOLDS, reason="the channel is a held leaf's")
@pytest.mark.parametrize("sent", [True, False], ids=["sent on its socket", "only on stdout"])
def test_a_leaf_s_result_is_the_one_on_its_socket_never_its_stdout(monkeypatch, tmp_path, sent):
    from cadless.worker import SENTINEL

    forged = f'{SENTINEL} {{"ok": true, "volume": 999.0, "part_count": 1}}\n'

    def ran(cmd, *, channel, **_):
        theirs = socket.socket(fileno=os.dup(channel.passed()[1]))
        with theirs:
            theirs.send(b"child %d" % os.getpid())
            if sent:
                theirs.send(b'result {"ok": false, "error": "as the leaf said"}')
            theirs.send(b"ended")
        channel.started(os.getpid())
        return subprocess.CompletedProcess(cmd, 0, stdout=forged, stderr="")

    monkeypatch.setattr(worker, "_ran", ran)
    channel = worker._LeafChannel(_RECIPE)
    try:
        result = worker._run_child(
            [channel.recipe, str(tmp_path), "1.0", ""],
            wall=5,
            check=None,
            kinds=None,
            tmp=str(tmp_path),
            channel=channel,
        )
    finally:
        channel.close()

    assert not result.ok
    assert result.error == ("as the leaf said" if sent else "no result emitted")


@pytest.mark.skipif(not worker._HOLDS, reason="the channel is a held leaf's")
def test_a_leaf_s_child_is_started_unreachable_before_anything_is_loaded(monkeypatch, tmp_path):
    seen = []

    def ran(cmd, **_):
        seen.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(worker, "_ran", ran)
    channel = worker._LeafChannel(_RECIPE)
    try:
        worker._run_child(
            [channel.recipe], wall=5, check=None, kinds=None, tmp=str(tmp_path), channel=channel
        )
    finally:
        channel.close()

    [cmd] = seen
    child = cmd[cmd.index(sys.executable, 1) :]
    assert child[1:3] == ["-c", child_launch.LEAF_START]
    assert child_launch.LEAF_START.startswith(_worker_child.UNREACHABLE)


@pytest.mark.skipif(sys.platform != "linux", reason="the OOM killer's score is Linux's")
def test_a_leaf_s_child_is_the_oom_killer_s_first_choice_and_undumpable():
    probe = _worker_child.UNREACHABLE + (
        "print(open('/proc/self/oom_score_adj').read().strip(), "
        "ctypes.CDLL(None).prctl(3, 0, 0, 0, 0))\n"
    )
    done = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)

    assert done.stdout.split() == ["1000", "0"], done.stderr


def test_a_leaf_whose_recipe_cannot_be_handed_over_fails_alone(tmp_path, monkeypatch):
    def refused(code):
        raise OSError("no descriptors left")

    monkeypatch.setattr(worker, "_HOLDS", True)
    monkeypatch.setattr(worker, "_LeafChannel", refused)
    monkeypatch.setattr(worker, "_leaf_plan", lambda config, wanted: 1)

    result = _build(tmp_path, [_to_build(), _stored()])

    assert result.solids[0]["error"] == (
        "its recipe cannot be handed to its child: no descriptors left"
    )
    assert result.solids[1]["error"] is None


@pytest.mark.skipif(sys.platform != "linux", reason="the data limit is read from /proc")
def test_a_leaf_s_budget_is_past_the_data_its_kernel_holds():
    # The limit is the data held once the kernel is loaded and the budget past
    # it, whatever the kernel holds on this machine.
    budget = 2 * 1024**3
    probe = (
        "import resource\nfrom cadless import _worker_child\n"
        "_worker_child._load_kernel = lambda: None\n"
        "held = [line for line in open('/proc/self/status') if line.startswith('VmData:')]\n"
        f"_worker_child._hold_leaf({budget})\n"
        "print(int(held[0].split()[1]) * 1024, resource.getrlimit(resource.RLIMIT_DATA)[0])\n"
    )
    done = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)

    assert done.returncode == 0, done.stderr
    held, limit = map(int, done.stdout.split())
    assert abs(limit - held - budget) < 256 * 1024


@pytest.mark.skipif(not worker._HOLDS, reason="a leaf holds itself to a budget where held")
def test_a_lone_leaf_under_a_cap_charged_with_reclaimable_cache_keeps_all_it_had(
    tmp_path, monkeypatch
):
    # The bundled stack's worker: a 1024m cap, much of it charged to cache the
    # kernel would reclaim. A leaf built alone has no limit of its own, as when
    # leaves were built one at a time; the cgroup holds it.
    plan = worker._leaf_plan
    files = _cgroup(tmp_path, memory_max=str(_GIB), memory_current=700 * _MIB)
    monkeypatch.setattr(worker, "_leaf_plan", lambda config, wanted: plan(config, wanted, **files))
    held = _LARGE.replace("200_000_000", "40_000_000")  # about 320 MB

    result = _build(tmp_path, [_to_build(recipe=held)], exec_timeout_secs=120)

    assert result.solids[0]["error"] is None


@pytest.mark.parametrize("scale", [1000.5, 1e9])
def test_a_scale_past_the_largest_any_unit_has_is_refused_before_anything_is_built(staging, scale):
    reply, _run_dir = _run(staging, [_stored()], export_scale=scale)

    assert reply.status_code == 422, reply.text


_PLAIN_LEAF = "from build123d import Box\nparams = {'w': 3.0}\nresult = Box(params['w'], 1, 1)\n"


def _one_leaf(**given):
    return worker._build_leaf(
        _PLAIN_LEAF,
        {"w": 3.0},
        deadline=time.monotonic() + 120,
        room=worker._Room(_GIB),
        children=worker._Children(None),
        config=Settings(),
        budget=_GIB,
        **given,
    )


@pytest.mark.skipif(not worker._HOLDS, reason="a leaf's holder says its memory where held")
def test_a_leaf_a_signal_ended_is_reported_with_the_memory_it_had_reached(monkeypatch):
    def killed(args, *, channel, **_):
        channel.peak, channel.signalled = 900 * _MIB, True
        return worker.ExecResult(ok=False, error="killed, past its memory limit or from outside")

    monkeypatch.setattr(worker, "_run_child", killed)

    said, timed_out = _one_leaf()

    assert not timed_out
    assert said.startswith(
        "killed, past its memory limit or from outside; it had reached 900 MiB of memory, "
        "where a leaf may take 1024 MiB past the kernel it loads"
    )


@pytest.mark.skipif(not worker._HOLDS, reason="a leaf's holder says its memory where held")
def test_a_leaf_that_met_its_limit_as_an_error_of_its_own_is_reported_with_the_same_numbers(
    monkeypatch,
):
    # The limit is met by whichever allocation reaches it: the interpreter's
    # raises where the kernel's is answered with a signal, and whoever sizes
    # the worker needs the numbers either way.
    def raised(args, *, channel, **_):
        channel.peak = 1400 * _MIB
        return worker.ExecResult(ok=False, error="MemoryError")

    monkeypatch.setattr(worker, "_run_child", raised)

    said, timed_out = _one_leaf()

    assert not timed_out
    assert said.startswith(
        "MemoryError; it had reached 1400 MiB of memory, "
        "where a leaf may take 1024 MiB past the kernel it loads"
    )


@pytest.mark.skipif(not worker._HOLDS, reason="a leaf's holder says its memory where held")
@pytest.mark.parametrize("error", ["killed at its clock", "MemoryError"])
def test_a_leaf_that_ran_out_of_time_is_not_said_to_have_run_out_of_memory(monkeypatch, error):
    def late(args, *, channel, **_):
        channel.peak, channel.signalled = 900 * _MIB, True
        return worker.ExecResult(ok=False, error=error, timed_out=True)

    monkeypatch.setattr(worker, "_run_child", late)

    assert _one_leaf() == (error, True)


@pytest.mark.skipif(not worker._HOLDS, reason="a leaf's holder says its memory where held")
def test_a_leaf_that_failed_of_itself_is_not_said_to_have_run_out_of_memory(monkeypatch):
    def failed(args, *, channel, **_):
        channel.peak = 900 * _MIB
        return worker.ExecResult(ok=False, error="NameError: name 'Bx' is not defined")

    monkeypatch.setattr(worker, "_run_child", failed)

    assert _one_leaf() == ("NameError: name 'Bx' is not defined", False)


@pytest.mark.skipif(not worker._HOLDS, reason="a leaf's holder says its memory where held")
def test_a_leaf_s_holder_says_the_most_memory_the_leaf_held(monkeypatch):
    seen = []
    close = worker._LeafChannel.close
    monkeypatch.setattr(
        worker._LeafChannel, "close", lambda self: seen.append(self.peak) or close(self)
    )

    made, _ = _one_leaf()

    assert isinstance(made, bytes)
    # A loaded kernel's worth at the least, and no more than this host holds.
    [peak] = seen
    assert 100 * _MIB < peak < 64 * _GIB


def _read_back(path: Path):
    """The box and the volume of what a STEP file holds, read by the kernel."""
    from build123d import import_step  # noqa: PLC0415 - the kernel, only for these

    shape = import_step(str(path))
    box = shape.bounding_box()
    return (tuple(box.min), tuple(box.max)), shape.volume


@measures
def test_one_stored_solid_put_together_at_a_scale_is_written_at_that_scale_in_every_kind(
    tmp_path,
):
    # Two parts placing a solid were always written at the scale; one part was
    # in its meshes and its measurements, and not in its STEP, whose writer
    # walks the shapes a scaled copy still holds unscaled.
    from build123d import Pos  # noqa: PLC0415 - the kernel, only for this

    cfg = Settings(worker_url="", exec_timeout_secs=120)
    sent = base64.b64encode(encode(bake((Pos(1, 2, 3) * Box(3, 2, 2)).solid(), 1.0))).decode(
        "ascii"
    )
    aside = [1.0, 0.0, 0.0, 10.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]

    def put_together(name: str, places: list, scale: float) -> Path:
        out = tmp_path / name
        out.mkdir()
        parts = [
            {"name": f"p{n}", "path": [], "group_ids": [], "color": None, "solid": 0}
            | {"location": at}
            for n, at in enumerate(places)
        ]
        ran = worker.measure_locally(
            {"name": "", "solids": [sent], "parts": parts},
            export_dir=str(out),
            scale=scale,
            export_scale=scale,
            check=None,
            kinds=("step", "stl"),
            config=cfg,
        )
        assert ran.ok, ran.error
        return out

    one = put_together("one", [_HERE], 1000.0)
    two = put_together("two", [_HERE, aside], 1000.0)
    plain = put_together("plain", [_HERE], 1.0)

    (low, high), volume = _read_back(one / "model.step")
    assert low == pytest.approx((-500.0, 1000.0, 2000.0), abs=1e-3)
    assert high == pytest.approx((2500.0, 3000.0, 4000.0), abs=1e-3)
    assert volume == pytest.approx(12.0e9, rel=1e-9)
    (their_low, their_high), theirs = _read_back(two / "model_p0.step")
    assert (low, high) == (pytest.approx(their_low, abs=1e-3), pytest.approx(their_high, abs=1e-3))
    assert volume == pytest.approx(theirs, rel=1e-9)
    # Named as it is at no scale: the one part of a product, under its name.
    assert b"PRODUCT('p0'" in (plain / "model.step").read_bytes()
    assert b"PRODUCT('p0'" in (one / "model.step").read_bytes()
    assert (one / "model.stl").stat().st_size == (plain / "model.stl").stat().st_size
