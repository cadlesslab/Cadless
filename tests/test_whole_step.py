"""A kit's whole STEP written from its stored solids, in a process that runs no code.

A kit of more parts than one process measures has its whole written here: each
distinct solid once, placed as often as the kit's parts place it. What holds
that process is held here too: a memory of its own, the request's clock, the
cap on one file, and a request of no more solid bytes than the operator set.
"""

from __future__ import annotations

import base64
import json
import math
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest
from build123d import Box, Cylinder
from fastapi import FastAPI
from fastapi.testclient import TestClient

from cadless import reaper, worker
from cadless.assembly_tree import MAX_PARTS, bake
from cadless.config import Settings
from cadless.solid_bytes import encode
from tests.live_server import LiveServer
from tests.measuring import measures
from tests.test_worker_items import _cgroup, _read_back
from worker import service

_HERE = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]
_MIB = 1024 * 1024


def _sent(shape) -> str:
    return base64.b64encode(encode(bake(shape.solid(), 1.0))).decode("ascii")


def _moved(x: float = 0.0, y: float = 0.0, z: float = 0.0) -> list[float]:
    return [1.0, 0.0, 0.0, x, 0.0, 1.0, 0.0, y, 0.0, 0.0, 1.0, z]


def _quarter(x: float = 0.0, y: float = 0.0, z: float = 0.0) -> list[float]:
    """A quarter turn about z, then a move."""
    return [0.0, -1.0, 0.0, x, 1.0, 0.0, 0.0, y, 0.0, 0.0, 1.0, z]


def _part(name: str, solid: int, location: list[float]) -> dict:
    return {
        "name": name,
        "path": [],
        "group_ids": [],
        "color": None,
        "solid": solid,
        "location": location,
    }


def _kit(scale: float = 1.0) -> dict:
    """A box three parts place, one of them turned, and a rod one part places."""
    return {
        "name": "",
        "solids": [_sent(Box(3, 2, 2)), _sent(Cylinder(1, 4))],
        "parts": [
            _part("a", 0, _HERE),
            _part("b", 0, _moved(x=10)),
            _part("c", 0, _quarter(y=20)),
            _part("rod", 1, _moved(z=30)),
        ],
        "scale": scale,
    }


_VOLUME = 3 * 12.0 + math.pi * 4.0
_LOW, _HIGH = (-1.5, -1.0, -1.0), (11.5, 21.5, 32.0)


def _cfg(**given) -> Settings:
    return Settings(**{"worker_url": "", "exec_timeout_secs": 120, **given})


@measures
def test_the_whole_holds_each_distinct_solid_once_and_places_it_once_a_part(tmp_path):
    result = worker.write_whole_locally(_kit(), export_dir=str(tmp_path), config=_cfg())

    assert result.ok, result.error
    assert result.assembly_step_path == str(tmp_path / "assembly.step")
    assert os.listdir(tmp_path) == ["assembly.step"]
    text = (tmp_path / "assembly.step").read_text()
    # Two solids' geometry, however many parts place them, and a placement a part.
    assert text.count("MANIFOLD_SOLID_BREP(") == 2
    assert text.count("NEXT_ASSEMBLY_USAGE_OCCURRENCE(") == 4
    assert "PRODUCT('rod'" in text
    # Each part where the kit places it: read back, the parts' box and volume.
    (low, high), volume = _read_back(tmp_path / "assembly.step")
    assert low == pytest.approx(_LOW, abs=1e-6)
    assert high == pytest.approx(_HIGH, abs=1e-6)
    assert volume == pytest.approx(_VOLUME, rel=1e-9)


@measures
def test_a_kit_in_other_units_has_its_whole_written_in_millimetres(tmp_path):
    # The solids arrive in the kit's units, as the store keeps them, and the
    # parts place them in those units: every length of the file is the scale's.
    result = worker.write_whole_locally(_kit(25.4), export_dir=str(tmp_path), config=_cfg())

    assert result.ok, result.error
    (low, high), volume = _read_back(tmp_path / "assembly.step")
    assert low == pytest.approx([25.4 * side for side in _LOW], abs=1e-4)
    assert high == pytest.approx([25.4 * side for side in _HIGH], abs=1e-4)
    assert volume == pytest.approx(_VOLUME * 25.4**3, rel=1e-9)
    assert (tmp_path / "assembly.step").read_text().count("MANIFOLD_SOLID_BREP(") == 2


@measures
def test_the_whole_is_written_under_a_memory_of_its_own_and_leaves_nothing_past_it(tmp_path):
    # The budget is what the work may take past the loaded kernel: a kit of
    # hundreds of solids, which is written in full at the default (below), is
    # past a budget of nothing.
    solids = [_sent(Box(1 + n / 100, 2, 2)) for n in range(300)]
    parts = [_part(f"p{n}", n % 300, _moved(x=4.0 * n)) for n in range(600)]
    kit = {"name": "", "solids": solids, "parts": parts, "scale": 1.0}
    held = tmp_path / "held"
    held.mkdir()

    starved = _cfg(worker_whole_memory_bytes=1, exec_timeout_secs=60)

    result = worker.write_whole_locally(kit, export_dir=str(held), config=starved)

    assert not result.ok
    # Named as the setting it is wherever the process ends, by its own word or
    # on a signal. A kernel with no memory left can also stay inside a call:
    # seen once in some dozens of runs, and that is what the clock ends.
    assert result.timed_out or "CADLESS_WORKER_WHOLE_MEMORY_BYTES" in result.error
    assert os.listdir(held) == []
    # Its own memory, and not a measurement's: that one set to nothing leaves
    # the whole what it is given.
    given = worker.write_whole_locally(
        kit, export_dir=str(tmp_path), config=_cfg(worker_measure_memory_bytes=1)
    )
    assert given.ok, given.error
    text = (tmp_path / "assembly.step").read_text()
    assert text.count("MANIFOLD_SOLID_BREP(") == 300
    assert text.count("NEXT_ASSEMBLY_USAGE_OCCURRENCE(") == 600


def test_a_whole_the_worker_has_no_room_for_is_refused_before_its_process_starts(
    tmp_path, monkeypatch, caplog
):
    # One job runs on the worker at a time, so a whole's process has the
    # worker to itself; what is asked is that the worker's own cap has room
    # for what the process is given, its kernel, its file and its holder.
    monkeypatch.setattr(worker, "_HOLDS", True)
    monkeypatch.setattr(worker, "_processors", lambda quota_file=None: 2)

    def cgroup(name: str, **files) -> dict:
        made = _cgroup(tmp_path / name, **files)
        return {key: made[key] for key in ("root", "own", "meminfo")}

    started = []
    monkeypatch.setattr(
        worker, "_run_child", lambda *a, **k: started.append(a) or worker.ExecResult(ok=True)
    )
    cfg = _cfg(worker_whole_memory_bytes=2304 * _MIB, worker_file_max_bytes=320 * _MIB)
    kit = {**_kit(), "solids": ["AAAA", "AAAA"]}
    needed = (352 + 2 * 12 + 2304 + 320 + 64) * _MIB + 6
    out = tmp_path / "out"
    out.mkdir()

    short = cgroup("short", memory_max=str(needed + 100 * _MIB - 1), memory_current=100 * _MIB)
    refused = worker.write_whole_locally(kit, export_dir=str(out), config=cfg, **short)
    assert not refused.ok and started == []
    # The caller is told the setting; how much room this worker had is its own log's.
    assert refused.error == (
        "the worker has no room for the memory a whole's process is given "
        "(CADLESS_WORKER_WHOLE_MEMORY_BYTES)"
    )
    assert f"room for {needed - 1} bytes" in caplog.text and f"may take {needed}" in caplog.text

    enough = cgroup("enough", memory_max=str(needed + 100 * _MIB), memory_current=100 * _MIB)
    assert worker.write_whole_locally(kit, export_dir=str(out), config=cfg, **enough).ok
    # Memory the worker holds as files it has read is given up when asked for.
    cached = cgroup("cached", memory_max=str(needed), memory_current=900 * _MIB)
    (tmp_path / "cached" / "cgroup" / "pod" / "worker" / "memory.stat").write_text(
        f"anon 1\ninactive_file {500 * _MIB}\nactive_file {400 * _MIB}\nshmem 7\n"
    )
    assert worker.write_whole_locally(kit, export_dir=str(out), config=cfg, **cached).ok
    # A cap that cannot be read refuses nothing, as for a measurement.
    unread = cgroup("unread", memory_max=None, memory_current=None)
    assert worker.write_whole_locally(kit, export_dir=str(out), config=cfg, **unread).ok
    assert len(started) == 3


def test_a_whole_s_process_that_ended_on_a_signal_is_said_with_the_memory_setting(
    tmp_path, monkeypatch
):
    # At its limit the kernel ends on the signal of a crash as often as it
    # raises: which of the two it was cannot be told, and the limit is named.
    ended = worker.ended_on_signal(-11, memory_limited=True)[0]
    monkeypatch.setattr(
        worker, "_run_child", lambda *a, **k: worker.ExecResult(ok=False, error=ended)
    )

    result = worker.write_whole_locally(_kit(), export_dir=str(tmp_path), config=_cfg())

    assert result.error == (
        "ended on SIGSEGV: a crash, or past its memory limit (CADLESS_WORKER_WHOLE_MEMORY_BYTES)"
    )


@measures
def test_a_whole_past_the_cap_on_one_file_is_refused_and_not_left_cut(tmp_path):
    cfg = _cfg(worker_file_max_bytes=4096)

    result = worker.write_whole_locally(_kit(), export_dir=str(tmp_path), config=cfg)

    assert not result.ok
    assert "4096" in result.error
    assert os.listdir(tmp_path) == []


@measures
def test_a_whole_not_written_within_the_request_s_clock_ran_out_of_time(tmp_path):
    cfg = _cfg(exec_timeout_secs=0.05)

    result = worker.write_whole_locally(_kit(), export_dir=str(tmp_path), config=cfg)

    assert not result.ok and result.timed_out
    assert os.listdir(tmp_path) == []


# Holds itself to the data it has and a little more, as the whole's process does once
# its kernel is loaded, and says each time whether it is at its memory.
_HELD_TO_WHAT_IT_HAS = """
import resource
from cadless._whole_child import _at_its_memory

said = [_at_its_memory()]
with open("/proc/self/status", encoding="ascii") as fh:
    held = next(int(line.split()[1]) * 1024 for line in fh if line.startswith("VmData:"))
hard = resource.getrlimit(resource.RLIMIT_DATA)[1]
resource.setrlimit(resource.RLIMIT_DATA, (held * 16, hard))
said.append(_at_its_memory())
resource.setrlimit(resource.RLIMIT_DATA, (held + held // 16, hard))
said.append(_at_its_memory())
print(said)
"""


@measures
def test_a_process_close_to_the_memory_it_holds_itself_to_is_said_to_be_at_it():
    # The kernel's STEP writer does not raise where an allocation fails: it
    # ends as a writer that wrote no file. The whole's process tells that from
    # any other failure of the writer by how close to its limit it is found.
    ran = subprocess.run(
        [sys.executable, "-c", _HELD_TO_WHAT_IT_HAS],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=Path(__file__).parent.parent,
    )

    assert ran.returncode == 0, ran.stderr
    assert ran.stdout.strip() == "[False, False, True]"


def _unplaced(kit: dict) -> None:
    kit["parts"] = kit["parts"][:3]


def _placing_nothing(kit: dict) -> None:
    kit["parts"][0]["solid"] = 2


def _mirrored(kit: dict) -> None:
    kit["parts"][1]["location"] = [-1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]


def _no_solid(kit: dict) -> None:
    kit["solids"][1] = base64.b64encode(b"not a solid").decode("ascii")


def _one_part(kit: dict) -> None:
    kit["solids"], kit["parts"] = kit["solids"][:1], kit["parts"][:1]


def _no_scale(kit: dict) -> None:
    kit["scale"] = -1.0


def _placed_solid(kit: dict) -> None:
    from build123d import Pos  # noqa: PLC0415 - the kernel, only for this

    kit["solids"][1] = base64.b64encode(encode((Pos(1, 0, 0) * Cylinder(1, 4)).solid())).decode()


def _a_bell_in_a_part_s_name(kit: dict) -> None:
    kit["parts"][0]["name"] = "a\x07" + "z" * 100


def _a_blank_group(kit: dict) -> None:
    kit["parts"][0] |= {"path": ["\u200b"], "group_ids": [0]}


def _a_line_in_the_kit_s_name(kit: dict) -> None:
    kit["name"] = "two\nlines"


_NO_NAME = "the kit sent cannot be written as a whole: a name in it is not one a build gives a part"


@measures
@pytest.mark.parametrize(
    ("change", "why"),
    [
        (_unplaced, "solid 1 is placed by no part"),
        (_placing_nothing, "a: it places no solid that was sent"),
        (_mirrored, "b: "),
        (_no_solid, "rod: the bytes are not a solid's"),
        (_one_part, "a whole is of several parts"),
        (_no_scale, "the scale"),
        (_placed_solid, "rod: its solid was sent placed, where only a part places one"),
    ],
    ids=[
        "a solid unplaced",
        "no such solid",
        "a mirror",
        "no solid",
        "one part",
        "no scale",
        "a solid sent placed",
    ],
)
def test_a_kit_that_is_no_kit_of_placed_solids_is_refused_with_nothing_written(
    tmp_path, change, why
):
    kit = _kit()
    change(kit)

    result = worker.write_whole_locally(kit, export_dir=str(tmp_path), config=_cfg())

    assert not result.ok
    assert why in result.error
    assert os.listdir(tmp_path) == []


@measures
@pytest.mark.parametrize(
    "change",
    [_a_bell_in_a_part_s_name, _a_blank_group, _a_line_in_the_kit_s_name],
    ids=["a part", "a group", "the kit"],
)
def test_a_name_no_build_gives_a_part_is_refused_in_words_that_repeat_none_of_it(tmp_path, change):
    # A kit's own names are held to a few characters long before they are sent;
    # the worker's route is not only a kit's to call, and what it is sent is
    # written into the file as a product's name.
    kit = _kit()
    change(kit)

    result = worker.write_whole_locally(kit, export_dir=str(tmp_path), config=_cfg())

    assert not result.ok
    assert result.error == _NO_NAME
    assert os.listdir(tmp_path) == []


def test_a_whole_is_written_only_on_a_worker_and_into_a_directory(tmp_path):
    with pytest.raises(RuntimeError):
        worker.write_whole_locally(
            _kit(), export_dir=str(tmp_path), config=_cfg(worker_url="http://worker:9000")
        )

    result = worker.write_whole(_kit(), export_dir=str(tmp_path), config=_cfg())
    assert not result.ok and result.unavailable

    nowhere = worker.write_whole_locally(_kit(), export_dir=None, config=_cfg())
    assert not nowhere.ok and "directory" in nowhere.error


def test_solids_past_what_the_operator_set_for_a_whole_are_refused_unsent(tmp_path):
    # Nothing listens there: sent, the answer would be that no worker did.
    cfg = _cfg(worker_url="http://127.0.0.1:9", worker_whole_max_bytes=64, data_dir=tmp_path)
    kit = {**_kit(), "solids": [b"s" * 40, b"t" * 40]}

    result = worker.write_whole(kit, export_dir=str(tmp_path), config=cfg, wall=5.0)

    assert not result.ok and not result.unavailable
    assert "80 bytes" in result.error and "64" in result.error


def test_the_whole_s_request_is_read_to_the_whole_s_cap_and_a_measurement_s_to_its_own(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("CADLESS_WORKER_STAGING_DIR", str(tmp_path))
    monkeypatch.setattr(service, "_stopped", None)
    client = TestClient(service.app)
    # Past either cap's room for parts, and no request anyone could read.
    body = json.dumps({"solids": ["A" * (MAX_PARTS * 1024 + 4096)]})
    sent = {"content": body, "headers": {"Content-Type": "application/json"}}

    monkeypatch.setenv("CADLESS_WORKER_WHOLE_MAX_BYTES", "1024")
    assert client.post("/whole", **sent).status_code == 413
    assert client.post("/measure", **sent).status_code == 422

    monkeypatch.delenv("CADLESS_WORKER_WHOLE_MAX_BYTES")
    monkeypatch.setenv("CADLESS_WORKER_MEASURE_MAX_BYTES", "1024")
    assert client.post("/whole", **sent).status_code == 422
    assert client.post("/measure", **sent).status_code == 413


def test_the_route_refuses_what_is_no_whole(monkeypatch, tmp_path):
    monkeypatch.setenv("CADLESS_WORKER_STAGING_DIR", str(tmp_path))
    monkeypatch.setattr(service, "_stopped", None)
    client = TestClient(service.app)
    part = _part("a", 0, _HERE)
    whole = {"solids": ["AAAA"], "parts": [part, part], "export_dir": str(tmp_path / "run")}

    assert client.post("/whole", json={**whole, "solids": []}).status_code == 422
    assert client.post("/whole", json={**whole, "parts": [part]}).status_code == 422
    assert client.post("/whole", json={**whole, "scale": 0}).status_code == 422
    assert client.post("/whole", json={**whole, "export_dir": None}).status_code == 422


@pytest.fixture
def on_a_worker(tmp_path, monkeypatch):
    """The worker service on loopback in this process, and the settings that reach it."""
    monkeypatch.setattr(reaper, "take_charge", lambda: None)
    monkeypatch.setattr(reaper, "running", frozenset)
    monkeypatch.setattr(reaper, "stop_all_since", lambda before: None)
    monkeypatch.setattr(service, "_stopped", None)
    data = tmp_path / "data"
    monkeypatch.setenv("CADLESS_WORKER_STAGING_DIR", str(data / "worker-staging"))
    live = LiveServer(service.app).start()
    try:
        yield Settings(
            worker_url=f"http://127.0.0.1:{live.port}",
            data_dir=data,
            worker_staging_dir=data / "worker-staging",
        )
    finally:
        live.stop()


def _solids_as_bytes(kit: dict) -> dict:
    return {**kit, "solids": [base64.b64decode(data) for data in kit["solids"]]}


@measures
def test_the_api_has_the_worker_write_a_whole_and_takes_the_one_file(on_a_worker, tmp_path):
    out = tmp_path / "out"
    out.mkdir()

    result = worker.write_whole(
        _solids_as_bytes(_kit()), export_dir=str(out), config=on_a_worker, wall=120.0
    )

    assert result.ok, result.error
    assert result.assembly_step_path == str(out / "assembly.step")
    assert os.listdir(out) == ["assembly.step"]
    assert _read_back(out / "assembly.step")[1] == pytest.approx(_VOLUME, rel=1e-9)
    # Nothing of the request is left in staging.
    assert os.listdir(on_a_worker.worker_staging_root) == []


def test_a_whole_s_request_is_one_of_a_kit_s_on_the_clock_it_was_given(monkeypatch):
    # As a kit's leaves are sent: a build that finds it ahead waits it out and
    # goes before the kit's next request, and the worker is held for its clock.
    asked = []

    def delegate(route, body, export_dir, cfg, wall, *, kit=False, **_):
        asked.append((route, wall, kit, sorted(body)))
        return worker.ExecResult(ok=True)

    monkeypatch.setattr(worker, "_delegate", delegate)
    cfg = _cfg(worker_url="http://worker:9000", bake_exec_timeout_secs=300.0)
    kit = _solids_as_bytes(_kit())

    worker.write_whole(kit, export_dir="out", config=cfg, wall=7.0)
    worker.write_whole(kit, export_dir="out", config=cfg)

    fields = ["name", "parts", "scale", "solids"]
    assert asked == [("/whole", 7.0, True, fields), ("/whole", 300.0, True, fields)]


def test_a_worker_without_the_route_is_one_of_an_earlier_release(tmp_path):
    live = LiveServer(FastAPI()).start()
    try:
        cfg = Settings(worker_url=f"http://127.0.0.1:{live.port}", data_dir=tmp_path / "data")
        result = worker.write_whole(
            _solids_as_bytes(_kit()), export_dir=str(tmp_path), config=cfg, wall=5.0
        )
    finally:
        live.stop()

    assert not result.ok and result.unavailable
    assert worker.of_an_earlier_release(result)


@measures
def test_a_build_sent_while_a_whole_is_written_is_answered_busy_not_run_beside_it(
    on_a_worker, tmp_path, monkeypatch
):
    # One job at a time on the worker, the whole's among them: no build's code
    # runs while the stored solids of another's kit are in its hands.
    writing, release, real = threading.Event(), threading.Event(), service.write_whole_locally

    def held(kit, **given):
        writing.set()
        release.wait(timeout=30)
        return real(kit, **given)

    monkeypatch.setattr(service, "write_whole_locally", held)
    out = tmp_path / "out"
    out.mkdir()
    results = []
    whole = threading.Thread(
        target=lambda: results.append(
            worker.write_whole(
                _solids_as_bytes(_kit()), export_dir=str(out), config=on_a_worker, wall=120.0
            )
        )
    )
    whole.start()
    try:
        assert writing.wait(timeout=30)
        client = TestClient(service.app)
        busy = client.post("/run", json={"code": "result = 1"})
    finally:
        release.set()
        whole.join(timeout=120)

    assert busy.status_code == 503 and busy.headers.get("Retry-After") == "1"
    assert results[0].ok, results[0].error
