"""Remote worker delegation + worker service tests."""

import base64
import contextlib
import http.server
import json
import os
import socket
import socketserver
import threading
import time
import urllib.request
from pathlib import Path

import pytest

from cadless import worker
from cadless.config import Settings, settings
from cadless.item_key import ItemKeyError
from cadless.solid_bytes import encode_kit
from cadless.staging import open_run
from cadless.worker import measure_solids, run_code


class _Once:
    """Reads as a reply does: its whole body once, then nothing."""

    def read1(self, size=-1):
        if getattr(self, "_given", False):
            return b""
        self._given = True
        return self.read()


@pytest.fixture(autouse=True)
def unreaped(monkeypatch):
    """The worker's reaper stood in for: no test here is about it, and it is Linux's alone."""
    from cadless import reaper

    monkeypatch.setattr(reaper, "take_charge", lambda: None)
    monkeypatch.setattr(reaper, "running", frozenset)
    monkeypatch.setattr(reaper, "stop_all_since", lambda before: None)


@pytest.fixture(autouse=True)
def staging(monkeypatch, tmp_path):
    """The staging root every setting built in a test here names, api and worker alike."""
    root = tmp_path / "staging"
    monkeypatch.setenv("CADLESS_WORKER_STAGING_DIR", str(root))
    return root


class _Reply(_Once):
    def __init__(self, body: dict):
        self._b = json.dumps(body).encode()

    def read(self):
        return self._b

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _worker_writing(monkeypatch, files, *, reply=None, sent=None, link=None):
    """A worker that writes ``files`` into the directory it is sent and reports their paths.

    ``link`` maps a name to a target the worker plants there as a link instead.
    """
    import urllib.request

    def worker(req, timeout=None):
        body = json.loads(req.data.decode())
        if sent is not None:
            sent.update(body, url=req.full_url)
        where = Path(body["export_dir"])
        paths = {}
        for field, (name, data) in files.items():
            (where / name).write_bytes(data)
            paths[field] = str(where / name)
        for name, target in (link or {}).items():
            os.symlink(target, where / name)
        return _Reply({"ok": True, "volume": 8.0, "bbox": [2, 2, 2], **paths, **(reply or {})})

    monkeypatch.setattr(urllib.request, "urlopen", worker)


def _remote() -> Settings:
    return Settings(worker_url="http://worker:9000")


class _SocketServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True


@pytest.fixture
def worker_socket(sockets):
    """A worker answering on a Unix socket: its path, and the requests it was sent."""
    path, seen = sockets / "worker.sock", []

    class Worker(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append(
                (self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            )
            reply = json.dumps({"ok": True, "volume": 8.0, "bbox": [2, 2, 2]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

        def log_message(self, *_):
            pass

    server = _SocketServer(str(path), Worker)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield path, seen
    server.shutdown()
    server.server_close()


def test_a_worker_on_a_unix_socket_is_reached_over_it_and_no_proxy(monkeypatch, worker_socket):
    path, seen = worker_socket
    # Were a proxy consulted, the request would reach the worker in the form a
    # proxy takes, which it does not route.
    for name in ("http_proxy", "HTTP_PROXY"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")

    res = run_code("result = 1", config=Settings(worker_url=f"unix:{path}"))

    assert res.ok and res.volume == 8.0
    assert [(url, body["code"]) for url, body in seen] == [("/run", "result = 1")]


def test_a_reply_over_the_socket_cannot_send_the_api_onto_the_network(sockets):
    # Anything at the socket's path is reached, so a redirect it answers with
    # must not be followed: the api has a network, the worker does not.
    outside, reached = socket.socket(), []
    outside.bind(("127.0.0.1", 0))
    outside.listen()
    outside.settimeout(5)

    def note_who_comes():
        try:
            reached.append(outside.accept())
        except OSError:
            pass

    watcher = threading.Thread(target=note_who_comes, daemon=True)
    watcher.start()
    where = f"https://127.0.0.1:{outside.getsockname()[1]}/elsewhere"

    class Redirecting(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(302)
            self.send_header("Location", where)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *_):
            pass

    path = sockets / "worker.sock"
    server = _SocketServer(str(path), Redirecting)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        res = run_code("result = 1", config=Settings(worker_url=f"unix:{path}"))
    finally:
        server.shutdown()
        server.server_close()
        outside.close()
        watcher.join(10)

    assert not res.ok
    assert reached == []


def test_a_unix_socket_with_no_worker_on_it_leaves_the_build_unavailable(sockets):
    res = run_code("result = 1", config=Settings(worker_url=f"unix:{sockets / 'none.sock'}"))

    # Dialled and found absent, not an address the client could not read.
    assert not res.ok and res.unavailable and "No such file" in res.error


def test_a_worker_on_a_socket_that_never_answers_is_given_up_on(sockets):
    path = sockets / "silent.sock"
    silent = socket.socket(socket.AF_UNIX)
    silent.bind(str(path))
    silent.listen()
    req = urllib.request.Request("http://worker/run", data=b"{}", method="POST")
    outcome, cutoffs = [], []

    def ask():
        try:
            worker._send(
                req, Settings(worker_url=f"unix:{path}"), 1.0, time.monotonic() + 30, cutoffs
            )
        except OSError as exc:
            outcome.append(exc)
        finally:
            for cutoff in cutoffs:
                cutoff.cancel()

    asking = threading.Thread(target=ask, daemon=True)
    try:
        asking.start()
        asking.join(10)
    finally:
        silent.close()

    assert not asking.is_alive() and outcome


def test_run_code_delegates_when_worker_url_set(monkeypatch, tmp_path, staging):
    sent = {}
    _worker_writing(monkeypatch, {}, sent=sent)

    res = run_code("result = 1", export_dir=str(tmp_path / "run"), config=_remote())

    assert res.ok and res.volume == 8.0 and res.bbox == (2, 2, 2)
    assert sent["url"] == "http://worker:9000/run"
    # Never the run directory itself: a staging directory of the build's own.
    assert Path(sent["export_dir"]).parent == staging.resolve()


def test_a_stored_solid_goes_to_the_worker_s_measure_route_as_its_bytes_and_no_code(
    monkeypatch, tmp_path
):
    from build123d import Box

    from cadless.assembly_tree import build_tree

    sent = {}
    _worker_writing(monkeypatch, {"stl_path": ("model.stl", b"stl")}, sent=sent)
    base = Box(1, 1, 1)
    base.label = "base"
    kit = encode_kit(build_tree(base))

    res = measure_solids(
        kit,
        export_dir=str(tmp_path / "run"),
        scale=10.0,
        check={"order": [0]},
        kinds=["stl"],
        config=_remote(),
    )

    assert res.ok and res.stl_path == str(tmp_path / "run" / "model.stl")
    assert sent["url"] == "http://worker:9000/measure"
    # Nothing asked of an older worker that it was never asked before.
    assert "code" not in sent and "levels" not in sent
    assert [base64.b64decode(data) for data in sent["solids"]] == kit["solids"]
    assert sent["parts"] == kit["parts"] and sent["name"] == "base"
    assert sent["scale"] == 10.0
    assert sent["check"]["order"] == [0] and sent["kinds"] == ["stl"]
    # A measurement of several parts is an assembly's, and runs on its clock.
    assert sent["timeout"] == _remote().assembly_exec_timeout_secs


def test_the_build_s_files_are_taken_out_of_staging_into_the_run_directory(
    monkeypatch, tmp_path, staging
):
    run_dir = tmp_path / "run"
    sent = {}
    _worker_writing(
        monkeypatch,
        {"step_path": ("model.step", b"step"), "glb_path": ("model.glb", b"glb")},
        sent=sent,
    )

    res = run_code("result = 1", export_dir=str(run_dir), config=_remote())

    assert (res.step_path, res.glb_path) == (
        str(run_dir / "model.step"),
        str(run_dir / "model.glb"),
    )
    assert (run_dir / "model.step").read_bytes() == b"step"
    # Staging is cleared once taken: nothing reads it again.
    assert not Path(sent["export_dir"]).exists()


def test_a_reported_path_that_was_not_taken_is_dropped(monkeypatch, tmp_path):
    secret = tmp_path / "settings.json"
    secret.write_text("keys")
    _worker_writing(
        monkeypatch,
        {"step_path": ("model.step", b"step")},
        reply={"stl_path": str(secret), "obj_path": "/elsewhere/model.obj"},
    )

    res = run_code("result = 1", export_dir=str(tmp_path / "run"), config=_remote())

    assert res.ok and res.step_path == str(tmp_path / "run" / "model.step")
    assert (res.stl_path, res.obj_path) == (None, None)


def test_a_run_with_no_export_directory_keeps_no_path(monkeypatch):
    import urllib.request

    reported = {"ok": True, "volume": 1.0, "bbox": [1, 1, 1], "stl_path": "/shared/model.stl"}
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: _Reply(reported))

    res = run_code("result = 1", config=_remote())

    assert res.ok and res.stl_path is None


def test_a_link_the_build_left_in_staging_fails_it(monkeypatch, tmp_path):
    secret = tmp_path / "settings.json"
    secret.write_text("keys")
    run_dir = tmp_path / "run"
    _worker_writing(monkeypatch, {}, link={"model.stl": secret})

    res = run_code("result = 1", export_dir=str(run_dir), config=_remote())

    assert (res.ok, res.unavailable) == (False, False)
    assert res.error == "the build's files were refused: model.stl is not a plain file"
    assert not (run_dir / "model.stl").exists()


def test_a_worker_refusing_the_build_s_directory_says_why_and_is_not_repaired(
    monkeypatch, tmp_path
):
    import io
    import urllib.error
    import urllib.request

    said = b'{"detail": "the export directory is not empty"}'

    def refused(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 503, "Service Unavailable", {}, io.BytesIO(said))

    monkeypatch.setattr(urllib.request, "urlopen", refused)

    res = run_code("result = 1", export_dir=str(tmp_path / "run"), config=_remote())

    assert res.unavailable
    assert res.error.endswith("(the export directory is not empty)")


def test_a_worker_that_gave_no_answer_leaves_the_run_directory_alone(monkeypatch, tmp_path):
    import urllib.error
    import urllib.request

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "model.stl").write_bytes(b"an earlier attempt")
    sent = {}

    def no_answer(req, timeout=None):
        sent.update(json.loads(req.data.decode()))
        (Path(sent["export_dir"]) / "model.stl").write_bytes(b"half written")
        raise urllib.error.HTTPError(req.full_url, 503, "busy", {}, None)

    monkeypatch.setattr(urllib.request, "urlopen", no_answer)

    res = run_code("result = 1", export_dir=str(run_dir), config=_remote())

    assert res.unavailable
    assert (run_dir / "model.stl").read_bytes() == b"an earlier attempt"
    assert not Path(sent["export_dir"]).exists()


def test_run_code_remote_forwards_export_scale(monkeypatch, tmp_path):
    captured = {}

    class FakeResp(_Once):
        def __init__(self, body):
            self._b = body.encode()

        def read(self):
            return self._b

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=None):
        captured["body"] = json.loads(req.data.decode())
        return FakeResp(json.dumps({"ok": True, "volume": 8.0, "bbox": [2, 2, 2]}))

    import urllib.request

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    cfg = Settings(worker_url="http://worker:9000")
    run_code("result = 1", export_dir=str(tmp_path / "run"), export_scale=1000.0, config=cfg)
    assert captured["body"]["export_scale"] == 1000.0


def test_worker_service_passes_export_scale_through(monkeypatch):
    from fastapi.testclient import TestClient

    import worker.service as service

    captured = {}

    def fake_run_code(
        code, *, export_dir=None, export_scale=1.0, check_assembly=False, config=None
    ):
        captured["export_scale"] = export_scale
        from cadless.worker import ExecResult

        return ExecResult(ok=True, volume=1.0, bbox=(1, 1, 1))

    monkeypatch.setattr(service, "run_code", fake_run_code)
    with TestClient(service.app) as c:
        r = c.post("/run", json={"code": "result = 1", "export_scale": 1000.0})
    assert r.status_code == 200
    assert captured["export_scale"] == 1000.0


def test_run_code_remote_handles_unreachable_worker(monkeypatch):
    def boom(req, timeout=None):
        raise OSError("connection refused")

    import urllib.request

    monkeypatch.setattr(urllib.request, "urlopen", boom)
    res = run_code("x", config=Settings(worker_url="http://worker:9000"))
    assert not res.ok and "worker unreachable" in res.error


def test_worker_service_health():
    from fastapi.testclient import TestClient

    from worker.service import app

    with TestClient(app) as c:
        assert c.get("/health").json() == {"status": "ok"}


@pytest.mark.build123d
def test_worker_service_run_executes_build123d(staging):
    from fastapi.testclient import TestClient

    from worker.service import app

    with TestClient(app) as c:
        r = c.post(
            "/run",
            json={
                "code": "from build123d import *\nresult = Box(3,3,3)",
                "export_dir": str(open_run(staging)),
            },
        )
    assert r.status_code == 200
    data = r.json()
    assert data["ok"] is True
    assert abs(data["volume"] - 27.0) < 0.1


# --- the assembly verdict, on the remote path -----------------------------


def test_run_code_remote_sends_the_assembly_flag(monkeypatch):
    import urllib.request

    captured = {}

    class FakeResp(_Once):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({"ok": True, "volume": 1.0, "bbox": [1, 1, 1]}).encode()

    def fake_urlopen(req, timeout=None):
        captured["body"] = json.loads(req.data.decode())
        return FakeResp()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    cfg = Settings(worker_url="http://worker:9000")
    run_code("result = 1", check_assembly=True, config=cfg)
    assert captured["body"]["check_assembly"] is True


@pytest.mark.parametrize("assembly_turn, clock", [(True, 90.0), (False, 30.0)])
def test_run_code_remote_sends_the_clock_the_build_runs_on(monkeypatch, assembly_turn, clock):
    import urllib.request

    captured = {}

    class FakeResp(_Once):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({"ok": True, "volume": 1.0, "bbox": [1, 1, 1]}).encode()

    def fake_urlopen(req, timeout=None):
        captured["body"] = json.loads(req.data.decode())
        captured["wait"] = timeout
        return FakeResp()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    cfg = Settings(
        worker_url="http://worker:9000", exec_timeout_secs=30.0, assembly_exec_timeout_secs=90.0
    )
    run_code("result = 1", check_assembly=True, assembly_turn=assembly_turn, config=cfg)
    assert captured["body"]["timeout"] == clock
    assert captured["wait"] > clock  # the api waits out the clock it sent


def test_worker_service_runs_a_measured_build_on_the_clock_it_is_sent():
    from fastapi.testclient import TestClient

    from worker.service import app

    loop = {"code": "while True:\n    pass\nresult = 1", "check_assembly": True, "timeout": 1.0}
    with TestClient(app) as c:
        reply = c.post("/run", json=loop).json()
    assert reply["timed_out"]
    assert "exceeded 1s" in reply["error"]


def test_run_code_remote_rebuilds_the_assembly_measurements(monkeypatch):
    import urllib.request

    class FakeResp(_Once):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps(
                {
                    "ok": True,
                    "volume": 1.0,
                    "bbox": [1, 1, 1],
                    "assembly": {
                        "part_bboxes": [[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]],
                        "overlaps": [],
                        "gaps": [[0, 1, 0.2]],
                        "order": [0, 1],
                        "trapped": [],
                        "unchecked": [],
                    },
                }
            ).encode()

    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: FakeResp())
    res = run_code("result = 1", config=Settings(worker_url="http://worker:9000"))
    assert res.assembly is not None
    assert res.assembly.order == [0, 1]
    assert res.assembly.part_bboxes == [[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]]


def test_run_code_remote_carries_the_part_names(monkeypatch):
    """A result rebuilt key by key drops whatever key it does not copy."""
    import urllib.request

    parts = [
        {"index": 0, "name": "chassis", "path": ["car"], "color": None},
        {"index": 1, "name": "wheel", "path": ["car"], "color": [1.0, 0.0, 0.0, 1.0]},
    ]

    class FakeResp(_Once):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps(
                {"ok": True, "volume": 1.0, "bbox": [1, 1, 1], "parts": parts}
            ).encode()

    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: FakeResp())
    res = run_code("result = 1", config=Settings(worker_url="http://worker:9000"))
    assert res.parts == parts


def _closure_named(length):
    """A closure's kit of one stored solid, named by ``length`` characters."""
    return {
        "name": "x" * length,
        "solids": [{"key": "c" * 64, "brep": "YnJlcA=="}],
        "parts": [{"name": "a", "solid": 0, "location": [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0]}],
    }


def _closure(tmp_path):
    """A closure's kit of one stored solid, sent to the worker's items route."""
    return worker.run_items(_closure_named(0), export_dir=str(tmp_path / "run"), config=_remote())


@pytest.mark.parametrize("ok", [True, False], ids=["built", "failed"])
def test_the_leaves_a_closure_s_worker_reports_are_read_whether_it_built_or_not(
    monkeypatch, tmp_path, ok
):
    leaves = [
        {"key": "a" * 64, "hit": True, "error": None},
        {"key": "b" * 64, "hit": False, "error": "the recipe is refused"},
    ]
    _worker_writing(monkeypatch, {}, reply={"ok": ok, "solids": leaves})

    res = _closure(tmp_path)

    # A worker of an earlier release names no toolchain for a leaf it built.
    assert res.solids == [{**leaf, "toolchain": None} for leaf in leaves]


def test_a_failed_build_s_files_are_not_taken_and_the_run_directory_is_left(monkeypatch, tmp_path):
    # What a build wrote before it failed -- a step cut short by a kill -- is
    # no file of a build, and an earlier build's files are not cleared for it.
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "model.stl").write_bytes(b"an earlier build's")
    _worker_writing(
        monkeypatch,
        {
            "step_path": ("model.step", b"half"),
            "stl_path": ("model.stl", b"half"),
            "solid": ("solid.brep", b"an older worker's"),
        },
        reply={"ok": False, "error": "post-process: the disk is full"},
    )

    res = run_code("result = 1", export_dir=str(run_dir), config=_remote())

    assert not res.ok
    assert sorted(p.name for p in run_dir.iterdir()) == ["model.stl"]
    assert (run_dir / "model.stl").read_bytes() == b"an earlier build's"


def test_a_failed_closure_s_built_leaves_are_still_taken(monkeypatch, tmp_path):
    # A closure fails where one leaf fails, and every leaf it did build is
    # still stored: those leaves are what the failed reply is for. An earlier
    # run's leaf is cleared all the same, or it would be read as this one's.
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "leaf_1.brep").write_bytes(b"an earlier run's")
    _worker_writing(
        monkeypatch,
        {"leaf": ("leaf_0.brep", b"brep"), "glb_path": ("model.glb", b"half")},
        reply={"ok": False, "solids": [{"key": "a" * 64, "hit": False, "error": None}]},
    )

    _closure(tmp_path)

    assert sorted(p.name for p in (tmp_path / "run").iterdir()) == ["leaf_0.brep"]


def test_what_a_worker_says_of_a_leaf_is_cut_short(monkeypatch, tmp_path):
    said = {"key": "a" * 64, "hit": False, "error": "x" * 100_000}
    _worker_writing(monkeypatch, {}, reply={"ok": False, "solids": [said]})

    res = _closure(tmp_path)

    assert 0 < len(res.solids[0]["error"]) <= 1000


def test_more_leaves_reported_than_a_build_has_parts_are_not_read(monkeypatch, tmp_path):
    monkeypatch.setattr(worker, "MAX_PARTS", 2)
    leaves = [{"key": key * 64, "hit": True, "error": None} for key in "abc"]
    _worker_writing(monkeypatch, {}, reply={"solids": leaves})

    res = _closure(tmp_path)

    assert res.ok and res.solids is None


@pytest.mark.parametrize("route", ["run", "measure"])
def test_leaves_any_other_build_reports_are_not_read(monkeypatch, tmp_path, route):
    # Only a closure's build has leaves; any other's result says it has none.
    leaves = [{"key": "a" * 64, "hit": True, "error": None}]
    _worker_writing(monkeypatch, {}, reply={"solids": leaves})
    out = str(tmp_path / "run")

    if route == "run":
        res = run_code("result = 1", export_dir=out, config=_remote())
    else:
        kit = {"name": "", "solids": [b"brep"], "parts": [{"name": "a", "solid": 0}]}
        res = measure_solids(kit, export_dir=out, config=_remote())

    assert res.ok and res.solids is None


def test_a_measurement_past_what_the_worker_reads_is_refused_with_nothing_sent(
    monkeypatch, tmp_path
):
    # Its solid is within the cap; what is past it is the request around it.
    sent = {}
    _worker_writing(monkeypatch, {}, sent=sent)
    kit = {"name": "x" * 3_000_000, "solids": [b"brep"], "parts": [{"name": "a", "solid": 0}]}
    cfg = _remote().model_copy(update={"worker_measure_max_bytes": 1000})

    res = measure_solids(kit, export_dir=str(tmp_path / "run"), config=cfg)

    assert not res.ok and not res.unavailable
    assert res.error.startswith("the request is ")
    assert not sent


def test_a_request_past_what_the_worker_reads_waits_for_no_slot(monkeypatch, tmp_path):
    # Refused however long it waited: waiting out the slot, it read as a busy worker.
    monkeypatch.setattr(worker, "_SLOTS", {})
    cfg = _remote().model_copy(update={"worker_measure_max_bytes": 1000, "worker_max_builds": 1})
    taken = worker._slots(1)
    taken.acquire()
    try:
        res = worker.run_items(
            _closure_named(3_000_000), export_dir=str(tmp_path / "run"), config=cfg, wall=0.5
        )
    finally:
        taken.release()

    assert not res.ok and not res.unavailable and not res.busy
    assert res.error.startswith("the request is ")


def test_a_request_its_directory_takes_past_what_the_worker_reads_is_refused_unsent(
    monkeypatch, tmp_path
):
    sent = {}
    _worker_writing(monkeypatch, {}, sent=sent)
    cfg = _remote().model_copy(update={"worker_measure_max_bytes": 1000})
    # Exactly at the cap with no directory named, so past it once one is.
    bare = len(worker._request(_closure_named(0), None, 30.0))
    build = _closure_named(worker.solids_request_cap(cfg) - bare)

    res = worker.run_items(build, export_dir=str(tmp_path / "run"), config=cfg, wall=30.0)

    assert not res.ok and res.error.startswith("the request is ")
    assert not sent


@pytest.mark.parametrize(
    "entry",
    [
        {"key": "A" * 64, "hit": False, "error": None},
        {"key": "a" * 63, "hit": False, "error": None},
        {"key": "a" * 64, "hit": 1, "error": None},
        {"key": "a" * 64, "hit": False, "error": 7},
        "a" * 64,
    ],
    ids=["key-not-lowercase", "key-short", "hit-not-a-flag", "error-not-text", "not-an-entry"],
)
def test_one_leaf_reported_as_anything_else_drops_them_all(monkeypatch, tmp_path, entry):
    # Read past, it would put the next leaf's outcome under another's key.
    good = {"key": "c" * 64, "hit": True, "error": None}
    _worker_writing(monkeypatch, {}, reply={"solids": [good, entry]})

    res = _closure(tmp_path)

    assert res.ok and res.solids is None


def test_run_code_remote_carries_the_whole_assembly_paths(monkeypatch, tmp_path):
    run_dir = tmp_path / "run"
    _worker_writing(
        monkeypatch,
        {
            "assembly_glb_path": ("assembly.glb", b"glb"),
            "assembly_step_path": ("assembly.step", b"step"),
        },
    )
    res = run_code("result = 1", export_dir=str(run_dir), config=_remote())
    assert (res.assembly_glb_path, res.assembly_step_path) == (
        str(run_dir / "assembly.glb"),
        str(run_dir / "assembly.step"),
    )


def test_run_code_remote_survives_a_payload_from_a_different_engine_build(monkeypatch):
    # Unpacked, a key the reader does not know raises TypeError, which turns an
    # api/worker version skew into a broken call. This field must degrade
    # instead: read what it recognises, ignore the rest.
    import urllib.request

    class FakeResp(_Once):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps(
                {
                    "ok": True,
                    "volume": 1.0,
                    "bbox": [1, 1, 1],
                    "assembly": {"order": [0, 1], "invented_by_a_later_build": 7},
                }
            ).encode()

    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: FakeResp())
    res = run_code("result = 1", config=Settings(worker_url="http://worker:9000"))
    assert res.assembly is not None
    assert res.assembly.order == [0, 1]


def test_run_code_remote_without_the_field_leaves_it_unset(monkeypatch):
    import urllib.request

    class FakeResp(_Once):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({"ok": True, "volume": 1.0, "bbox": [1, 1, 1]}).encode()

    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: FakeResp())
    res = run_code("result = 1", config=Settings(worker_url="http://worker:9000"))
    assert res.assembly is None


def test_worker_service_passes_the_assembly_flag_through(monkeypatch):
    from fastapi.testclient import TestClient

    import worker.service as service

    captured = {}

    def fake_run_code(
        code, *, export_dir=None, export_scale=1.0, check_assembly=False, config=None
    ):
        captured["check_assembly"] = check_assembly
        from cadless.worker import ExecResult

        return ExecResult(ok=True, volume=1.0, bbox=(1, 1, 1))

    monkeypatch.setattr(service, "run_code", fake_run_code)
    with TestClient(service.app) as c:
        r = c.post("/run", json={"code": "result = 1", "check_assembly": True})
    assert r.status_code == 200
    assert captured["check_assembly"] is True


def test_worker_service_can_serialise_a_result_carrying_measurements(monkeypatch):
    # worker/service.py returns asdict(result) straight to FastAPI, so a field
    # holding anything but a dataclass of primitives becomes a 500. Executed
    # rather than assumed: that is the whole reason the type is what it is.
    from fastapi.testclient import TestClient

    import worker.service as service
    from cadless.assembly_check import AssemblyMeasurements
    from cadless.worker import ExecResult

    def fake_run_code(code, **kw):
        return ExecResult(
            ok=True,
            volume=1.0,
            bbox=(1, 1, 1),
            assembly=AssemblyMeasurements(
                part_bboxes=[[1.0, 1.0, 1.0]], gaps=[[0, 1, 0.2]], order=[0, 1]
            ),
        )

    monkeypatch.setattr(service, "run_code", fake_run_code)
    with TestClient(service.app) as c:
        r = c.post("/run", json={"code": "result = 1", "check_assembly": True})
    assert r.status_code == 200
    assert r.json()["assembly"]["order"] == [0, 1]


def test_worker_service_names_the_toolchain_it_built_on(monkeypatch):
    from fastapi.testclient import TestClient

    import worker.service as service
    from cadless.item_key import helpers_called, toolchain_identity
    from cadless.worker import ExecResult

    code = "result = split_and_join(Box(1, 1, 1))\n"
    monkeypatch.setattr(
        service, "run_code", lambda code, **kw: ExecResult(ok=True, volume=1.0, bbox=(1, 1, 1))
    )
    with TestClient(service.app) as c:
        r = c.post("/run", json={"code": code})

    assert r.status_code == 200
    assert r.json()["toolchain"] == toolchain_identity(helpers_called(code))


def test_worker_service_names_no_toolchain_for_a_build_that_failed(monkeypatch):
    from fastapi.testclient import TestClient

    import worker.service as service
    from cadless.worker import ExecResult

    monkeypatch.setattr(service, "run_code", lambda code, **kw: ExecResult(ok=False, error="no"))
    monkeypatch.setattr(worker, "toolchain_identity", lambda helpers=(): NAMED)
    with TestClient(service.app) as c:
        r = c.post("/run", json={"code": "result = Box(1, 1, 1)\n"})

    assert (r.status_code, r.json()["ok"], r.json()["toolchain"]) == (200, False, None)


@pytest.mark.parametrize("error", [ItemKeyError("refused"), OSError("unreadable")], ids=str)
def test_worker_service_keeps_a_build_whose_toolchain_it_cannot_name(monkeypatch, capsys, error):
    from fastapi.testclient import TestClient

    import worker.service as service
    from cadless.worker import ExecResult

    def unnamed(helpers=()):
        raise error

    monkeypatch.setattr(
        service, "run_code", lambda code, **kw: ExecResult(ok=True, volume=1.0, bbox=(1, 1, 1))
    )
    monkeypatch.setattr(worker, "toolchain_identity", unnamed)
    with TestClient(service.app) as c:
        r = c.post("/run", json={"code": "result = Box(1, 1, 1)\n"})

    assert (r.status_code, r.json()["ok"], r.json()["toolchain"]) == (200, True, None)
    assert f"cannot name the toolchain a build ran on: {error!r}" in capsys.readouterr().err


# A toolchain in the form the key library writes, for a reader that checks no more.
NAMED = (
    "build123d=build123d==0.11.1;ocp=cadquery-ocp-novtk==7.9.3.1.1;python=3.12;"
    "platform=linux-x86_64;runtime=" + "ab" * 32 + ";helpers=-;fonts=" + "ef" * 32
)


@pytest.mark.parametrize(
    ("sent", "read"),
    [
        (NAMED, NAMED),
        (NAMED.replace("0.11.1", "1" * 128), NAMED.replace("0.11.1", "1" * 128)),
        (NAMED + ";zzz=1", None),
        (NAMED.replace("0.11.1", "1" * 129), None),
        ("x" * 2**20, None),
        (7, None),
    ],
    ids=[
        "in its form",
        "a part at its most",
        "in another",
        "a part past its most",
        "far past",
        "not text",
    ],
)
def test_run_code_remote_reads_the_toolchain_the_worker_names(monkeypatch, sent, read):
    body = {"ok": True, "volume": 1.0, "bbox": [1, 1, 1], "toolchain": sent}
    body["release"] = worker.engine_release()

    assert _reply(monkeypatch, json.dumps(body)).toolchain == read


@pytest.mark.parametrize("release", [None, "0.0.0+another", 7], ids=["none", "another", "not text"])
def test_a_toolchain_is_read_only_beside_this_api_s_engine_release(monkeypatch, release):
    # No key holds how a worker carries what it built, so a worker of another
    # release names the same toolchain: the build it made is stored under none.
    body = {"ok": True, "volume": 1.0, "bbox": [1, 1, 1], "toolchain": NAMED}
    if release is not None:
        body["release"] = release

    assert _reply(monkeypatch, json.dumps(body)).toolchain is None


def test_a_toolchain_is_not_read_by_default():
    from cadless.worker import _read_result

    payload = {"ok": True, "volume": 1.0, "bbox": [1, 1, 1], "toolchain": NAMED}

    assert _read_result(payload, None).toolchain is None


def test_a_toolchain_on_a_measurement_s_reply_is_not_read(monkeypatch, tmp_path):
    _worker_writing(monkeypatch, {}, reply={"toolchain": NAMED})

    res = measure_solids(_ONE_SOLID, export_dir=str(tmp_path / "run"), config=_remote())

    assert res.ok and res.toolchain is None


# --- a reply that is no reading ------------------------------------------------


def _reply(monkeypatch, body: str, **asked):
    """What the remote path makes of the worker service answering ``body`` to a run asked with ``asked``."""
    import urllib.request

    class FakeResp(_Once):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return body.encode()

    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: FakeResp())
    return run_code("result = 1", config=Settings(worker_url="http://worker:9000"), **asked)


def test_a_reply_that_is_not_an_object_is_a_failed_build(monkeypatch):
    res = _reply(monkeypatch, "[1]")
    assert res.ok is False
    assert res.error


def test_a_reply_is_read_as_the_child_s_own_result_is(monkeypatch):
    # One reader for both paths: a value one path refuses, the other refuses too.
    reply = {"ok": True, "volume": 1.0, "bbox": [1, 1, 1], "part_count": "3"}
    assert _reply(monkeypatch, json.dumps(reply)).part_count is None


def test_a_reply_that_timed_out_says_so(monkeypatch):
    reply = {"ok": False, "timed_out": True, "error": "execution exceeded 30s wall-clock limit"}
    assert _reply(monkeypatch, json.dumps(reply)).timed_out is True


def test_a_reply_saying_ok_in_anything_but_true_is_no_success(monkeypatch):
    # Readable otherwise, so that the flag alone decides.
    reply = {"ok": "false", "error": "refused", "volume": 1.0, "bbox": [1, 1, 1]}
    res = _reply(monkeypatch, json.dumps(reply))
    assert (res.ok, res.error) == (False, "refused")


def test_a_repair_context_from_another_build_keeps_what_it_recognises(monkeypatch):
    context = {
        "error_type": "ValueError",
        "message": "bad",
        "offending_line": "x = 1",
        "last_traceback": "tb",
        "added_later": 1,
    }
    res = _reply(monkeypatch, json.dumps({"ok": False, "error": "bad", "repair_context": context}))
    assert res.repair_context is not None
    assert (
        res.repair_context.error_type,
        res.repair_context.offending_line,
        res.repair_context.last_traceback,
    ) == ("ValueError", "x = 1", "tb")


# --- what a caller asks of the assembly check, on the remote path --------------


def _sent(monkeypatch, **asked) -> dict:
    """The body the remote path posts for a run asked with ``asked``."""
    import urllib.request

    captured = {}

    class FakeResp(_Once):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({"ok": True, "volume": 1.0, "bbox": [1, 1, 1]}).encode()

    def fake_urlopen(req, timeout=None):
        captured.update(json.loads(req.data.decode()))
        return FakeResp()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    run_code("result = 1", config=Settings(worker_url="http://worker:9000"), **asked)
    return captured


def test_run_code_remote_sends_what_was_asked_of_the_check(monkeypatch):
    from cadless.assembly_check import CheckRequest

    body = _sent(monkeypatch, check=CheckRequest(order=[1, 0], releases=[[], [0, 0, 2]]))

    assert body["check"] == {
        "order": [1, 0],
        "releases": [[], [0.0, 0.0, 1.0]],
        "binds": True,
        "poses": None,
        "time_budget": None,
        "probe_budget": None,
    }
    assert body["check_assembly"] is True  # the request asks for the measurement


def test_run_code_remote_sends_no_request_where_none_was_made(monkeypatch):
    assert "check" not in _sent(monkeypatch, check_assembly=True)


def test_a_reply_that_says_nothing_of_an_order_that_binds_does_not_establish_it(monkeypatch):
    # The api and the worker can be of different releases, and a worker that
    # takes no request ignores the field and searches.
    import urllib.request

    from cadless.assembly_check import CheckRequest

    reply = {
        "ok": True,
        "volume": 1.0,
        "bbox": [1, 1, 1],
        "assembly": {"part_bboxes": [[1, 1, 1], [1, 1, 1]], "order": [1, 0]},
    }

    class FakeResp(_Once):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps(reply).encode()

    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: FakeResp())
    cfg = Settings(worker_url="http://worker:9000")

    res = run_code("result = 1", config=cfg, check=CheckRequest(order=[0, 1]))

    assert res.assembly.order is None
    assert any("was not checked" in reason for reason in res.assembly.unchecked)


def test_worker_service_hands_what_was_asked_to_run_code(monkeypatch):
    from fastapi.testclient import TestClient

    import worker.service as service

    captured = {}

    def fake_run_code(code, **asked):
        captured.update(asked)
        from cadless.worker import ExecResult

        return ExecResult(ok=True, volume=1.0, bbox=(1, 1, 1))

    monkeypatch.setattr(service, "run_code", fake_run_code)
    asked = {"order": [1, 0], "binds": False}
    with TestClient(service.app) as c:
        r = c.post("/run", json={"code": "result = 1", "check": asked})
    assert r.status_code == 200
    assert captured["check"] == asked


_TWO_BLOCKS = "from build123d import *\nresult = Compound([Box(10, 10, 10), Pos(30, 0, 0) * Box(10, 10, 10)])\n"


@pytest.mark.build123d
def test_worker_service_confirms_a_declared_order():
    from fastapi.testclient import TestClient

    from worker.service import app

    asked = {"order": [1, 0], "releases": [[], [-3, 0, 0]]}
    with TestClient(app) as c:
        reply = c.post("/run", json={"code": _TWO_BLOCKS, "check": asked}).json()

    assert reply["ok"] is True
    assert reply["assembly"]["declared"] == {"binds": True, "outcome": "confirmed"}
    assert reply["assembly"]["order"] == [1, 0]
    assert reply["assembly"]["releases"] == [[-1.0, 0.0, 0.0], []]


def test_worker_service_refuses_a_request_it_cannot_use():
    from fastapi.testclient import TestClient

    from worker.service import app

    with TestClient(app) as c:
        reply = c.post("/run", json={"code": _TWO_BLOCKS, "check": {"order": [0, 0]}}).json()

    assert reply["ok"] is False
    assert "request" in reply["error"]
    assert "order" in reply["error"]


def test_worker_service_leaves_a_request_that_is_no_object_to_its_reader():
    # Typed as an object, the field was answered by the framework before the
    # reader saw it: with all of what was sent, and for a lone surrogate with an
    # error of the service's own.
    from fastapi.testclient import TestClient

    from worker.service import app

    with TestClient(app) as c:
        r = c.post(
            "/run",
            content=b'{"code": "result = 1", "check": "\\ud800"}',
            headers={"Content-Type": "application/json"},
        )

    assert r.status_code == 200
    assert r.json()["ok"] is False
    assert r.json()["error"].startswith("the assembly check's request cannot be used: ")
    assert r.json()["error"].endswith(" rather than an object")


# --- the kinds a caller asks a run for, on the remote path ---------------------

_REFUSED_KINDS = "the run's export kinds cannot be used: "


def test_run_code_remote_sends_the_kinds_as_they_were_read(monkeypatch):
    body = _sent(monkeypatch, kinds=["glb", "step", "glb"])

    assert body["kinds"] == ["step", "glb"]


def test_run_code_remote_sends_no_kinds_where_none_were_asked(monkeypatch):
    assert "kinds" not in _sent(monkeypatch)


@pytest.mark.parametrize(
    ("kinds", "fault"),
    [
        ([], "the list names no kind"),
        ("stl", "the kinds are the text 'stl' rather than a list of names"),
        (["dxf"], "dxf is not an export kind (step, glb, stl, obj)"),
    ],
    ids=["an empty list", "a bare name", "an unknown name"],
)
def test_kinds_that_cannot_be_used_are_refused_before_a_worker_is_asked(monkeypatch, kinds, fault):
    import urllib.request

    def asked_of_the_worker(req, timeout=None):
        raise AssertionError("a worker was asked")

    monkeypatch.setattr(urllib.request, "urlopen", asked_of_the_worker)

    res = run_code("result = 1", config=Settings(worker_url="http://worker:9000"), kinds=kinds)

    assert (res.ok, res.error) == (False, _REFUSED_KINDS + fault)


def test_a_worker_that_takes_no_kinds_is_reported_as_writing_every_kind_it_wrote(
    monkeypatch, tmp_path
):
    # The api and the worker can be of different releases. A worker that
    # predates the kinds ignores them, and what it wrote is not passed off as
    # what was asked.
    kinds = ("step", "glb", "stl", "obj")
    _worker_writing(monkeypatch, {f"{kind}_path": (f"model.{kind}", b"") for kind in kinds})

    run_dir = tmp_path / "run"
    res = run_code("result = 1", export_dir=str(run_dir), config=_remote(), kinds=["glb"])

    assert res.ok is True
    assert (res.step_path, res.glb_path, res.stl_path, res.obj_path) == tuple(
        str(run_dir / f"model.{kind}") for kind in kinds
    )


def test_worker_service_hands_kinds_to_run_code_only_where_they_were_asked(monkeypatch):
    from fastapi.testclient import TestClient

    import worker.service as service

    calls = []

    def fake_run_code(code, **asked):
        calls.append(asked)
        from cadless.worker import ExecResult

        return ExecResult(ok=True, volume=1.0, bbox=(1, 1, 1))

    monkeypatch.setattr(service, "run_code", fake_run_code)
    with TestClient(service.app) as c:
        c.post("/run", json={"code": "result = 1"})
        c.post("/run", json={"code": "result = 1", "kinds": []})

    assert "kinds" not in calls[0]
    # An empty list is a request, and the reader's to refuse.
    assert calls[1]["kinds"] == []


@pytest.mark.parametrize(
    ("sent", "fault"),
    [
        (b"[]", "the list names no kind"),
        (b'"stl"', "the kinds are the text 'stl' rather than a list of names"),
        (b'{"glb": true}', "the kinds are of type dict rather than a list of names"),
        (b'"\\ud800"', "the kinds are the text '\\ud800' rather than a list of names"),
    ],
    ids=["an empty list", "a text", "an object", "a lone surrogate"],
)
def test_worker_service_answers_kinds_it_cannot_use_with_the_reader_s_sentence(sent, fault):
    from fastapi.testclient import TestClient

    from worker.service import app

    with TestClient(app) as c:
        r = c.post(
            "/run",
            content=b'{"code": "result = 1", "kinds": ' + sent + b"}",
            headers={"Content-Type": "application/json"},
        )

    assert r.status_code == 200
    assert (r.json()["ok"], r.json()["error"]) == (False, _REFUSED_KINDS + fault)


@pytest.mark.build123d
def test_worker_service_writes_only_the_kinds_asked(staging):
    from fastapi.testclient import TestClient

    from worker.service import app

    run_dir = open_run(staging)
    asked = {"code": _TWO_BLOCKS, "export_dir": str(run_dir), "kinds": ["stl"]}
    with TestClient(app) as c:
        reply = c.post("/run", json=asked).json()

    assert reply["ok"] is True
    # Beside the kind asked, only what the build leaves for the solid store.
    assert sorted(path.name for path in run_dir.iterdir()) == [
        "kit.json",
        "model_p0.stl",
        "model_p1.stl",
        "solid_0.brep",
        "solid_1.brep",
    ]
    assert reply["stl_path"] == str(run_dir / "model_p0.stl")
    assert (reply["glb_path"], reply["assembly_glb_path"]) == (None, None)


def test_a_part_solid_past_what_a_measurement_may_send_is_not_taken(staging, tmp_path):
    """The store measures each part solid again, so it refuses one past that."""
    run_dir = open_run(staging)
    (run_dir / "model_p0.stl").write_bytes(b"this build")
    (run_dir / "solid_0.brep").write_bytes(b"a part solid")
    (run_dir / "kit.json").write_bytes(b"{}")
    cfg = settings.model_copy(update={"worker_measure_max_bytes": len(b"a part solid") - 1})
    dest = tmp_path / "taken"

    worker._taken(worker.ExecResult(ok=True), run_dir, str(dest), cfg)

    assert sorted(path.name for path in dest.iterdir()) == ["model_p0.stl"]


_RESULT = json.dumps({"ok": True, "volume": 8.0, "bbox": [2, 2, 2]}).encode()


def _answer(handler, status, body):
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


@contextlib.contextmanager
def _worker_answering(path, answer):
    """A worker on a Unix socket at ``path`` answering each build with ``answer(handler)``.

    Yields the paths it was asked for, in order. Anything it is asked with GET
    it answers with a result, so a redirect followed to it would succeed.
    """
    asked = []

    class Worker(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            asked.append(self.path)
            self.rfile.read(int(self.headers["Content-Length"]))
            answer(self)

        def do_GET(self):
            asked.append(self.path)
            _answer(self, 200, _RESULT)

        def log_message(self, *_):
            pass

    server = _SocketServer(str(path), Worker)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield asked
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize("status", [502, 503, 504])
def test_a_worker_that_gave_no_answer_over_the_socket_leaves_the_build_unavailable(sockets, status):
    path = sockets / "worker.sock"
    refused = json.dumps({"detail": "the export directory is not empty"}).encode()
    with _worker_answering(path, lambda handler: _answer(handler, status, refused)) as asked:
        res = run_code("result = 1", config=Settings(worker_url=f"unix:{path}"))

    # Read as over http, so never repaired as the script's own fault, and,
    # asking for nothing, never sent again.
    assert not res.ok and res.unavailable
    assert res.error.startswith("the worker gave no answer")
    assert res.error.endswith("(the export directory is not empty)")
    assert asked == ["/run"]


def test_a_worker_without_the_measure_route_leaves_a_measurement_unavailable(sockets):
    # A worker of a release from before measuring has no such route: no worker
    # here measures, which is not a verdict on the solids.
    from build123d import Box

    from cadless.assembly_tree import build_tree

    path = sockets / "worker.sock"
    missing = json.dumps({"detail": "Not Found"}).encode()
    with _worker_answering(path, lambda handler: _answer(handler, 404, missing)) as asked:
        res = measure_solids(
            encode_kit(build_tree(Box(1, 1, 1))), config=Settings(worker_url=f"unix:{path}")
        )

    assert not res.ok and res.unavailable
    assert asked == ["/measure"]


def test_a_worker_without_a_kit_s_routes_is_told_apart_as_one_of_an_earlier_release(
    sockets, tmp_path
):
    # Both routes came with building a kit leaf by leaf: a worker without them
    # took nothing, and it is not one that was busy or away for a while.
    path = sockets / "worker.sock"
    cfg = Settings(worker_url=f"unix:{path}", data_dir=tmp_path / "data")
    cfg.worker_staging_root.mkdir(parents=True)
    missing = json.dumps({"detail": "Not Found"}).encode()
    leaf = {"key": "a" * 64, "recipe": "result = 1", "params": {}}
    into = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with _worker_answering(path, lambda handler: _answer(handler, 404, missing)) as asked:
            built = worker.run_leaves([leaf], export_dir="", config=cfg, wall=5.0)
            [measured] = worker.measure_each([b"a solid"], {}, into=[into], config=cfg, wall=5.0)
            run = run_code("result = 1", config=cfg)
    finally:
        os.close(into)

    assert asked == ["/leaves", "/measures", "/run"]
    for result in (built, measured):
        assert not result.ok and result.unavailable
        assert worker.of_an_earlier_release(result)
    assert not worker.of_an_earlier_release(run)
    away = worker.ExecResult(ok=False, unavailable=True, error="worker unreachable: no")
    assert not worker.of_an_earlier_release(away)


def test_solids_past_the_cap_together_are_refused_before_any_is_sent(monkeypatch):
    # Each within the cap, and their request within what the worker reads of
    # one: only their sum says the measurement would hold more than it may.
    sent = []
    monkeypatch.setattr(worker, "_delegate", lambda *a, **k: sent.append(a))
    cfg = _remote().model_copy(update={"worker_measure_max_bytes": 100})
    assert worker.solids_request_cap(cfg) > 10 * 120

    results = worker.measure_each([b"a" * 60, b"b" * 60], {}, into=[0, 0], config=cfg)

    assert [(one.ok, one.error) for one in results] == [
        (False, "the solids are 120 bytes, past the cap of 100")
    ] * 2
    assert sent == []


def test_a_worker_under_a_path_of_its_own_without_the_route_leaves_it_unavailable():
    # Its address names a path the routes go under, so the route is not the
    # whole of the path a request is sent to.
    import http.server

    from build123d import Box

    from cadless.assembly_tree import build_tree

    asked = []

    class Worker(http.server.BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802 - the server's name
            asked.append(self.path)
            _answer(self, 404, json.dumps({"detail": "Not Found"}).encode())

        def log_message(self, *_):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Worker)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    address = f"http://127.0.0.1:{server.server_address[1]}/cad"
    try:
        res = measure_solids(
            encode_kit(build_tree(Box(1, 1, 1))), config=Settings(worker_url=address)
        )
    finally:
        server.shutdown()
        server.server_close()

    assert not res.ok and res.unavailable
    assert asked == ["/cad/measure"]


def test_a_build_a_worker_answers_not_found_to_is_still_its_failure(sockets):
    path = sockets / "worker.sock"
    missing = json.dumps({"detail": "Not Found"}).encode()
    with _worker_answering(path, lambda handler: _answer(handler, 404, missing)):
        res = run_code("result = 1", config=Settings(worker_url=f"unix:{path}"))

    assert not res.ok and not res.unavailable


def test_a_worker_busy_over_the_socket_is_sent_the_build_again(sockets, monkeypatch):
    monkeypatch.setattr(worker, "_BUSY_POLL_SECS", 0.05)
    path = sockets / "worker.sock"
    busy = json.dumps({"detail": "this worker is running another build"}).encode()

    def busy_once(handler):
        if len(asked) == 1:
            handler.send_response(503)
            handler.send_header("Retry-After", "1")
            handler.send_header("Content-Type", "application/json")
            handler.send_header("Content-Length", str(len(busy)))
            handler.end_headers()
            handler.wfile.write(busy)
        else:
            _answer(handler, 200, _RESULT)

    with _worker_answering(path, busy_once) as asked:
        res = run_code("result = 1", config=Settings(worker_url=f"unix:{path}"))

    assert res.ok and res.volume == 8.0
    assert asked == ["/run", "/run"]


def test_a_worker_that_failed_over_the_socket_fails_the_build(sockets):
    path = sockets / "worker.sock"
    failed = json.dumps({"detail": "Internal Server Error"}).encode()
    with _worker_answering(path, lambda handler: _answer(handler, 500, failed)):
        res = run_code("result = 1", config=Settings(worker_url=f"unix:{path}"))

    assert not res.ok and not res.unavailable
    assert res.error.startswith("the worker failed")


def test_a_redirect_over_the_socket_is_not_followed_even_to_the_socket(sockets):
    path = sockets / "worker.sock"

    def redirect(handler):
        handler.send_response(302)
        handler.send_header("Location", "http://worker/elsewhere")
        handler.send_header("Content-Length", "0")
        handler.end_headers()

    with _worker_answering(path, redirect) as asked:
        res = run_code("result = 1", config=Settings(worker_url=f"unix:{path}"))

    assert not res.ok and res.error.startswith("the worker failed")
    assert asked == ["/run"]


def test_a_reply_past_the_cap_is_given_up_on_before_it_is_read_whole(sockets, monkeypatch):
    monkeypatch.setattr(worker, "_REPLY_MAX_BYTES", 1024)
    path = sockets / "worker.sock"
    padded = _RESULT + b" " * 4096
    with _worker_answering(path, lambda handler: _answer(handler, 200, padded)):
        res = run_code("result = 1", config=Settings(worker_url=f"unix:{path}"))

    assert not res.ok and res.unavailable
    assert res.error == "the worker's reply ran past 1024 bytes"


def test_a_refusal_past_its_cap_is_repeated_without_what_it_said(sockets, monkeypatch):
    monkeypatch.setattr(worker, "_SAID_MAX_BYTES", 64)
    path = sockets / "worker.sock"
    said = json.dumps({"detail": "busy" + " " * 200}).encode()
    with _worker_answering(path, lambda handler: _answer(handler, 503, said)):
        res = run_code("result = 1", config=Settings(worker_url=f"unix:{path}"))

    assert not res.ok and res.unavailable
    assert res.error.endswith("Service Unavailable")


def test_a_reply_trickled_past_the_build_s_clock_is_given_up_on(sockets, monkeypatch):
    monkeypatch.setattr(worker, "_REPLY_GRACE_SECS", 0.0)
    path = sockets / "worker.sock"

    def trickle(handler):
        handler.send_response(200)
        handler.send_header("Content-Length", str(len(_RESULT)))
        handler.end_headers()
        try:
            for at in range(len(_RESULT)):
                handler.wfile.write(_RESULT[at : at + 1])
                handler.wfile.flush()
                time.sleep(0.1)
        except OSError:
            pass  # given up on: the api closed the connection

    started = time.monotonic()
    with _worker_answering(path, trickle):
        res = run_code(
            "result = 1", config=Settings(worker_url=f"unix:{path}", exec_timeout_secs=1)
        )

    # Each byte comes well inside the socket's timeout, so only the deadline
    # over the whole reply ends it; read to the end, it would take over 4s.
    assert not res.ok and res.unavailable
    assert res.error == "the worker's reply was still arriving past the build's clock"
    assert time.monotonic() - started < 3


def test_an_answer_trickled_before_its_body_is_given_up_on_at_the_build_s_clock(
    sockets, monkeypatch
):
    # The status line and headers come a byte at a time, each well inside the
    # socket's timeout, so only the deadline over the whole exchange ends it.
    monkeypatch.setattr(worker, "_REPLY_GRACE_SECS", 0.0)
    path = sockets / "worker.sock"
    head = b"HTTP/1.1 200 OK\r\n" + b"X-Pad: " + b"a" * 60 + b"\r\n"

    class Trickling(socketserver.StreamRequestHandler):
        def handle(self):
            try:
                for at in range(len(head)):
                    self.wfile.write(head[at : at + 1])
                    self.wfile.flush()
                    time.sleep(0.1)
            except OSError:
                pass  # given up on: the api closed the connection

    server = _SocketServer(str(path), Trickling)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    started = time.monotonic()
    try:
        res = run_code(
            "result = 1", config=Settings(worker_url=f"unix:{path}", exec_timeout_secs=1)
        )
    finally:
        server.shutdown()
        server.server_close()

    # Read to its end the head alone would take over 8s.
    assert not res.ok and res.unavailable
    assert res.error == "the worker's reply was still arriving past the build's clock"
    assert time.monotonic() - started < 4


def test_a_timed_out_build_answered_just_past_its_clock_is_read_as_timed_out(sockets):
    # The worker answers a build it ended at its clock a moment after that clock;
    # the grace past it is what keeps the answer the script's timeout, which is
    # repaired, rather than no answer at all.
    path = sockets / "worker.sock"
    timed_out = json.dumps(
        {"ok": False, "timed_out": True, "error": "execution exceeded 0.3s wall-clock limit"}
    ).encode()

    def late(handler):
        time.sleep(0.6)
        _answer(handler, 200, timed_out)

    with _worker_answering(path, late):
        res = run_code(
            "result = 1", config=Settings(worker_url=f"unix:{path}", exec_timeout_secs=0.3)
        )

    assert res.timed_out and not res.unavailable


def test_a_build_that_brought_nothing_back_over_a_socket_holds_the_slot_a_moment(
    sockets, monkeypatch
):
    # A worker that could not stop what a build started exits without answering,
    # and what was left can hold the socket until its container ends: the next
    # build waits that moment out rather than being sent into it.
    monkeypatch.setattr(worker, "_SETTLE_SECS", 0.5)
    path = sockets / "worker.sock"
    arrived, closed, results = [], [], {}

    def silent_first(handler):
        arrived.append(time.monotonic())
        if len(arrived) == 1:
            time.sleep(0.2)  # the next build is waiting on the slot by now
            handler.close_connection = True
            closed.append(time.monotonic())
            return
        _answer(handler, 200, _RESULT)

    cfg = Settings(worker_url=f"unix:{path}")

    def build(name):
        results[name] = run_code("result = 1", config=cfg)

    with _worker_answering(path, silent_first):
        first = threading.Thread(target=build, args=("first",))
        first.start()
        while not arrived:
            time.sleep(0.01)
        second = threading.Thread(target=build, args=("second",))
        second.start()
        first.join(timeout=10)
        second.join(timeout=10)

    assert results["first"].unavailable
    assert results["second"].ok
    assert arrived[1] - closed[0] >= 0.45


def _cutoffs_waiting():
    return [
        thread
        for thread in threading.enumerate()
        if isinstance(thread, threading.Timer)
        and thread.function is worker._shut
        and thread.is_alive()
    ]


def test_an_exchange_over_a_socket_leaves_no_cut_off_waiting_once_it_ends(sockets):
    # Each exchange's cut-off would otherwise sleep out the build's whole clock
    # and its grace, a thread for every build.
    path = sockets / "worker.sock"
    with _worker_answering(path, lambda handler: _answer(handler, 200, _RESULT)):
        assert run_code("result = 1", config=Settings(worker_url=f"unix:{path}")).ok

    gone_by = time.monotonic() + 5
    while _cutoffs_waiting() and time.monotonic() < gone_by:
        time.sleep(0.05)
    assert _cutoffs_waiting() == []


def test_a_stored_solid_s_levels_are_asked_for_and_taken_out_of_staging(monkeypatch, tmp_path):
    from build123d import Box

    from cadless.assembly_tree import build_tree

    sent = {}
    written = {"glb_path": ("model.glb", b"0"), "a": ("lod1.glb", b"1"), "b": ("lod2.glb", b"2")}
    _worker_writing(monkeypatch, written, sent=sent, reply={"levels": [{"level": 0}]})

    res = measure_solids(
        encode_kit(build_tree(Box(1, 1, 1))),
        export_dir=str(tmp_path / "run"),
        kinds=["glb"],
        config=_remote(),
        levels=True,
    )

    assert res.ok and sent["levels"] is True
    assert {p.name: p.read_bytes() for p in (tmp_path / "run").iterdir()} == {
        "model.glb": b"0",
        "lod1.glb": b"1",
        "lod2.glb": b"2",
    }


_ONE_SOLID = {"name": "", "solids": [b"brep"], "parts": [{"name": "a", "solid": 0}]}


@pytest.mark.parametrize("numbered", ["as opened", "zero"])
def test_files_taken_into_a_held_directory_are_reported_by_name(monkeypatch, tmp_path, numbered):
    """A directory held open is taken into whatever its descriptor's number -- 0, which
    reads as false, included -- and what is reported in it is named by name alone."""
    _worker_writing(monkeypatch, {"glb_path": ("model.glb", b"glb")})
    into = tmp_path / "into"
    into.mkdir()
    held = os.open(into, os.O_RDONLY | os.O_DIRECTORY)
    stdin = os.dup(0)
    try:
        if numbered == "zero":
            os.dup2(held, 0)
        res = measure_solids(
            _ONE_SOLID, export_dir=0 if numbered == "zero" else held, config=_remote()
        )
    finally:
        os.dup2(stdin, 0)
        os.close(stdin)
        os.close(held)

    assert res.ok and res.glb_path == "model.glb"
    assert {p.name: p.read_bytes() for p in into.iterdir()} == {"model.glb": b"glb"}


def test_the_levels_a_worker_wrote_are_read_by_the_names_it_gave(monkeypatch, tmp_path):
    levels = [{"level": n, "file": name} for n, name in enumerate(("model.glb", "lod1.glb"))]
    _worker_writing(monkeypatch, {}, reply={"levels": levels})

    res = measure_solids(
        _ONE_SOLID, export_dir=str(tmp_path / "run"), config=_remote(), levels=True
    )

    assert res.levels == levels


@pytest.mark.parametrize("route", ["run", "measure-not-asked"])
def test_levels_any_other_reply_reports_are_not_read(monkeypatch, tmp_path, route):
    # Only a measurement asked for its levels writes them; any other reply has none.
    _worker_writing(monkeypatch, {}, reply={"levels": [{"level": 0, "file": "model.glb"}]})
    out = str(tmp_path / "run")

    if route == "run":
        res = run_code("result = 1", export_dir=out, config=_remote())
    else:
        res = measure_solids(_ONE_SOLID, export_dir=out, config=_remote())

    assert res.ok and res.levels is None


@pytest.mark.parametrize(
    "said", ["lod1.glb", [1, 2], {"level": 0}], ids=["text", "numbers", "a-record"]
)
def test_levels_that_are_not_a_list_of_records_are_read_as_none(monkeypatch, tmp_path, said):
    _worker_writing(monkeypatch, {}, reply={"levels": said})

    res = measure_solids(
        _ONE_SOLID, export_dir=str(tmp_path / "run"), config=_remote(), levels=True
    )

    assert res.levels is None


def test_an_export_directory_named_through_a_link_takes_the_build_s_files(monkeypatch, tmp_path):
    """As it does without a worker: the caller's link is followed, once."""
    real = tmp_path / "real"
    real.mkdir()
    (tmp_path / "out").symlink_to(real)
    _worker_writing(monkeypatch, {"stl_path": ("model.stl", b"stl")})

    res = run_code("result = 1", export_dir=str(tmp_path / "out"), config=_remote())

    assert res.ok
    assert (real / "model.stl").read_bytes() == b"stl"


def test_a_build_into_a_directory_named_through_a_link_is_named_as_given(monkeypatch, tmp_path):
    """The caller reads what it gave: the chat route matches a file's directory
    against the one it named."""
    real = tmp_path / "real"
    real.mkdir()
    (tmp_path / "out").symlink_to(real)
    _worker_writing(monkeypatch, {"glb_path": ("model.glb", b"glb")})

    res = run_code("result = 1", export_dir=str(tmp_path / "out"), config=_remote())

    assert Path(res.glb_path) == tmp_path / "out" / "model.glb"
