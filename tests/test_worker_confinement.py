"""What a build run by the worker service can reach (ADR-0011 rule 1)."""

import contextlib
import errno
import http.server
import json
import os
import signal
import socket
import socketserver
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import worker.service as service
from cadless import reaper
from cadless.staging import open_run
from cadless.worker import ExecResult

#: The real one, before the fixture below stands in for it in every test.
_END_THIS_PROCESS = service._end_this_process
_END_AT_ONCE = service._end_at_once


@pytest.fixture
def staging(monkeypatch, tmp_path):
    """The worker's staging root, with its clocks pinned so a clamp reads the same anywhere."""
    root = tmp_path / "staging"
    for name, value in (
        ("CADLESS_WORKER_STAGING_DIR", str(root)),
        ("CADLESS_EXEC_TIMEOUT_SECS", "30"),
        ("CADLESS_ASSEMBLY_EXEC_TIMEOUT_SECS", "90"),
        ("CADLESS_BAKE_EXEC_TIMEOUT_SECS", "300"),
    ):
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(service, "_stopped", None)
    return root


#: The reaper reads /proc and calls prctl, which only Linux has.
_LINUX = pytest.mark.skipif(sys.platform != "linux", reason="the reaper is Linux's alone")


@pytest.fixture(autouse=True)
def ended(monkeypatch):
    """Each time the worker ended itself: recorded rather than sent, which would end the tests."""
    ends = []
    monkeypatch.setattr(service, "_end_this_process", lambda: ends.append(True))
    return ends


class _Exited(Exception):
    """The worker exiting at once, raised where it would otherwise end the tests."""


@pytest.fixture(autouse=True)
def _exits(monkeypatch):
    def end_at_once(reason):
        raise _Exited(reason)

    monkeypatch.setattr(service, "_end_at_once", end_at_once)


@pytest.fixture
def unreaped(monkeypatch):
    """The reaper stood in for, in the tests that are not about it."""
    monkeypatch.setattr(reaper, "take_charge", lambda: None)
    monkeypatch.setattr(reaper, "running", frozenset)
    monkeypatch.setattr(reaper, "stop_all_since", lambda before: None)


@pytest.fixture
def ran(monkeypatch):
    """What run_code was handed, one entry per build the worker started."""
    calls = []

    def run_code(code, *, export_dir=None, config=None, **_):
        calls.append({"export_dir": export_dir, "clock": config.exec_timeout_secs})
        return ExecResult(ok=True, volume=1.0, bbox=(1, 1, 1))

    monkeypatch.setattr(service, "run_code", run_code)
    return calls


def _run(**body):
    with TestClient(service.app) as client:
        return client.post("/run", json={"code": "result = 1", **body})


# --- where a build may write ------------------------------------------------


@pytest.mark.usefixtures("unreaped")
def test_an_export_directory_outside_staging_is_refused(staging, ran, tmp_path):
    elsewhere = tmp_path / "artifacts" / "7"
    elsewhere.mkdir(parents=True)

    reply = _run(export_dir=str(elsewhere))

    assert reply.status_code == 503
    assert ran == []


@pytest.mark.usefixtures("unreaped")
def test_an_export_directory_reached_through_a_link_out_of_staging_is_refused(
    staging, ran, tmp_path
):
    elsewhere = tmp_path / "artifacts" / "7"
    elsewhere.mkdir(parents=True)
    staging.mkdir()
    (staging / "run").symlink_to(elsewhere)

    reply = _run(export_dir=str(staging / "run"))

    assert reply.status_code == 503
    assert ran == []


@pytest.mark.usefixtures("unreaped")
@pytest.mark.parametrize("where", ["the staging root", "a directory inside a run's"])
def test_only_a_run_s_own_directory_directly_in_staging_is_taken(staging, ran, where):
    run_dir = open_run(staging)
    export_dir = staging if where == "the staging root" else run_dir / "inner"
    export_dir.mkdir(exist_ok=True)

    assert _run(export_dir=str(export_dir)).status_code == 503
    assert ran == []


@pytest.mark.usefixtures("unreaped")
def test_an_export_directory_that_does_not_exist_is_refused(staging, ran):
    assert _run(export_dir=str(staging / "missing")).status_code == 503
    assert ran == []


@pytest.mark.usefixtures("unreaped")
def test_an_export_directory_holding_anything_already_is_refused(staging, ran):
    # Put there before the build started, by something that is not the build,
    # and it would be taken out of staging as the build's own.
    run_dir = open_run(staging)
    (run_dir / "model.stl").write_bytes(b"planted")

    reply = _run(export_dir=str(run_dir))

    assert (reply.status_code, reply.json()["detail"]) == (503, "the export directory is not empty")
    assert ran == []


@pytest.mark.usefixtures("unreaped")
def test_a_run_s_own_directory_is_handed_on_with_its_links_resolved(staging, ran, tmp_path):
    run_dir = open_run(staging)
    (tmp_path / "linked-staging").symlink_to(staging)

    reply = _run(export_dir=str(tmp_path / "linked-staging" / run_dir.name))

    assert reply.status_code == 200
    assert ran == [{"export_dir": str(run_dir), "clock": 30.0}]


# --- how long a build may run -----------------------------------------------


@pytest.mark.usefixtures("unreaped")
@pytest.mark.parametrize(
    "asked, clock",
    [(5.0, 5.0), (10_000.0, 300.0), (None, 30.0), (0.0, 30.0), (-4.0, 30.0)],
)
def test_the_clock_asked_for_is_held_to_the_worker_s_longest(staging, ran, asked, clock):
    assert _run(timeout=asked).status_code == 200
    assert ran[0]["clock"] == clock


@pytest.mark.usefixtures("unreaped")
@pytest.mark.parametrize("asked", [b"NaN", b"Infinity"])
def test_a_clock_that_is_no_number_gets_the_plain_one(staging, ran, asked):
    with TestClient(service.app) as client:
        reply = client.post(
            "/run",
            content=b'{"code": "result = 1", "timeout": ' + asked + b"}",
            headers={"Content-Type": "application/json"},
        )

    assert reply.status_code == 200
    assert ran[0]["clock"] == 30.0


# --- one build at a time, and nothing it started outlives it ---------------


@pytest.mark.usefixtures("unreaped")
def test_a_worker_running_a_build_turns_the_next_away(staging, ran):
    assert service._ONE_BUILD.acquire(blocking=False)
    try:
        reply = _run()
    finally:
        service._ONE_BUILD.release()

    assert (reply.status_code, reply.json()["detail"]) == (
        503,
        "this worker is running another build",
    )
    # What tells the api to send it again, and no other refusal carries.
    assert reply.headers["retry-after"] == "1"
    assert ran == []


def _alive(handle: int) -> bool:
    try:
        signal.pidfd_send_signal(handle, 0)
    except ProcessLookupError:
        return False
    return True


@_LINUX
def test_a_detached_double_forked_process_is_gone_when_the_build_returns(
    staging, monkeypatch, tmp_path
):
    pidfile = tmp_path / "daemon.pid"
    seen = {}

    def leaves_a_daemon(code, *, config=None, **_):
        # The shell that starts it ends at once, and the one between it and the
        # daemon puts the daemon in a session of its own: neither the build's
        # process nor its process group still holds it.
        subprocess.run(
            ["sh", "-c", f"setsid sh -c 'sleep 300 & echo $! > {pidfile}' &"], check=True
        )
        deadline = time.monotonic() + 10
        while not pidfile.exists() or not pidfile.read_text().endswith("\n"):
            assert time.monotonic() < deadline, "the daemon never started"
            time.sleep(0.02)
        pid = int(pidfile.read_text())
        seen["handle"] = os.pidfd_open(pid)
        seen["detached"] = os.getsid(pid) != os.getsid(0)
        return ExecResult(ok=True)

    monkeypatch.setattr(service, "run_code", leaves_a_daemon)
    try:
        assert _run().status_code == 200
        assert seen["detached"]
        assert not _alive(seen["handle"])
    finally:
        if "handle" in seen:
            if _alive(seen["handle"]):
                signal.pidfd_send_signal(seen["handle"], signal.SIGKILL)
            os.close(seen["handle"])


@_LINUX
def test_a_worker_that_ran_a_build_cannot_be_traced_by_one(staging, ran):
    # A build runs as the worker's own user; traceable, the worker's memory is
    # one a build could reach into and make the kill do nothing.
    import ctypes

    assert _run().status_code == 200
    assert ctypes.CDLL(None).prctl(3, 0, 0, 0, 0) == 0  # PR_GET_DUMPABLE


_SYS_EXIT = {"x86_64": 60, "aarch64": 93}.get(os.uname().machine)


@_LINUX
@pytest.mark.skipif(_SYS_EXIT is None, reason="exit syscall number unknown on this machine")
def test_a_detached_process_whose_first_thread_ended_is_gone_when_the_build_returns(
    staging, monkeypatch, tmp_path
):
    # Its first thread ends alone, so the process is listed as ended while its
    # other thread runs on: one read as finished and never killed would outlive
    # the build.
    pidfile = tmp_path / "daemon.pid"
    body = (
        "import ctypes, os, threading, time\n"
        f"open({str(pidfile)!r}, 'w').write(f'{{os.getpid()}}\\n')\n"
        "threading.Thread(target=time.sleep, args=(300,)).start()\n"
        f"ctypes.CDLL(None).syscall({_SYS_EXIT}, 0)\n"
    )
    script = tmp_path / "daemon.py"
    script.write_text(body)
    seen = {}

    def leaves_a_daemon(code, *, config=None, **_):
        subprocess.run(
            ["sh", "-c", f"setsid {sys.executable} {script} >/dev/null 2>&1 &"], check=True
        )
        deadline = time.monotonic() + 10
        while not pidfile.exists() or not pidfile.read_text().endswith("\n"):
            assert time.monotonic() < deadline, "the daemon never started"
            time.sleep(0.02)
        pid = int(pidfile.read_text())
        seen["handle"] = os.pidfd_open(pid)
        while Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z":
            assert time.monotonic() < deadline, "the daemon's first thread never ended"
            time.sleep(0.02)
        return ExecResult(ok=True)

    monkeypatch.setattr(service, "run_code", leaves_a_daemon)
    try:
        assert _run().status_code == 200
        assert not _alive(seen["handle"])
    finally:
        if "handle" in seen:
            if _alive(seen["handle"]):
                signal.pidfd_send_signal(seen["handle"], signal.SIGKILL)
            os.close(seen["handle"])


@_LINUX
def test_a_process_that_was_running_before_the_build_is_left(staging, ran):
    older = subprocess.Popen(["sleep", "300"])
    try:
        assert _run().status_code == 200
        assert older.poll() is None
    finally:
        older.kill()
        older.wait()


@pytest.mark.usefixtures("unreaped")
def test_a_worker_whose_stop_failed_any_other_way_exits_at_once(staging, ran, monkeypatch, ended):
    # A stop that broke partway has not shown that nothing was left running.
    def broken(before):
        raise RuntimeError("the reaper broke")

    monkeypatch.setattr(reaper, "stop_all_since", broken)
    with pytest.raises(_Exited) as exited:
        _run()

    assert str(exited.value) == (
        "this worker could not stop everything a build started: the reaper broke"
    )
    assert ended == []


@_LINUX
def test_a_worker_that_could_not_stop_a_build_takes_no_more(staging, ran, monkeypatch, ended):
    def short(before):
        raise reaper.StoppedShort("still running")

    stop_all_since = reaper.stop_all_since
    monkeypatch.setattr(reaper, "stop_all_since", short)
    with pytest.raises(_Exited) as exited:
        _run()
    # Stopping works again, and the worker, stood in for here rather than gone,
    # stays stopped all the same.
    monkeypatch.setattr(reaper, "stop_all_since", stop_all_since)
    second = _run()
    with TestClient(service.app) as client:
        health = client.get("/health")

    reason = "this worker could not stop everything a build started: still running"
    # Exited at once though reached over no socket, answering nothing: what was
    # left ends with its container.
    assert str(exited.value) == reason
    assert (second.status_code, second.json()["detail"]) == (503, reason)
    assert (health.status_code, health.json()["status"]) == (503, "stopped")
    assert len(ran) == 1
    assert ended == []


@pytest.mark.usefixtures("unreaped")
def test_a_worker_that_cannot_become_a_subreaper_runs_nothing(staging, ran, monkeypatch):
    def refused():
        raise OSError(1, "could not become a child subreaper: Operation not permitted")

    monkeypatch.setattr(reaper, "take_charge", refused)

    reply = _run()

    assert reply.status_code == 503
    assert "cannot stop what a build starts" in reply.json()["detail"]
    assert ran == []


def test_a_host_with_no_prctl_refuses_builds_rather_than_failing_each(staging, ran, monkeypatch):
    class NoPrctl:
        pass

    monkeypatch.setattr(reaper.ctypes, "CDLL", lambda *args, **kwargs: NoPrctl())

    with pytest.raises(OSError) as refused:
        reaper.take_charge()
    reply = _run()

    assert refused.value.errno == errno.ENOSYS
    assert reply.status_code == 503
    assert "cannot stop what a build starts" in reply.json()["detail"]
    assert ran == []


@pytest.mark.usefixtures("unreaped")
def test_an_export_directory_naming_a_nul_is_refused_as_any_other(staging, ran):
    staging.mkdir()  # so the name is read as far as the NUL

    reply = _run(export_dir=str(staging / "bad\x00name"))

    assert reply.status_code == 503
    assert ran == []


# --- the compose stack ------------------------------------------------------


def _compose() -> dict[str, dict]:
    """Each service of the compose file, as its keys to a list or a mapping.

    Read by indentation, for the shape this file has: a service's keys at four
    spaces, their entries at six, either ``- item`` or ``KEY: value``.
    """
    text = (Path(__file__).resolve().parents[1] / "docker-compose.yml").read_text()
    services: dict[str, dict] = {}
    section = service_name = key = None
    for raw in text.splitlines():
        line = raw.split(" #", 1)[0].rstrip()
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        indent = len(line) - len(line.lstrip())
        body = line.strip()
        if indent == 0:
            section = body.rstrip(":")
        elif section != "services":
            continue
        elif indent == 2:
            service_name = body.rstrip(":")
            services[service_name] = {}
        elif indent == 4:
            key, _, value = body.partition(":")
            services[service_name][key] = value.strip() or None
        elif indent == 6:
            entries = services[service_name]
            if body.startswith("- "):
                entries[key] = [*(entries[key] or []), body[2:].strip()]
            else:
                name, _, value = body.partition(":")
                entries[key] = {**(entries[key] or {}), name: value.strip().strip('"')}
    return services


def _socket(services: dict[str, dict]) -> tuple[str, str]:
    """The socket the compose worker listens on, and the volume that holds it."""
    words = json.loads(services["worker"]["command"])[-1].split()
    path = words[words.index("--uds") + 1]
    (volume,) = [
        entry.split(":")[0]
        for entry in services["worker"]["volumes"]
        if entry.split(":")[1] == str(Path(path).parent)
    ]
    return path, volume


def test_the_compose_worker_mounts_staging_and_no_store_path():
    services = _compose()
    worker, api = services["worker"], services["api"]
    staging = worker["environment"]["CADLESS_WORKER_STAGING_DIR"]
    _, socket_volume = _socket(services)

    assert sorted(worker["volumes"]) == sorted(
        [f"staging:{staging}", f"{socket_volume}:{Path(_socket(services)[0]).parent}"]
    )
    # The api names the same directory on the same volume, and keeps its store
    # on a volume the worker does not have.
    assert api["environment"]["CADLESS_WORKER_STAGING_DIR"] == staging
    assert f"staging:{staging}" in api["volumes"]
    data_dir = api["environment"]["CADLESS_DATA_DIR"]
    assert f"data:{data_dir}" in api["volumes"]
    assert not staging.startswith(data_dir) and not data_dir.startswith(staging)


def test_the_compose_file_gives_the_worker_every_clock_it_gives_the_api():
    """The worker holds a build to the longest clock it has itself, so a clock
    raised on the api alone is cut short there. The clock an import's step is
    rebuilt on reached neither service from the environment: a kit of a few
    hundred parts, which is one step, could not be given longer than 300 s."""
    services = _compose()
    clocks = [
        "CADLESS_EXEC_TIMEOUT_SECS",
        "CADLESS_ASSEMBLY_EXEC_TIMEOUT_SECS",
        "CADLESS_BAKE_EXEC_TIMEOUT_SECS",
    ]

    for name in clocks:
        given = services["api"]["environment"].get(name)
        assert given is not None and given.startswith("${" + name + ":-"), name
        assert services["worker"]["environment"].get(name) == given, name


def test_the_compose_worker_is_given_nothing_but_what_is_listed():
    # A key that is not here -- volumes_from, extends, another volume list -- can
    # hand the worker the api's storage without touching its volumes.
    assert set(_compose()["worker"]) <= {
        "build",
        "environment",
        "volumes",
        "network_mode",
        "command",
        "mem_limit",
        "cpus",
        "pids_limit",
        "read_only",
        "tmpfs",
        "cap_drop",
        "security_opt",
        "init",
        "healthcheck",
        "restart",
    }


def test_the_compose_worker_is_on_no_network():
    # Nothing a build runs can reach the api's port, or anything else, over a
    # network: the api reaches the worker through a socket instead.
    worker = _compose()["worker"]

    assert worker["network_mode"] == "none"
    assert "networks" not in worker


def test_the_api_reaches_the_worker_through_a_socket_the_two_alone_share():
    services = _compose()
    path, volume = _socket(services)

    # Pinned, not only read back: a worker given another volume at that path
    # would otherwise pass as well.
    assert (path, volume) == ("/run/cadless-worker/worker.sock", "worker-socket")
    # Mounted where the address names, in both: one elsewhere would pass every
    # other check here and leave builds with no worker to reach.
    for name in ("api", "worker"):
        assert f"{volume}:{Path(path).parent}" in services[name]["volumes"]
    assert services["api"]["environment"]["CADLESS_WORKER_URL"] == f"unix:{path}"
    assert {
        name
        for name, service in services.items()
        if any(entry.split(":")[0] == volume for entry in service.get("volumes") or ())
    } == {"api", "worker"}


@pytest.mark.parametrize("status, healthy", [(200, True), (503, False)])
def test_the_compose_worker_s_healthcheck_asks_over_its_socket(sockets, status, healthy):
    services = _compose()
    path, _ = _socket(services)
    check = json.loads(services["worker"]["healthcheck"]["test"])
    assert check[:3] == ["CMD", "python", "-c"]
    here = sockets / "w.sock"
    asked = []

    class Worker(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            asked.append(self.path)
            self.send_response(status)
            self.end_headers()

        def log_message(self, *_):
            pass

    server = socketserver.UnixStreamServer(str(here), Worker)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        run = subprocess.run([sys.executable, "-c", check[3].replace(path, str(here))], timeout=30)
    finally:
        server.shutdown()
        server.server_close()

    assert asked == ["/health"]
    assert (run.returncode == 0) is healthy


def test_the_compose_worker_clears_its_socket_s_directory_before_it_listens(tmp_path):
    # A build can leave anything at the path -- a file, a directory -- and a
    # worker that could not bind there again would never start; and anything
    # it left beside the path would outlive it on the volume.
    services = _compose()
    path, _ = _socket(services)
    command = json.loads(services["worker"]["command"])
    assert command[:2] == ["sh", "-c"]
    clearing, _, serving = command[2].partition(" && exec ")
    assert serving.startswith("uvicorn worker.service:app")
    socket_dir = tmp_path / "socket-dir"
    planted = socket_dir / "worker.sock"
    (planted / "locked" / "deeper").mkdir(parents=True)
    (planted / "locked").chmod(0)
    (socket_dir / "left-by-a-build").write_text("for whatever runs next")
    socket_dir.chmod(0)
    script = clearing.replace(path, str(planted)).replace(str(Path(path).parent), str(socket_dir))

    try:
        subprocess.run(["sh", "-c", script], check=True, timeout=30)
    finally:
        socket_dir.chmod(0o700)
        if (planted / "locked").exists():
            (planted / "locked").chmod(0o700)

    assert socket_dir.is_dir() and list(socket_dir.iterdir()) == []


def _on_socket(path):
    """The worker service as uvicorn serves it on a Unix socket at ``path``."""

    async def app(scope, receive, send):
        if scope["type"] == "http":
            scope = {**scope, "server": (str(path), None)}
        await service.app(scope, receive, send)

    return app


@pytest.mark.usefixtures("unreaped")
@pytest.mark.parametrize("taken", ["removed", "replaced", "locked", "linked"])
def test_a_worker_whose_socket_a_build_took_ends_itself(
    staging, monkeypatch, sockets, taken, ended
):
    path = sockets / "w.sock"
    listening = socket.socket(socket.AF_UNIX)
    listening.bind(str(path))

    def takes_the_socket(code, **_):
        if taken == "locked":
            # Left in place, so the same file, and no longer one anyone can reach.
            path.chmod(0)
        elif taken == "linked":
            # Kept under another name, with a link to it where it stood.
            path.rename(path.with_name("kept.sock"))
            path.symlink_to(path.with_name("kept.sock"))
        else:
            path.unlink()
            if taken == "replaced":
                path.write_text("not a socket")
        return ExecResult(ok=True, volume=1.0, bbox=(1, 1, 1))

    monkeypatch.setattr(service, "run_code", takes_the_socket)
    try:
        with TestClient(_on_socket(path)) as client:
            reply = client.post("/run", json={"code": "result = 1"})
            health = client.get("/health")
    finally:
        listening.close()

    # The build's own result still goes back; the worker then ends, to be
    # started afresh on a socket it holds.
    assert reply.status_code == 200 and reply.json()["ok"]
    assert ended == [True]
    assert health.status_code == 503


@pytest.mark.usefixtures("unreaped")
@pytest.mark.parametrize("socket_left", ["in place", "taken"])
def test_a_worker_that_stopped_short_exits_at_once_whatever_its_socket(
    staging, ran, monkeypatch, sockets, ended, socket_left
):
    # What could not be stopped can take the socket after any look at it, so the
    # worker exits whether or not it was taken, and answers nothing first.
    path = sockets / "w.sock"
    listening = socket.socket(socket.AF_UNIX)
    listening.bind(str(path))

    def stops_short(before):
        if socket_left == "taken":
            path.unlink()
        raise reaper.StoppedShort("one is still running")

    monkeypatch.setattr(reaper, "stop_all_since", stops_short)
    try:
        with TestClient(_on_socket(path)) as client, pytest.raises(_Exited):
            client.post("/run", json={"code": "result = 1"})
    finally:
        listening.close()

    assert ended == []


def test_a_worker_exits_at_once_though_its_reason_cannot_be_written(monkeypatch):
    # Not exiting would leave a worker that could not stop a build running beside
    # what it left, answering the request it was handling as if it had failed.
    class Unwritable:
        def write(self, _text):
            raise BrokenPipeError

        def flush(self):
            raise BrokenPipeError

    exited = []
    monkeypatch.setattr(service.sys, "stderr", Unwritable())
    monkeypatch.setattr(service.os, "_exit", exited.append)

    with contextlib.suppress(BrokenPipeError):
        _END_AT_ONCE("this worker could not stop everything a build started")

    assert exited == [1]


def test_an_ending_worker_exits_outright_whatever_is_still_open(monkeypatch):
    # Asked to stop, the server waits on every open connection, and one held
    # open by anything at the socket would keep the worker on a socket no longer
    # its own.
    signals, exited = [], threading.Event()
    monkeypatch.setattr(service, "_END_GRACE_SECS", 0.01)
    monkeypatch.setattr(service.os, "kill", lambda pid, sent: signals.append(sent))
    monkeypatch.setattr(service.os, "_exit", lambda code: exited.set())

    _END_THIS_PROCESS()

    assert exited.wait(timeout=5)
    assert signals == [signal.SIGTERM]


def test_a_worker_reached_through_no_socket_of_its_own_ends_itself(staging, tmp_path, ended):
    # A plain file where the socket should be, as a build could have left a
    # link or a file there before this request came in: nothing it was reached
    # through is its own, so it ends however the build ends.
    planted = tmp_path / "worker.sock"
    planted.write_text("not a socket")
    held = service._socket_held({"server": (str(planted), None)})

    service._end_if_taken(held)

    assert ended == [True]


@pytest.mark.usefixtures("unreaped")
def test_a_worker_whose_build_raised_after_taking_its_socket_ends_itself(
    staging, monkeypatch, sockets, ended
):
    path = sockets / "w.sock"
    listening = socket.socket(socket.AF_UNIX)
    listening.bind(str(path))

    def takes_the_socket_and_raises(code, **_):
        path.unlink()
        raise RuntimeError("the build broke the worker")

    monkeypatch.setattr(service, "run_code", takes_the_socket_and_raises)
    try:
        with TestClient(_on_socket(path), raise_server_exceptions=False) as client:
            reply = client.post("/run", json={"code": "result = 1"})
    finally:
        listening.close()

    assert reply.status_code == 500
    assert ended == [True]


@pytest.mark.usefixtures("unreaped")
def test_a_worker_whose_socket_is_where_it_was_keeps_running(staging, ran, sockets, ended):
    path = sockets / "w.sock"
    listening = socket.socket(socket.AF_UNIX)
    listening.bind(str(path))
    try:
        with TestClient(_on_socket(path)) as client:
            assert client.post("/run", json={"code": "result = 1"}).status_code == 200
            assert client.get("/health").status_code == 200
    finally:
        listening.close()

    assert ended == []


def test_the_compose_worker_is_started_again_once_it_ends():
    # Ending is how it recovers from a build it could not stop or one that took
    # its socket: only a restart starts it afresh.
    assert _compose()["worker"]["restart"] == "unless-stopped"


def test_the_compose_worker_can_gain_no_privilege():
    worker = _compose()["worker"]

    assert worker["cap_drop"] == ["ALL"]
    assert worker["security_opt"] == ["no-new-privileges:true"]
    assert worker["read_only"] == "true"


def test_the_compose_worker_keeps_the_api_s_clocks():
    services = _compose()
    api = services["api"]["environment"]
    clocks = {name: value for name, value in api.items() if name.endswith("_EXEC_TIMEOUT_SECS")}

    assert clocks
    assert {name: services["worker"]["environment"].get(name) for name in clocks} == clocks


@pytest.mark.parametrize("name", ["CADLESS_WORKER_FILE_MAX_BYTES", "CADLESS_WORKER_RUN_MAX_BYTES"])
def test_the_compose_api_takes_each_staging_cap_from_the_host(name):
    # The api takes the copy out of staging, so a cap the host sets must reach
    # it; named with no value, it arrives only where the host sets it.
    api = _compose()["api"]["environment"]

    assert api.get(name) == ""


# --- the api's own setup ------------------------------------------------------


@pytest.mark.parametrize(("staging_dir", "warned"), [(None, True), ("staging", False)])
def test_the_api_says_at_startup_where_a_worker_is_not_confined_to_staging(
    tmp_path, monkeypatch, caplog, staging_dir, warned
):
    import logging

    from backend.app import create_app
    from cadless.config import settings
    from cadless.store import Store

    monkeypatch.setattr(settings, "worker_url", "http://worker:9000")
    monkeypatch.setattr(settings, "worker_staging_dir", staging_dir and tmp_path / staging_dir)
    store = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "artifacts")

    with caplog.at_level(logging.WARNING), TestClient(create_app(store=store)):
        pass

    assert ("CADLESS_WORKER_STAGING_DIR is unset" in caplog.text) is warned


# --- ending under the real server, with a connection held open ----------------

#: The worker service under uvicorn on a socket, its reaper and builds stood in
#: for: "short" stops short of a build's processes, "taken" takes the socket.
_SERVE = """
import os
import sys

import uvicorn

import worker.service as service
from cadless.worker import ExecResult
from cadless import reaper

path, case = sys.argv[1], sys.argv[2]
reaper.take_charge = lambda: None
reaper.running = frozenset


def stopped_short(before):
    raise reaper.StoppedShort("one is still running")


def built(code, **_):
    if case == "taken":
        os.unlink(path)
    return ExecResult(ok=True, volume=1.0, bbox=(1.0, 1.0, 1.0))


reaper.stop_all_since = stopped_short if case == "short" else (lambda before: None)
service.run_code = built
uvicorn.run(service.app, uds=path, log_level="warning")
"""


def _served(tmp_path, path, case):
    script = tmp_path / "serve.py"
    script.write_text(_SERVE)
    env = {
        **os.environ,
        "PYTHONPATH": str(Path(__file__).resolve().parents[1]),
        "CADLESS_WORKER_STAGING_DIR": str(tmp_path / "staging"),
    }
    server = subprocess.Popen(
        [sys.executable, str(script), str(path), case],
        env=env,
        stderr=subprocess.PIPE,
        text=True,
    )
    deadline = time.monotonic() + 30
    while not path.exists():
        if server.poll() is not None or time.monotonic() > deadline:
            server.kill()
            pytest.fail(f"the worker never listened: {server.stderr.read()}")
        time.sleep(0.05)
    return server


def _held_open(path):
    """A connection holding a request open, as a process a build left running could."""
    held = socket.socket(socket.AF_UNIX)
    held.connect(str(path))
    held.sendall(
        b"POST /run HTTP/1.1\r\nHost: w\r\nContent-Type: application/json\r\n"
        b"Content-Length: 100000\r\n\r\n{"
    )
    return held


def _asked_to_build(path) -> bytes:
    """Everything the worker answers one build with, until it closes the connection."""
    body = b'{"code": "result = 1"}'
    asking = socket.socket(socket.AF_UNIX)
    asking.settimeout(10)
    asking.connect(str(path))
    asking.sendall(
        b"POST /run HTTP/1.1\r\nHost: w\r\nContent-Type: application/json\r\n"
        b"Connection: close\r\nContent-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body
    )
    answer = []
    try:
        while chunk := asking.recv(65536):
            answer.append(chunk)
    except ConnectionResetError:
        pass  # closed by a worker that exited mid-answer: the answer is what came
    finally:
        asking.close()
    return b"".join(answer)


def test_a_worker_that_stopped_short_exits_at_once_under_its_server(tmp_path, sockets):
    # Answering, or waiting on the connection held open, would give what was
    # left a moment to take the socket and answer the next build itself.
    path = sockets / "w.sock"
    server = _served(tmp_path, path, "short")
    held = _held_open(path)
    try:
        answer = _asked_to_build(path)
        code = server.wait(timeout=10)
    finally:
        held.close()
        server.kill()

    assert answer == b""
    assert code == 1
    assert "could not stop everything a build started" in server.stderr.read()


def test_a_worker_whose_socket_was_taken_exits_though_a_connection_is_held_open(tmp_path, sockets):
    # A graceful stop waits on every open connection; the worker exits anyway.
    path = sockets / "w.sock"
    server = _served(tmp_path, path, "taken")
    held = _held_open(path)
    try:
        answer = _asked_to_build(path)
        code = server.wait(timeout=10)
    finally:
        held.close()
        server.kill()

    assert answer.startswith(b"HTTP/1.1 200")
    assert code == 1
