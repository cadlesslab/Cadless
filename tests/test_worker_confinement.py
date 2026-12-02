"""What a build run by the worker service can reach (ADR-0011 rule 1)."""

import errno
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import worker.service as service
from cadless.staging import open_run
from cadless.worker import ExecResult
from worker import reaper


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


@_LINUX
def test_a_worker_that_could_not_stop_a_build_takes_no_more(staging, ran, monkeypatch):
    def short(before):
        raise reaper.StoppedShort("still running")

    stop_all_since = reaper.stop_all_since
    monkeypatch.setattr(reaper, "stop_all_since", short)
    first = _run()
    # Stopping works again, and the worker stays stopped all the same.
    monkeypatch.setattr(reaper, "stop_all_since", stop_all_since)
    second = _run()
    with TestClient(service.app) as client:
        health = client.get("/health")

    reason = "this worker could not stop everything a build started: still running"
    assert (first.status_code, first.json()["detail"]) == (503, reason)
    assert (second.status_code, second.json()["detail"]) == (503, reason)
    assert (health.status_code, health.json()["status"]) == (503, "stopped")
    assert len(ran) == 1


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


def test_the_compose_worker_mounts_staging_and_no_store_path():
    services = _compose()
    worker, api = services["worker"], services["api"]
    staging = worker["environment"]["CADLESS_WORKER_STAGING_DIR"]

    assert worker["volumes"] == [f"staging:{staging}"]
    # The api names the same directory on the same volume, and keeps its store
    # on a volume the worker does not have.
    assert api["environment"]["CADLESS_WORKER_STAGING_DIR"] == staging
    assert f"staging:{staging}" in api["volumes"]
    data_dir = api["environment"]["CADLESS_DATA_DIR"]
    assert f"data:{data_dir}" in api["volumes"]
    assert not staging.startswith(data_dir) and not data_dir.startswith(staging)


def test_the_compose_worker_is_given_nothing_but_what_is_listed():
    # A key that is not here -- volumes_from, extends, another volume list -- can
    # hand the worker the api's storage without touching its volumes.
    assert set(_compose()["worker"]) <= {
        "build",
        "environment",
        "volumes",
        "networks",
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
