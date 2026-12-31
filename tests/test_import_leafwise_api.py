"""A kit sent to ``POST /packages/import`` is rebuilt leaf by leaf, and what it
opens as is laid out as a run of its script leaves it.

Against the worker service itself, in this process: one import with the kit's
script run, as a format-2 package was imported before, and one with its leaves
built, held to each other; and an import cut short, sent again.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import subprocess
import sys
import threading
import time

import pytest
from fastapi.testclient import TestClient

from backend.app import create_app
from backend.routers import packages
from cadless import reaper, worker
from cadless.catalog import importer, leafwise
from cadless.catalog.cli import main as cli_main
from cadless.catalog.importer import CatalogImportNoBuilder, imported_catalog_root
from cadless.catalog.ledger import Ledger
from cadless.catalog.pack import pack_closure
from cadless.catalog.rebuild import RebuildRefused, RebuildUnavailable
from cadless.config import settings
from cadless.store import Store
from tests.item_fixtures import assembly, leaf, member
from tests.live_server import LiveServer
from tests.measuring import measures
from tests.test_import_leafwise import BOX, MOVED, ODD, QUARTER, ROUND, _floats
from worker import service

META = {"content_version": "1.0.0", "license": "MIT", "title": "Stand"}


def stand(bad: str | None = None) -> bytes:
    """A kit of three leaves, one placed three times and once off the axes, one in a
    sub-assembly; ``bad``, given, is the recipe of its last leaf instead."""
    box = leaf("box", recipe=BOX, params=_floats(w=10.0))
    tab = leaf("tab", recipe=MOVED, params=_floats(w=3.0))
    pin = leaf("pin", recipe=bad or ROUND, params=_floats(r=2.0))
    foot = assembly("foot", [member("tab", tab), member("pin", pin, at=[0, 0, 9, 0, 0, 0, 1])])
    root = assembly(
        "stand",
        [
            member("base", box),
            member("top", box, at=[0, 0, 30, *QUARTER]),
            member("brace", box, at=[0, 40, 0, *ODD]),
            member("foot", foot, at=[20, 0, 0, 0, 0, 0, 1]),
        ],
    )
    return pack_closure([root, foot, box, tab, pin], root["key"], meta=META)


@pytest.fixture
def serving(tmp_path, monkeypatch):
    """The worker service on loopback, and a call that starts an engine on an empty
    data directory that builds on it: ``(client, store)``."""
    monkeypatch.setattr(reaper, "take_charge", lambda: None)
    monkeypatch.setattr(reaper, "running", frozenset)
    monkeypatch.setattr(reaper, "stop_all_since", lambda before: None)
    monkeypatch.setattr(service, "_stopped", None)
    staging = tmp_path / "worker-staging"
    monkeypatch.setenv("CADLESS_WORKER_STAGING_DIR", str(staging))
    monkeypatch.setenv("CADLESS_BAKE_EXEC_TIMEOUT_SECS", "120")
    live = LiveServer(service.app).start()
    monkeypatch.setattr(settings, "worker_url", f"http://127.0.0.1:{live.port}")
    monkeypatch.setattr(settings, "worker_staging_dir", staging)
    monkeypatch.setattr(settings, "bake_exec_timeout_secs", 120.0)
    monkeypatch.setattr(settings, "catalog_root", tmp_path / "catalog")
    opened = []

    def engine(name: str):
        data = tmp_path / name
        data.mkdir()
        monkeypatch.setattr(settings, "data_dir", data)
        store = Store(db_path=data / "db.sqlite", artifacts_dir=data / "artifacts")
        client = TestClient(create_app(store=store))
        client.__enter__()
        opened.append(client)
        return client, store

    try:
        yield engine
    finally:
        for client in opened:
            client.__exit__(None, None, None)
        live.stop()


HEADERS = {"Content-Type": "application/octet-stream"}


def imported(
    client: TestClient, payload: bytes, read: threading.Event | None = None
) -> tuple[dict, list[dict]]:
    """The job an import of ``payload`` settles as, and each progress it told on the way.

    ``read`` is set once a progress naming the second leaf as in flight has been read, for a rebuild
    that waits on it (:func:`read_at_a_leaf`): what is told is then read while
    the rebuild stands still, not caught as it passes.
    """
    started = client.post("/packages/import", content=payload, headers=HEADERS)
    assert started.status_code == 202, started.text
    return settled(client, started.json()["id"], read)


def settled(client: TestClient, job_id: str, read: threading.Event | None = None):
    told, give_up = [], time.monotonic() + 600
    while True:
        job = client.get(f"/packages/import/{job_id}").json()
        if job["state"] != "pending":
            return job, told
        if "progress" in job and job["progress"] not in told:
            told.append(job["progress"])
            in_flight = job["progress"].get("leaves_in_flight", [])
            if read is not None and any(leaf_["index"] == 2 for leaf_ in in_flight):
                read.set()
        assert time.monotonic() < give_up, "the import never settled"
        time.sleep(0.05)


@pytest.fixture
def read_at_a_leaf(monkeypatch) -> threading.Event:
    """Every rebuild sends a leaf a request, and waits, as it sends its second, until
    the event this gives is set: whoever reads the job sets it once it has read
    that leaf named."""
    read = threading.Event()
    real = leafwise._Rebuild._round
    monkeypatch.setattr(leafwise, "ROUND_MOST", 1)

    async def round_(self, numbers, alone):
        if numbers == [1]:
            self.progress.index, self.progress.id = 2, self.plan.ids[1]
            self.progress.flight = ((2, self.plan.ids[1]),)
            while not read.is_set():
                await asyncio.sleep(0.01)
        return await real(self, numbers, alone)

    monkeypatch.setattr(leafwise._Rebuild, "_round", round_)
    return read


def kept(client: TestClient, store: Store, result: dict) -> dict:
    """What the import left, as its readers find it."""
    item = next(imported_catalog_root().glob("*/stand"))
    manifest = json.loads((item / "manifest.json").read_text())
    (step,) = manifest["steps"]
    (version,) = asyncio.run(store.list_versions(result["project_id"]))
    artifacts = asyncio.run(store.list_artifacts(version.id))
    parts = client.get(f"/versions/{version.id}/kept-parts").json()
    return {
        "step": step,
        "files": sorted(path.name for path in (item / "artifacts").rglob("*") if path.is_file()),
        "key": json.loads((item / "source.json").read_text())["rebuilt"]["steps"],
        "code": version.code,
        "kinds": sorted((a.kind, a.part) for a in artifacts),
        "parts": parts,
        "version": client.get(f"/versions/{version.id}").json(),
    }


@measures
def test_a_kit_imported_leaf_by_leaf_is_kept_as_one_whose_script_was_run(
    serving, monkeypatch, read_at_a_leaf
):
    payload = stand()
    # As a format-2 package was imported before: its script, run in one process.
    with monkeypatch.context() as as_before:
        as_before.setattr(importer, "kit_plan", lambda package, root: None)
        client, store = serving("script")
        job, _ = imported(client, payload)
        assert job["state"] == "done", job
        assert "rebuilt" not in job["result"]
        script = kept(client, store, job["result"])

    client, store = serving("leaves")
    job, told = imported(client, payload, read_at_a_leaf)

    assert job["state"] == "done", job
    said = job["result"]["rebuilt"]
    assert (said["by"], said["script_run"]) == ("leaf", False)
    assert (said["leaves"], said["leaves_built"], said["parts"]) == (3, 3, 5)
    assert "was not run" in said["note"]
    leaves = kept(client, store, job["result"])
    # The same script kept under the same key, the lab's handle on the kit.
    assert leaves["code"] == script["code"]
    assert leaves["key"] == script["key"]
    assert leaves["key"][0]["key"] is not None
    # The same files under the same names, registered under the same kinds.
    assert leaves["files"] == script["files"]
    assert leaves["kinds"] == script["kinds"]
    assert sorted(leaves["step"]["artifacts"]) == sorted(script["step"]["artifacts"])
    # The same parts, each placing the same solid.
    assert leaves["step"]["parts"] == script["step"]["parts"]
    assert [p["solid"] for p in leaves["step"]["placements"]] == [
        p["solid"] for p in script["step"]["placements"]
    ]
    assert leaves["step"]["geometry"]["volume"] == pytest.approx(
        script["step"]["geometry"]["volume"], rel=1e-9
    )
    assert leaves["step"]["geometry"]["bbox"] == pytest.approx(
        script["step"]["geometry"]["bbox"], abs=1e-6
    )
    # As their readers list them: the same rows but for where each solid's own
    # frame puts its part's location.
    assert leaves["parts"]["total"] == script["parts"]["total"] == 5
    assert [
        {name: value for name, value in part.items() if name != "location"}
        for part in leaves["parts"]["parts"]
    ] == [
        {name: value for name, value in part.items() if name != "location"}
        for part in script["parts"]["parts"]
    ]
    assert set(leaves["version"]) == set(script["version"])
    # While it ran, the job said how far it had come: read as it stood at its
    # second leaf, one had and one built.
    at_second = next(
        view for view in told if view.get("leaves_in_flight") == [{"index": 2, "id": "tab"}]
    )
    assert at_second["leaf"] == {"index": 2, "id": "tab"}
    assert (at_second["phase"], at_second["leaves"]) == ("building", 3)
    assert (at_second["leaves_done"], at_second["leaves_built"]) == (1, 1)


@measures
def test_an_import_refused_at_a_leaf_keeps_the_leaves_built_and_goes_on_when_sent_again(
    serving, monkeypatch
):
    client, _ = serving("data")
    builds = []
    real = worker._build_leaf

    def counted(recipe, *args, **kwargs):
        builds.append(recipe)
        if "Cylinder" in recipe and len(builds) <= 3:
            return "killed, past its memory limit or from outside; it had reached 9 MiB", False
        return real(recipe, *args, **kwargs)

    monkeypatch.setattr(worker, "_build_leaf", counted)
    payload = stand()

    first, _ = imported(client, payload)

    assert (first["state"], first["status"]) == ("refused", 400)
    assert "leaf 3 of 3 ('pin') was not built: killed, past its memory limit" in first["detail"]
    assert "it had reached 9 MiB" in first["detail"]
    assert len(builds) == 3
    assert not list(imported_catalog_root().glob("*/stand"))

    second, _ = imported(client, payload)

    assert second["state"] == "done", second
    # Only the leaf that was missing: the two built before it were read from the store.
    assert len(builds) == 4
    assert second["result"]["rebuilt"]["leaves_built"] == 1


def test_a_kit_is_rebuilt_before_the_import_gate_is_asked_for(tmp_path, monkeypatch):
    # No worker and no kernel: the rebuild is stood in for, and says whether the
    # gate was held while it ran. Held, an import of hours would keep every
    # other import and every removal from the catalog waiting on it.
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    monkeypatch.setattr(settings, "worker_url", "http://127.0.0.1:9")
    (tmp_path / "data").mkdir()
    monkeypatch.setattr(settings, "catalog_root", tmp_path / "catalog")
    monkeypatch.setattr(importer, "kit_plan", lambda package, root: "a plan")
    seen = {}

    async def rebuilt(plan, directory, *, progress, **_):
        seen["plan"], seen["gate held"] = plan, client.app.state.import_gate.locked()
        progress.total = progress.done = 1
        for name in ("solid_0.glb", "solid_0.step", "assembly.glb"):
            (directory / name).write_bytes(b"stood in\n")
        unturned = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        parts = [
            {"index": n, "name": name, "solid": 0, "location": unturned}
            for n, name in enumerate(("base", "top"))
        ]
        return leafwise.KitBuilt(directory, parts, 2.0, (1.0, 1.0, 1.0), None, {"by": "leaf"})

    monkeypatch.setattr(leafwise, "rebuild_kit", rebuilt)
    store = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "artifacts")
    with TestClient(create_app(store=store)) as client:
        job, _ = imported(client, stand())

        assert job["state"] == "done", job
        assert seen == {"plan": "a plan", "gate held": False}
        assert job["result"]["rebuilt"] == {"by": "leaf"}
        item = next(imported_catalog_root().glob("*/stand"))
        (step,) = json.loads((item / "manifest.json").read_text())["steps"]
        # What the rebuild left is what the item keeps, and nothing was run for it.
        assert sorted(step["artifacts"]) == ["assembly_glb", "solid_glb", "solid_step"]
        assert step["parts"] == ["base", "top"]
        assert [placing["solid"] for placing in step["placements"]] == [0, 0]
        # Its directory is not left in staging.
        assert not list((tmp_path / "data" / ".importing").iterdir())


def solo(named: str = "stand") -> bytes:
    """A kit of one part: a root placing one leaf, turned off the axes."""
    tab = leaf("tab", recipe=MOVED, params=_floats(w=3.0))
    root = assembly(named, [member("only", tab, at=[1, 2, 3, *ODD])])
    return pack_closure([root, tab], root["key"], meta=META)


def _read(client: TestClient, version: int) -> dict:
    """What each of a version's artifact routes answers with."""
    kinds = ("step", "stl", "glb", "obj", "3mf", "assembly_glb", "assembly_step", "solid_step")
    reads = {
        kind: client.get(f"/versions/{version}/artifacts/{kind}").status_code for kind in kinds
    }
    reads["kept-parts"] = client.get(f"/versions/{version}/kept-parts").status_code
    return reads


@measures
def test_a_kit_of_one_part_is_kept_as_its_script_s_run_keeps_it(serving, monkeypatch):
    payload = solo()
    with monkeypatch.context() as as_before:
        as_before.setattr(importer, "kit_plan", lambda package, root: None)
        client, store = serving("script")
        job, _ = imported(client, payload)
        assert job["state"] == "done", job
        script = kept(client, store, job["result"])
        script_reads = _read(client, script["version"]["id"])

    client, store = serving("import")
    job, _ = imported(client, payload)

    assert job["state"] == "done", job
    ours = kept(client, store, job["result"])
    # One part's own files and no placement, as a run keeps one part; its whole
    # STEP among them, which a rebuild by leaf would not have written.
    assert ours["kinds"] == script["kinds"]
    assert ours["files"] == script["files"]
    assert ours["step"].get("placements") == script["step"].get("placements")
    reads = _read(client, ours["version"]["id"])
    assert reads == script_reads
    assert reads["step"] == 200
    # Nothing is said of a rebuild by leaf that did not happen.
    assert "rebuilt" not in job["result"]


@pytest.fixture
def stood_in(tmp_path, monkeypatch):
    """An engine with no worker and no kernel, whose kit rebuilds are stood in for:
    ``(client, rebuilds, let_go)``. Each rebuild is listed as it starts, and
    waits for ``let_go`` to be set."""
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    monkeypatch.setattr(settings, "worker_url", "http://127.0.0.1:9")
    (tmp_path / "data").mkdir()
    monkeypatch.setattr(settings, "catalog_root", tmp_path / "catalog")
    monkeypatch.setattr(
        importer, "kit_plan", lambda package, root: "a plan" if len(package.closure()) > 1 else None
    )
    rebuilds, let_go = [], threading.Event()

    async def rebuilt(plan, directory, *, progress, **_):
        rebuilds.append(directory)
        while not let_go.is_set():
            await asyncio.sleep(0.01)
        for name in ("solid_0.glb", "solid_0.step", "assembly.glb"):
            (directory / name).write_bytes(b"stood in\n")
        unturned = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        parts = [
            {"index": n, "name": name, "solid": 0, "location": unturned}
            for n, name in enumerate(("base", "top"))
        ]
        return leafwise.KitBuilt(directory, parts, 2.0, (1.0, 1.0, 1.0), None, {"by": "leaf"})

    monkeypatch.setattr(leafwise, "rebuild_kit", rebuilt)
    store = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "artifacts")
    with TestClient(create_app(store=store)) as client:
        yield client, rebuilds, let_go
        let_go.set()


def _until(done, what: str) -> None:
    give_up = time.monotonic() + 30
    while not done():
        assert time.monotonic() < give_up, what
        time.sleep(0.01)


def test_one_kit_is_rebuilt_at_a_time_and_a_second_is_refused_where_it_is_sent(stood_in):
    client, rebuilds, let_go = stood_in
    payload = stand()
    first = client.post("/packages/import", content=payload, headers=HEADERS)
    assert first.status_code == 202, first.text
    _until(lambda: rebuilds, "the first kit's rebuild never started")

    # The same kit again, and another kit: neither is given a job, so neither
    # builds a leaf the first is building, nor holds the other admission place.
    again = client.post("/packages/import", content=payload, headers=HEADERS)
    other = client.post("/packages/import", content=solo("lone"), headers=HEADERS)

    for refused in (again, other):
        assert refused.status_code == 503, refused.text
        assert "rebuilding a kit, and rebuilds one at a time" in refused.json()["detail"]
        assert int(refused.headers["Retry-After"]) >= 1
    # A package that is no kit still has the other place.
    box = leaf("box", recipe=BOX, params=_floats(w=10.0))
    plain = client.post(
        "/packages/import", content=pack_closure([box], box["key"], meta=META), headers=HEADERS
    )
    assert plain.status_code == 202, plain.text
    settled(client, plain.json()["id"])

    let_go.set()
    job, _ = settled(client, first.json()["id"])

    assert job["state"] == "done", job
    assert len(rebuilds) == 1
    # The turn is given back with the job: the next kit is taken.
    later = client.post("/packages/import", content=solo("lone"), headers=HEADERS)
    assert later.status_code == 202, later.text
    settled(client, later.json()["id"])
    assert len(rebuilds) == 2


def test_a_refused_kit_gives_its_turn_back(stood_in, monkeypatch):
    client, rebuilds, let_go = stood_in
    let_go.set()

    async def refused(plan, directory, **_):
        raise leafwise.RebuildRefused("leaf 1 of 1 ('box') was not built: no")

    monkeypatch.setattr(leafwise, "rebuild_kit", refused)
    job, _ = imported(client, stand())
    assert (job["state"], job["status"]) == ("refused", 400)

    assert client.post("/packages/import", content=stand(), headers=HEADERS).status_code == 202


def test_a_kit_whose_id_is_taken_is_refused_before_its_first_leaf(stood_in, monkeypatch):
    client, rebuilds, let_go = stood_in
    let_go.set()
    job, _ = imported(client, stand())
    assert job["state"] == "done", job

    # Taken between the request's own check and the job: asked again before
    # hours of building, not only under the gate after them.
    async def unchecked(store, package):
        return None

    monkeypatch.setattr(packages, "_check_unread", unchecked)
    job, _ = imported(client, stand())

    assert (job["state"], job["status"]) == ("refused", 409)
    assert len(rebuilds) == 1


def test_a_kit_past_its_sender_s_quota_is_refused_before_its_first_leaf(stood_in, monkeypatch):
    client, rebuilds, let_go = stood_in
    let_go.set()
    monkeypatch.setattr(importer, "MOST_HELD_BYTES_PER_SOURCE", 1)

    job, _ = imported(client, stand())

    assert (job["state"], job["status"]) == ("refused", 413), job
    assert rebuilds == []


def test_with_no_budget_for_kits_a_kit_is_built_as_its_script(tmp_path, monkeypatch):
    # The operator's switch: nothing is rebuilt leaf by leaf, and the kit goes
    # to the worker as its one script, as it did before kits were.
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    monkeypatch.setattr(settings, "worker_url", "http://127.0.0.1:9")
    (tmp_path / "data").mkdir()
    monkeypatch.setattr(settings, "catalog_root", tmp_path / "catalog")
    monkeypatch.setattr(settings, "import_kit_budget_secs", 0.0)
    monkeypatch.setattr(
        leafwise, "plan_of", lambda *a, **k: pytest.fail("a kit was planned leaf by leaf")
    )
    store = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "artifacts")
    with TestClient(create_app(store=store)) as client:
        job, told = imported(client, stand())

    # No worker answers here: the script's one build is what was refused.
    assert (job["state"], job["status"]) == ("refused", 503), job
    assert "leaf" not in job["detail"]


@measures
def test_builds_sent_while_a_kit_s_leaves_are_in_flight_are_all_served_before_its_next_request(
    serving, monkeypatch
):
    client, _ = serving("data")
    quick = settings.model_copy(update={"exec_timeout_secs": 20.0})
    gate = worker._slots(settings.worker_max_builds)
    events, leaf_held, waited_out = [], threading.Event(), threading.Event()
    real, real_measured = worker._build_leaf, service.measure_each_locally
    # Two leaves in flight at a time, whatever this machine has room for, and
    # every leaf in the one request however slowly this machine builds one.
    monkeypatch.setattr(leafwise, "ROUND_SECS", 600.0)
    monkeypatch.setattr(
        worker,
        "_leaf_shares",
        lambda config, wanted, *paths, **given: (2, config.worker_leaf_memory_bytes),
    )

    def slow(recipe, *args, **kwargs):
        events.append("leaf")
        if events.count("leaf") == 1:
            # The first leaf holds the worker until each build sent meanwhile
            # has waited longer than its own clock; the kit's other leaves are
            # built beside it meanwhile.
            leaf_held.set()
            assert waited_out.wait(timeout=180)
        return real(recipe, *args, **kwargs)

    def measured(*args, **kwargs):
        events.append("measured")
        return real_measured(*args, **kwargs)

    monkeypatch.setattr(worker, "_build_leaf", slow)
    monkeypatch.setattr(service, "measure_each_locally", measured)
    results = []

    def build():
        ran = worker.run_code(BOX, config=quick)
        events.append("build")
        results.append(ran)

    started = client.post("/packages/import", content=stand(), headers=HEADERS)
    assert started.status_code == 202, started.text
    assert leaf_held.wait(timeout=120)
    builds = [threading.Thread(target=build) for _ in range(3)]
    for thread in builds:
        thread.start()
    _until(lambda: len(gate._waiting) == 3, "the builds never waited for the slot")
    give_up = time.monotonic() + 180
    while events.count("leaf") < 3:
        assert time.monotonic() < give_up, "no leaf was built beside the one held"
        time.sleep(0.05)
    time.sleep(quick.exec_timeout_secs + 1.0)
    waited_out.set()
    job, _ = settled(client, started.json()["id"])
    for thread in builds:
        thread.join(timeout=120)

    assert [(ran.ok, ran.busy, ran.error) for ran in results] == [(True, False, None)] * 3
    assert job["state"] == "done", job
    assert job["result"]["rebuilt"]["leaves_built"] == 3
    # Each build waited out the leaves in flight and went before the kit's
    # next request, the measuring of what they built: slowed by one request,
    # no more, and none refused.
    assert events[:7] == ["leaf", "leaf", "leaf", "build", "build", "build", "measured"]


# ---- the command line ---------------------------------------------------------


@pytest.fixture
def at_the_command_line(tmp_path, monkeypatch):
    """An engine with no worker and no kernel, whose kit rebuilds are stood in for, and a
    call that imports a package file at its command line: ``(run, rebuilds)``, each
    rebuild listed by the directory it was given. ``run.refuses`` set, the rebuild
    is refused with it."""
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    monkeypatch.setattr(settings, "worker_url", "http://127.0.0.1:9")
    (tmp_path / "data").mkdir()
    monkeypatch.setattr(settings, "catalog_root", tmp_path / "catalog")
    monkeypatch.setattr(
        importer, "kit_plan", lambda package, root: "a plan" if len(package.closure()) > 1 else None
    )
    rebuilds = []

    async def rebuilt(plan, directory, *, store, solids, progress, closing, **_):
        rebuilds.append(directory)
        assert (plan, isinstance(store, Store)) == ("a plan", True)
        if run.refuses is not None:
            raise run.refuses
        for name in ("solid_0.glb", "solid_0.step", "assembly.glb"):
            (directory / name).write_bytes(b"stood in\n")
        unturned = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        parts = [
            {"index": n, "name": name, "solid": 0, "location": unturned}
            for n, name in enumerate(("base", "top"))
        ]
        said = {"by": "leaf", "leaves": 3, "leaves_built": 2}
        return leafwise.KitBuilt(directory, parts, 2.0, (1.0, 1.0, 1.0), None, said)

    monkeypatch.setattr(leafwise, "rebuild_kit", rebuilt)

    def run(payload: bytes) -> int:
        path = tmp_path / "stand.cls"
        path.write_bytes(payload)
        store = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "artifacts")
        return cli_main(["import", str(path)], store=store, ledger=Ledger(tmp_path / "ledger"))

    run.refuses = None
    return run, rebuilds


def test_the_command_line_rebuilds_a_kit_leaf_by_leaf_as_the_api_does(at_the_command_line, capsys):
    run, rebuilds = at_the_command_line

    code = run(stand())

    out = capsys.readouterr().out
    assert code == 0, out
    assert "stand: rebuilt leaf by leaf, 2 of 3 leaves built" in out
    # The kit's files are the step's, its script kept and not run; and the
    # directory they were built in is gone.
    item = next(imported_catalog_root().glob("*/stand"))
    kept_files = sorted(p.name for p in (item / "artifacts").rglob("*") if p.is_file())
    assert {"solid_0.glb", "solid_0.step", "assembly.glb"} <= set(kept_files)
    (step,) = json.loads((item / "manifest.json").read_text())["steps"]
    assert [placed["solid"] for placed in step["placements"]] == [0, 0]
    assert len(rebuilds) == 1 and not rebuilds[0].exists()


@contextlib.contextmanager
def _another_process_rebuilding_a_kit():
    """Another process holding the turn at rebuilding a kit in this data directory."""
    script = (
        "import fcntl, sys\n"
        "held = open(sys.argv[1], 'a')\n"
        "try:\n"
        "    fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
        "    print('held', flush=True)\n"
        "except BlockingIOError:\n"
        "    print('taken', flush=True)\n"
        "sys.stdin.read()\n"
    )
    other = subprocess.Popen(
        [sys.executable, "-c", script, str(settings.data_dir / importer.KIT_TURN_FILE)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )
    try:
        assert other.stdout.readline() == b"held\n"
        yield
    finally:
        other.communicate(b"", timeout=30)


def test_the_command_line_rebuilds_no_kit_while_another_process_rebuilds_one(
    at_the_command_line, capsys
):
    # The API holds itself to one kit at a time by a flag of its own, which a
    # second process never saw: each built the leaves the other was building,
    # two kits' worth of the worker's memory at once.
    run, rebuilds = at_the_command_line

    with _another_process_rebuilding_a_kit():
        code = run(stand())
    out = capsys.readouterr().out

    assert code == 1
    assert "another process on this machine is rebuilding a kit" in out
    assert rebuilds == []
    assert not list(imported_catalog_root().glob("*/stand"))
    # Given back with that process's end, and by a rebuild once it is over.
    assert run(stand()) == 0, capsys.readouterr().out
    assert len(rebuilds) == 1
    with _another_process_rebuilding_a_kit():
        pass


def test_a_kit_s_rebuild_holds_the_turn_only_while_it_runs_and_refuses_to_be_tried_again(
    at_the_command_line,
):
    _run, rebuilds = at_the_command_line

    with _another_process_rebuilding_a_kit(), pytest.raises(CatalogImportNoBuilder) as refused:
        asyncio.run(importer.rebuilt_kit("a plan", store=None))

    assert refused.value.transient and rebuilds == []


@pytest.mark.parametrize(
    ("refusal", "said"),
    [
        (
            RebuildRefused("leaf 2 of 3 ('tab') was not built: no"),
            "refused: this package was not imported: leaf 2 of 3 ('tab') was not built: no",
        ),
        (
            RebuildUnavailable("leaf 1 of 3 ('box') could not be built now", transient=True),
            "refused: this package was not imported: leaf 1 of 3 ('box') could not be built now",
        ),
    ],
    ids=["a leaf refused", "no worker answered"],
)
def test_the_command_line_refuses_a_kit_in_the_words_the_api_does_and_keeps_nothing(
    at_the_command_line, capsys, refusal, said
):
    run, rebuilds = at_the_command_line
    run.refuses = refusal

    code = run(stand())

    out = capsys.readouterr().out
    assert code == 1 and said in out
    assert not list(imported_catalog_root().glob("*/stand"))
    assert len(rebuilds) == 1 and not rebuilds[0].exists()
