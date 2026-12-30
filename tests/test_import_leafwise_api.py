"""A kit sent to ``POST /packages/import`` is rebuilt leaf by leaf, and what it
opens as is laid out as a run of its script leaves it.

Against the worker service itself, in this process: one import with the kit's
script run, as a format-2 package was imported before, and one with its leaves
built, held to each other; and an import cut short, sent again.
"""

from __future__ import annotations

import asyncio
import json
import time

import pytest
from fastapi.testclient import TestClient

from backend.app import create_app
from cadless import reaper, worker
from cadless.catalog import importer, leafwise
from cadless.catalog.importer import imported_catalog_root
from cadless.catalog.pack import pack_closure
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


def imported(client: TestClient, payload: bytes) -> tuple[dict, list[dict]]:
    """The job an import of ``payload`` settles as, and each progress it told on the way."""
    started = client.post(
        "/packages/import", content=payload, headers={"Content-Type": "application/octet-stream"}
    )
    assert started.status_code == 202, started.text
    told, give_up = [], time.monotonic() + 600
    while True:
        job = client.get(f"/packages/import/{started.json()['id']}").json()
        if job["state"] != "pending":
            return job, told
        if "progress" in job and job["progress"] not in told:
            told.append(job["progress"])
        assert time.monotonic() < give_up, "the import never settled"
        time.sleep(0.05)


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
def test_a_kit_imported_leaf_by_leaf_is_kept_as_one_whose_script_was_run(serving, monkeypatch):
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
    job, told = imported(client, payload)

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
    # While it ran, the job said how far it had come.
    assert told and all(view["leaves"] in (0, 3) for view in told)
    assert any(view.get("leaf", {}).get("id") in ("box", "tab", "pin") for view in told)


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
