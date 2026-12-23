"""Version history API tests."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from backend.app import create_app
from cadless.store import Store
from tests.catalog_helpers import load_catalog_item


@pytest.fixture
def store(tmp_path):
    return Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "artifacts")


@pytest.fixture
def client(store):
    with TestClient(create_app(store=store)) as c:
        yield c


def _seed(store, ok=True, code="from build123d import *\nresult = Box(5,5,5)"):
    async def go():
        p = await store.create_project("P")
        v = await store.add_version(p.id, "a cube", code, ok=ok, volume=125.0, bbox=(5, 5, 5))
        return p.id, v.id

    return asyncio.run(go())


def test_list_and_get_versions(client, store):
    pid, vid = _seed(store)
    lst = client.get(f"/projects/{pid}/versions").json()
    assert [v["id"] for v in lst] == [vid]
    got = client.get(f"/versions/{vid}").json()
    assert got["code"].startswith("from build123d") and got["volume"] == 125.0


def test_plan_step_in_version_payload(client, store):
    """plan_step is surfaced in the version payload for UI narration;
    a version with no plan step reports null."""

    async def go():
        p = await store.create_project("P")
        annotated = await store.add_version(
            p.id, "a cube", "result = Box(1,1,1)", ok=True, plan_step=3
        )
        plain = await store.add_version(p.id, "a rod", "result = Box(1,1,3)", ok=True)
        return p.id, annotated.id, plain.id

    pid, annotated_id, plain_id = asyncio.run(go())
    assert client.get(f"/versions/{annotated_id}").json()["plan_step"] == 3
    assert client.get(f"/versions/{plain_id}").json()["plan_step"] is None
    lst = {v["id"]: v for v in client.get(f"/projects/{pid}/versions").json()}
    assert lst[annotated_id]["plan_step"] == 3
    assert lst[plain_id]["plan_step"] is None


def test_built_as_assembly_in_version_payload(client, store):
    """The payload tells a version built as an assembly from one that was not."""

    async def go():
        p = await store.create_project("P")
        split = await store.add_version(
            p.id, "a shelf", "result = Box(1,1,1)", ok=True, built_as_assembly=True
        )
        whole = await store.add_version(p.id, "a cube", "result = Box(1,1,1)", ok=True)
        return p.id, split.id, whole.id

    pid, split_id, whole_id = asyncio.run(go())
    assert client.get(f"/versions/{split_id}").json()["built_as_assembly"] is True
    assert client.get(f"/versions/{whole_id}").json()["built_as_assembly"] is False
    listed = {v["id"]: v for v in client.get(f"/projects/{pid}/versions").json()}
    assert (listed[split_id]["built_as_assembly"], listed[whole_id]["built_as_assembly"]) == (
        True,
        False,
    )


def test_a_version_kept_with_a_lone_surrogate_in_its_params_is_still_served(client, store):
    # Kept before such a block was refused: it failed the reply for every
    # version of the project, not only its own.
    async def keep():
        p = await store.create_project("P")
        await store.add_version(p.id, "a", "result = 1", ok=True)
        await store.add_version(p.id, "b", "result = 1", ok=True, parameters={"s": "a\ud800"})
        return p.id

    pid = asyncio.run(keep())
    r = client.get(f"/projects/{pid}/versions")
    assert r.status_code == 200
    assert [v["parameters"] for v in r.json()] == [{}, {"s": "a?"}]


def test_list_versions_unknown_project_404(client):
    assert client.get("/projects/999/versions").status_code == 404


def test_get_version_404(client):
    assert client.get("/versions/999").status_code == 404


def test_list_candidates_returns_forge_losers(client, store):
    """GET /versions/{id}/candidates surfaces the forge best-of-N losers recorded
    against a winning version; a normal version reports an empty race."""

    async def go():
        p = await store.create_project("P")
        winner = await store.add_version(p.id, "a bracket", "result = Box(1,1,1)", ok=True)
        loser = await store.add_version(
            p.id, "a bracket", "result = Box(2,2,2)", ok=True, candidate_of_version_id=winner.id
        )
        plain = await store.add_version(p.id, "a rod", "result = Box(1,1,3)", ok=True)
        return winner.id, loser.id, plain.id

    winner_id, loser_id, plain_id = asyncio.run(go())

    cands = client.get(f"/versions/{winner_id}/candidates").json()
    assert [v["id"] for v in cands] == [loser_id]
    assert client.get(f"/versions/{plain_id}/candidates").json() == []


def test_list_candidates_unknown_version_404(client):
    assert client.get("/versions/999/candidates").status_code == 404


def test_set_current(client, store):
    pid, vid = _seed(store)
    r = client.post(f"/projects/{pid}/current", json={"version_id": vid})
    assert r.status_code == 200 and r.json()["current_version_id"] == vid
    assert client.get(f"/projects/{pid}").json()["current_version_id"] == vid


def test_set_current_bad_version_404(client, store):
    pid, _ = _seed(store)
    assert client.post(f"/projects/{pid}/current", json={"version_id": 999}).status_code == 404


def test_set_current_rejects_catalog_item_403(client, store, tmp_path):
    """Moving a catalog item's current version is a mutation like any other, and
    it is the one that strands the baked thumbnail on a version nobody points at."""
    pid = load_catalog_item(store, tmp_path / "cat")
    before = client.get(f"/projects/{pid}").json()["current_version_id"]
    first = client.get(f"/projects/{pid}/versions").json()[0]["id"]
    assert first != before  # the request would really move the pointer

    r = client.post(f"/projects/{pid}/current", json={"version_id": first})

    assert r.status_code == 403
    assert "read-only" in r.json()["detail"].lower()
    assert client.get(f"/projects/{pid}").json()["current_version_id"] == before


def test_set_current_on_a_deleted_catalog_project_is_404_not_403(client, store, tmp_path):
    """Deleting a project does not prune the ledger, so the entry outlives it.
    A project that is gone must read as gone rather than as read-only.

    Deleted through the store rather than through `DELETE /projects/{id}`, which
    refuses a catalog item now. The state it makes is still reachable — the
    catalog CLI clears projects this way, and so does a reload.
    """
    pid = load_catalog_item(store, tmp_path / "cat")
    vid = client.get(f"/projects/{pid}/versions").json()[0]["id"]
    assert asyncio.run(store.delete_project(pid))

    r = client.post(f"/projects/{pid}/current", json={"version_id": vid})

    assert r.status_code == 404


def test_rerun_rejects_catalog_item_403(client, store, tmp_path, monkeypatch):
    """Regression for #31: rerun re-executes step code and exports at scale 1.0,
    which would clobber baked catalog artifacts (houses bake at 1000x). Catalog
    items are read-only — rerun must refuse before touching the sandbox."""
    from cadless.catalog.ledger import Ledger
    from cadless.catalog.loader import load_house

    house = tmp_path / "cat" / "deepcad-1"
    (house / "steps").mkdir(parents=True)
    (house / "steps" / "01.py").write_text("from build123d import *\nresult = Box(5,5,5)\n")
    (house / "manifest.json").write_text(
        json.dumps(
            {
                "id": "deepcad-1",
                "name": "Cube Part",
                "domain": "mechanical",
                "steps": [{"index": 1, "instruction": "s1", "code": "steps/01.py"}],
            }
        )
    )
    # The ledger lives beside the store db, where catalog_state.ledger_for looks.
    ledger = Ledger(Path(store.db_path).parent / "catalog-ledger.json")

    async def go():
        return await load_house(store, ledger, house)

    pid = asyncio.run(go())

    calls: list = []
    monkeypatch.setattr("backend.routers.versions.run_code", lambda *a, **k: calls.append((a, k)))

    vid = client.get(f"/projects/{pid}/versions").json()[-1]["id"]
    r = client.post(f"/versions/{vid}/rerun")
    assert r.status_code == 403
    assert "read-only" in r.json()["detail"].lower()
    assert calls == []  # the baked artifacts were never re-exported


def test_rerun_refuses_a_version_in_pieces(client, store, monkeypatch):
    """Re-running a version held in pieces would leave it half-regenerated.

    A re-export writes one file per kind, so it matches none of the pieces
    already recorded. It would either be filed as one more piece holding the
    whole model, or skipped while every recorded piece stayed stale — and
    neither is an answer, so the route declines instead of choosing.
    """

    async def go():
        project = await store.create_project("P")
        version = await store.add_version(project.id, "x", "result=1", ok=True)
        directory = Path(store.version_artifact_dir(version.id))
        for n in range(2):
            piece = directory / f"model_p{n}.stl"
            piece.write_text("solid")
            await store.add_artifact(version.id, "stl", str(piece))
        return version.id

    vid = asyncio.run(go())
    calls: list = []

    def _record(*args, **kwargs):
        calls.append((args, kwargs))
        # A result shaped like the real one, so that a broken guard fails on the
        # status this test is about rather than on the stub's own shape.
        return SimpleNamespace(ok=False, error="stub")

    monkeypatch.setattr("backend.routers.versions.run_code", _record)

    r = client.post(f"/versions/{vid}/rerun")
    assert r.status_code == 409
    assert calls == []  # nothing was executed


@pytest.mark.build123d
def test_rerun_keeps_the_artifacts_of_a_version_that_rebuilds_in_pieces(client, store):
    """The row count cannot see this case, and it is the dangerous one.

    A version recorded before a build could hold several files of a kind has one
    row per kind whatever its geometry, so the guard above passes it. Re-running
    it exported into the version's *own* directory: the clearing step removed
    each `model.{kind}`, the rebuild wrote `model_p*` instead, and the four rows
    were left pointing at deleted files while the response still read ok. What
    this pins is that the version's artifacts survive being refused.
    """
    two_solids = "from build123d import *\nresult = Box(10,10,10) + Pos(30,0,0) * Box(5,5,5)\n"
    _pid, vid = _seed(store, code=two_solids)
    kinds = ("step", "glb", "stl", "obj")

    async def seed_rows():
        directory = Path(store.version_artifact_dir(vid))
        for kind in kinds:
            path = directory / f"model.{kind}"
            path.write_text("built before a build could hold several files of a kind")
            await store.add_artifact(vid, kind, str(path))

    asyncio.run(seed_rows())

    r = client.post(f"/versions/{vid}/rerun")

    assert r.status_code == 409
    directory = Path(store.version_artifact_dir(vid))
    for kind in kinds:
        assert (directory / f"model.{kind}").exists(), f"the rerun deleted {kind}"
    # The rows still resolve — a row pointing at a deleted file downloads as 404.
    assert client.get(f"/versions/{vid}/artifacts/stl").status_code == 200


@pytest.mark.build123d
def test_rerun_executes_stored_code_and_creates_artifacts(client, store):
    pid, vid = _seed(store)  # version has no artifacts yet
    r = client.post(f"/versions/{vid}/rerun")
    assert r.status_code == 200
    data = r.json()
    assert data["ok"] is True, data["error"]
    kinds = {a["kind"] for a in data["version"]["artifacts"]}
    assert kinds == {"step", "glb", "stl", "obj"}


# ---- the scale a version kept in solids was served at --------------------------

_TWO_PARTS = (
    "from build123d import *\n"
    "result = Compound(children=[Box(4, 2, 1), Pos(10, 0, 0) * Cylinder(1, 3)])\n"
)


def test_a_version_serving_only_its_solids_is_measured_by_them_against_a_rebuild(tmp_path):
    """A copy of a build kept in solids serves each distinct solid at its own origin and
    no model-frame mesh, and may file no size: its solids alone tell its scale."""
    from backend.routers.versions import _served_scale
    from cadless.exporters import solid_files
    from cadless.worker import run_code

    served_dir, rebuilt_dir = tmp_path / "served", tmp_path / "rebuilt"
    served_dir.mkdir()
    rebuilt_dir.mkdir()
    assert run_code(_TWO_PARTS, export_dir=str(served_dir), export_scale=1000.0).ok
    assert run_code(_TWO_PARTS, export_dir=str(rebuilt_dir), export_scale=1.0).ok
    served = [
        SimpleNamespace(kind="solid_glb", path=str(path))
        for path in solid_files(served_dir, "solid_glb")
    ]
    assert served
    rebuilt = {"solid_glb": solid_files(rebuilt_dir, "solid_glb")}

    assert _served_scale(served, rebuilt, 1.0, None) == 1000.0
