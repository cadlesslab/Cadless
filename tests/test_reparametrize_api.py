"""Parametric re-run endpoint tests.

Override-validation paths are pure (no geometry); the success path executes the
spliced script under build123d and is marked accordingly.
"""

import asyncio
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app import create_app
from cadless.store import Store

pytestmark = pytest.mark.usefixtures("a_generous_build_clock")

PARAMS_CODE = (
    "from build123d import *\n"
    'params = {"size": 10}\n'
    'result = Box(params["size"], params["size"], params["size"])\n'
)


@pytest.fixture
def store(tmp_path):
    return Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "artifacts")


@pytest.fixture
def client(store):
    with TestClient(create_app(store=store)) as c:
        yield c


def _seed(store, code=PARAMS_CODE, params=None, built_as_assembly=False):
    params = {"size": 10} if params is None else params

    async def go():
        p = await store.create_project("P")
        v = await store.add_version(
            p.id,
            "a cube",
            code,
            ok=True,
            volume=1000.0,
            bbox=(10, 10, 10),
            parameters=params,
            built_as_assembly=built_as_assembly,
        )
        return p.id, v.id

    return asyncio.run(go())


def test_reparametrize_unknown_param_400(client, store):
    _pid, vid = _seed(store)
    r = client.post(f"/versions/{vid}/reparametrize", json={"params": {"depth": 5}})
    assert r.status_code == 400
    assert "unknown parameter" in r.json()["detail"]


@pytest.mark.parametrize("value", ["NaN", "Infinity"])
def test_reparametrize_a_number_that_is_not_finite_400(client, store, value):
    # Spliced into the script, it is no literal: the script read back has no
    # params, and the build fails on the name instead.
    _pid, vid = _seed(store)
    r = client.post(
        f"/versions/{vid}/reparametrize",
        content=f'{{"params": {{"size": {value}}}}}',
        headers={"content-type": "application/json"},
    )
    assert r.status_code == 400
    assert "entry 'size' holds a number that is not finite" in r.json()["detail"]


def test_reparametrize_a_name_with_a_lone_surrogate_400(client, store):
    # Named in a refusal as unknown, it is one no reply can carry: the
    # refusal itself failed, as a 500.
    _pid, vid = _seed(store)
    r = client.post(
        f"/versions/{vid}/reparametrize",
        content='{"params": {"\\ud800": 5}}',
        headers={"content-type": "application/json"},
    )
    assert r.status_code == 400
    assert "keyed by a string with a lone surrogate" in r.json()["detail"]


def test_reparametrize_a_deeply_nested_value_400(client, store):
    # Refused as no number, string or boolean before anything walks into it.
    _pid, vid = _seed(store)
    r = client.post(
        f"/versions/{vid}/reparametrize",
        content='{"params": {"size": ' + "[" * 900 + "]" * 900 + "}}",
        headers={"content-type": "application/json"},
    )
    assert r.status_code == 400
    assert "override values must be numbers, strings, or booleans: size" in r.json()["detail"]


def test_reparametrize_version_without_params_400(client, store):
    _pid, vid = _seed(store, code="from build123d import *\nresult = Box(1,1,1)\n", params={})
    r = client.post(f"/versions/{vid}/reparametrize", json={"params": {"size": 5}})
    assert r.status_code == 400
    assert "no parameters" in r.json()["detail"]


def test_reparametrize_unknown_version_404(client):
    assert client.post("/versions/999/reparametrize", json={"params": {}}).status_code == 404


def test_reparametrize_rejects_catalog_item_403(client, store, tmp_path):
    """Catalog items are read-only — editing parameters must be refused (clone first)."""
    import json as _json

    from cadless.catalog.ledger import Ledger
    from cadless.catalog.loader import load_house

    house = tmp_path / "cat" / "deepcad-1"
    (house / "steps").mkdir(parents=True)
    (house / "steps" / "01.py").write_text(PARAMS_CODE)
    (house / "manifest.json").write_text(
        _json.dumps(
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

    vid = client.get(f"/projects/{pid}/versions").json()[-1]["id"]
    r = client.post(f"/versions/{vid}/reparametrize", json={"params": {"size": 20}})
    assert r.status_code == 403
    assert "read-only" in r.json()["detail"].lower()


@pytest.mark.build123d
def test_reparametrize_produces_new_geometry_without_llm(client, store):
    pid, vid = _seed(store)
    r = client.post(f"/versions/{vid}/reparametrize", json={"params": {"size": 20}})
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["ok"] is True, data["error"]

    new = data["version"]
    assert new["id"] != vid  # a brand-new version
    assert new["parameters"] == {"size": 20}  # merged overrides persisted
    assert new["volume"] == pytest.approx(8000, rel=1e-3)  # 20^3, was 10^3=1000
    assert {a["kind"] for a in new["artifacts"]} == {"step", "glb", "stl", "obj"}

    # the reparametrized version becomes current
    assert client.get(f"/projects/{pid}").json()["current_version_id"] == new["id"]
    # the original version is untouched
    assert client.get(f"/versions/{vid}").json()["parameters"] == {"size": 10}


@pytest.mark.build123d
def test_reparametrize_keeps_the_assembly_record(client, store):
    """Different numbers, same model — so it is still an assembly.

    This route reaches the same store method the agent's set_parameters tool does,
    and dropping the record here would leave the model in pieces with nothing
    saying so: the next chat edit would lose the bed it was split for. Read from
    the store rather than the response because the flag is deliberately not on
    the wire.
    """
    pid, vid = _seed(store, built_as_assembly=True)

    r = client.post(f"/versions/{vid}/reparametrize", json={"params": {"size": 20}})

    assert r.status_code == 200, r.text
    new_id = r.json()["version"]["id"]
    assert asyncio.run(store.get_version(new_id)).built_as_assembly is True


@pytest.mark.build123d
def test_reparametrize_stores_the_names_its_rebuild_gives_the_parts(client, store):
    code = PARAMS_CODE + 'result.label = "block"\n'
    pid, vid = _seed(store, code=code)

    r = client.post(f"/versions/{vid}/reparametrize", json={"params": {"size": 20}})

    assert r.status_code == 200, r.text
    assert [p["name"] for p in r.json()["version"]["parts"]] == ["block"]


TWO_BOXES = (
    "from build123d import *\n"
    'params = {"gap": 5}\n'
    "left = Box(10, 10, 10)\n"
    'left.label = "left"\n'
    'right = Pos(10 + params["gap"], 0, 0) * Box(10, 10, 10)\n'
    'right.label = "right"\n'
    "result = Compound(children=[left, right])\n"
)


@pytest.mark.build123d
def test_an_edit_that_makes_two_parts_overlap_is_kept_with_its_findings(client, store):
    """Nobody asked for an assembly, so the edit stands -- with the overlap said."""
    pid, vid = _seed(store, code=TWO_BOXES, params={"gap": 5})

    r = client.post(f"/versions/{vid}/reparametrize", json={"params": {"gap": -5}})

    assert r.status_code == 200, r.text
    data = r.json()
    assert data["ok"] is True, data["error"]
    assert any("left and right share" in line for line in data["assembly_findings"]["failures"])
    assert client.get(f"/projects/{pid}").json()["current_version_id"] == data["version"]["id"]


@pytest.mark.build123d
def test_an_edit_that_leaves_parts_apart_is_kept_with_a_note_and_no_finding(client, store):
    _pid, vid = _seed(store, code=TWO_BOXES, params={"gap": 5})

    r = client.post(f"/versions/{vid}/reparametrize", json={"params": {"gap": 10}})

    assert r.status_code == 200, r.text
    found = r.json()["assembly_findings"]
    assert found["failures"] == [] and found["unchecked"] == []
    assert any("left and right touch no other part" in line for line in found["notes"])


@pytest.mark.build123d
def test_an_edit_that_breaks_an_assembly_is_refused_with_its_findings(client, store, monkeypatch):
    from cadless.config import settings

    monkeypatch.setattr(settings, "assembly_enabled", True)
    pid, vid = _seed(store, code=TWO_BOXES, params={"gap": 5}, built_as_assembly=True)

    r = client.post(f"/versions/{vid}/reparametrize", json={"params": {"gap": -5}})

    assert r.status_code == 200, r.text
    data = r.json()
    assert data["ok"] is False
    assert data["error"].startswith("assembly: ")
    assert any("left and right share" in line for line in data["assembly_findings"]["failures"])
    # Recorded as failed, so nothing that looks for the last good version picks it.
    assert data["version"]["ok"] is False
    # Refused: the rebuild is recorded but never becomes the model on screen.
    assert client.get(f"/projects/{pid}").json()["current_version_id"] != data["version"]["id"]


@pytest.mark.build123d
def test_an_accepted_edit_keeps_its_motion_and_draws_no_guide(client, store):
    """The viewport plays the motion; the guide's drawings are read in the chat,
    and this edit has no turn to show them in."""
    _pid, vid = _seed(store, code=TWO_BOXES, params={"gap": 5})

    r = client.post(f"/versions/{vid}/reparametrize", json={"params": {"gap": 10}})

    assert r.status_code == 200, r.text
    kinds = {a["kind"] for a in r.json()["version"]["artifacts"]}
    assert "assembly" in kinds
    assert "guide" not in kinds


def _rebuilt_with(monkeypatch) -> list:
    """The motion each rebuild the route asks for is handed, by its bytes."""
    from backend.routers import versions

    handed: list = []
    real = versions.rebuild

    def recording(code, **kwargs):
        handed.append(kwargs.get("motion"))
        return real(code, **kwargs)

    monkeypatch.setattr(versions, "rebuild", recording)
    return handed


@pytest.mark.build123d
def test_an_edit_hands_its_rebuild_the_motion_stored_with_the_version(
    client, store, monkeypatch, tmp_path
):
    # The edited model mostly goes together as the one it was made from, so its
    # proved order goes on to the check, to be confirmed rather than searched for.
    _pid, vid = _seed(store, code=TWO_BOXES, params={"gap": 5})
    stored = b'{"order": [0, 1], "releases": [[], [1, 0, 0]], "stretch": [1, 1]}'
    motion = tmp_path / "assembly.json"
    motion.write_bytes(stored)
    asyncio.run(store.add_artifact(vid, "assembly", str(motion)))
    handed = _rebuilt_with(monkeypatch)

    r = client.post(f"/versions/{vid}/reparametrize", json={"params": {"gap": 6}})

    assert r.status_code == 200, r.text
    assert r.json()["ok"] is True
    assert handed == [stored]


@pytest.mark.build123d
def test_an_edit_of_a_version_with_no_motion_hands_its_rebuild_none(client, store, monkeypatch):
    _pid, vid = _seed(store, code=TWO_BOXES, params={"gap": 5})
    handed = _rebuilt_with(monkeypatch)

    r = client.post(f"/versions/{vid}/reparametrize", json={"params": {"gap": 6}})

    assert r.status_code == 200, r.text
    assert handed == [None]


@pytest.mark.build123d
def test_an_edit_whose_stored_motion_cannot_be_read_is_rebuilt_without_one(
    client, store, monkeypatch, tmp_path
):
    # A link in the motion's place is not followed, and the edit goes on.
    _pid, vid = _seed(store, code=TWO_BOXES, params={"gap": 5})
    target = tmp_path / "elsewhere.json"
    target.write_bytes(b'{"order": [0, 1]}')
    link = tmp_path / "assembly.json"
    link.symlink_to(target)
    asyncio.run(store.add_artifact(vid, "assembly", str(link)))
    handed = _rebuilt_with(monkeypatch)

    r = client.post(f"/versions/{vid}/reparametrize", json={"params": {"gap": 6}})

    assert r.status_code == 200, r.text
    assert handed == [None]
