"""An item imported before imports were rebuilt is served only as an unverified preview.

ADR-0011 rule 2's "Shown by": a preview is served only from its own route, a
preview past its cap or of a bad format is refused, and the artifact, print,
copy and branch routes refuse one, as the version payload withholds its size.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app import create_app
from backend.routers import previews as previews_routes
from backend.routers import printing as printing_routes
from cadless import preview_files, user_settings
from cadless.catalog.importer import imported_domain_dir, preview_items
from cadless.config import settings
from cadless.store import Store
from tests.preview_fixtures import glb, gltf, motion, png

REBUILT = {"rebuilt": {"steps": [{"index": 1, "key": "k"}]}}
ACT = {printing_routes.ACTION_HEADER: "1"}


@pytest.fixture(autouse=True)
def _own_roots(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "catalog_root", tmp_path / "catalog")
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    (tmp_path / "data").mkdir()
    monkeypatch.setattr(user_settings, "_ENV_AT_START", frozenset())
    monkeypatch.setattr(settings, "printing", "auto")


@pytest.fixture
def store(tmp_path):
    return Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "artifacts")


@pytest.fixture
def client(store):
    with TestClient(create_app(store=store), headers=ACT) as c:
        yield c


def _item_dir(directory: Path, item_id: str, source: dict | None = None) -> Path:
    item = directory / item_id
    item.mkdir(parents=True)
    (item / "manifest.json").write_text(json.dumps({"id": item_id}))
    if source is not None:
        (item / "source.json").write_text(json.dumps(source))
    return item


def _received(item_id: str, source: dict | None = None) -> Path:
    return _item_dir(imported_domain_dir("house"), item_id, source)


def _bundled(item_id: str) -> Path:
    return _item_dir(settings.domain_catalog_dir("house"), item_id)


def _version(store, files: dict[str, list[bytes]], *, item_id: str | None = None) -> int:
    """A version holding ``files`` by kind, under a catalog item or none."""

    async def go():
        project = await store.create_project(item_id or "mine", catalog_item_id=item_id)
        version = await store.add_version(
            project.id, "s1", "result = 1\n", ok=True, volume=5.0, bbox=(1.0, 2.0, 3.0)
        )
        directory = Path(store.version_artifact_dir(version.id))
        for kind, pieces in files.items():
            for part, data in enumerate(pieces):
                path = directory / f"{kind}_p{part}"
                path.write_bytes(data)
                await store.add_artifact(version.id, kind, str(path))
        return version.id

    return asyncio.run(go())


VIEWED = {"glb": [glb()], "assembly_glb": [glb()], "thumbnail": [png()]}


@pytest.fixture
def preview(store):
    _received("old-kit")
    return _version(store, {**VIEWED, "stl": [b"\x00" * 84]}, item_id="old-kit")


# --- which items are previews -------------------------------------------------


def test_a_received_item_with_no_rebuild_record_is_a_preview():
    _received("old-kit", {"dataset": "imported from a file"})

    assert preview_items(["old-kit"]) == {"old-kit"}


def test_a_received_item_the_import_rebuilt_is_not_a_preview():
    _received("new-kit", REBUILT)

    assert preview_items(["new-kit"]) == set()


@pytest.mark.parametrize(
    "rebuilt",
    [{}, {"steps": "all of them"}, ["steps"]],
    ids=["no-steps", "steps-not-a-list", "list"],
)
def test_a_received_rebuild_record_not_shaped_as_an_import_writes_it_is_a_preview(rebuilt):
    _received("kit", {"rebuilt": rebuilt})

    assert preview_items(["kit"]) == {"kit"}


def test_a_bundled_item_is_not_a_preview():
    _bundled("sample")

    assert preview_items(["sample"]) == set()


def test_a_received_item_whose_provenance_cannot_be_read_is_a_preview():
    (_received("kit") / "source.json").write_text("{not json")

    assert preview_items(["kit"]) == {"kit"}


def test_an_item_neither_root_holds_is_a_preview():
    _bundled("sample")

    assert preview_items(["gone"]) == {"gone"}


def test_a_received_copy_wins_over_a_bundled_one_of_the_same_id():
    _bundled("kit")
    _received("kit")

    assert preview_items(["kit"]) == {"kit"}


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a file whatever its mode")
def test_an_unreadable_received_copy_of_a_bundled_id_is_a_preview():
    """It may be the copy that was loaded, and nothing can say it was rebuilt."""
    _bundled("kit")
    manifest = _received("kit") / "manifest.json"
    manifest.chmod(0)
    try:
        assert preview_items(["kit"]) == {"kit"}
        assert preview_items(["other"]) == {"other"}  # under neither root
    finally:
        manifest.chmod(0o644)


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a file whatever its mode")
def test_an_unreadable_received_item_elsewhere_leaves_a_bundled_one_alone():
    _bundled("sample")
    manifest = _received("unrelated") / "manifest.json"
    manifest.chmod(0)
    try:
        assert preview_items(["sample"]) == set()
    finally:
        manifest.chmod(0o644)


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a file whatever its mode")
def test_an_unreadable_received_domain_leaves_no_bundled_item_vouched_for():
    """A domain that could not be walked could hold a received copy of any id."""
    _bundled("sample")
    _received("unrelated")
    domain = imported_domain_dir("house")
    domain.chmod(0)
    try:
        assert preview_items(["sample"]) == {"sample"}
    finally:
        domain.chmod(0o755)


def test_a_received_directory_claiming_no_id_where_a_bundled_id_would_land_is_a_preview():
    _bundled("kit")
    (_received("kit") / "manifest.json").write_text("{not json")

    assert preview_items(["kit"]) == {"kit"}


# --- served only from its own route -------------------------------------------


@pytest.mark.parametrize(
    ("kind", "media"),
    [
        ("glb", "model/gltf-binary"),
        ("assembly_glb", "model/gltf-binary"),
        ("thumbnail", "image/png"),
    ],
)
def test_a_preview_is_served_from_its_own_route_as_the_engine_types_it(
    client, preview, kind, media
):
    answer = client.get(f"/versions/{preview}/preview/{kind}")

    assert answer.status_code == 200
    assert answer.headers["content-type"] == media
    assert answer.headers["x-content-type-options"] == "nosniff"
    assert answer.content == VIEWED[kind][0]


def test_a_preview_part_is_served_by_its_number(client, store):
    _received("old-kit")
    vid = _version(store, {"glb": [glb(), glb(gltf(nodes=[{"mesh": 0}, {}]))]}, item_id="old-kit")

    answer = client.get(f"/versions/{vid}/preview/glb/1")

    assert answer.status_code == 200
    assert b'{"mesh": 0}, {}' in answer.content


def test_a_preview_in_pieces_is_not_served_whole(client, store):
    _received("old-kit")
    vid = _version(store, {"glb": [glb(), glb()]}, item_id="old-kit")

    answer = client.get(f"/versions/{vid}/preview/glb")

    assert answer.status_code == 409
    assert "in 2 pieces" in answer.json()["detail"]


def test_a_preview_motion_for_its_own_parts_is_served(client, store):
    _received("old-kit")
    vid = _version(store, {"glb": [glb(), glb()], "assembly": [motion(2)]}, item_id="old-kit")

    answer = client.get(f"/versions/{vid}/preview/assembly")

    assert answer.status_code == 200
    assert answer.json()["order"] == [0, 1]


@pytest.mark.parametrize(
    "path",
    [
        "step",
        "stl",
        "obj",
        "glb",
        "thumbnail",
        "assembly",
        "assembly_glb",
        "assembly_step",
        "glb/0",
        "stl/0",
    ],
)
def test_the_artifact_routes_refuse_a_preview(client, preview, path):
    answer = client.get(f"/versions/{preview}/artifacts/{path}")

    assert answer.status_code == 409
    assert "unverified preview" in answer.json()["detail"]
    assert f"/versions/{preview}/preview" in answer.json()["detail"]


@pytest.mark.parametrize("item", ["bundled", "rebuilt", "mine"])
def test_the_preview_route_serves_nothing_that_is_not_a_preview(client, store, item):
    if item == "bundled":
        _bundled("sample")
    elif item == "rebuilt":
        _received("sample", REBUILT)
    vid = _version(store, VIEWED, item_id=None if item == "mine" else "sample")

    assert client.get(f"/versions/{vid}/preview/glb").status_code == 404
    assert client.get(f"/versions/{vid}/artifacts/glb").status_code == 200


def test_the_preview_route_answers_404_for_a_version_nobody_has(client):
    assert client.get("/versions/999/preview/glb").status_code == 404


# --- caps and format ----------------------------------------------------------


@pytest.mark.parametrize(
    ("kind", "data"),
    [
        ("glb", glb(gltf(extensionsRequired=["KHR_draco_mesh_compression"]))),
        ("assembly_glb", b"not a glb at all"),
        ("thumbnail", png(preview_files.PNG_MOST_SIDE + 1, 1)),
    ],
)
def test_a_preview_file_of_a_bad_format_is_refused(client, store, kind, data):
    _received("old-kit")
    vid = _version(store, {kind: [data]}, item_id="old-kit")

    answer = client.get(f"/versions/{vid}/preview/{kind}")

    assert answer.status_code == 409
    assert "is not served" in answer.json()["detail"]


def test_a_preview_motion_for_other_parts_is_refused(client, store):
    _received("old-kit")
    vid = _version(store, {"glb": [glb()], "assembly": [motion(3)]}, item_id="old-kit")

    assert client.get(f"/versions/{vid}/preview/assembly").status_code == 409


def test_a_preview_motion_past_what_a_motion_may_be_is_refused_before_it_is_read(
    client, store, monkeypatch
):
    """Held to a motion's own bound, not a model file's, so no more is read than one may be."""
    _received("old-kit")
    oversized = motion(2) + b" " * (1024 * 1024)
    vid = _version(store, {"glb": [glb(), glb()], "assembly": [oversized]}, item_id="old-kit")
    decoded = []
    monkeypatch.setattr(previews_routes, "read_motion", lambda raw, parts: decoded.append(raw))

    answer = client.get(f"/versions/{vid}/preview/assembly")

    assert answer.status_code == 409
    assert decoded == []


def test_a_preview_file_past_its_cap_is_refused(client, preview, monkeypatch):
    monkeypatch.setattr(preview_files, "PREVIEW_FILE_MOST_BYTES", len(glb()) - 1)

    answer = client.get(f"/versions/{preview}/preview/glb")

    assert answer.status_code == 409
    assert "more than the" in answer.json()["detail"]


def test_a_preview_whose_files_together_are_past_the_version_cap_is_refused(
    client, preview, monkeypatch
):
    """The thumbnail alone is small; it is what the version holds that is counted."""
    held = 2 * len(glb()) + len(png())
    monkeypatch.setattr(preview_files, "PREVIEW_VERSION_MOST_BYTES", held - 1)

    answer = client.get(f"/versions/{preview}/preview/thumbnail")

    assert answer.status_code == 409
    assert "together" in answer.json()["detail"]


# --- never printed, copied or measured ----------------------------------------


@pytest.mark.parametrize("call", ["slice", "gcode", "send"])
def test_a_preview_is_never_printed(client, preview, call):
    user_settings.save({"printer_address": "10.0.0.9"})
    if call == "gcode":
        answer = client.get(f"/printing/versions/{preview}/gcode")
    else:
        answer = client.post(f"/printing/versions/{preview}/{call}")

    assert answer.status_code == 409
    assert "cannot be printed" in answer.json()["detail"]


def test_a_preview_is_not_copied(client, store, preview):
    project_id = asyncio.run(store.get_version(preview)).project_id

    answer = client.post(f"/projects/{project_id}/clone", json={})

    assert answer.status_code == 409
    assert "cannot be copied" in answer.json()["detail"]
    assert len(asyncio.run(store.list_projects())) == 1


def test_a_preview_is_not_branched(client, store, preview):
    project_id = asyncio.run(store.get_version(preview)).project_id

    answer = client.post(f"/projects/{project_id}/branch", json={"version_id": preview})

    assert answer.status_code == 409
    assert len(asyncio.run(store.list_projects())) == 1


def test_a_preview_version_carries_no_measured_size(client, store, preview):
    project_id = asyncio.run(store.get_version(preview)).project_id

    one = client.get(f"/versions/{preview}").json()
    (listed,) = client.get(f"/projects/{project_id}/versions").json()

    for body in (one, listed):
        assert body["unverified"] is True
        assert (body["volume"], body["bbox"]) == (None, None)


def test_a_rebuilt_item_s_version_keeps_its_size(client, store):
    _received("new-kit", REBUILT)
    vid = _version(store, VIEWED, item_id="new-kit")

    body = client.get(f"/versions/{vid}").json()

    assert body["unverified"] is False
    assert (body["volume"], body["bbox"]) == (5.0, [1.0, 2.0, 3.0])
