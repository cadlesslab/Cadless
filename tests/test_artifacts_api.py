"""Artifact serving tests."""

import asyncio
import json
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app import create_app
from cadless.store import Store


@pytest.fixture
def store(tmp_path):
    return Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "artifacts")


@pytest.fixture
def client(store):
    with TestClient(create_app(store=store)) as c:
        yield c


def _seed_with_artifacts(store):
    async def go():
        p = await store.create_project("P")
        v = await store.add_version(p.id, "x", "result=1", ok=True)
        d = Path(store.version_artifact_dir(v.id))
        (d / "model.step").write_text("ISO-10303-21;")
        (d / "model.glb").write_bytes(b"glTF\x02\x00\x00\x00")
        (d / "model.stl").write_bytes(b"\x00" * 84)  # minimal binary STL stub
        (d / "model.obj").write_text("v 0 0 0\nf 1 1 1\n")
        for kind in ("step", "glb", "stl", "obj"):
            await store.add_artifact(v.id, kind, str(d / f"model.{kind}"))
        return v.id

    return asyncio.run(go())


def test_step_download(client, store):
    vid = _seed_with_artifacts(store)
    r = client.get(f"/versions/{vid}/artifacts/step")
    assert r.status_code == 200
    assert r.headers["content-type"] == "application/step"
    assert "attachment" in r.headers["content-disposition"]
    assert r.content == b"ISO-10303-21;"


def test_glb_fetch_inline(client, store):
    vid = _seed_with_artifacts(store)
    r = client.get(f"/versions/{vid}/artifacts/glb")
    assert r.status_code == 200
    assert r.headers["content-type"] == "model/gltf-binary"
    assert r.content.startswith(b"glTF")


def test_stl_download(client, store):
    vid = _seed_with_artifacts(store)
    r = client.get(f"/versions/{vid}/artifacts/stl")
    assert r.status_code == 200
    assert r.headers["content-type"] == "model/stl"
    assert "attachment" in r.headers["content-disposition"]
    assert f"model_{vid}.stl" in r.headers["content-disposition"]


def test_obj_download(client, store):
    vid = _seed_with_artifacts(store)
    r = client.get(f"/versions/{vid}/artifacts/obj")
    assert r.status_code == 200
    assert r.headers["content-type"] == "model/obj"
    assert "attachment" in r.headers["content-disposition"]
    assert r.text.startswith("v ")


def test_missing_artifact_404(client, store):
    async def seed():
        p = await store.create_project("P")
        v = await store.add_version(p.id, "x", "result=1", ok=True)
        return v.id

    vid = asyncio.run(seed())
    assert client.get(f"/versions/{vid}/artifacts/step").status_code == 404
    assert client.get("/versions/999/artifacts/glb").status_code == 404


def test_thumbnail_fetch_inline(client, store):
    async def seed():
        p = await store.create_project("P")
        v = await store.add_version(p.id, "x", "result=1", ok=True)
        d = Path(store.version_artifact_dir(v.id))
        (d / "thumbnail.png").write_bytes(b"\x89PNG\r\n\x1a\nfake")
        await store.add_artifact(v.id, "thumbnail", str(d / "thumbnail.png"))
        return v.id

    vid = asyncio.run(seed())
    r = client.get(f"/versions/{vid}/artifacts/thumbnail")
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/png"
    assert "attachment" not in r.headers.get("content-disposition", "")
    assert r.content.startswith(b"\x89PNG")


def test_thumbnail_missing_404(client, store):
    async def seed():
        p = await store.create_project("P")
        v = await store.add_version(p.id, "x", "result=1", ok=True)
        return v.id

    vid = asyncio.run(seed())
    assert client.get(f"/versions/{vid}/artifacts/thumbnail").status_code == 404


def _seed_with_unserveable_kind(store):
    """A stored artifact whose kind the serving layer has no media type for."""

    async def go():
        p = await store.create_project("P")
        v = await store.add_version(p.id, "x", "result=1", ok=True)
        d = Path(store.version_artifact_dir(v.id))
        (d / "sidecar.dat").write_bytes(b"whatever")
        await store.add_artifact(v.id, "sidecar", str(d / "sidecar.dat"))
        return v.id

    return asyncio.run(go())


def _seed_with_stl_parts(store, count):
    async def go():
        p = await store.create_project("P")
        v = await store.add_version(p.id, "x", "result=1", ok=True)
        d = Path(store.version_artifact_dir(v.id))
        for n in range(count):
            f = d / f"model_p{n}.stl"
            f.write_bytes(bytes([n]) * 84)
            await store.add_artifact(v.id, "stl", str(f))
        return v.id

    return asyncio.run(go())


def test_each_part_is_downloadable_by_its_number(client, store):
    """Every part is reachable, and they do not arrive under one filename.

    A browser saving three downloads that all claim to be the same file
    overwrites two of them, so the filename is part of what makes the parts
    reachable rather than a cosmetic detail.
    """
    vid = _seed_with_stl_parts(store, 3)
    seen = set()
    for n in range(3):
        r = client.get(f"/versions/{vid}/artifacts/stl/{n}")
        assert r.status_code == 200
        assert r.headers["content-type"] == "model/stl"
        assert r.content == bytes([n]) * 84
        seen.add(r.headers["content-disposition"])
    assert len(seen) == 3


def test_the_unnumbered_route_refuses_a_model_in_several_pieces(client, store):
    """Never the first piece under the whole model's name.

    Served, it would be a fragment downloaded as the model, with nothing to say
    it is one. Refused, the answer says how many pieces there are and where each
    one is.
    """
    vid = _seed_with_stl_parts(store, 3)
    r = client.get(f"/versions/{vid}/artifacts/stl")
    assert r.status_code == 409
    assert r.json()["detail"] == (
        "This model is in 3 pieces, so no one stl file holds it. Download each "
        f"piece by its number: /versions/{vid}/artifacts/stl/0, 1 and 2."
    )


def _seed_stl_files(store, *, stl=1, names=None, glb_parts=0):
    """``stl`` stl files, under the part names and the number of glb files given."""

    async def go():
        p = await store.create_project("P")
        parts = [{"index": n, "name": name, "path": []} for n, name in enumerate(names or ())]
        v = await store.add_version(p.id, "x", "result=1", ok=True, parts=parts or None)
        d = Path(store.version_artifact_dir(v.id))
        stems = ["model"] if stl == 1 else [f"model_p{n}" for n in range(stl)]
        for stem in stems:
            (d / f"{stem}.stl").write_bytes(b"\x00" * 84)
            await store.add_artifact(v.id, "stl", str(d / f"{stem}.stl"))
        for n in range(glb_parts):
            f = d / f"model_p{n}.glb"
            f.write_bytes(b"glTF")
            await store.add_artifact(v.id, "glb", str(f))
        return v.id

    return asyncio.run(go())


def test_one_file_of_a_model_its_record_names_in_parts_is_not_served_as_the_model(client, store):
    """The file count alone cannot see a part that has no file of this kind: the
    names its build gave its parts can."""
    vid = _seed_stl_files(store, names=["base", "lid"])

    r = client.get(f"/versions/{vid}/artifacts/stl")

    assert r.status_code == 409
    assert r.json()["detail"] == (
        "This model is in 2 parts, but stl files are kept for only 1 of them, so no "
        "one stl file holds it and none is served."
    )


def test_one_file_of_a_model_another_kind_holds_in_parts_is_not_served_as_the_model(client, store):
    vid = _seed_stl_files(store, glb_parts=3)

    r = client.get(f"/versions/{vid}/artifacts/stl")

    assert r.status_code == 409
    assert r.json()["detail"].startswith("This model is in 3 parts, but stl files are kept")


def test_several_files_of_a_model_held_in_more_parts_than_that_are_not_named_as_its_pieces(
    client, store
):
    """Named as the model's pieces, two files of a model in three parts would
    send the person away with two thirds of it."""
    vid = _seed_stl_files(store, stl=2, names=["base", "lid", "hinge"])

    r = client.get(f"/versions/{vid}/artifacts/stl")

    assert r.status_code == 409
    assert r.json()["detail"] == (
        "This model is in 3 parts, but stl files are kept for only 2 of them, so no "
        "one stl file holds it and none is served."
    )


def test_a_version_counts_the_parts_its_build_named_where_its_files_fall_short(client, store):
    vid = _seed_stl_files(store, stl=2, names=["base", "lid", "hinge"])

    assert client.get(f"/versions/{vid}").json()["parts_held"] == 3


def test_a_version_counts_the_parts_of_the_kind_with_the_most_files(client, store):
    vid = _seed_stl_files(store, glb_parts=3)

    assert client.get(f"/versions/{vid}").json()["parts_held"] == 3


def test_a_model_its_record_names_in_parts_with_no_file_of_a_kind_has_none_to_serve(client, store):
    vid = _seed_stl_files(store, stl=0, names=["base", "lid"])

    r = client.get(f"/versions/{vid}/artifacts/stl")

    assert r.status_code == 404


def test_a_model_of_one_named_part_downloads_as_before(client, store):
    vid = _seed_stl_files(store, names=["bracket"])

    r = client.get(f"/versions/{vid}/artifacts/stl")

    assert r.status_code == 200
    assert r.content == b"\x00" * 84


def test_a_kind_with_no_media_type_is_refused_rather_than_served(client, store):
    """A kind is user input on this route, unlike the fixed ones beside it.

    The row has to exist for this to mean anything: with no row, the not-found
    branch answers first and the media-type lookup is never reached, so the test
    would pass with or without the check it claims to guard. Nothing constrains
    a stored kind to one the browser is told how to render, so this is the case
    that turns a lookup into a server error.
    """
    vid = _seed_with_unserveable_kind(store)
    assert client.get(f"/versions/{vid}/artifacts/sidecar/0").status_code == 404


def test_a_part_beyond_the_last_is_not_found(client, store):
    vid = _seed_with_stl_parts(store, 2)
    assert client.get(f"/versions/{vid}/artifacts/stl/7").status_code == 404


def test_a_part_number_that_cannot_be_one_is_a_bad_request(client, store):
    """A number outside the ordinal's range is a malformed address, not a miss.

    The value is bound as a SQLite integer, and one too large to fit raises out
    of the driver instead of answering — which reaches the caller as a server
    error, saying the tool is broken rather than that the address is.
    """
    vid = _seed_with_stl_parts(store, 2)
    huge = "9" * 24
    assert client.get(f"/versions/{vid}/artifacts/stl/{huge}").status_code == 422
    assert client.get(f"/versions/{vid}/artifacts/stl/-1").status_code == 422


def _seed_with_guide_frames(store, count):
    async def go():
        p = await store.create_project("P")
        v = await store.add_version(p.id, "x", "result=1", ok=True)
        d = Path(store.version_artifact_dir(v.id))
        for n in range(count):
            f = d / f"guide_f{n}.png"
            f.write_bytes(b"\x89PNG\r\n\x1a\n" + bytes([n]))
            await store.add_artifact(v.id, "guide", str(f))
        return v.id

    return asyncio.run(go())


def test_guide_frame_served_inline_as_png(client, store):
    """A guide frame is a picture, so it is displayed rather than downloaded --
    the same way a thumbnail is (``_INLINE``), and it reaches the browser only
    through the generic ``/{kind}/{part}`` route, since there is no fixed
    ``/guide`` route the way there is a ``/thumbnail`` one."""
    vid = _seed_with_guide_frames(store, 2)
    r = client.get(f"/versions/{vid}/artifacts/guide/1")
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/png"
    assert "attachment" not in r.headers.get("content-disposition", "")
    assert r.content == b"\x89PNG\r\n\x1a\n" + bytes([1])


def _seed_with_motion(store, body: bytes | None):
    async def go():
        p = await store.create_project("P")
        v = await store.add_version(p.id, "x", "result=1", ok=True)
        if body is not None:
            f = Path(store.version_artifact_dir(v.id)) / "assembly.json"
            f.write_bytes(body)
            await store.add_artifact(v.id, "assembly", str(f))
        return v.id

    return asyncio.run(go())


def test_the_assembly_motion_is_served_inline_as_json(client, store):
    """The viewport reads it as data, so it is handed over in place as JSON
    rather than offered as a file to save, and on a fixed address of its own
    like the thumbnail's: there is one per version, not one per part."""
    body = b'{"order": [1, 0], "releases": [[0.0, 0.0, 1.0], []], "explode_fraction": 0.35}'
    vid = _seed_with_motion(store, body)
    r = client.get(f"/versions/{vid}/artifacts/assembly")
    assert r.status_code == 200
    assert r.headers["content-type"] == "application/json"
    assert "attachment" not in r.headers.get("content-disposition", "")
    assert r.content == body


def test_a_version_with_no_assembly_motion_is_not_found(client, store):
    # Most versions have none -- one part, or no assembly asked for -- and the
    # viewport takes a miss to mean there is nothing to play, not that the
    # server failed.
    vid = _seed_with_motion(store, None)
    r = client.get(f"/versions/{vid}/artifacts/assembly")
    assert r.status_code == 404
    # The route's own answer, which an address nothing serves would not give.
    assert r.json()["detail"] == "assembly artifact not found"


def test_the_wire_says_which_part_each_artifact_is(client, store):
    """Without this a client can see three files and name none of them."""
    vid = _seed_with_stl_parts(store, 3)
    r = client.get(f"/versions/{vid}")
    assert r.status_code == 200
    artifacts = r.json()["artifacts"]
    assert sorted(a["part"] for a in artifacts if a["kind"] == "stl") == [0, 1, 2]


def _seed_with_whole_assembly(store, parts=None):
    async def go():
        p = await store.create_project("P")
        v = await store.add_version(p.id, "x", "result=1", ok=True, parts=parts)
        d = Path(store.version_artifact_dir(v.id))
        for n in range(2):
            f = d / f"model_p{n}.stl"
            f.write_bytes(bytes([n]) * 84)
            await store.add_artifact(v.id, "stl", str(f))
        (d / "assembly.glb").write_bytes(b"glTF-whole")
        (d / "assembly.step").write_text("ISO-10303-21; whole")
        await store.add_artifact(v.id, "assembly_glb", str(d / "assembly.glb"))
        await store.add_artifact(v.id, "assembly_step", str(d / "assembly.step"))
        return v.id

    return asyncio.run(go())


def test_the_whole_assembly_glb_is_served_inline_on_its_own_address(client, store):
    vid = _seed_with_whole_assembly(store)

    r = client.get(f"/versions/{vid}/artifacts/assembly_glb")

    assert r.status_code == 200
    assert r.headers["content-type"] == "model/gltf-binary"
    assert "attachment" not in r.headers.get("content-disposition", "")
    assert r.content == b"glTF-whole"


def test_the_whole_assembly_step_is_offered_as_a_named_download(client, store):
    vid = _seed_with_whole_assembly(store)

    r = client.get(f"/versions/{vid}/artifacts/assembly_step")

    assert r.status_code == 200
    assert r.headers["content-type"] == "application/step"
    assert f"model_{vid}_assembly.step" in r.headers["content-disposition"]
    assert r.text == "ISO-10303-21; whole"


def test_a_version_with_no_whole_assembly_answers_not_found(client, store):
    vid = _seed_with_stl_parts(store, 1)

    r = client.get(f"/versions/{vid}/artifacts/assembly_glb")

    assert r.status_code == 404
    assert r.json() == {"detail": "assembly_glb artifact not found"}


def test_a_version_returns_the_names_its_build_gave_its_parts(client, store):
    parts = [
        {"index": 0, "name": "chassis", "path": ["car"], "color": None},
        {"index": 1, "name": "wheel", "path": ["car"], "color": [1.0, 0.0, 0.0, 1.0]},
    ]
    vid = _seed_with_whole_assembly(store, parts=parts)

    assert client.get(f"/versions/{vid}").json()["parts"] == parts


_MOVED = [1.0, 0.0, 0.0, 4.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]


def _seed_kept_in_solids(store):
    """Two parts placing one solid, its glb and STEP kept once beside their files."""
    parts = [
        {"index": n, "name": "wheel", "path": [], "color": None, "solid": 0, "location": _MOVED}
        for n in range(2)
    ]
    vid = _seed_with_whole_assembly(store, parts=parts)

    async def go():
        d = Path(store.version_artifact_dir(vid))
        (d / "solid_0.glb").write_bytes(b"glTF-solid")
        (d / "solid_0.step").write_text("ISO-10303-21; solid")
        await store.add_artifact(vid, "solid_glb", str(d / "solid_0.glb"))
        await store.add_artifact(vid, "solid_step", str(d / "solid_0.step"))

    asyncio.run(go())
    return vid, parts


def test_a_version_kept_in_solids_says_which_solid_each_part_places_and_where(client, store):
    vid, parts = _seed_kept_in_solids(store)

    assert client.get(f"/versions/{vid}").json()["parts"] == parts


def test_a_kept_solid_s_files_are_served_by_its_number_in_their_own_format(client, store):
    vid, _ = _seed_kept_in_solids(store)

    mesh = client.get(f"/versions/{vid}/artifacts/solid_glb/0")
    step = client.get(f"/versions/{vid}/artifacts/solid_step/0")

    assert (mesh.status_code, mesh.headers["content-type"]) == (200, "model/gltf-binary")
    assert "attachment" not in mesh.headers.get("content-disposition", "")
    assert mesh.content == b"glTF-solid"
    assert step.status_code == 200
    assert f"model_{vid}_solid0.step" in step.headers["content-disposition"]


def test_a_version_stored_before_parts_had_names_names_them_by_number(client, store):
    vid = _seed_with_stl_parts(store, 3)

    assert client.get(f"/versions/{vid}").json()["parts"] == [
        {"index": n, "name": f"part{n}", "path": [], "color": None} for n in range(3)
    ]


def test_the_whole_assembly_files_are_not_served_by_part_number(client, store):
    vid = _seed_with_whole_assembly(store)

    r = client.get(f"/versions/{vid}/artifacts/assembly_step/0")

    assert r.status_code == 404
    assert r.json() == {"detail": "assembly_step has no numbered parts"}


def test_a_stored_list_that_does_not_number_the_files_gives_way_to_numbers(client, store):
    parts = [{"index": n, "name": f"named{n}", "path": [], "color": None} for n in range(3)]
    vid = _seed_with_whole_assembly(store, parts=parts)

    assert [p["name"] for p in client.get(f"/versions/{vid}").json()["parts"]] == [
        "part0",
        "part1",
    ]


def test_a_version_with_no_files_names_no_parts(client, store):
    async def go():
        p = await store.create_project("P")
        v = await store.add_version(
            p.id,
            "x",
            "result=1",
            ok=True,
            parts=[{"index": 0, "name": "a", "path": [], "color": None}],
        )
        return v.id

    vid = asyncio.run(go())

    assert client.get(f"/versions/{vid}").json()["parts"] == []


def test_a_project_s_versions_stay_readable_whatever_a_worker_reported(client, store):
    async def go():
        p = await store.create_project("P")
        v = await store.add_version(
            p.id, "x", "result=1", ok=True, parts=[{"index": 0, "name": 7, "path": []}]
        )
        f = Path(store.version_artifact_dir(v.id)) / "model.stl"
        f.write_bytes(b"\x00" * 84)
        await store.add_artifact(v.id, "stl", str(f))
        return p.id

    pid = asyncio.run(go())

    assert client.get(f"/projects/{pid}/versions").status_code == 200


def test_a_row_another_build_wrote_is_read_as_numbered_parts(client, store, tmp_path):
    """A row written past this build's checks -- by another engine build, or by
    hand -- is checked again where it is read."""
    vid = _seed_with_stl_parts(store, 1)
    with sqlite3.connect(tmp_path / "db.sqlite") as db:
        db.execute(
            "UPDATE script_versions SET parts_json=? WHERE id=?",
            (json.dumps([{"index": 0, "name": 7, "path": []}]), vid),
        )
    pid = client.get(f"/versions/{vid}").json()["project_id"]

    r = client.get(f"/projects/{pid}/versions")

    assert r.status_code == 200
    assert r.json()[0]["parts"] == [{"index": 0, "name": "part0", "path": [], "color": None}]


# --- a version kept in solids keeps no part file: its whole is written on request ---


def _triangle_glb() -> bytes:
    """A GLB of one triangle, one by two millimetres, at its own origin."""
    import json
    import struct

    binary = struct.pack("<9f", 0, 0, 0, 0.001, 0, 0, 0, 0.002, 0)
    document = {
        "asset": {"version": "2.0"},
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "mode": 4}]}],
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"}],
        "bufferViews": [{"buffer": 0, "byteLength": len(binary)}],
        "buffers": [{"byteLength": len(binary)}],
    }
    text = json.dumps(document).encode()
    text += b" " * (-len(text) % 4)
    body = (
        struct.pack("<I4s", len(text), b"JSON") + text + struct.pack("<I4s", 36, b"BIN\0") + binary
    )
    return struct.pack("<4sII", b"glTF", 2, 12 + len(body)) + body


def _seed_kept_only(store, *, mesh: bool = True):
    """Two parts placing one solid four millimetres apart, and nothing of either part's own."""
    at = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    parts = [
        {"index": 0, "name": "a", "path": [], "color": None, "solid": 0, "location": at},
        {"index": 1, "name": "b", "path": [], "color": None, "solid": 0, "location": _MOVED},
    ]

    async def go():
        p = await store.create_project("P")
        v = await store.add_version(p.id, "x", "result=1", ok=True, parts=parts)
        d = Path(store.version_artifact_dir(v.id))
        (d / "solid_0.glb").write_bytes(_triangle_glb())
        (d / "solid_0.step").write_text("ISO-10303-21; solid")
        (d / "assembly.glb").write_bytes(b"glTF-whole")
        (d / "assembly.step").write_text("ISO-10303-21; whole")
        for kind, name in (
            ("solid_glb", "solid_0.glb"),
            ("solid_step", "solid_0.step"),
            ("assembly_glb", "assembly.glb"),
            ("assembly_step", "assembly.step"),
        ):
            await store.add_artifact(v.id, kind, str(d / name))
        if not mesh:
            (d / "solid_0.glb").unlink()
        return v.id

    return asyncio.run(go())


def test_the_whole_of_a_version_kept_in_solids_is_written_as_an_stl_on_request(
    client, store, monkeypatch
):
    import struct
    import tempfile

    made: list[str] = []
    real = tempfile.mkdtemp
    monkeypatch.setattr(tempfile, "mkdtemp", lambda **kw: made.append(real(**kw)) or made[-1])
    vid = _seed_kept_only(store)

    r = client.get(f"/versions/{vid}/artifacts/stl")

    assert r.status_code == 200 and r.headers["content-type"] == "model/stl"
    assert f"model_{vid}.stl" in r.headers["content-disposition"]
    (count,) = struct.unpack_from("<I", r.content, 80)
    assert count == 2
    corners = [struct.unpack_from("<9f", r.content, 84 + 50 * n + 12) for n in range(2)]
    assert sorted(round(c[3], 3) for c in corners) == [1.0, 5.0]
    assert made and not any(Path(d).exists() for d in made)


def test_the_whole_of_a_version_kept_in_solids_is_a_3mf_of_each_part(client, store):
    import io
    import zipfile

    vid = _seed_kept_only(store)

    r = client.get(f"/versions/{vid}/artifacts/3mf")

    assert r.status_code == 200 and r.headers["content-type"] == "model/3mf"
    model = zipfile.ZipFile(io.BytesIO(r.content)).read("3D/3dmodel.model").decode()
    assert model.count("<object ") == 2


@pytest.mark.parametrize(
    ("kind", "body"), [("step", b"ISO-10303-21; whole"), ("glb", b"glTF-whole")]
)
def test_a_version_kept_in_solids_serves_its_whole_assembly_file_for_a_kind_it_has(
    client, store, kind, body
):
    vid = _seed_kept_only(store)

    r = client.get(f"/versions/{vid}/artifacts/{kind}")

    assert r.status_code == 200 and r.content == body


def test_a_version_kept_in_solids_with_its_mesh_gone_writes_nothing(client, store):
    vid = _seed_kept_only(store, mesh=False)

    assert client.get(f"/versions/{vid}/artifacts/stl").status_code == 404


def test_a_version_of_part_files_keeps_no_3mf_and_writes_none(client, store):
    vid = _seed_with_whole_assembly(store)

    assert client.get(f"/versions/{vid}/artifacts/3mf").status_code == 404


# --- a distinct part's file by its number in a version ----------------------------


def test_a_kept_solid_s_stl_is_at_its_own_origin_wherever_its_parts_place_it(client, store):
    import struct

    vid = _seed_kept_only(store)

    r = client.get(f"/versions/{vid}/solids/0/file/stl")

    assert r.status_code == 200 and r.headers["content-type"] == "model/stl"
    assert f"model_{vid}_solid0.stl" in r.headers["content-disposition"]
    (count,) = struct.unpack_from("<I", r.content, 80)
    corner = struct.unpack_from("<9f", r.content, 84 + 12)
    assert count == 1 and round(corner[3], 3) == 1.0  # not moved by four


def test_a_kept_solid_s_step_and_3mf_are_offered_by_its_number(client, store):
    vid = _seed_kept_only(store)

    step = client.get(f"/versions/{vid}/solids/0/file/step")
    three = client.get(f"/versions/{vid}/solids/0/file/3mf")

    assert step.status_code == 200 and step.content == b"ISO-10303-21; solid"
    assert three.status_code == 200 and three.headers["content-type"] == "model/3mf"


@pytest.mark.parametrize("path", ["1/file/stl", "0/file/obj", "0/file/glb"])
def test_a_solid_or_kind_a_version_does_not_keep_is_not_found(client, store, path):
    vid = _seed_kept_only(store)

    assert client.get(f"/versions/{vid}/solids/{path}").status_code == 404


# --- a derived file leaves nothing behind, however its request ends -----------------


@pytest.fixture
def derived_dirs(tmp_path, monkeypatch):
    """Where a derived file is written: a directory of this test's own, read after."""
    import tempfile

    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    return lambda: sorted(p.name for p in scratch.iterdir())


@pytest.mark.parametrize("ranged", ["bytes=999999999-", "bytes=x-y", "bytes=0-9"])
def test_a_derived_file_asked_for_by_range_is_served_whole_and_leaves_nothing(
    client, store, derived_dirs, ranged
):
    vid = _seed_kept_only(store)

    r = client.get(f"/versions/{vid}/artifacts/stl", headers={"Range": ranged})

    assert r.status_code == 200 and len(r.content) == 84 + 50 * 2
    assert derived_dirs() == []


def test_a_derived_file_whose_writing_fails_unforeseen_leaves_nothing(
    store, derived_dirs, monkeypatch
):
    from cadless import exporters

    def broken(*args, **kwargs):
        scratch = args[4]
        Path(scratch, "partial.stl").write_bytes(b"x" * 1000)
        raise RuntimeError("unforeseen")

    monkeypatch.setattr(exporters, "derive", broken)

    with TestClient(create_app(store=store), raise_server_exceptions=False) as c:
        vid = _seed_kept_only(store)
        assert c.get(f"/versions/{vid}/artifacts/stl").status_code == 500
    assert derived_dirs() == []


def test_a_derived_file_whose_request_is_cancelled_leaves_nothing(store, derived_dirs):
    import threading

    from backend.routers import artifacts

    started, release = threading.Event(), threading.Event()

    def slow(scratch):
        started.set()
        release.wait(10)
        Path(scratch, "late.stl").write_bytes(b"x")
        return str(Path(scratch, "late.stl"))

    async def go():
        task = asyncio.ensure_future(artifacts.derived_response(slow, "stl", "m.stl"))
        await asyncio.to_thread(started.wait, 10)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        release.set()
        # The thread still writing finishes, then clears what it wrote.
        for _ in range(200):
            if not derived_dirs():
                return
            await asyncio.sleep(0.05)

    asyncio.run(go())
    assert derived_dirs() == []


def test_no_more_than_two_derived_files_are_written_at_once(store):
    import threading

    from backend.routers import artifacts

    lock, running, most = threading.Lock(), [0], [0]

    def counted(scratch):
        with lock:
            running[0] += 1
            most[0] = max(most[0], running[0])
        threading.Event().wait(0.2)
        with lock:
            running[0] -= 1
        Path(scratch, "m.stl").write_bytes(b"x")
        return str(Path(scratch, "m.stl"))

    async def go():
        await asyncio.gather(
            *(artifacts.derived_response(counted, "stl", "m.stl") for _ in range(6))
        )

    asyncio.run(go())
    assert most[0] == 2


@pytest.mark.parametrize("vid", ["0", str(2**63), "99999999999999999999999"])
def test_a_version_id_out_of_range_is_refused_not_failed(client, vid):
    assert client.get(f"/versions/{vid}/artifacts/stl").status_code == 422
    assert client.get(f"/versions/{vid}/solids/0/file/stl").status_code == 422


# --- a version keeping both its solids and part files, as builds once did -----------


def _seed_kept_and_part_files(store):
    """``_seed_kept_only``'s two parts, with an STL and a STEP of each part as well."""
    vid = _seed_kept_only(store)

    async def go():
        d = Path(store.version_artifact_dir(vid))
        for n in range(2):
            for kind in ("stl", "step"):
                (d / f"model_p{n}.{kind}").write_bytes(b"part file")
                await store.add_artifact(vid, kind, str(d / f"model_p{n}.{kind}"))

    asyncio.run(go())
    return vid


@pytest.mark.parametrize(("kind", "whole"), [("stl", None), ("step", b"ISO-10303-21; whole")])
def test_the_whole_of_a_version_keeping_part_files_beside_its_solids_is_served(
    client, store, kind, whole
):
    vid = _seed_kept_and_part_files(store)

    r = client.get(f"/versions/{vid}/artifacts/{kind}")

    assert r.status_code == 200
    if whole is not None:
        assert r.content == whole
    else:
        assert len(r.content) == 84 + 50 * 2


@pytest.mark.parametrize(
    ("kind", "body"), [("step", b"ISO-10303-21; whole"), ("glb", b"glTF-whole")]
)
def test_a_whole_file_is_served_though_a_solid_s_mesh_is_gone(client, store, kind, body):
    vid = _seed_kept_only(store, mesh=False)

    r = client.get(f"/versions/{vid}/artifacts/{kind}")

    assert r.status_code == 200 and r.content == body


def test_a_derived_file_is_streamed_from_a_handle_once_its_directory_is_gone(
    store, derived_dirs, monkeypatch
):
    from starlette.responses import StreamingResponse

    from backend.routers import artifacts

    body = b"x" * (3 * artifacts.STREAM_CHUNK + 5)

    def write(scratch):
        Path(scratch, "m.stl").write_bytes(body)
        return str(Path(scratch, "m.stl"))

    async def go():
        response = await artifacts.derived_response(write, "stl", "m.stl")
        assert isinstance(response, StreamingResponse)
        assert response.headers["content-length"] == str(len(body))
        # Nothing left on disk before a byte is sent, and held a chunk at a time.
        assert derived_dirs() == []
        chunks = [chunk async for chunk in response.body_iterator]
        return chunks

    chunks = asyncio.run(go())

    assert b"".join(chunks) == body
    assert max(len(chunk) for chunk in chunks) <= artifacts.STREAM_CHUNK


def test_a_derived_file_waiting_past_its_turn_is_refused_busy(store, monkeypatch):
    from fastapi import HTTPException

    from backend.routers import artifacts

    monkeypatch.setattr(artifacts, "DERIVE_WAIT_SECS", 0.1)

    def write(scratch):
        Path(scratch, "m.stl").write_bytes(b"x")
        return str(Path(scratch, "m.stl"))

    async def go():
        places = artifacts._places()
        for _ in range(artifacts.MOST_DERIVING):
            await places.acquire()
        try:
            with pytest.raises(HTTPException) as busy:
                await artifacts.derived_response(write, "stl", "m.stl")
        finally:
            for _ in range(artifacts.MOST_DERIVING):
                places.release()
        return busy.value

    busy = asyncio.run(go())

    assert busy.status_code == 503 and busy.headers["Retry-After"]


# --- a version kept in its solids alone lists its parts ----------------------------------

_HOME = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]


def _kept_parts(count: int, solids: int) -> list[dict]:
    return [
        {
            "index": n,
            "name": f"piece {n % solids}",
            "path": ["kit"],
            "color": [0.5, 0.25, 0.125, 1.0] if n == 0 else None,
            "solid": n % solids,
            "location": [*_HOME[:3], float(n), *_HOME[4:]],
        }
        for n in range(count)
    ]


def _seed_kept_in_solids_alone(store, parts, *, files=True, **version):
    """A version recorded as its solids and its whole files, with no file of any part."""
    solids = sorted({part["solid"] for part in parts})

    async def go():
        p = await store.create_project("P")
        v = await store.add_version(p.id, "x", "result=1", ok=True, parts=parts, **version)
        d = Path(store.version_artifact_dir(v.id))
        for n in solids if files else ():
            (d / f"solid_{n}.glb").write_bytes(b"glTF-solid")
            (d / f"solid_{n}.step").write_text("ISO-10303-21; solid")
            await store.add_artifact(v.id, "solid_glb", str(d / f"solid_{n}.glb"))
            await store.add_artifact(v.id, "solid_step", str(d / f"solid_{n}.step"))
        if files:
            (d / "assembly.glb").write_bytes(b"glTF-whole")
            await store.add_artifact(v.id, "assembly_glb", str(d / "assembly.glb"))
        return p.id, v.id

    return asyncio.run(go())


def test_a_version_kept_in_its_solids_alone_lists_its_parts_apart_from_its_part_files(
    client, store
):
    """It keeps no file of any part, so ``parts``, which lists the files a part
    route serves, stays empty: a client fetching a file for each entry would
    be answered 404 for every one. Its parts are told beside it."""
    parts = _kept_parts(3, solids=2)
    _pid, vid = _seed_kept_in_solids_alone(store, parts)

    sent = client.get(f"/versions/{vid}").json()

    assert sent["parts"] == []
    assert sent["parts_held"] == 3
    assert (sent["kept_parts"], sent["kept_parts_total"]) == (parts, 3)
    for part in sent["kept_parts"]:
        assert client.get(f"/versions/{vid}/artifacts/glb/{part['index']}").status_code == 404
        assert client.get(f"/versions/{vid}/solids/{part['solid']}/file/step").status_code == 200


def test_a_version_that_is_not_kept_in_its_solids_alone_is_sent_as_it_always_was(client, store):
    one = _seed_with_artifacts(store)
    several = _seed_with_whole_assembly(
        store, parts=[{"index": n, "name": f"p{n}", "path": [], "color": None} for n in range(2)]
    )
    both, listed = _seed_kept_in_solids(store)

    assert "kept_parts" not in client.get(f"/versions/{one}").json()
    assert "kept_parts" not in client.get(f"/versions/{several}").json()
    # Its part files number its parts, so ``parts`` names them, placements and all.
    sent = client.get(f"/versions/{both}").json()
    assert sent["parts"] == listed and "kept_parts" not in sent


def test_a_version_whose_solids_are_not_all_kept_lists_no_kept_parts(client, store):
    """No files, no parts: a part placing a solid no file holds could not be drawn."""
    _pid, none = _seed_kept_in_solids_alone(store, _kept_parts(3, solids=2), files=False)
    _pid, short = _seed_kept_in_solids_alone(store, _kept_parts(3, solids=2))
    asyncio.run(_forget_artifact(store, short, "solid_glb", 1))

    for vid in (none, short):
        sent = client.get(f"/versions/{vid}").json()
        assert sent["parts"] == [] and "kept_parts" not in sent


async def _forget_artifact(store, version_id, kind, part):
    with sqlite3.connect(store.db_path) as db:
        db.execute(
            "DELETE FROM artifacts WHERE version_id = ? AND kind = ? AND part = ?",
            (version_id, kind, part),
        )


def test_an_unverified_version_kept_in_its_solids_lists_no_kept_parts(client, store):
    """Its solids are a package's own and are not served, and where its parts are
    placed is the package's claim as its size is."""
    _pid, vid = _seed_kept_in_solids_alone(store, _kept_parts(3, solids=2), unverified_copy=True)

    sent = client.get(f"/versions/{vid}").json()

    assert sent["unverified"] is True and "kept_parts" not in sent


def test_a_kit_of_517_parts_is_listed_by_its_version_and_not_by_its_project_s_list(client, store):
    """A project's list sends every version, and a kit's every edit is a version of
    517 parts: listed there, the parts would be sent once for each of them."""
    parts = _kept_parts(517, solids=270)
    pid, vid = _seed_kept_in_solids_alone(store, parts)

    one = client.get(f"/versions/{vid}")
    listed = client.get(f"/projects/{pid}/versions")

    assert one.json()["kept_parts"] == parts[:256]
    [entry] = listed.json()
    assert "kept_parts" not in entry and "kept_parts_total" not in entry
    assert (entry["parts"], entry["parts_held"]) == ([], 517)
    # What the list is spared: the parts are most of the version's own answer.
    assert len(one.content) - len(listed.content) > len(one.content) / 2


def test_one_answer_lists_so_many_kept_parts_and_the_rest_are_read_in_as_many_again(client, store):
    """A kit's parts have no bound on their number or their names, and a version's
    answer is made in one piece: it lists the first of them and says how many
    there are, and the rest are read a page at a time."""
    from backend import schemas

    parts = _kept_parts(517, solids=270)
    _pid, vid = _seed_kept_in_solids_alone(store, parts)

    sent = client.get(f"/versions/{vid}").json()
    pages = [client.get(f"/versions/{vid}/kept-parts", params={"start": n}) for n in (0, 256, 512)]

    assert schemas.MOST_KEPT_PARTS_LISTED == 256
    assert (len(sent["kept_parts"]), sent["kept_parts_total"]) == (256, 517)
    assert [page.status_code for page in pages] == [200, 200, 200]
    assert [(p.json()["total"], p.json()["start"], len(p.json()["parts"])) for p in pages] == [
        (517, 0, 256),
        (517, 256, 256),
        (517, 512, 5),
    ]
    assert sent["kept_parts"] == pages[0].json()["parts"]
    assert [part for page in pages for part in page.json()["parts"]] == parts
    past = client.get(f"/versions/{vid}/kept-parts", params={"start": 517}).json()
    assert (past["total"], past["parts"]) == (517, [])
    assert client.get(f"/versions/{vid}/kept-parts", params={"start": -1}).status_code == 422


def test_the_longest_answer_about_a_kit_s_parts_is_bounded_whatever_its_parts_number(client, store):
    """A version keeps a part list of up to 2,304 KiB: 900 parts with the longest
    names and the deepest paths a list keeps are 2 MB, which one answer listed
    whole. Whatever a kit holds, one answer carries the same few hundred."""
    long = "n" * 128
    parts = [
        {**part, "name": long, "path": [long] * 16, "color": [0.5, 0.5, 0.5, 1.0]}
        for part in _kept_parts(900, solids=270)
    ]
    assert len(json.dumps(parts)) > 2 * 1024 * 1024
    _pid, vid = _seed_kept_in_solids_alone(store, parts)

    one = client.get(f"/versions/{vid}")
    page = client.get(f"/versions/{vid}/kept-parts", params={"start": 768})

    assert one.json()["kept_parts_total"] == 900 and len(one.json()["kept_parts"]) == 256
    assert len(page.json()["parts"]) == 132
    assert len(one.content) < 1024 * 1024 and len(page.content) < 1024 * 1024


def test_the_kept_parts_route_lists_none_for_a_version_that_lists_none(client, store):
    """Asked of a version its own answer lists no kept parts for -- one with its
    part files, an unverified one -- it sends none, not what that answer withheld."""
    _pid, unverified = _seed_kept_in_solids_alone(
        store, _kept_parts(3, solids=2), unverified_copy=True
    )

    sent = client.get(f"/versions/{unverified}/kept-parts")

    assert sent.status_code == 200 and sent.json() == {"total": 0, "start": 0, "parts": []}
    assert client.get("/versions/999999/kept-parts").status_code == 404


def test_a_race_s_candidates_are_listed_without_their_kept_parts(client, store):
    """A list of versions as a project's is: each candidate's parts are its own
    route's to send."""
    parts = _kept_parts(3, solids=2)
    _pid, winner = _seed_kept_in_solids_alone(store, parts)
    _pid, loser = _seed_kept_in_solids_alone(store, parts, candidate_of_version_id=winner)

    [entry] = client.get(f"/versions/{winner}/candidates").json()

    assert entry["id"] == loser and "kept_parts" not in entry
    assert client.get(f"/versions/{loser}").json()["kept_parts"] == parts
