"""A build kept in solids: its meshes read back, and every format written from them.

A build that is its solids alone keeps one GLB of each distinct solid, at the
solid's own origin, and its parts say where each places one. What a part file
held, in the world frame, is then derived from those meshes on request. The
promise pinned here is that a derived file is the part file it stands in for:
the same mesh in the same place, read off the GLB without the kernel.
"""

from __future__ import annotations

import json
import os
import shutil
import struct
import zipfile
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pytest

from cadless import exporters, mesh_files
from cadless.catalog import thumbnail
from cadless.pipeline import critique_subject
from cadless.worker import run_code

pytestmark = pytest.mark.build123d

_PEGGED = (
    "from build123d import *\n"
    "peg = Box(6, 4, 10)\n"
    "peg.label = 'peg'\n"
    "base = Cylinder(15, 4)\n"
    "base.label = 'base'\n"
    "result = Compound(children=[base, Pos(8, 0, 7) * Rot(0, 0, 90) * peg,"
    " Pos(-8, 3, 7) * Rot(10, 0, 30) * peg])\n"
)


@pytest.fixture(scope="module")
def pegged(tmp_path_factory):
    """A build of three parts, two placing one solid, as its run leaves it -- with, to
    hold what is derived against, the part files in the world frame that the same
    build writes where no kind it is asked for is kept in solids."""
    out = tmp_path_factory.mktemp("pegged")
    res = run_code(_PEGGED, export_dir=str(out))
    assert res.ok, res.error
    assert not list(out.glob("model_p*")), "a build kept in solids writes no part file"
    world = tmp_path_factory.mktemp("pegged-world")
    alone = run_code(_PEGGED, export_dir=str(world), kinds=["step", "stl", "obj"])
    assert alone.ok, alone.error
    for written in world.glob("model_p*.stl"):
        shutil.copyfile(written, out / written.name)
    return out, res.parts


@pytest.fixture(scope="module")
def one_part(tmp_path_factory):
    """A build of one part, which keeps its files as it always has."""
    out = tmp_path_factory.mktemp("one-part")
    res = run_code(
        "from build123d import *\nresult = Rot(10, 0, 30) * Box(6, 4, 10)\n", export_dir=str(out)
    )
    assert res.ok, res.error
    return out


def _sorted(corners: np.ndarray) -> np.ndarray:
    corners = np.round(corners.reshape(-1, 3), 3)
    return corners[np.lexsort(corners.T[::-1])]


def _stl(path) -> np.ndarray:
    return _sorted(thumbnail.load_mesh(Path(path)))


#: Room enough for any build here: the bound is the caller's to name.
_MOST = 1_000_000


def _assert_same_mesh(derived, written, within: float = 1e-4) -> None:
    """Every corner of each mesh lies within ``within`` mm of a corner of the other."""
    a = thumbnail.load_mesh(Path(derived)).reshape(-1, 3)
    b = thumbnail.load_mesh(Path(written)).reshape(-1, 3)
    assert len(a) == len(b)
    for one, other in ((a, b), (b, a)):
        nearest = np.sqrt(((one[:, None, :] - other[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
        assert nearest.max() <= within, nearest.max()


def test_each_part_derived_from_the_kept_solids_is_its_part_file(pegged, tmp_path):
    out, parts = pegged
    solids = exporters.solid_files(out, "solid_glb")

    derived = exporters.derive_each("stl", solids, parts, str(tmp_path), most_triangles=_MOST)

    assert len(solids) == 2 and len(derived) == 3
    for part, path in enumerate(derived):
        _assert_same_mesh(path, out / f"model_p{part}.stl")


def test_one_part_derived_by_its_number_is_that_part_where_the_build_put_it(pegged, tmp_path):
    out, parts = pegged
    solids = exporters.solid_files(out, "solid_glb")

    path = exporters.derive("stl", 2, solids, parts, str(tmp_path), "third", most_triangles=_MOST)

    assert Path(path).name == "third.stl"
    _assert_same_mesh(path, out / "model_p2.stl")


def test_the_whole_derived_as_a_3mf_holds_each_part_under_its_name(pegged, tmp_path):
    out, parts = pegged
    solids = exporters.solid_files(out, "solid_glb")

    path = exporters.derive("3mf", None, solids, parts, str(tmp_path), most_triangles=_MOST)

    with zipfile.ZipFile(path) as archive:
        root = ElementTree.fromstring(archive.read("3D/3dmodel.model"))
    objects = [o for o in root.iter() if o.tag.endswith("}object")]
    assert [o.get("name") for o in objects] == ["base", "peg", "peg"]
    for part, found in enumerate(objects):
        corners = np.array(
            [[float(v.get(a)) for a in "xyz"] for v in found.iter() if v.tag.endswith("}vertex")]
        )
        wanted = np.unique(_stl(out / f"model_p{part}.stl"), axis=0)
        np.testing.assert_allclose(np.unique(_sorted(corners), axis=0), wanted, atol=1e-3)


def test_the_whole_derived_as_an_obj_holds_every_part(pegged, tmp_path):
    out, parts = pegged
    solids = exporters.solid_files(out, "solid_glb")

    path = exporters.derive("obj", None, solids, parts, str(tmp_path), most_triangles=_MOST)

    whole = _sorted(thumbnail.load_mesh(Path(path)))
    every = _sorted(
        np.concatenate([thumbnail.load_mesh(out / f"model_p{n}.stl") for n in range(3)])
    )
    np.testing.assert_allclose(whole, every, atol=1e-3)


@pytest.mark.parametrize(
    ("kind", "key", "said"),
    [
        ("glb", None, "not written on request"),
        ("stl", 3, "part 3 is not one of the 3 parts"),
        ("stl", -1, "part -1 is not one of the 3 parts"),
    ],
)
def test_a_derivation_that_names_no_kind_or_part_is_refused(pegged, tmp_path, kind, key, said):
    out, parts = pegged

    with pytest.raises(ValueError, match=said):
        exporters.derive(
            kind,
            key,
            exporters.solid_files(out, "solid_glb"),
            parts,
            str(tmp_path),
            most_triangles=_MOST,
        )


def test_parts_that_place_no_kept_solid_are_refused(pegged, tmp_path):
    out, parts = pegged
    unplaced = [{k: p[k] for k in ("index", "name", "path", "color")} for p in parts]

    with pytest.raises(ValueError, match="say nothing of the solids"):
        exporters.derive(
            "stl",
            None,
            exporters.solid_files(out, "solid_glb"),
            unplaced,
            str(tmp_path),
            most_triangles=_MOST,
        )
    with pytest.raises(ValueError, match="places solid 1, which is not kept"):
        exporters.derive(
            "stl",
            1,
            exporters.solid_files(out, "solid_glb")[:1],
            parts,
            str(tmp_path),
            most_triangles=_MOST,
        )


def test_parts_past_the_triangles_asked_are_refused_before_any_file_is_written(pegged, tmp_path):
    out, parts = pegged
    solids = exporters.solid_files(out, "solid_glb")
    every = sum(
        mesh_files.drawn_counts(Path(solids[p["solid"]]).read_bytes(), most_triangles=_MOST)[0]
        for p in parts
    )

    with pytest.raises(mesh_files.MeshTooLarge):
        exporters.derive_each("stl", solids, parts, str(tmp_path / "cut"), most_triangles=every - 1)

    assert not (tmp_path / "cut").exists()
    assert (
        len(exporters.derive_each("stl", solids, parts, str(tmp_path), most_triangles=every)) == 3
    )


# --------------------------------------------------------------------------- #
# A stored GLB is read as a stranger's file
# --------------------------------------------------------------------------- #


def _glb(document: dict, binary: bytes) -> bytes:
    text = json.dumps(document).encode()
    text += b" " * (-len(text) % 4)
    binary += b"\0" * (-len(binary) % 4)
    body = (
        struct.pack("<I4s", len(text), b"JSON")
        + text
        + struct.pack("<I4s", len(binary), b"BIN\0")
        + binary
    )
    return struct.pack("<4sII", b"glTF", 2, 12 + len(body)) + body


def _triangle(mode: int = 4, count: int = 3, length: int = 36) -> dict:
    return {
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "mode": mode}]}],
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": count, "type": "VEC3"}],
        "bufferViews": [{"buffer": 0, "byteLength": length}],
    }


#: A part placed where its solid is: no turn, no move.
_HOME = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]

_CORNERS = np.array([[0, 0, 0], [0.001, 0, 0], [0, 0.002, 0]], dtype="<f4").tobytes()


def test_a_glb_s_triangle_is_read_back_into_the_build_s_frame():
    points, triangles = mesh_files.glb_mesh(_glb(_triangle(), _CORNERS), most_triangles=1)

    # One millimetre along x, and two along glTF's y, which is the build's z.
    np.testing.assert_allclose(points, [[0, 0, 0], [1, 0, 0], [0, 0, 2]], atol=1e-6)
    assert triangles.tolist() == [[0, 1, 2]]


@pytest.mark.parametrize(
    ("data", "said"),
    [
        (_glb(_triangle(), _CORNERS)[:30], "runs past|too short"),
        (_glb(_triangle(mode=1), _CORNERS), "other than triangles"),
        (_glb(_triangle(count=4), _CORNERS), "reaches past"),
        (_glb(_triangle(count=2, length=24), _CORNERS[:24]), "whole triangles"),
        (b"solid not a glb at all, but long enough to be read", "no binary glTF"),
    ],
    ids=["truncated", "lines", "count-past-data", "not-triangles", "not-glb"],
)
def test_a_glb_that_does_not_read_as_triangles_is_refused(data, said):
    with pytest.raises(mesh_files.MeshUnread, match=said):
        mesh_files.glb_mesh(data, most_triangles=_MOST)


def _with(change) -> dict:
    document = _triangle()
    change(document)
    return document


@pytest.mark.parametrize(
    "document",
    [
        _with(lambda d: d["accessors"][0].update(count=float("inf"))),
        _with(lambda d: d["bufferViews"][0].update(byteStride=float("inf"))),
        _with(lambda d: d["bufferViews"][0].update(byteOffset=float("inf"))),
        _with(lambda d: d.update(scene=float("inf"))),
        _with(lambda d: d["nodes"][0].update(matrix=[1e308] * 16)),
    ],
    ids=["count", "stride", "offset", "scene", "matrix"],
)
def test_a_glb_whose_numbers_are_past_any_length_is_refused_as_unread(document):
    with pytest.raises(mesh_files.MeshUnread):
        mesh_files.glb_mesh(_glb(document, _CORNERS), most_triangles=_MOST)


def test_a_glb_whose_points_are_not_finite_is_refused():
    corners = np.array([[np.nan, 0, 0], [np.inf, 0, 0], [0, 1, 0]], dtype="<f4").tobytes()

    with pytest.raises(mesh_files.MeshUnread, match="not finite"):
        mesh_files.glb_mesh(_glb(_triangle(), corners), most_triangles=_MOST)


def test_a_glb_whose_nodes_double_at_each_level_is_refused_before_it_is_walked():
    # Each node names the next twice: 64 levels of it would be 2**64 visits.
    document = _triangle()
    document["nodes"] = [{"children": [n + 1, n + 1]} for n in range(64)] + [{"mesh": 0}]

    with pytest.raises(mesh_files.MeshUnread, match="not a tree"):
        mesh_files.glb_mesh(_glb(document, _CORNERS), most_triangles=_MOST)


def test_a_glb_that_draws_one_mesh_under_too_many_nodes_is_refused():
    document = _triangle()
    count = 40_000
    document["nodes"] = [{"children": list(range(1, count + 1))}] + [{"mesh": 0}] * count

    with pytest.raises(mesh_files.MeshUnread, match="nodes"):
        mesh_files.glb_mesh(_glb(document, _CORNERS), most_triangles=_MOST)


def _instanced(instances: int, triangles: int) -> bytes:
    """A GLB drawing one mesh of ``triangles`` triangles under ``instances`` nodes."""
    rng = np.random.default_rng(0)
    corners = rng.random((triangles * 3, 3)).astype("<f4").tobytes()
    document = _triangle(count=triangles * 3, length=len(corners))
    document["nodes"] = [{"children": list(range(1, instances + 1))}] + [{"mesh": 0}] * instances
    return _glb(document, corners)


def test_a_glb_drawing_more_triangles_than_asked_is_refused_before_any_is_decoded():
    # About a megabyte that draws three million triangles.
    data = _instanced(100, 30_000)

    with pytest.raises(mesh_files.MeshTooLarge) as past:
        mesh_files.glb_mesh(data, most_triangles=500_000)
    assert (past.value.held, past.value.most) == (3_000_000, 500_000)


def test_a_glb_whose_json_is_longer_than_its_triangles_allow_is_refused_unparsed():
    # A whole file that reads as a triangle, its JSON past what a thousand
    # triangles' faces would name.
    document = _triangle()
    document["extras"] = " " * (1000 * mesh_files.JSON_BYTES_A_TRIANGLE)

    with pytest.raises(mesh_files.MeshUnread, match="JSON"):
        mesh_files.glb_mesh(_glb(document, _CORNERS), most_triangles=1000)
    # The same file is read where the bound allows its JSON.
    assert len(mesh_files.glb_mesh(_glb(document, _CORNERS), most_triangles=2000)[1]) == 1


def _faces(count: int) -> bytes:
    """A GLB of ``count`` primitives of one triangle each, as the kernel's writer
    gives a solid a primitive a face."""
    document = _triangle()
    document["meshes"] = [{"primitives": [{"attributes": {"POSITION": 0}}] * count}]
    return _glb(document, _CORNERS)


def test_a_solid_of_more_faces_than_a_scene_draws_is_read_within_its_triangle_bound():
    count = 20_000

    points, triangles = mesh_files.glb_mesh(_faces(count), most_triangles=500_000)

    assert len(triangles) == count
    with pytest.raises(mesh_files.MeshTooLarge, match="more than"):
        mesh_files.glb_mesh(_faces(count), most_triangles=count - 1)


def _spare_points(spare: int, instances: int = 1) -> bytes:
    """A GLB of one triangle that holds ``spare`` points none but three of its corners
    use, drawn under ``instances`` nodes."""
    corners = np.zeros((spare, 3), dtype="<f4")
    corners[1], corners[2] = (0.001, 0, 0), (0, 0.001, 0)
    binary = corners.tobytes() + np.array([0, 1, 2], dtype="<u4").tobytes()
    document = _triangle(count=spare, length=spare * 12)
    document["bufferViews"].append({"buffer": 0, "byteOffset": spare * 12, "byteLength": 12})
    document["accessors"].append(
        {"bufferView": 1, "componentType": 5125, "count": 3, "type": "SCALAR"}
    )
    document["meshes"][0]["primitives"][0]["indices"] = 1
    document["nodes"] = [{"children": list(range(1, instances + 1))}] + [{"mesh": 0}] * instances
    return _glb(document, binary)


def test_a_glb_of_few_triangles_and_many_points_is_refused_before_any_is_decoded():
    # Three corners used of twenty thousand, drawn a hundred times: two million
    # points for a hundred triangles.
    data = _spare_points(20_000, instances=100)

    with pytest.raises(mesh_files.MeshTooLarge) as past:
        mesh_files.glb_mesh(data, most_triangles=500_000)
    assert (past.value.held, past.value.what) == (2_000_000, "points")


def _placed_by(count: int) -> list[dict]:
    return [
        {"index": n, "name": f"p{n}", "path": [], "color": None, "solid": 0, "location": _HOME}
        for n in range(count)
    ]


def test_parts_that_copy_more_points_than_allowed_are_refused_before_any_is_placed(tmp_path):
    (tmp_path / "solid_0.glb").write_bytes(_spare_points(20_000))

    with pytest.raises(mesh_files.MeshTooLarge) as past:
        exporters.derive_each(
            "stl",
            [tmp_path / "solid_0.glb"],
            _placed_by(200),
            str(tmp_path / "out"),
            most_triangles=500_000,
        )
    assert (past.value.held, past.value.what) == (4_000_000, "points")
    assert not (tmp_path / "out").exists()


def test_a_placed_part_copies_only_the_points_its_triangles_use(tmp_path):
    (tmp_path / "solid_0.glb").write_bytes(_spare_points(1_000))

    path = exporters.derive(
        "obj", None, [tmp_path / "solid_0.glb"], _placed_by(2), str(tmp_path), most_triangles=1000
    )

    lines = Path(path).read_text().splitlines()
    assert sum(line.startswith("v ") for line in lines) == 6


def test_a_thumbnail_of_a_glb_is_bounded_where_its_caller_names_no_bound(tmp_path):
    (tmp_path / "many.glb").write_bytes(_instanced(10, thumbnail.DRAWN_MOST_TRIANGLES // 10 + 1))

    with pytest.raises(thumbnail.DrawingTooLarge):
        thumbnail.load_mesh(tmp_path / "many.glb")


def test_the_pipeline_asks_the_critic_whether_it_can_see_before_anything_is_derived(
    pegged, monkeypatch
):
    from cadless import pipeline
    from cadless.config import Settings
    from cadless.llm.provider import ImagesUnsupported

    out, parts = pegged
    derived = []
    monkeypatch.setattr(pipeline, "critique_subject", lambda *a: derived.append(a))

    class _Blind:
        def confirm_images(self):
            raise ImagesUnsupported("blind")

        def critique(self, intent, mesh_path):
            raise AssertionError("never asked")

    pipe = pipeline.Pipeline(config=Settings(vlm_critique_enabled=True), critic=_Blind())
    res = pipeline.GenerationResult(
        ok=True, intent="a pegged base", stl_path=str(out / "model_p0.stl"), parts=parts
    )

    assert pipe._try_critique(lambda *_: None, "a pegged base", res, 1) is None
    assert derived == []


def test_a_glb_file_larger_than_asked_is_refused_before_it_is_read(tmp_path):
    (tmp_path / "one.glb").write_bytes(_glb(_triangle(), _CORNERS))
    size = (tmp_path / "one.glb").stat().st_size

    with pytest.raises(mesh_files.MeshUnread, match="past"):
        mesh_files.glb_bytes(tmp_path / "one.glb", size - 1)
    assert len(mesh_files.glb_bytes(tmp_path / "one.glb", size)) == size


def test_a_link_in_a_glb_s_place_is_not_read_through(tmp_path):
    (tmp_path / "real.glb").write_bytes(_glb(_triangle(), _CORNERS))
    os.symlink(tmp_path / "real.glb", tmp_path / "linked.glb")

    with pytest.raises(ValueError, match="is a link"):
        mesh_files.glb_bytes(tmp_path / "linked.glb", 1 << 20)


# --------------------------------------------------------------------------- #
# The critique render and the thumbnail
# --------------------------------------------------------------------------- #


def test_the_critique_is_shown_each_part_from_the_kept_solids_for_its_block_alone(pegged):
    out, parts = pegged

    with critique_subject(str(out / "model_p0.stl"), parts) as shown:
        assert len(shown) == 3 and all(Path(p).parent != out for p in shown)
        for part, path in enumerate(shown):
            _assert_same_mesh(path, out / f"model_p{part}.stl")
        scratch = Path(shown[0]).parent

    assert not scratch.exists()


def test_the_critique_of_a_build_not_kept_in_solids_is_shown_its_part_files(pegged):
    out, parts = pegged
    unplaced = [{k: p[k] for k in ("index", "name", "path", "color")} for p in parts]

    with critique_subject(str(out / "model_p0.stl"), unplaced) as shown:
        assert shown == [str(out / f"model_p{n}.stl") for n in range(3)]


def test_the_critique_of_solids_past_what_a_drawing_takes_is_refused_before_any_is_written(
    tmp_path,
):
    (tmp_path / "solid_0.glb").write_bytes(_instanced(10, thumbnail.DRAWN_MOST_TRIANGLES // 5))
    parts = [
        {"index": 0, "name": "a", "path": [], "color": None, "solid": 0, "location": _HOME},
        {"index": 1, "name": "b", "path": [], "color": None, "solid": 0, "location": _HOME},
    ]

    with (
        pytest.raises(thumbnail.MeshesTooLarge),
        critique_subject(str(tmp_path / "model_p0.stl"), parts),
    ):
        pass


def test_the_judge_shows_the_critic_each_part_derived_from_the_kept_solids(pegged):
    from cadless.judge import _shown_to_match
    from cadless.pipeline import GenerationResult

    out, parts = pegged
    shown = []

    class _Critic:
        def critique(self, intent, mesh_path):
            shown.append(mesh_path)
            return type("C", (), {"matches": True})()

    candidate = GenerationResult(
        ok=True, intent="a pegged base", stl_path=str(out / "model_p0.stl"), parts=parts
    )

    assert _shown_to_match(_Critic(), "a pegged base", candidate)
    assert len(shown[0]) == 3 and all(Path(p).parent != out for p in shown[0])


def test_a_critic_whose_model_cannot_see_is_asked_before_anything_is_derived(pegged, monkeypatch):
    from cadless import judge
    from cadless.llm.provider import ImagesUnsupported
    from cadless.pipeline import GenerationResult

    out, parts = pegged
    derived = []
    monkeypatch.setattr(judge, "critique_subject", lambda *a: derived.append(a))

    class _Blind:
        def confirm_images(self):
            raise ImagesUnsupported("blind")

        def critique(self, intent, mesh_path):
            raise AssertionError("never asked")

    candidate = GenerationResult(
        ok=True, intent="a pegged base", stl_path=str(out / "model_p0.stl"), parts=parts
    )

    with pytest.raises(ImagesUnsupported):
        judge._shown_to_match(_Blind(), "a pegged base", candidate)
    assert derived == []


def test_a_thumbnail_reads_a_stored_glb_as_the_stl_written_beside_it(one_part):
    out = one_part

    np.testing.assert_allclose(
        _sorted(thumbnail.load_mesh(out / "model.glb")), _stl(out / "model.stl"), atol=2e-3
    )


def test_an_item_whose_final_step_keeps_only_glb_still_gets_a_picture(one_part, tmp_path):
    from cadless.catalog.manifest import CatalogManifest

    out = one_part
    (tmp_path / "artifacts").mkdir()
    (tmp_path / "artifacts" / "model.glb").write_bytes((out / "model.glb").read_bytes())
    step = {
        "index": 1,
        "instruction": "s",
        "code": "steps/01.py",
        "artifacts": {"glb": "artifacts/model.glb"},
    }
    manifest = CatalogManifest.model_validate({"id": "h", "name": "H", "steps": [step]})

    assert thumbnail.render_item_thumbnail(tmp_path, manifest) == "artifacts/thumbnail.png"
    assert (tmp_path / "artifacts" / "thumbnail.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_a_thumbnail_of_a_glb_past_its_triangles_is_refused_as_too_large_to_draw(tmp_path):
    (tmp_path / "one.glb").write_bytes(_glb(_triangle(), _CORNERS))

    with pytest.raises(thumbnail.DrawingTooLarge):
        thumbnail.load_mesh(tmp_path / "one.glb", most_drawn=0)
    assert thumbnail.load_mesh(tmp_path / "one.glb", most_drawn=1).shape == (1, 3, 3)


# --- (c) the readers that draw or measure a build kept in solids ------------------


def _kept_alone(out: Path, into: Path) -> Path:
    """The build's kept solids, copied to ``into`` with none of its part files."""
    into.mkdir(parents=True, exist_ok=True)
    for path in exporters.solid_files(out, "solid_glb"):
        (into / path.name).write_bytes(path.read_bytes())
    return into


def test_each_part_placed_from_the_kept_solids_is_its_part_file(pegged):
    out, parts = pegged
    placed = [(part["solid"], part["location"]) for part in parts]

    meshes = thumbnail.load_placed_meshes(exporters.solid_files(out, "solid_glb"), placed)

    assert len(meshes) == 3
    for part, mesh in enumerate(meshes):
        np.testing.assert_allclose(_sorted(mesh), _stl(out / f"model_p{part}.stl"), atol=2e-3)


def test_placements_past_the_triangles_drawn_are_refused_before_any_is_copied(pegged):
    out, parts = pegged
    solids = exporters.solid_files(out, "solid_glb")
    placed = [(part["solid"], part["location"]) for part in parts]
    # The peg's triangles fit once; placed twice with the base they do not.
    one_each = sum(len(thumbnail.load_mesh(path)) for path in solids)

    with pytest.raises(thumbnail.DrawingTooLarge):
        thumbnail.load_placed_meshes(solids, placed, most_drawn=one_each)


def test_many_placements_of_a_few_solids_are_drawn(pegged):
    """A kit of many copies: the solids read are what a drawing counts, not the parts."""
    out, parts = pegged
    solids = exporters.solid_files(out, "solid_glb")
    placed = [(part["solid"], part["location"]) for part in parts] * 22

    meshes = thumbnail.load_placed_meshes(solids, placed)

    assert len(meshes) == 66
    np.testing.assert_allclose(meshes[3], meshes[0])


def test_placements_past_the_parts_a_step_places_are_refused_before_any_is_read(pegged):
    out, parts = pegged
    solids = exporters.solid_files(out, "solid_glb")
    (solid, location) = (parts[0]["solid"], parts[0]["location"])

    with pytest.raises(thumbnail.DrawingTooLarge, match="2001 > 2000"):
        thumbnail.load_placed_meshes(solids, [(solid, location)] * 2001)


def test_more_distinct_solids_than_a_drawing_reads_unbounded_are_refused_before_any_is_read(
    tmp_path,
):
    solids = [tmp_path / f"solid_{n}.glb" for n in range(65)]  # never read: none exists
    placed = [(n, _HOME) for n in range(65)]

    # With nothing else bounding what is read, the count of solids is the bound;
    # a bound left open leaves a cost of reading many solids open, so only the
    # bytes read, the triangles drawn and the time, together, lift it.
    clock = thumbnail.drawing_deadline(20.0)
    for bounds in (
        {},
        {"most_bytes": 10**6},
        {"most_drawn": 10**6},
        {"most_bytes": 10**6, "most_drawn": 10**6},
        {"most_bytes": 10**6, "deadline": clock},
        {"most_drawn": 10**6, "deadline": clock},
    ):
        with pytest.raises(thumbnail.DrawingTooLarge, match="65 > 64"):
            thumbnail.load_placed_meshes(solids, placed, **bounds)


def _kit_of_solids(item: Path, solids: int, parts: int):
    """An item whose one step keeps ``solids`` one-triangle solids and places ``parts`` of them."""
    from cadless.catalog.manifest import CatalogManifest

    (item / "artifacts").mkdir(parents=True)
    artifacts = {}
    for n in range(solids):
        corners = np.array([[n, 0, 0], [n + 0.001, 0, 0], [n, 0.002, 0]], dtype="<f4").tobytes()
        (item / "artifacts" / f"solid_{n}.glb").write_bytes(_glb(_triangle(), corners))
        artifacts["solid_glb" if n == 0 else f"solid_glb:{n}"] = f"artifacts/solid_{n}.glb"
    step = {
        "index": 1,
        "instruction": "s",
        "code": "steps/01.py",
        "artifacts": artifacts,
        "placements": [{"solid": n % solids, "location": _HOME} for n in range(parts)],
    }
    return CatalogManifest.model_validate({"id": "kit", "name": "Kit", "steps": [step]})


def test_a_kit_of_517_parts_over_270_solids_is_drawn_within_the_bounds_an_import_holds(tmp_path):
    from cadless.catalog import importer

    manifest = _kit_of_solids(tmp_path, solids=270, parts=517)
    drawn: list[np.ndarray] = []
    original = thumbnail.RENDERERS[:]
    thumbnail.RENDERERS[:] = [lambda tris, path, size, **_: drawn.append(tris)] + original
    try:
        kept = importer._drawn(manifest, tmp_path)
    finally:
        thumbnail.RENDERERS[:] = original

    assert kept.thumbnail == "artifacts/thumbnail.png"
    assert len(drawn[0]) == 517


def test_a_kit_of_many_solids_past_the_triangles_drawn_has_no_picture_and_no_copy(
    tmp_path, monkeypatch
):
    from cadless import mesh_files
    from cadless.catalog import importer

    manifest = _kit_of_solids(tmp_path, solids=270, parts=517)
    copied: list[int] = []
    monkeypatch.setattr(mesh_files, "placed", lambda *a, **k: copied.append(1))
    monkeypatch.setattr(importer, "DRAWN_MOST_TRIANGLES", 516)

    # Refused, and the item is kept without a picture, as any drawing past a bound is.
    assert importer._drawn(manifest, tmp_path).thumbnail is None
    assert copied == []
    solids = sorted((tmp_path / "artifacts").glob("solid_*.glb"))
    with pytest.raises(thumbnail.DrawingTooLarge):
        thumbnail.load_placed_meshes(
            solids,
            [(n, _HOME) for n in range(270)],
            most_bytes=10**6,
            most_drawn=269,
            deadline=thumbnail.drawing_deadline(20.0),
        )


def test_a_kit_of_many_solids_past_the_bytes_read_is_refused_before_any_is_read(
    tmp_path, monkeypatch
):
    _kit_of_solids(tmp_path, solids=270, parts=270)
    solids = sorted((tmp_path / "artifacts").glob("solid_*.glb"))
    listed = sum(path.stat().st_size for path in solids)
    monkeypatch.setattr(thumbnail, "load_mesh", lambda *a, **k: pytest.fail("a solid was read"))

    with pytest.raises(thumbnail.MeshesTooLarge):
        thumbnail.load_placed_meshes(
            solids,
            [(n, _HOME) for n in range(270)],
            most_bytes=listed - 1,
            most_drawn=10**6,
            deadline=thumbnail.drawing_deadline(20.0),
        )


def _late_once_read(monkeypatch, late: float) -> None:
    """A CPU clock that reads nought until a solid has been read, and ``late`` after."""
    now = [0.0]
    real = thumbnail.load_mesh

    def read(path, **bounds):
        mesh = real(path, **bounds)
        now[0] = late
        return mesh

    monkeypatch.setattr(thumbnail, "load_mesh", read)
    monkeypatch.setattr(thumbnail.time, "thread_time", lambda: now[0])


def test_placing_a_kit_s_parts_is_on_the_drawing_s_clock(tmp_path, monkeypatch):
    _kit_of_solids(tmp_path, solids=1, parts=3)
    solids = sorted((tmp_path / "artifacts").glob("solid_*.glb"))
    _late_once_read(monkeypatch, late=11.0)

    # Read in time, and past it before the first part is placed.
    with pytest.raises(thumbnail.DrawingTooLarge, match="past its time placing the parts"):
        thumbnail.load_placed_meshes(
            solids, [(0, _HOME)] * 3, most_bytes=10**6, most_drawn=10**6, deadline=10.0
        )


def test_a_kit_is_painted_on_the_clock_its_solids_were_read_on(tmp_path, monkeypatch):
    # One time for reading, placing and painting together: read at 0 s with 20 s
    # allowed, the painting at 15 s has until 20 s, not a fresh 20 s of its own.
    manifest = _kit_of_solids(tmp_path, solids=1, parts=1)
    _late_once_read(monkeypatch, late=15.0)
    until: list = []

    def painter(tris, path, size, **bounds):
        until.append(bounds.get("deadline"))
        return thumbnail.render_software(tris, path, size)

    monkeypatch.setattr(thumbnail, "RENDERERS", [painter])

    thumbnail.render_item_thumbnail(
        tmp_path, manifest, most_bytes=10**6, most_drawn=10**6, most_seconds=20.0
    )

    assert until == [20.0]


def test_reading_a_kit_s_solids_is_on_the_drawing_s_clock(tmp_path, monkeypatch):
    manifest = _kit_of_solids(tmp_path, solids=270, parts=270)
    real, read = thumbnail.load_mesh, []

    def counted(path, **bounds):
        read.append(path)
        return real(path, **bounds)

    monkeypatch.setattr(thumbnail, "load_mesh", counted)

    # No time at all: the clock is read before each solid, so none is.
    with pytest.raises(thumbnail.DrawingTooLarge, match="time"):
        thumbnail.render_item_thumbnail(
            tmp_path, manifest, most_bytes=10**6, most_drawn=10**6, most_seconds=-1.0
        )
    assert read == []


def test_the_guide_and_the_motion_read_a_build_kept_in_solids_with_no_part_files(pegged, tmp_path):
    from cadless.pipeline import _read_meshes

    out, parts = pegged
    alone = _kept_alone(out, tmp_path / "alone")

    meshes = _read_meshes(alone, "unused", parts)

    assert meshes is not None and len(meshes) == 3
    for part, mesh in enumerate(meshes):
        np.testing.assert_allclose(_sorted(mesh), _stl(out / f"model_p{part}.stl"), atol=2e-3)


def test_the_motion_of_a_build_kept_in_solids_carries_its_travel(pegged, tmp_path):
    from cadless.assembly_guide import MOTION_FILE
    from cadless.pipeline import Pipeline

    out, parts = pegged
    alone = _kept_alone(out, tmp_path / "alone")

    Pipeline._write_motion(alone, [0, 1, 2], [[], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], parts)

    motion = json.loads((alone / MOTION_FILE).read_text())
    assert motion["travel"][0] == 0.0 and min(motion["travel"][1:]) > 0.0


def test_an_item_whose_final_step_is_kept_in_solids_is_drawn_whole(pegged, tmp_path):
    from cadless.catalog.manifest import CatalogManifest

    out, parts = pegged
    item = tmp_path / "item"
    _kept_alone(out, item / "artifacts")
    step = {
        "index": 1,
        "instruction": "s",
        "code": "steps/01.py",
        "artifacts": {"solid_glb": "artifacts/solid_0.glb", "solid_glb:1": "artifacts/solid_1.glb"},
        "placements": [{"solid": p["solid"], "location": p["location"]} for p in parts],
    }
    manifest = CatalogManifest.model_validate({"id": "h", "name": "H", "steps": [step]})
    drawn: list[np.ndarray] = []
    original = thumbnail.RENDERERS[:]
    thumbnail.RENDERERS[:] = [lambda tris, path, size, **_: drawn.append(tris)] + original
    try:
        assert thumbnail.render_item_thumbnail(item, manifest) == "artifacts/thumbnail.png"
    finally:
        thumbnail.RENDERERS[:] = original

    whole = np.concatenate([thumbnail.load_mesh(out / f"model_p{n}.stl") for n in range(3)])
    np.testing.assert_allclose(_sorted(drawn[0]), _sorted(whole), atol=2e-3)


def test_an_item_kept_in_solids_with_a_solid_missing_has_no_picture(pegged, tmp_path):
    from cadless.catalog.manifest import CatalogManifest

    out, parts = pegged
    item = tmp_path / "item"
    _kept_alone(out, item / "artifacts")
    (item / "artifacts" / "solid_1.glb").unlink()
    step = {
        "index": 1,
        "instruction": "s",
        "code": "steps/01.py",
        "artifacts": {"solid_glb": "artifacts/solid_0.glb", "solid_glb:1": "artifacts/solid_1.glb"},
        "placements": [{"solid": p["solid"], "location": p["location"]} for p in parts],
    }
    manifest = CatalogManifest.model_validate({"id": "h", "name": "H", "steps": [step]})

    assert thumbnail.render_item_thumbnail(item, manifest) is None


# --- (d) a build kept in its solids is critiqued from them -------------------------


def test_a_build_kept_in_its_solids_is_critiqued_from_beside_its_whole_assembly():
    from cadless.pipeline import critique_path
    from cadless.worker import ExecResult

    placed = [{"index": 0, "name": "a", "solid": 0, "location": _HOME}]
    kept = ExecResult(ok=True, parts=placed, assembly_glb_path="/run/assembly.glb")
    files = ExecResult(ok=True, parts=placed, stl_path="/run/model.stl")
    neither = ExecResult(ok=True, parts=[{"index": 0, "name": "a"}], assembly_glb_path="/x.glb")

    assert critique_path(kept) == "/run/assembly.glb"
    assert critique_path(files) == "/run/model.stl"
    assert critique_path(neither) is None


def test_a_build_kept_in_its_solids_with_none_beside_it_is_not_critiqued_from_that_file(
    pegged, tmp_path
):
    _, parts = pegged
    (tmp_path / "assembly.glb").write_bytes(b"glTF")

    with pytest.raises(ValueError, match="not beside"):
        with critique_subject(str(tmp_path / "assembly.glb"), parts):
            pass


def test_solids_whose_files_together_pass_the_bytes_a_derive_reads_are_refused_unread(
    pegged, tmp_path, monkeypatch
):
    out, parts = pegged
    solids = exporters.solid_files(out, "solid_glb")
    listed = sum(Path(path).stat().st_size for path in solids)
    monkeypatch.setattr(exporters, "DERIVE_MOST_BYTES", listed - 1)
    read = []
    real = mesh_files.glb_bytes
    monkeypatch.setattr(mesh_files, "glb_bytes", lambda *a: read.append(a) or real(*a))

    with pytest.raises(mesh_files.MeshTooLarge, match="bytes"):
        exporters.derive("stl", None, solids, parts, str(tmp_path), most_triangles=_MOST)

    assert read == []
    monkeypatch.setattr(exporters, "DERIVE_MOST_BYTES", listed)
    assert exporters.derive("stl", None, solids, parts, str(tmp_path), most_triangles=_MOST)


def test_a_part_placed_by_a_number_past_a_float_is_read_as_no_placement():
    """Read as a version not kept in solids, as the store reads such a part,
    rather than raised out of every reader of the version's parts."""
    from cadless.artifact_kinds import placements

    parts = [{"solid": 0, "location": [10**400] + [0.0] * 11}]

    assert placements(parts) is None
