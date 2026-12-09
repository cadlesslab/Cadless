"""A stored solid's meshes: the fine one and its coarser levels, none larger than the one before."""

from pathlib import Path

import pytest

pytestmark = pytest.mark.build123d


def _parts():
    from build123d import Box, Cylinder, Pos, Sphere, Torus

    return {
        "box": Box(10, 10, 10),
        "cylinder": Cylinder(5, 20),
        "torus": Torus(20, 5),
        "sphere-with-a-cut": Sphere(10) - Pos(5, 5, 5) * Box(10, 10, 10),
    }


_CURVED = ("cylinder", "torus", "sphere-with-a-cut")


def _levels(part, out: Path):
    from cadless.exporters import export_glb, export_levels

    export_glb(part, str(out))
    return export_levels(part, str(out))


@pytest.mark.parametrize("name", list(_parts()))
def test_no_level_holds_more_triangles_or_bytes_than_the_one_finer_than_it(name, tmp_path):
    levels = _levels(_parts()[name], tmp_path)

    assert [level["file"] for level in levels] == ["model.glb", "lod1.glb", "lod2.glb"]
    sizes = [(tmp_path / level["file"]).stat().st_size for level in levels]
    triangles = [level["triangles"] for level in levels]
    assert sizes == sorted(sizes, reverse=True)
    assert triangles == sorted(triangles, reverse=True)


@pytest.mark.parametrize("name", _CURVED)
def test_on_a_curved_part_the_first_level_keeps_at_most_a_quarter_of_the_triangles(name, tmp_path):
    fine, coarse, _ = _levels(_parts()[name], tmp_path)

    assert coarse["triangles"] * 4 <= fine["triangles"]


@pytest.mark.parametrize("name", _CURVED)
def test_on_a_curved_part_the_second_level_holds_fewer_triangles_than_the_first(name, tmp_path):
    # Strictly: test_no_level_holds_more_triangles_or_bytes_than_the_one_finer_than_it
    # passes a second level that is only a copy of the first.
    _, first, second = _levels(_parts()[name], tmp_path)

    assert second["triangles"] < first["triangles"]


def test_each_level_is_counted_from_the_file_written(tmp_path):
    from cadless.exporters import glb_triangles

    levels = _levels(_parts()["torus"], tmp_path)

    assert [level["triangles"] for level in levels] == [
        glb_triangles(tmp_path / level["file"]) for level in levels
    ]


def test_a_box_s_glb_holds_its_twelve_triangles(tmp_path):
    from cadless.exporters import export_glb, glb_triangles

    assert glb_triangles(export_glb(_parts()["box"], str(tmp_path))) == 12


def test_each_level_is_described_by_the_deflections_it_was_cut_at(tmp_path, monkeypatch):
    from cadless import exporters

    monkeypatch.setattr(exporters, "COARSE_LEVELS", ((0.6, 0.4), (1.5, 0.9)))
    levels = _levels(_parts()["torus"], tmp_path)

    assert [(level["level"], level["linear"], level["angular"]) for level in levels] == [
        (0, 0.1, 0.1),
        (1, 0.6, 0.4),
        (2, 1.5, 0.9),
    ]
    assert {level["mesher"] for level in levels} == {exporters.mesher()}


def test_the_mesher_names_the_kernel_and_the_exporter_s_own_code():
    import hashlib

    import cadless.exporters as exporters

    named = exporters.mesher()

    assert "ocp=" in named and "build123d=" in named
    assert hashlib.sha256(Path(exporters.__file__).read_bytes()).hexdigest() in named
    # It sits inside a blob's level name, whose fields a semicolon parts, and the
    # store records only a mesher of printable text.
    assert ";" not in named and named.isprintable()


def test_a_level_that_would_come_out_larger_is_the_finer_one_again(tmp_path, monkeypatch):
    from cadless import exporters

    # Finer than the fine level: cut as asked, it would hold more triangles.
    monkeypatch.setattr(exporters, "COARSE_LEVELS", ((0.02, 0.05), (2.0, 1.0)))
    fine, coarse, coarsest = _levels(_parts()["torus"], tmp_path)

    assert (tmp_path / "lod1.glb").read_bytes() == (tmp_path / "model.glb").read_bytes()
    assert (coarse["linear"], coarse["angular"], coarse["triangles"]) == (
        fine["linear"],
        fine["angular"],
        fine["triangles"],
    )
    assert coarsest["triangles"] < fine["triangles"]


@pytest.mark.parametrize("larger", ["bytes", "triangles"])
def test_a_level_larger_by_one_measure_alone_is_the_finer_one_again(tmp_path, monkeypatch, larger):
    from cadless import exporters

    counted = exporters.glb_triangles
    if larger == "bytes":
        # Cut finer than the fine level, so its file is the larger, while every
        # level is counted as holding as many triangles as the next.
        monkeypatch.setattr(exporters, "COARSE_LEVELS", ((0.02, 0.05), (2.0, 1.0)))
        monkeypatch.setattr(exporters, "glb_triangles", lambda path: 1)
    else:
        # Cut as it is, so its file is the smaller, while it is counted as
        # holding more triangles than the fine one.
        monkeypatch.setattr(
            exporters,
            "glb_triangles",
            lambda path: 10**6 if Path(path).name == "lod1.glb" else counted(path),
        )

    _levels(_parts()["torus"], tmp_path)

    assert (tmp_path / "lod1.glb").read_bytes() == (tmp_path / "model.glb").read_bytes()


def test_a_part_that_still_carries_a_fine_mesh_is_cut_coarse_all_the_same(tmp_path):
    from cadless.exporters import export_glb, export_levels

    part = _parts()["torus"]
    export_glb(part, str(tmp_path))
    # A mesh left on it, as finely as the fine level: the mesher keeps a mesh at
    # least as fine as the one asked for, so meshed in place it would stay fine.
    part.mesh(0.1, 0.1)

    fine, coarse, _ = export_levels(part, str(tmp_path))

    assert coarse["triangles"] < fine["triangles"]


def test_levels_need_the_fine_mesh_written_first(tmp_path):
    from cadless.exporters import export_levels

    with pytest.raises(FileNotFoundError):
        export_levels(_parts()["box"], str(tmp_path))


def test_a_coarser_angle_reaches_the_mesh(tmp_path):
    from cadless.exporters import export_glb, glb_triangles

    part = _parts()["cylinder"]
    fine = glb_triangles(export_glb(part, str(tmp_path)))
    coarse = glb_triangles(export_glb(part, str(tmp_path), name="coarse", angular=0.5))

    assert coarse < fine


def _glb(document: bytes, *, said: int | None = None) -> bytes:
    """A binary glTF holding ``document`` as its JSON, whose chunk says it is ``said`` long."""
    import struct

    size = len(document) if said is None else said
    return (
        struct.pack("<4sII", b"glTF", 2, 20 + len(document))
        + struct.pack("<I4s", size, b"JSON")
        + document
    )


_LINES = b'{"accessors": [{"count": 6}], "meshes": [{"primitives": [{"mode": 1, "indices": 0}]}]}'
_NO_ACCESSOR = b'{"accessors": [], "meshes": [{"primitives": [{"indices": 0}]}]}'


@pytest.mark.parametrize(
    "damage",
    [
        b"",
        _glb(b"{}", said=100),
        b"PK\x03\x04" + b"\x00" * 32,
        _glb(b"not json"),
        _glb(_LINES),
        _glb(_NO_ACCESSOR),
    ],
    ids=["empty", "its-json-cut-short", "not-a-glb", "not-json", "lines", "no-accessor"],
)
def test_a_file_that_is_no_glb_has_no_triangles_to_count(tmp_path, damage):
    from cadless.exporters import glb_triangles

    path = tmp_path / "model.glb"
    path.write_bytes(damage)

    with pytest.raises(ValueError):
        glb_triangles(path)
