"""Thumbnail renderer tests (catalog discovery, #21).

The renderer is a pure-software path (numpy + Pillow) because the bake step
runs headless in containers with no GL context guarantee. These tests exercise
mesh parsing (binary/ascii STL, OBJ), the PNG output, and the renderer chain.
"""

import os
import re
import struct
import time
import tracemalloc
from pathlib import Path

import numpy as np
import pytest

from cadless.catalog import thumbnail as thumb

_MATH_TS = Path(__file__).resolve().parents[1] / "frontend" / "src" / "viewport" / "math.ts"

# --------------------------------------------------------------------------- #
# mesh fixtures
# --------------------------------------------------------------------------- #

# A unit tetrahedron: 4 triangular faces.
_TET_TRIS = [
    ((0, 0, 0), (1, 0, 0), (0, 1, 0)),
    ((0, 0, 0), (1, 0, 0), (0, 0, 1)),
    ((0, 0, 0), (0, 1, 0), (0, 0, 1)),
    ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
]


def _write_ascii_stl(path: Path) -> Path:
    lines = ["solid tet"]
    for tri in _TET_TRIS:
        lines.append("  facet normal 0 0 0")
        lines.append("    outer loop")
        for v in tri:
            lines.append(f"      vertex {v[0]} {v[1]} {v[2]}")
        lines.append("    endloop")
        lines.append("  endfacet")
    lines.append("endsolid tet")
    path.write_text("\n".join(lines))
    return path


def _write_binary_stl(path: Path, tris=_TET_TRIS) -> Path:
    blob = b"\x00" * 80 + struct.pack("<I", len(tris))
    for tri in tris:
        blob += struct.pack("<3f", 0, 0, 0)  # normal (recomputed by renderer)
        for v in tri:
            blob += struct.pack("<3f", *v)
        blob += struct.pack("<H", 0)
    path.write_bytes(blob)
    return path


def _write_obj(path: Path) -> Path:
    path.write_text(
        "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 0 0 1\n"
        "f 1 2 3 4\n"  # quad -> fan-triangulated into 2 triangles
        "f 1/1 2/2 5/5\n"  # v/vt style indices
    )
    return path


# --------------------------------------------------------------------------- #
# mesh loading
# --------------------------------------------------------------------------- #


def test_load_mesh_ascii_stl(tmp_path):
    tris = thumb.load_mesh(_write_ascii_stl(tmp_path / "tet.stl"))
    assert tris.shape == (4, 3, 3)
    assert tris.max() == 1.0 and tris.min() == 0.0


def test_load_mesh_binary_stl(tmp_path):
    tris = thumb.load_mesh(_write_binary_stl(tmp_path / "tet.stl"))
    assert tris.shape == (4, 3, 3)
    np.testing.assert_allclose(tris[0][1], (1, 0, 0))


def test_load_mesh_obj_triangulates_polygons(tmp_path):
    tris = thumb.load_mesh(_write_obj(tmp_path / "mesh.obj"))
    # 1 quad (2 tris) + 1 triangle = 3 triangles
    assert tris.shape == (3, 3, 3)


@pytest.mark.parametrize("write", [_write_binary_stl, _write_obj], ids=["stl", "obj"])
def test_load_mesh_refuses_a_mesh_a_byte_past_its_bound(tmp_path, write):
    path = write(tmp_path / ("mesh.obj" if write is _write_obj else "mesh.stl"))
    bound = path.stat().st_size - 1

    with pytest.raises(ValueError, match=f"past {bound} bytes"):
        thumb.load_mesh(path, most_bytes=bound)


def test_load_mesh_reads_a_mesh_at_its_bound(tmp_path):
    path = _write_binary_stl(tmp_path / "tet.stl")

    assert thumb.load_mesh(path, most_bytes=path.stat().st_size).shape == (4, 3, 3)


@pytest.mark.skipif(not Path("/proc/self/status").exists(), reason="needs /proc")
def test_a_mesh_is_held_to_its_bound_by_what_is_read_not_by_its_listed_size():
    # A file can hold more than its size says, as /proc's do: the bound is held
    # on the read itself, so at most a byte past it is read whatever was listed.
    # Read by the reader itself, since a mesh is only ever read by its own name.
    with pytest.raises(ValueError, match="past 10 bytes"):
        thumb._read(Path("/proc/self/status"), 10)


def test_load_mesh_reads_no_link(tmp_path):
    """A name in an export directory is the built code's to choose, and a link
    there reads whatever it points at."""
    target = _write_binary_stl(tmp_path / "tet.stl")
    (tmp_path / "mesh.stl").symlink_to(target)

    with pytest.raises(ValueError, match="mesh.stl is a link"):
        thumb.load_mesh(tmp_path / "mesh.stl")


def test_load_mesh_reads_no_more_than_a_byte_past_its_bound(tmp_path):
    path = tmp_path / "big.stl"
    path.write_bytes(b"\0" * (4 << 20))
    tracemalloc.start()
    try:
        with pytest.raises(ValueError, match="past 10 bytes"):
            thumb.load_mesh(path, most_bytes=10)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak < 1 << 20


@pytest.mark.parametrize("make", ["directory", "fifo"])
def test_load_mesh_refuses_what_is_not_a_plain_file(tmp_path, make, not_waited_on):
    path = tmp_path / "mesh.stl"
    if make == "directory":
        path.mkdir()
    else:
        os.mkfifo(path)

    with not_waited_on(), pytest.raises(ValueError, match="not a plain file"):
        thumb.load_mesh(path)


def _corners_alone(path: Path, corners: int) -> Path:
    """A text mesh of corners and nothing else: the fewest bytes a triangle takes."""
    if path.suffix == ".stl":
        path.write_bytes(b"solid s\nfacet\n" + b"vertex 0 0 0\n" * corners)
    else:
        path.write_bytes(b"v 0 0 0\n" * corners)
    return path


def _one_face(path: Path, corners: int) -> Path:
    """An OBJ face of ``corners`` corners, fan-triangulated into two fewer triangles."""
    path.write_bytes(b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2" + b" 3" * (corners - 2) + b"\n")
    return path


def test_an_ascii_stl_is_read_up_to_the_triangles_it_may_draw(tmp_path):
    path = _corners_alone(tmp_path / "mesh.stl", 3 * 10)

    assert thumb.load_mesh(path, most_drawn=10).shape == (10, 3, 3)


@pytest.mark.parametrize("name", ["mesh.stl", "mesh.obj"])
def test_a_text_mesh_is_read_no_further_than_the_triangles_it_may_draw_could_use(tmp_path, name):
    """A few bytes of text make a corner, so the bytes a mesh is held to do not
    hold what is built of them."""
    path = _corners_alone(tmp_path / name, 3 * 10 + 1)

    with pytest.raises(thumb.DrawingTooLarge, match="more than 10 triangles"):
        thumb.load_mesh(path, most_drawn=10)


def test_an_obj_face_is_read_up_to_the_triangles_it_may_draw(tmp_path):
    assert thumb.load_mesh(_one_face(tmp_path / "mesh.obj", 12), most_drawn=10).shape == (
        10,
        3,
        3,
    )


def test_an_obj_face_one_triangle_past_what_it_may_draw_is_refused(tmp_path):
    with pytest.raises(thumb.DrawingTooLarge, match="more than 10 triangles"):
        thumb.load_mesh(_one_face(tmp_path / "mesh.obj", 13), most_drawn=10)


def test_an_obj_face_is_counted_before_it_is_built(tmp_path):
    """One face line of corner after corner is a triangle per two bytes."""
    path = _one_face(tmp_path / "mesh.obj", 400_000)
    tracemalloc.start()
    try:
        with pytest.raises(thumb.DrawingTooLarge, match="more than 10 triangles"):
            thumb.load_mesh(path, most_drawn=10)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak < 3 * path.stat().st_size


def test_an_ascii_stl_is_read_into_no_more_than_what_it_makes(tmp_path):
    path = _corners_alone(tmp_path / "mesh.stl", 3 * 20_000)
    tracemalloc.start()
    try:
        tris = thumb.load_mesh(path)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert tris.shape == (20_000, 3, 3)
    assert peak < path.stat().st_size + 3 * tris.nbytes


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("mesh.stl", b"solid s\nfacet\nvertex 0 0 " + b"x" * 100_000 + b"\n"),
        ("mesh.stl", b"solid s\nfacet\nvertex 0 0\n"),
        ("mesh.stl", b"solid s\nfacet\nvertex 0 0 0\n"),
        ("mesh.obj", b"v 0 0 " + b"x" * 100_000 + b"\n"),
        ("mesh.obj", b"v 0 0 0\nf 1 1 " + b"9" * 100_000 + b"\n"),
        ("mesh.obj", b"v 0 0 0\nf 1 1 2\n"),
        ("mesh.obj", b"v 0 0 0\nf 1 1 -2\n"),
        ("mesh.stl", b"\0" * 80),
    ],
    ids=[
        "stl-word",
        "stl-short-corner",
        "stl-one-corner",
        "obj-word",
        "obj-long-index",
        "obj-index-past",
        "obj-index-before",
        "stl-short-header",
    ],
)
def test_a_mesh_that_cannot_be_read_is_refused_in_words_of_its_own(tmp_path, name, text):
    """The parser's own words quote the text it could not read, which is the
    built code's to choose and reaches the person a critique is reported to."""
    (tmp_path / name).write_bytes(text)

    with pytest.raises(ValueError) as refused:
        thumb.load_mesh(tmp_path / name)

    assert str(refused.value) == f"{name} is not a mesh this can read"


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a file of no mode")
def test_a_mesh_that_cannot_be_opened_is_named_by_its_name_alone(tmp_path):
    path = _write_binary_stl(tmp_path / "mesh.stl")
    path.chmod(0)
    try:
        with pytest.raises(ValueError) as refused:
            thumb.load_mesh(path)
    finally:
        path.chmod(0o600)

    assert str(refused.value) == "mesh.stl cannot be read: Permission denied"


def test_a_mesh_that_is_not_there_to_weigh_is_named_by_its_name_alone(tmp_path):
    with pytest.raises(ValueError) as refused:
        thumb.load_meshes([tmp_path / "absent.stl"], most_bytes=100)

    assert str(refused.value) == "absent.stl cannot be read: No such file or directory"


@pytest.mark.parametrize(
    ("name", "line"),
    [
        ("mesh.obj", b"f\n"),
        ("mesh.obj", b"f 1 2\n"),
        ("mesh.obj", b"vt\n"),
        ("mesh.stl", b"\n"),
    ],
    ids=["bare-face", "two-corner-face", "texture", "stl-blank"],
)
def test_lines_that_hold_nothing_read_are_passed_over_without_being_read(tmp_path, name, line):
    """A few megabytes of lines that make no triangle cost seconds, read a line
    at a time, under any bound on triangles, as they never reach it. The bound
    here is a multiple of what the search takes, in CPU time, which a busy
    machine does not lengthen."""
    head = b"solid s\nfacet\n" if name == "mesh.stl" else b""
    path = tmp_path / name
    path.write_bytes(head + line * ((2 << 20) // len(line)))
    spent = time.thread_time()

    with pytest.raises(ValueError, match="no triangles"):
        thumb.render_views(path, size=64, most_drawn=100)

    assert time.thread_time() - spent < 0.5


@pytest.mark.parametrize("ending", [b"\r", b"\r\n"], ids=["cr", "crlf"])
def test_a_text_mesh_is_read_whatever_ends_its_lines(tmp_path, ending):
    obj = tmp_path / "mesh.obj"
    obj.write_bytes(_write_obj(tmp_path / "lf.obj").read_bytes().replace(b"\n", ending))
    stl = tmp_path / "mesh.stl"
    stl.write_bytes(_write_ascii_stl(tmp_path / "lf.stl").read_bytes().replace(b"\n", ending))

    assert thumb.load_mesh(obj).shape == (3, 3, 3)
    assert thumb.load_mesh(stl).shape == (4, 3, 3)


def test_meshes_are_read_no_further_than_the_triangles_drawn_between_them(tmp_path):
    first = _corners_alone(tmp_path / "first.stl", 3 * 6)
    second = _corners_alone(tmp_path / "second.stl", 3 * 5)

    with pytest.raises(thumb.DrawingTooLarge, match="more than 4 triangles"):
        thumb.load_meshes([first, second], most_drawn=10)


@pytest.mark.parametrize("render", ["views", "thumbnail"])
def test_a_drawing_reads_no_further_than_its_bound(tmp_path, render):
    path = _one_face(tmp_path / "mesh.obj", 400_000)
    tracemalloc.start()
    try:
        with pytest.raises(thumb.DrawingTooLarge):
            if render == "views":
                thumb.render_views(path, size=64, most_drawn=100)
            else:
                thumb.render_thumbnail(path, tmp_path / "out.png", size=64, most_drawn=100)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak < 3 * path.stat().st_size


def test_load_mesh_unknown_format_raises(tmp_path):
    p = tmp_path / "mesh.xyz"
    p.write_text("nope")
    with pytest.raises(ValueError):
        thumb.load_mesh(p)


def test_load_mesh_missing_file_raises(tmp_path):
    with pytest.raises((ValueError, FileNotFoundError)):
        thumb.load_mesh(tmp_path / "absent.stl")


# --------------------------------------------------------------------------- #
# rendering
# --------------------------------------------------------------------------- #


def _png_size(path: Path) -> tuple[int, int]:
    from PIL import Image

    with Image.open(path) as im:
        return im.size


def test_render_thumbnail_writes_png(tmp_path):
    stl = _write_binary_stl(tmp_path / "tet.stl")
    out = thumb.render_thumbnail(stl, tmp_path / "out" / "thumbnail.png", size=128)
    assert out == tmp_path / "out" / "thumbnail.png"
    data = out.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    assert _png_size(out) == (128, 128)


def test_render_thumbnail_draws_something(tmp_path):
    from PIL import Image

    stl = _write_ascii_stl(tmp_path / "tet.stl")
    out = thumb.render_thumbnail(stl, tmp_path / "thumbnail.png")
    with Image.open(out) as im:
        alpha = np.asarray(im.convert("RGBA"))[..., 3]
    # a real model renders opaque pixels on a transparent background
    assert (alpha > 0).any() and (alpha == 0).any()


def test_render_thumbnail_empty_mesh_raises(tmp_path):
    empty = tmp_path / "empty.stl"
    empty.write_bytes(b"\x00" * 80 + struct.pack("<I", 0))
    with pytest.raises((ValueError, RuntimeError)):
        thumb.render_thumbnail(empty, tmp_path / "thumbnail.png")


# --------------------------------------------------------------------------- #
# multi-body meshes (#43)
# --------------------------------------------------------------------------- #
#
# mm-scale multi-body Compounds (piston assembly, butt hinge) bake to a single
# STL whose triangles form several disjoint solids. The renderer must fit its
# camera to the union bbox so every body lands in frame — a fit against a
# single body would push its siblings off-canvas.


def _cube_tris(center, half):
    """12 triangles of an axis-aligned cube (winding irrelevant: no culling)."""
    x, y, z = center
    v = [
        (x + sx * half, y + sy * half, z + sz * half)
        for sx in (-1, 1)
        for sy in (-1, 1)
        for sz in (-1, 1)
    ]
    quads = [
        (0, 1, 3, 2),
        (4, 6, 7, 5),  # -x / +x
        (0, 4, 5, 1),
        (2, 3, 7, 6),  # -y / +y
        (0, 2, 6, 4),
        (1, 5, 7, 3),  # -z / +z
    ]
    tris = []
    for a, b, c, d in quads:
        tris.append((v[a], v[b], v[c]))
        tris.append((v[a], v[c], v[d]))
    return tris


# Two 10 mm cubes 60 mm apart — a mm-scale two-body assembly stand-in.
_BODY_A = _cube_tris((0.0, 0.0, 0.0), 5.0)
_BODY_B = _cube_tris((60.0, 0.0, 0.0), 5.0)


def _projected_px(all_tris, body_tris, size):
    """Final-image pixel coords of body vertices, mirroring render_software."""
    basis = thumb.isometric_basis()
    xy_all = (np.asarray(all_tris, float).reshape(-1, 3) @ basis.T)[:, :2]
    lo, hi = xy_all.min(axis=0), xy_all.max(axis=0)
    extent = float(max((hi - lo).max(), 1e-9))
    canvas = size * thumb._SUPERSAMPLE
    scale = canvas * (1 - 2 * thumb._MARGIN) / extent
    pts = (np.asarray(body_tris, float).reshape(-1, 3) @ basis.T)[:, :2]
    pts = (pts - (lo + hi) / 2) * scale
    pts[:, 1] *= -1
    pts += canvas / 2
    return pts / thumb._SUPERSAMPLE


def _opaque_alpha(png_path: Path) -> np.ndarray:
    from PIL import Image

    with Image.open(png_path) as im:
        return np.asarray(im.convert("RGBA"))[..., 3] > 0


def test_load_mesh_multi_solid_ascii_stl(tmp_path):
    """ASCII STLs may carry several `solid` blocks — all must be loaded."""
    blocks = []
    for name, dx in (("a", 0.0), ("b", 3.0)):
        lines = [f"solid {name}"]
        for tri in _TET_TRIS:
            lines.append("  facet normal 0 0 0")
            lines.append("    outer loop")
            for v in tri:
                lines.append(f"      vertex {v[0] + dx} {v[1]} {v[2]}")
            lines.append("    endloop")
            lines.append("  endfacet")
        lines.append(f"endsolid {name}")
        blocks.append("\n".join(lines))
    p = tmp_path / "two.stl"
    p.write_text("\n".join(blocks))
    tris = thumb.load_mesh(p)
    assert tris.shape == (8, 3, 3)
    assert tris[..., 0].max() == 4.0  # second solid's offset survived


def test_render_thumbnail_multibody_all_bodies_in_frame(tmp_path):
    size = 192
    stl = _write_binary_stl(tmp_path / "assembly.stl", tris=_BODY_A + _BODY_B)
    out = thumb.render_thumbnail(stl, tmp_path / "thumbnail.png", size=size)
    opaque = _opaque_alpha(out)
    assert opaque.any()

    # camera fitted to the union bbox: nothing clips the canvas border
    assert not opaque[0].any() and not opaque[-1].any()
    assert not opaque[:, 0].any() and not opaque[:, -1].any()

    # the opaque footprint matches the union-projected bbox. A fit against a
    # single body instead of the union magnifies that body until it blankets
    # the frame — the per-body region checks below would then false-pass, but
    # this bbox comparison catches the skew.
    pad = 5  # LANCZOS ring + rounding
    all_tris = _BODY_A + _BODY_B
    px_all = _projected_px(all_tris, all_tris, size)
    ys, xs = np.where(opaque)
    assert abs(xs.min() - px_all[:, 0].min()) <= pad
    assert abs(xs.max() - px_all[:, 0].max()) <= pad
    assert abs(ys.min() - px_all[:, 1].min()) <= pad
    assert abs(ys.max() - px_all[:, 1].max()) <= pad

    # opaque pixels exist inside each body's own projected footprint
    for body in (_BODY_A, _BODY_B):
        px = _projected_px(_BODY_A + _BODY_B, body, size)
        x0, y0 = np.floor(px.min(axis=0)).astype(int)
        x1, y1 = np.ceil(px.max(axis=0)).astype(int)
        assert 0 <= x0 <= x1 < size and 0 <= y0 <= y1 < size
        assert opaque[y0 : y1 + 1, x0 : x1 + 1].any(), "body missing from frame"


def test_render_thumbnail_multibody_bodies_render_separately(tmp_path):
    """Both cubes appear as distinct blobs with background between them."""
    size = 192
    stl = _write_binary_stl(tmp_path / "assembly.stl", tris=_BODY_A + _BODY_B)
    out = thumb.render_thumbnail(stl, tmp_path / "thumbnail.png", size=size)
    opaque = _opaque_alpha(out)

    # LANCZOS downscale of the supersampled canvas rings a few pixels past
    # each blob's true edge — pad the projected bboxes before gap-checking.
    pad = 4
    px_a = _projected_px(_BODY_A + _BODY_B, _BODY_A, size)
    px_b = _projected_px(_BODY_A + _BODY_B, _BODY_B, size)
    a_right = int(np.ceil(px_a[:, 0].max())) + pad
    b_left = int(np.floor(px_b[:, 0].min())) - pad
    assert a_right < b_left  # fixtures project to disjoint x-ranges
    gap = opaque[:, a_right + 1 : b_left]
    assert gap.size > 0 and not gap.any()


def test_renderer_chain_falls_back(tmp_path, monkeypatch):
    """A failing (e.g. GL) renderer ahead of the software one is skipped."""
    calls = []

    def broken(tris, out_path, size):
        calls.append("broken")
        raise RuntimeError("no GL context")

    monkeypatch.setattr(thumb, "RENDERERS", [broken, *thumb.RENDERERS])
    out = thumb.render_thumbnail(
        _write_binary_stl(tmp_path / "tet.stl"), tmp_path / "thumbnail.png"
    )
    assert calls == ["broken"]
    assert out.exists() and out.read_bytes()[:4] == b"\x89PNG"


def test_renderer_chain_all_fail_raises(tmp_path, monkeypatch):
    def broken(tris, out_path, size):
        raise RuntimeError("boom")

    monkeypatch.setattr(thumb, "RENDERERS", [broken])
    with pytest.raises(RuntimeError):
        thumb.render_thumbnail(_write_binary_stl(tmp_path / "tet.stl"), tmp_path / "thumbnail.png")


def test_render_item_thumbnail_refuses_a_mesh_outside_the_item(tmp_path):
    """The refusal comes before the existence check, so no mesh is needed."""
    from cadless.catalog.manifest import CatalogManifest

    step = {"index": 1, "instruction": "s", "code": "steps/01.py", "artifacts": {"stl": "../a.stl"}}
    manifest = CatalogManifest.model_validate({"id": "h", "name": "H", "steps": [step]})
    with pytest.raises(ValueError, match="inside the item directory"):
        thumb.render_item_thumbnail(tmp_path, manifest)


def _item_with(tmp_path: Path, artifacts: dict[str, str]):
    from cadless.catalog.manifest import CatalogManifest

    step = {"index": 1, "instruction": "s", "code": "steps/01.py", "artifacts": artifacts}
    return CatalogManifest.model_validate({"id": "h", "name": "H", "steps": [step]})


def test_render_item_thumbnail_reads_the_final_step_mesh(tmp_path):
    (tmp_path / "artifacts" / "01").mkdir(parents=True)
    _write_binary_stl(tmp_path / "artifacts" / "01" / "model.stl")
    manifest = _item_with(tmp_path, {"stl": "artifacts/01/model.stl"})
    assert thumb.render_item_thumbnail(tmp_path, manifest) == "artifacts/thumbnail.png"
    assert (tmp_path / "artifacts" / "thumbnail.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_render_item_thumbnail_draws_the_first_part_of_a_step_built_as_several(tmp_path):
    """A listing gets one picture, and it is the first part's.

    The later parts are not meshes, so drawing either of them fails; and the
    keys are listed out of part order, so the first one listed is not the first
    part.
    """
    (tmp_path / "artifacts" / "01").mkdir(parents=True)
    _write_binary_stl(tmp_path / "artifacts" / "01" / "base.stl")
    for name in ("arm.stl", "pin.stl"):
        (tmp_path / "artifacts" / "01" / name).write_text("not a mesh")
    manifest = _item_with(
        tmp_path,
        {
            "stl:2": "artifacts/01/pin.stl",
            "stl": "artifacts/01/base.stl",
            "stl:1": "artifacts/01/arm.stl",
        },
    )

    assert thumb.render_item_thumbnail(tmp_path, manifest) == "artifacts/thumbnail.png"
    assert (tmp_path / "artifacts" / "thumbnail.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_render_item_thumbnail_reads_a_step_that_names_no_stl(tmp_path):
    """A kind the final step does not name at all is passed over, not looked up."""
    (tmp_path / "artifacts" / "01").mkdir(parents=True)
    _write_obj(tmp_path / "artifacts" / "01" / "model.obj")
    manifest = _item_with(tmp_path, {"obj": "artifacts/01/model.obj"})
    assert thumb.render_item_thumbnail(tmp_path, manifest) == "artifacts/thumbnail.png"
    assert (tmp_path / "artifacts" / "thumbnail.png").exists()


def test_render_item_thumbnail_falls_through_to_the_next_mesh_kind(tmp_path):
    """An stl the manifest names but the item lacks is skipped in favour of the obj."""
    (tmp_path / "artifacts" / "01").mkdir(parents=True)
    _write_obj(tmp_path / "artifacts" / "01" / "model.obj")
    manifest = _item_with(
        tmp_path, {"stl": "artifacts/01/model.stl", "obj": "artifacts/01/model.obj"}
    )
    assert thumb.render_item_thumbnail(tmp_path, manifest) == "artifacts/thumbnail.png"
    assert (tmp_path / "artifacts" / "thumbnail.png").exists()


# --------------------------------------------------------------------------- #
# named views
# --------------------------------------------------------------------------- #
#
# One isometric view cannot show a back face or a far-side hole, so a reviewer
# comparing a solid against a request needs several. A *set* of views is only
# comparable when three things hold, and each is pinned below: one frame per
# requested view, one shared scale across the set, and shading that stays with
# the model instead of rotating with the camera.


def _decode(png: bytes):
    from io import BytesIO

    from PIL import Image

    with Image.open(BytesIO(png)) as im:
        return np.asarray(im.convert("RGBA"))


def _alpha_bbox(png: bytes) -> tuple[int, int]:
    """(width, height) in pixels of a PNG blob's opaque region."""
    opaque = _decode(png)[..., 3] > 0
    rows, cols = np.flatnonzero(opaque.any(axis=1)), np.flatnonzero(opaque.any(axis=0))
    if rows.size == 0:
        return (0, 0)
    return (int(cols[-1] - cols[0] + 1), int(rows[-1] - rows[0] + 1))


def _interior_rgb(png: bytes) -> tuple[int, int, int]:
    """The most common fully-opaque colour — edge pixels are antialiased."""
    arr = _decode(png)
    interior = arr[..., :3][arr[..., 3] == 255]
    assert interior.size, "nothing was drawn"
    vals, counts = np.unique(interior.reshape(-1, 3), axis=0, return_counts=True)
    return tuple(int(v) for v in vals[counts.argmax()])


def _box_tris(half):
    """Axis-aligned box triangles with per-axis half-extents."""
    return np.asarray(_cube_tris((0.0, 0.0, 0.0), 1.0), dtype=float) * np.asarray(half, dtype=float)


def test_view_names_mirror_the_viewport():
    """The renderer and the interactive viewport must name views alike.

    They cannot share the direction vectors — one space is Z-up and the other
    Y-up — so this assertion is the only thing holding the vocabulary together.
    Drift is quiet in both directions: a capture labelled with a word the
    viewport never uses, or a viewport button the renderer cannot answer, is a
    mismatch that no type check on either side can see.
    """
    if not _MATH_TS.exists():  # pragma: no cover — frontend absent
        pytest.skip(f"{_MATH_TS} not present")
    declaration = re.search(r"export type ViewName\s*=\s*([^;]+);", _MATH_TS.read_text())
    assert declaration, "ViewName declaration not found"
    assert set(re.findall(r'"([a-z]+)"', declaration.group(1))) == set(thumb.VIEW_EYES)


def test_view_order_covers_every_view_exactly_once():
    """The order a count slices must reach every view and repeat none.

    A name in the map but missing from the order is unreachable however high
    the count goes; a name in the order but missing from the map raises only
    once someone raises the count that far.
    """
    assert sorted(thumb.VIEW_ORDER) == sorted(thumb.VIEW_EYES)
    assert len(set(thumb.VIEW_ORDER)) == len(thumb.VIEW_ORDER)
    assert thumb.DEFAULT_VIEWS == thumb.VIEW_ORDER[: len(thumb.DEFAULT_VIEWS)]


# Two boxes side by side whose tops stand at different heights. From above both
# tops face the light alike, so a flat-shaded top view gives them one colour and
# the step between them disappears.
_STEPPED = _cube_tris((0.0, 0.0, 0.0), 5.0) + _cube_tris((10.0, 0.0, -2.0), 5.0)


def _cylinder_tris(radius: float, height: float, segments: int):
    """A closed Z-axis cylinder as a mesher draws one: flat side facets meeting at
    a few degrees, and fan caps."""
    ring = [
        (radius * np.cos(2 * np.pi * k / segments), radius * np.sin(2 * np.pi * k / segments))
        for k in range(segments)
    ]
    tris = []
    for k in range(segments):
        (x0, y0), (x1, y1) = ring[k], ring[(k + 1) % segments]
        low0, low1, high1, high0 = (x0, y0, 0.0), (x1, y1, 0.0), (x1, y1, height), (x0, y0, height)
        tris += [(low0, low1, high1), (low0, high1, high0)]
        tris += [((0.0, 0.0, 0.0), low1, low0), ((0.0, 0.0, height), high0, high1)]
    return tris


def _middle_row(tris, view: str, edges: bool) -> np.ndarray:
    """Brightness along the middle row of one view of ``tris``, inside its outline."""
    png = thumb.render_bytes(
        np.asarray(tris, float), 384, basis=thumb._view_basis(view), edges=edges
    )
    row = _decode(png)[192]
    opaque = np.nonzero(row[:, 3] == 255)[0]
    return row[opaque.min() + 4 : opaque.max() - 3, :3].astype(int).sum(axis=1)


def test_edge_lines_draw_a_step_the_shading_cannot_show():
    """The case a reader of the critique's pictures needs the line for: a
    counterbore's floor takes the colour of the face around it, so the step
    between them shows only as a line."""
    plain, lined = _middle_row(_STEPPED, "top", False), _middle_row(_STEPPED, "top", True)

    assert plain.max() - plain.min() < 30, "the step already shows without lines"
    assert lined.min() < plain.min() - 100


def test_edge_lines_leave_a_curved_surface_smooth():
    """A mesher draws a cylinder's side as flat facets meeting a few degrees
    apart; a line at every one of those would stripe the side with edges the part
    does not have."""
    cylinder = _cylinder_tris(5.0, 10.0, 64)
    plain, lined = _middle_row(cylinder, "front", False), _middle_row(cylinder, "front", True)

    # Pixel by pixel: the side's own shading runs dark towards its outline, so a
    # line there can be no darker than the darkest face in the row.
    assert (plain - lined).max() < 30


# A cube inside a larger one: from the front, the outer cube's face hides the inner
# cube and every crease on it.
_NESTED = _cube_tris((0.0, 0.0, 0.0), 5.0) + _cube_tris((0.0, 0.0, 0.0), 2.0)


def test_edge_lines_stay_behind_the_faces_that_hide_them():
    """A crease behind a nearer face is not drawn through it: the reviewer is told
    that a feature inside a closed part shows in no view, and a line showing one
    through a wall would say otherwise."""
    plain, lined = _middle_row(_NESTED, "front", False), _middle_row(_NESTED, "front", True)

    assert (plain - lined).max() < 30


# Two cubes side by side with flush tops: from above, one flat face to the eye.
_FLUSH = _cube_tris((0.0, 0.0, 0.0), 5.0) + _cube_tris((10.0, 0.0, 0.0), 5.0)


def test_edge_lines_mark_where_two_parts_meet():
    """Where parts drawn together meet, an edge is shared by more than two facets.
    It is drawn even where the faces either side lie flat, so the seam between two
    parts shows."""
    plain, lined = _middle_row(_FLUSH, "top", False), _middle_row(_FLUSH, "top", True)

    assert plain.max() - plain.min() < 30, "the seam already shows without lines"
    assert lined.min() < plain.min() - 100


def _unit_normals(tris: np.ndarray) -> np.ndarray:
    cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    length = np.linalg.norm(cross, axis=1, keepdims=True)
    return np.divide(cross, length, out=np.zeros_like(cross), where=length > 0)


# A flat square in two triangles, with a facet of no area lying along their shared
# diagonal, as a mesher leaves one at a pole or a cone's tip.
_SLIVERED = np.asarray(
    [
        ((0.0, 0.0, 0.0), (10.0, 0.0, 0.0), (10.0, 10.0, 0.0)),
        ((0.0, 0.0, 0.0), (10.0, 10.0, 0.0), (0.0, 10.0, 0.0)),
        ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (10.0, 10.0, 0.0)),
    ]
)


def test_a_45_degree_fold_is_a_crease():
    """A 45-degree chamfer meets the faces either side at a 45-degree fold; the
    lines exist so the reviewer can find such an edge, so that fold has to count."""
    s = 10.0 * np.sqrt(0.5)
    folded = np.asarray(
        [
            ((0.0, 0.0, 0.0), (10.0, 0.0, 0.0), (5.0, 10.0, 0.0)),
            ((10.0, 0.0, 0.0), (0.0, 0.0, 0.0), (5.0, -s, -s)),
        ]
    )
    lines = thumb._creases(folded, _unit_normals(folded))

    assert lines[0, 0] and lines[1, 0]


def test_a_facet_wound_the_other_way_makes_no_crease():
    """Facets are compared without regard to which way each is wound, as they are
    shaded: a flat face whose triangles disagree on winding is still flat."""
    flat = np.asarray(
        [
            ((0.0, 0.0, 0.0), (10.0, 0.0, 0.0), (10.0, 10.0, 0.0)),
            ((0.0, 0.0, 0.0), (0.0, 10.0, 0.0), (10.0, 10.0, 0.0)),
        ]
    )
    lines = thumb._creases(flat, _unit_normals(flat))

    assert not lines[0, 2] and not lines[1, 2]


def test_a_facet_with_no_area_makes_no_crease():
    """A facet with no area has no direction to compare: it neither turns the flat
    diagonal it lies along into a crease nor draws a line of its own."""
    lines = thumb._creases(_SLIVERED, _unit_normals(_SLIVERED))

    assert not lines[0, 2] and not lines[1, 0], "the flat diagonal was drawn"
    assert not lines[2].any()


def test_render_views_draws_edge_lines_when_asked(tmp_path):
    """``render_views`` is what the critique's renderer calls, so the option has
    to reach every frame it draws."""
    stl = _write_binary_stl(tmp_path / "stepped.stl", tris=_STEPPED)

    lined = thumb.render_views(stl, ("top", "front"), size=128, edges=True)
    plain = thumb.render_views(stl, ("top", "front"), size=128)

    assert all(a != b for (_, a), (_, b) in zip(lined, plain, strict=True))


def test_a_render_draws_no_edge_lines_unless_asked():
    """Thumbnails and the guide's drawings keep their look; the lines are asked for."""
    tris = np.asarray(_STEPPED, float)
    top = thumb._view_basis("top")

    assert thumb.render_bytes(tris, 128, basis=top) == thumb.render_bytes(
        tris, 128, basis=top, edges=False
    )


def test_render_views_returns_a_png_per_view(tmp_path):
    stl = _write_binary_stl(tmp_path / "tet.stl")
    shots = thumb.render_views(stl, ("front", "right", "top", "iso"), size=96)
    assert [name for name, _ in shots] == ["front", "right", "top", "iso"]
    for _, png in shots:
        assert png[:8] == b"\x89PNG\r\n\x1a\n"
    from io import BytesIO

    from PIL import Image

    for _, png in shots:
        with Image.open(BytesIO(png)) as im:
            assert im.size == (96, 96)


def test_render_views_rejects_an_unknown_view(tmp_path):
    stl = _write_binary_stl(tmp_path / "tet.stl")
    with pytest.raises(ValueError):
        thumb.render_views(stl, ("sideways",), size=64)


def test_several_parts_render_as_the_one_model_they_form(tmp_path):
    """Parts handed in together are one subject, drawn where they already sit.

    The strong form of the claim: the pair must come out byte-for-byte as a
    single file holding both, because a build exports its parts already
    positioned. The second assertion is what stops the first passing vacuously
    -- the two cubes are far apart, so part 0 alone cannot resemble the whole,
    and a renderer that read only the first mesh would satisfy neither.
    """
    left = _cube_tris((0.0, 0.0, 0.0), 5.0)
    right = _cube_tris((20.0, 0.0, 0.0), 5.0)
    first = _write_binary_stl(tmp_path / "model_p0.stl", left)
    second = _write_binary_stl(tmp_path / "model_p1.stl", right)
    whole = _write_binary_stl(tmp_path / "whole.stl", left + right)

    assert thumb.render_views([first, second], ("iso",), size=96) == thumb.render_views(
        whole, ("iso",), size=96
    )
    assert thumb.render_views([first], ("iso",), size=96) != thumb.render_views(
        whole, ("iso",), size=96
    )


def test_render_views_refuses_an_empty_set_of_parts():
    """Nothing to draw is a refusal, not a blank frame filed against the model.

    Matched on the message: numpy refuses to concatenate nothing on its own, so
    an assertion that only asks for ``ValueError`` passes whether this module
    refuses or merely falls through to the library.
    """
    with pytest.raises(ValueError, match="no mesh to render"):
        thumb.render_views([], ("iso",), size=64)


def test_render_views_refuses_more_parts_than_it_will_draw_together(tmp_path):
    """The ceiling is stated here rather than left to the export budget to imply.

    None of these paths exists, which is the assertion: the count is taken before
    anything is read, so a refusal costs nothing and reads nothing. A ceiling
    applied after loading would raise about a missing file instead.
    """
    too_many = [tmp_path / f"model_p{i}.stl" for i in range(thumb.MAX_COMPOSITE_PARTS + 1)]
    with pytest.raises(thumb.DrawingTooLarge, match="too many parts"):
        thumb.render_views(too_many, ("iso",), size=64)


def test_render_views_draws_right_up_to_the_ceiling(tmp_path):
    """Off by one here is a review that silently declines on a legitimate split."""
    parts = [
        _write_binary_stl(tmp_path / f"model_p{i}.stl", _cube_tris((i * 2.0, 0.0, 0.0), 0.5))
        for i in range(thumb.MAX_COMPOSITE_PARTS)
    ]

    assert [name for name, _ in thumb.render_views(parts, ("iso",), size=64)] == ["iso"]


def _two_parts(tmp_path) -> tuple[list, int]:
    parts = [
        _write_binary_stl(tmp_path / f"model_p{i}.stl", _cube_tris((i * 2.0, 0.0, 0.0), 0.5))
        for i in range(2)
    ]
    return parts, sum(Path(part).stat().st_size for part in parts)


def test_render_views_reads_no_mesh_past_its_bound(tmp_path, monkeypatch):
    """Weighed before anything is read, as a caller drawing what a stranger's
    code built, in a process that serves others, needs."""
    parts, held = _two_parts(tmp_path)
    read: list = []
    real = thumb.load_mesh
    monkeypatch.setattr(
        thumb, "load_mesh", lambda path, **bound: read.append(path) or real(path, **bound)
    )

    with pytest.raises(ValueError, match=f"past {held - 1}"):
        thumb.render_views(parts, ("iso",), size=64, most_bytes=held - 1)

    assert read == []


def test_render_views_draws_meshes_within_its_bound(tmp_path):
    parts, held = _two_parts(tmp_path)

    assert [name for name, _ in thumb.render_views(parts, ("iso",), size=64, most_bytes=held)] == [
        "iso"
    ]


def _drawn(monkeypatch) -> list:
    drawn: list = []
    real = thumb.render_bytes
    monkeypatch.setattr(
        thumb, "render_bytes", lambda tris, *a, **k: drawn.append(len(tris)) or real(tris, *a, **k)
    )
    return drawn


def test_render_views_draws_no_frame_past_its_bound_on_the_model(tmp_path, monkeypatch):
    """Two cubes of 12 triangles each are 24 triangles to draw from: the second
    is refused as it is read, past what the first left of the bound."""
    parts, _ = _two_parts(tmp_path)
    drawn = _drawn(monkeypatch)

    with pytest.raises(thumb.DrawingTooLarge, match="12 triangles to draw, past 11"):
        thumb.render_views(parts, ("iso", "front"), size=64, most_drawn=23)

    assert drawn == []


def test_render_views_holds_the_model_to_its_bound_not_every_view_of_it(tmp_path):
    """Four views of the same 24 triangles hold 24 in memory: counted per view,
    they were 96, which refused the critique of an ordinary build."""
    parts, _ = _two_parts(tmp_path)
    views = thumb.render_views(parts, thumb.DEFAULT_VIEWS, size=64, most_drawn=24)

    assert [name for name, _ in views] == list(thumb.DEFAULT_VIEWS)


def test_projected_window_is_the_window_of_every_drawing_together():
    """Read one at a time, the drawings are still fitted as one: a guide's
    frames share a window so a part keeps its size and its place."""
    basis = thumb.isometric_basis()
    drawings = [
        np.asarray(_cube_tris(c, h)) for c, h in (((0.0, 0.0, 0.0), 5.0), ((40.0, 0.0, 9.0), 2.0))
    ]
    together = np.concatenate(drawings)

    extent, centre = thumb.projected_window(iter(drawings), basis)

    assert extent == pytest.approx(thumb.projected_extent(together, basis))
    assert centre == pytest.approx(thumb.projected_centre(together, basis))


def test_the_drawing_bounds_are_the_ones_the_pipeline_guide_states():
    """Policy lock: whoever runs the API sizes it by what the guide says a
    drawing may hold and take; changed in one place alone, the other misleads."""
    stated = (Path(__file__).resolve().parents[1] / "docs" / "pipeline.md").read_text()

    assert (thumb.DRAWN_MOST_TRIANGLES, thumb.DRAWN_MOST_SECONDS) == (200_000, 20.0)
    assert "no more than 200,000 triangles" in stated
    assert "no more than 20 CPU seconds" in stated


def test_render_thumbnail_draws_nothing_past_its_bound_on_what_is_drawn(tmp_path):
    stl = _write_binary_stl(tmp_path / "tet.stl")

    with pytest.raises(thumb.DrawingTooLarge, match="past 3"):
        thumb.render_thumbnail(stl, tmp_path / "out.png", most_drawn=3)

    assert not (tmp_path / "out.png").exists()
    assert thumb.render_thumbnail(stl, tmp_path / "out.png", most_drawn=4).exists()


def test_render_item_thumbnail_holds_its_drawing_to_its_bound(tmp_path):
    (tmp_path / "artifacts" / "01").mkdir(parents=True)
    _write_binary_stl(tmp_path / "artifacts" / "01" / "model.stl")
    manifest = _item_with(tmp_path, {"stl": "artifacts/01/model.stl"})

    with pytest.raises(thumb.DrawingTooLarge):
        thumb.render_item_thumbnail(tmp_path, manifest, most_drawn=3)


def test_render_views_holds_one_mesh_to_its_bound(tmp_path):
    stl = _write_binary_stl(tmp_path / "tet.stl")

    with pytest.raises(ValueError, match="past"):
        thumb.render_views(stl, ("iso",), size=64, most_bytes=Path(stl).stat().st_size - 1)


def test_top_and_bottom_are_not_degenerate(tmp_path):
    """A pure top view is where the naive basis divides by a zero cross product."""
    stl = _write_binary_stl(tmp_path / "tet.stl")
    for name, png in thumb.render_views(stl, ("top", "bottom"), size=96):
        assert _alpha_bbox(png) != (0, 0), f"{name} drew nothing"


def test_top_and_bottom_differ(tmp_path):
    """They are mirror images, so an asymmetric model must not render alike."""
    stl = _write_binary_stl(tmp_path / "tet.stl")
    shots = dict(thumb.render_views(stl, ("top", "bottom"), size=96))
    assert shots["top"] != shots["bottom"]


def test_views_share_one_scale(tmp_path):
    """A 40x10x10 box: front spans X, right spans Y, and both span the same Z.

    Fitted per view the box would fill each frame and the two heights would
    diverge by the aspect ratio; fitted once across the set they match, which
    is what makes the four frames readable as one object.
    """
    stl = _write_binary_stl(tmp_path / "box.stl", _box_tris((20.0, 5.0, 5.0)))
    shots = dict(thumb.render_views(stl, ("front", "right"), size=256))
    w_front, h_front = _alpha_bbox(shots["front"])
    w_right, h_right = _alpha_bbox(shots["right"])
    assert abs(h_front - h_right) <= 2, (h_front, h_right)
    assert w_front > 3 * w_right, (w_front, w_right)


def test_shading_stays_with_the_model(tmp_path):
    """One facet keeps its colour across views.

    With the light in view space every view is lit identically relative to the
    camera, so a facet changes shade as the camera moves and the set carries no
    orientation cue. In world space the facet's colour is a property of the
    facet.
    """
    facet = [((0.0, 0.0, 0.0), (1.0, 0.0, 0.3), (0.0, 1.0, 0.6))]
    stl = _write_binary_stl(tmp_path / "facet.stl", facet)
    shots = dict(thumb.render_views(stl, ("top", "iso"), size=128))
    assert _interior_rgb(shots["top"]) == _interior_rgb(shots["iso"])


def test_thumbnail_path_and_a_lone_iso_view_agree(tmp_path):
    """One view fits its own extent, so the two paths must produce one image.

    This is what keeps the generalisation from quietly moving the thumbnail
    the publish path renders: the shared-extent code has to reduce to the
    single-view case exactly.
    """
    stl = _write_binary_stl(tmp_path / "tet.stl")
    out = thumb.render_thumbnail(stl, tmp_path / "thumbnail.png", size=128)
    iso = dict(thumb.render_views(stl, ("iso",), size=128))["iso"]
    assert out.read_bytes() == iso


def _ticking(monkeypatch) -> list:
    """A CPU clock that reads one second later each time it is read."""
    reads: list = []

    def tick() -> float:
        reads.append(len(reads))
        return float(len(reads) - 1)

    monkeypatch.setattr(thumb.time, "thread_time", tick)
    return reads


def test_render_views_holds_every_frame_to_one_time(tmp_path, monkeypatch):
    """Two frames of 24 triangles each read the clock once each, at 1 s and at
    2 s. Each fits a second and a half on its own; the two together do not."""
    parts, _ = _two_parts(tmp_path)
    _ticking(monkeypatch)

    with pytest.raises(thumb.DrawingTooLarge, match="past its time"):
        thumb.render_views(parts, ("iso", "front"), size=64, most_seconds=1.5)


def test_render_views_draws_every_frame_within_its_time(tmp_path, monkeypatch):
    parts, _ = _two_parts(tmp_path)
    _ticking(monkeypatch)

    views = thumb.render_views(parts, ("iso", "front"), size=64, most_seconds=2.0)

    assert [name for name, _ in views] == ["iso", "front"]


def test_one_frame_stops_part_way_past_its_time(tmp_path, monkeypatch):
    """A frame can take its whole time alone, so the clock is read as it paints:
    200 triangles would read it at 0, 64, 128 and 192 painted; the read at 128
    is past 2.5 s."""
    rng = np.random.default_rng(0)
    stl = _write_binary_stl(tmp_path / "many.stl", rng.random((200, 3, 3)))
    _ticking(monkeypatch)

    with pytest.raises(thumb.DrawingTooLarge, match="128 triangles into a frame"):
        thumb.render_views(stl, ("iso",), size=64, most_seconds=2.5)


def test_render_thumbnail_stops_past_its_time_and_tries_no_other_renderer(tmp_path, monkeypatch):
    stl = _write_binary_stl(tmp_path / "tet.stl")
    tried: list = []
    monkeypatch.setattr(
        thumb, "RENDERERS", [thumb.render_software, lambda *a, **k: tried.append(a)]
    )

    with pytest.raises(thumb.DrawingTooLarge):
        thumb.render_thumbnail(stl, tmp_path / "out.png", most_seconds=-1.0)

    assert tried == []
    assert not (tmp_path / "out.png").exists()


def test_render_item_thumbnail_holds_its_drawing_to_its_time(tmp_path):
    (tmp_path / "artifacts" / "01").mkdir(parents=True)
    _write_binary_stl(tmp_path / "artifacts" / "01" / "model.stl")
    manifest = _item_with(tmp_path, {"stl": "artifacts/01/model.stl"})

    with pytest.raises(thumb.DrawingTooLarge):
        thumb.render_item_thumbnail(tmp_path, manifest, most_seconds=-1.0)


def test_meshes_weighed_before_reading_are_weighed_without_following_a_link(tmp_path):
    """Followed to weigh it, a link that points nowhere raised before the reader
    could refuse it, and a caller that reads a refusal as "not drawn" failed."""
    (tmp_path / "model_p0.stl").symlink_to(tmp_path / "missing.stl")

    with pytest.raises(ValueError, match="model_p0.stl is a link"):
        thumb.load_meshes([tmp_path / "model_p0.stl"], most_bytes=1_000)


def test_a_link_where_the_picture_goes_is_replaced_not_written_through(tmp_path):
    secret = tmp_path / "secret"
    secret.write_bytes(b"kept")
    out = tmp_path / "thumbnail.png"
    out.symlink_to(secret)

    thumb.render_software(np.asarray(_box_tris((1.0, 1.0, 1.0))), out, 32)

    assert secret.read_bytes() == b"kept"
    assert not out.is_symlink()
    assert out.read_bytes().startswith(b"\x89PNG")


def test_a_picture_is_drawn_into_a_directory_its_caller_linked(tmp_path):
    """The directory is the caller's to place, an operator's link included."""
    real = tmp_path / "real"
    real.mkdir()
    (tmp_path / "out").symlink_to(real)

    thumb.render_software(np.asarray(_box_tris((1.0, 1.0, 1.0))), tmp_path / "out" / "a.png", 32)

    assert (real / "a.png").read_bytes().startswith(b"\x89PNG")
