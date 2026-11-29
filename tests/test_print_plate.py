"""Laying a multi-part version's parts out on one plate, and writing the plate.

The parts arrive as the exporter writes them: one binary STL each, with the
part's assembled position baked in, so a part can sit anywhere, including well
past the bed. Every case reads the 3MF back and checks it as the slicer will
receive it.
"""

from __future__ import annotations

import struct
import zipfile
from pathlib import Path
from xml.etree import ElementTree

import pytest

from cadless import print_plate
from cadless.printer_profile import BuildVolume

NS = {"m": "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"}
BED = BuildVolume(width=210.0, depth=200.0, height=195.0)


def _box(path: Path, origin, size) -> str:
    """A closed box as a binary STL, its lowest corner at ``origin``."""
    (x0, y0, z0), (w, d, h) = origin, size
    corner = [(x0 + i * w, y0 + j * d, z0 + k * h) for k in (0, 1) for j in (0, 1) for i in (0, 1)]
    faces = [(0, 2, 1), (1, 2, 3), (4, 5, 6), (5, 7, 6), (0, 1, 4), (1, 5, 4)]
    faces += [(2, 6, 3), (3, 6, 7), (0, 4, 2), (2, 4, 6), (1, 3, 5), (3, 7, 5)]
    body = b"".join(
        struct.pack("<12fH", 0, 0, 0, *corner[a], *corner[b], *corner[c], 0) for a, b, c in faces
    )
    path.write_bytes(b"\0" * 80 + struct.pack("<I", len(faces)) + body)
    return str(path)


def _objects(plate: str) -> dict[str, list[tuple[float, float, float]]]:
    """Each object's name and its vertices, as the 3MF holds them."""
    with zipfile.ZipFile(plate) as z:
        assert {"[Content_Types].xml", "_rels/.rels", "3D/3dmodel.model"} <= set(z.namelist())
        root = ElementTree.fromstring(z.read("3D/3dmodel.model"))
    assert root.get("unit") == "millimeter"
    objects = {}
    for obj in root.iterfind("m:resources/m:object", NS):
        points = [
            (float(v.get("x")), float(v.get("y")), float(v.get("z")))
            for v in obj.iterfind("m:mesh/m:vertices/m:vertex", NS)
        ]
        count = len(points)
        for t in obj.iterfind("m:mesh/m:triangles/m:triangle", NS):
            assert all(0 <= int(t.get(k)) < count for k in ("v1", "v2", "v3"))
        objects[obj.get("name")] = points
    items = [i.get("objectid") for i in root.iterfind("m:build/m:item", NS)]
    assert len(items) == len(objects)
    return objects


def _extent(points):
    xs, ys, zs = zip(*points, strict=True)
    return min(xs), min(ys), min(zs), max(xs), max(ys), max(zs)


def test_two_parts_become_two_named_objects_lying_on_the_bed(tmp_path):
    base = _box(tmp_path / "model_p0.stl", (-50, 400, 30), (40, 30, 10))
    lid = _box(tmp_path / "model_p1.stl", (300, 300, 300), (20, 25, 5))
    out = str(tmp_path / "plate.3mf")

    assert print_plate.make_plate([base, lid], ["base", "lid"], BED, out) is None

    objects = _objects(out)
    assert list(objects) == ["base", "lid"]
    for name, size in (("base", (40, 30, 10)), ("lid", (20, 25, 5))):
        x0, y0, z0, x1, y1, z1 = _extent(objects[name])
        assert z0 == pytest.approx(0.0)
        assert 0 <= x0 and x1 <= BED.width and 0 <= y0 and y1 <= BED.depth
        assert (x1 - x0, y1 - y0, z1 - z0) == pytest.approx(size)
        assert len(objects[name]) == 8  # shared corners are written once


def test_parts_keep_a_gap_and_the_block_is_centred(tmp_path):
    paths = [_box(tmp_path / f"p{i}.stl", (i * 7, 0, 0), (50, 40 + i, 10)) for i in range(5)]
    out = str(tmp_path / "plate.3mf")

    assert print_plate.make_plate(paths, [f"part {i}" for i in range(5)], BED, out) is None

    boxes = [_extent(points) for points in _objects(out).values()]
    for i, a in enumerate(boxes):
        for b in boxes[i + 1 :]:
            apart_x = max(b[0] - a[3], a[0] - b[3])
            apart_y = max(b[1] - a[4], a[1] - b[4])
            assert max(apart_x, apart_y) >= print_plate.GAP_MM - 1e-6
    left, front = min(b[0] for b in boxes), min(b[1] for b in boxes)
    right, back = max(b[3] for b in boxes), max(b[4] for b in boxes)
    assert (left + right) / 2 == pytest.approx(BED.width / 2)
    assert (front + back) / 2 == pytest.approx(BED.depth / 2)


def test_a_part_that_fits_only_turned_is_turned_a_quarter(tmp_path):
    narrow = BuildVolume(width=100.0, depth=220.0, height=100.0)
    rail = _box(tmp_path / "rail.stl", (0, 0, 0), (200, 40, 10))
    out = str(tmp_path / "plate.3mf")

    assert print_plate.make_plate([rail], ["rail"], narrow, out) is None

    x0, y0, z0, x1, y1, z1 = _extent(_objects(out)["rail"])
    assert (x1 - x0, y1 - y0, z1 - z0) == pytest.approx((40, 200, 10))
    assert 0 <= x0 and x1 <= narrow.width and 0 <= y0 and y1 <= narrow.depth


def test_a_part_that_fits_as_it_stands_is_not_turned(tmp_path):
    shelf = _box(tmp_path / "shelf.stl", (0, 0, 0), (150, 40, 10))
    out = str(tmp_path / "plate.3mf")

    assert print_plate.make_plate([shelf], ["shelf"], BED, out) is None

    x0, y0, _, x1, y1, _ = _extent(_objects(out)["shelf"])
    assert (x1 - x0, y1 - y0) == pytest.approx((150, 40))


def test_a_part_taller_than_the_printer_is_refused_by_name(tmp_path):
    post = _box(tmp_path / "post.stl", (0, 0, 0), (20, 20, 250))
    foot = _box(tmp_path / "foot.stl", (0, 0, 0), (20, 20, 5))
    out = tmp_path / "plate.3mf"

    why = print_plate.make_plate([foot, post], ["foot", "post"], BED, str(out))

    assert why is not None and "post" in why and "250" in why and "195" in why
    assert not out.exists()


def test_a_part_bigger_than_the_bed_either_way_round_is_refused_by_name(tmp_path):
    slab = _box(tmp_path / "slab.stl", (0, 0, 0), (260, 230, 10))
    out = tmp_path / "plate.3mf"

    why = print_plate.make_plate([slab], ["slab"], BED, str(out))

    assert why is not None and "slab" in why and "260" in why and "210" in why
    assert not out.exists()


def test_parts_that_need_more_than_one_plate_are_refused(tmp_path):
    paths = [_box(tmp_path / f"p{i}.stl", (0, 0, 0), (100, 90, 10)) for i in range(6)]
    out = tmp_path / "plate.3mf"

    why = print_plate.make_plate(paths, [f"panel {i}" for i in range(6)], BED, str(out))

    assert why is not None and "6 parts" in why and "one plate" in why
    assert not out.exists()


@pytest.mark.parametrize(
    "content",
    [
        pytest.param(b"\0" * 80 + struct.pack("<I", 2) + b"\0" * 50, id="shorter-than-its-count"),
        pytest.param(b"\0" * 84, id="no-triangles"),
        pytest.param(b"solid part\nendsolid part\n", id="ascii"),
        pytest.param(
            b"\0" * 80 + struct.pack("<I", 1) + struct.pack("<12fH", *[float("nan")] * 12, 0),
            id="not-a-number",
        ),
    ],
)
def test_an_unreadable_part_is_refused_by_name(tmp_path, content):
    good = _box(tmp_path / "good.stl", (0, 0, 0), (10, 10, 10))
    bad = tmp_path / "bad.stl"
    bad.write_bytes(content)
    out = tmp_path / "plate.3mf"

    why = print_plate.make_plate([good, str(bad)], ["good", "wing"], BED, str(out))

    assert why is not None and "wing" in why
    assert not out.exists()


def test_parts_past_the_triangle_limit_are_refused_before_reading(tmp_path, monkeypatch):
    monkeypatch.setattr(print_plate, "MOST_TRIANGLES", 20)
    paths = [_box(tmp_path / f"p{i}.stl", (0, 0, 0), (10, 10, 10)) for i in range(2)]
    out = tmp_path / "plate.3mf"

    why = print_plate.make_plate(paths, ["a", "b"], BED, str(out))

    assert why is not None and "24" in why and "20" in why
    assert not out.exists()


def test_a_name_with_markup_characters_stays_one_readable_name(tmp_path):
    part = _box(tmp_path / "p.stl", (0, 0, 0), (10, 10, 10))
    out = str(tmp_path / "plate.3mf")
    name = 'gear <"left"> & spacer'

    assert print_plate.make_plate([part], [name], BED, out) is None

    assert list(_objects(out)) == [name]
