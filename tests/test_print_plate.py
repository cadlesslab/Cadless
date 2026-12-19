"""Laying a multi-part version's parts out on plates, and writing them.

Each part arrives as one binary STL that can sit anywhere, including well past
the bed. A plate that gets written is read back and checked as the slicer will
receive it; a refusal is checked for the sentence and for leaving nothing behind.
"""

from __future__ import annotations

import os
import re
import struct
import zipfile
from xml.etree import ElementTree

import pytest

from cadless import print_plate
from cadless.printer_profile import BuildVolume
from tests.stl_boxes import box_stl as _box

NS = {"m": "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"}
BED = BuildVolume(width=210.0, depth=200.0, height=195.0)


def _one_plate(paths, names, volume, out):
    """The parts held to one plate, written to ``out``: the refusal, or ``None``."""
    made = print_plate.make_plates(paths, names, volume, lambda _: str(out), most=1)
    return made if isinstance(made, str) else None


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


def _signed_volume(plate: str, name: str) -> float:
    with zipfile.ZipFile(plate) as z:
        root = ElementTree.fromstring(z.read("3D/3dmodel.model"))
    [obj] = [o for o in root.iterfind("m:resources/m:object", NS) if o.get("name") == name]
    points = [
        tuple(float(v.get(k)) for k in "xyz")
        for v in obj.iterfind("m:mesh/m:vertices/m:vertex", NS)
    ]
    total = 0.0
    for t in obj.iterfind("m:mesh/m:triangles/m:triangle", NS):
        (ax, ay, az), (bx, by, bz), (cx, cy, cz) = (
            points[int(t.get(k))] for k in ("v1", "v2", "v3")
        )
        total += ax * (by * cz - bz * cy) - ay * (bx * cz - bz * cx) + az * (bx * cy - by * cx)
    return total / 6


def _extent(points):
    xs, ys, zs = zip(*points, strict=True)
    return min(xs), min(ys), min(zs), max(xs), max(ys), max(zs)


def test_two_parts_become_two_named_objects_lying_on_the_bed(tmp_path):
    base = _box(tmp_path / "model_p0.stl", (-50, 400, 30), (40, 30, 10))
    lid = _box(tmp_path / "model_p1.stl", (300, 300, 300), (20, 25, 5))
    out = str(tmp_path / "plate.3mf")

    assert _one_plate([base, lid], ["base", "lid"], BED, out) is None

    objects = _objects(out)
    assert list(objects) == ["base", "lid"]
    for name, size in (("base", (40, 30, 10)), ("lid", (20, 25, 5))):
        x0, y0, z0, x1, y1, z1 = _extent(objects[name])
        assert z0 == pytest.approx(0.0)
        assert 0 <= x0 and x1 <= BED.width and 0 <= y0 and y1 <= BED.depth
        assert (x1 - x0, y1 - y0, z1 - z0) == pytest.approx(size)


def test_a_corner_shared_by_several_triangles_is_written_once(tmp_path):
    box = _box(tmp_path / "p.stl", (3, 4, 5), (10, 20, 30))
    out = str(tmp_path / "plate.3mf")

    assert _one_plate([box], ["box"], BED, out) is None

    assert len(_objects(out)["box"]) == 8


def test_parts_keep_a_gap_and_the_block_is_centred(tmp_path):
    paths = [_box(tmp_path / f"p{i}.stl", (i * 7, 0, 0), (50, 40 + i, 10)) for i in range(5)]
    out = str(tmp_path / "plate.3mf")

    assert _one_plate(paths, [f"part {i}" for i in range(5)], BED, out) is None

    boxes = [_extent(points) for points in _objects(out).values()]
    for i, a in enumerate(boxes):
        for b in boxes[i + 1 :]:
            apart_x = max(b[0] - a[3], a[0] - b[3])
            apart_y = max(b[1] - a[4], a[1] - b[4])
            assert max(apart_x, apart_y) >= 5.0 - 1e-6
    left, front = min(b[0] for b in boxes), min(b[1] for b in boxes)
    right, back = max(b[3] for b in boxes), max(b[4] for b in boxes)
    assert (left + right) / 2 == pytest.approx(BED.width / 2)
    assert (front + back) / 2 == pytest.approx(BED.depth / 2)


def test_a_part_that_fits_only_turned_is_turned_a_quarter(tmp_path):
    narrow = BuildVolume(width=100.0, depth=220.0, height=100.0)
    rail = _box(tmp_path / "rail.stl", (0, 0, 0), (200, 40, 10))
    out = str(tmp_path / "plate.3mf")

    assert _one_plate([rail], ["rail"], narrow, out) is None

    x0, y0, z0, x1, y1, z1 = _extent(_objects(out)["rail"])
    assert (x1 - x0, y1 - y0, z1 - z0) == pytest.approx((40, 200, 10))
    assert 0 <= x0 and x1 <= narrow.width and 0 <= y0 and y1 <= narrow.depth


def test_a_turned_part_is_turned_and_not_mirrored(tmp_path):
    """A mirror image measures the same as a turned one and prints inside out.

    The signed volume tells them apart: a mirror flips its sign.
    """
    narrow = BuildVolume(width=100.0, depth=220.0, height=100.0)
    rail = _box(tmp_path / "rail.stl", (0, 0, 0), (200, 40, 10))
    out = str(tmp_path / "plate.3mf")

    assert _one_plate([rail], ["rail"], narrow, out) is None

    assert _signed_volume(out, "rail") == pytest.approx(200 * 40 * 10)


def test_a_part_made_to_the_room_s_exact_size_fits(tmp_path):
    """Single-precision meshes can put a part made to the size it may take a hair over it."""
    panel = _box(tmp_path / "panel.stl", (33.3, 0, 0), (196.8, 150, 10))
    out = str(tmp_path / "plate.3mf")

    assert _one_plate([panel], ["panel"], BED, out) is None


def test_a_part_that_fits_as_it_stands_is_not_turned(tmp_path):
    shelf = _box(tmp_path / "shelf.stl", (0, 0, 0), (150, 40, 10))
    out = str(tmp_path / "plate.3mf")

    assert _one_plate([shelf], ["shelf"], BED, out) is None

    x0, y0, _, x1, y1, _ = _extent(_objects(out)["shelf"])
    assert (x1 - x0, y1 - y0) == pytest.approx((150, 40))


def test_a_part_taller_than_the_printer_is_refused_by_name(tmp_path):
    post = _box(tmp_path / "post.stl", (0, 0, 0), (20, 20, 250))
    foot = _box(tmp_path / "foot.stl", (0, 0, 0), (20, 20, 5))
    out = tmp_path / "plate.3mf"

    why = _one_plate([foot, post], ["foot", "post"], BED, str(out))

    assert why is not None and "post" in why and "250" in why and "195" in why
    assert not out.exists()


def test_a_part_a_fraction_of_a_millimetre_too_tall_is_refused(tmp_path):
    """The slicer would leave it off the plate and print the rest without a word."""
    post = _box(tmp_path / "post.stl", (0, 0, 0), (20, 20, 195.005))
    foot = _box(tmp_path / "foot.stl", (0, 0, 0), (20, 20, 5))
    out = tmp_path / "plate.3mf"

    why = _one_plate([foot, post], ["foot", "post"], BED, str(out))

    assert why is not None and why.startswith("post is ")
    assert float(why.removeprefix("post is ").split(" mm")[0]) > 195
    assert not out.exists()


def test_a_part_s_last_layer_is_held_to_the_printer_s_own_layers(tmp_path):
    """At a 0.25 mm nozzle the first layer is finer, and a part the default
    layers end within the height ends past it."""
    post = _box(tmp_path / "post.stl", (0, 0, 0), (20, 20, 194.96))
    fine = BuildVolume(width=210.0, depth=200.0, height=195.0, first_layer=0.25, layer=0.2)

    assert _one_plate([post], ["post"], BED, str(tmp_path / "coarse.3mf")) is None
    why = _one_plate([post], ["post"], fine, str(tmp_path / "fine.3mf"))

    assert why is not None and "195.05" in why


def test_a_part_bigger_than_the_bed_either_way_round_is_refused_by_name(tmp_path):
    slab = _box(tmp_path / "slab.stl", (0, 0, 0), (260, 230, 10))
    out = tmp_path / "plate.3mf"

    why = _one_plate([slab], ["slab"], BED, str(out))

    assert why is not None and "slab" in why and "260" in why and "210" in why
    assert not out.exists()


def test_parts_that_need_more_than_one_plate_are_refused(tmp_path):
    paths = [_box(tmp_path / f"p{i}.stl", (0, 0, 0), (100, 90, 10)) for i in range(6)]
    out = tmp_path / "plate.3mf"

    why = _one_plate(paths, [f"panel {i}" for i in range(6)], BED, str(out))

    assert why is not None and "6 parts" in why and "one plate" in why
    assert not out.exists()


def _beam_and_block(tmp_path):
    """As modelled the two take two rows and overrun the room; with the beam
    turned to lie along the bed's depth, they stand side by side in one row."""
    beam = _box(tmp_path / "beam.stl", (0, 0, 0), (180, 90, 10))
    block = _box(tmp_path / "block.stl", (300, 0, 0), (90, 120, 10))
    out = str(tmp_path / "plate.3mf")
    why = _one_plate([beam, block], ["beam", "block"], BED, out)
    return why, out


def test_parts_that_share_the_bed_only_with_one_turned_are_laid_out_that_way(tmp_path):
    why, out = _beam_and_block(tmp_path)

    assert why is None
    beam = _extent(_objects(out)["beam"])
    assert (beam[3] - beam[0], beam[4] - beam[1]) == pytest.approx((90, 180))


def test_a_part_turned_to_share_the_bed_keeps_its_gap_from_the_next(tmp_path):
    _, out = _beam_and_block(tmp_path)

    placed = _objects(out)
    beam, block = _extent(placed["beam"]), _extent(placed["block"])
    for x0, y0, _, x1, y1, _ in (beam, block):
        assert 0 <= x0 and x1 <= BED.width and 0 <= y0 and y1 <= BED.depth
    apart_x = max(block[0] - beam[3], beam[0] - block[3])
    apart_y = max(block[1] - beam[4], beam[1] - block[4])
    assert max(apart_x, apart_y) >= 5.0 - 1e-6


def test_parts_that_fit_no_layout_tried_say_what_was_tried(tmp_path):
    paths = [_box(tmp_path / f"p{i}.stl", (0, 0, 0), (100, 90, 10)) for i in range(6)]

    why = _one_plate(paths, [f"panel {i}" for i in range(6)], BED, str(tmp_path / "plate.3mf"))

    assert why is not None and "shorter side" in why
    assert "100 x 565" in why and "185 x 310" in why


def test_parts_no_turn_lays_out_otherwise_are_refused_naming_one_layout(tmp_path):
    """Neither part fits with its shorter side along the bed's width, so the
    second layout would be the first again, and is not named as another."""
    paths = [_box(tmp_path / f"p{i}.stl", (0, 0, 0), (190, 150, 10)) for i in range(2)]

    why = _one_plate(paths, ["a", "b"], BED, str(tmp_path / "plate.3mf"))

    assert why is not None and why.count("190 x 305") == 1
    assert "shorter side" not in why


def _numbers(text: str) -> list[float]:
    return [float(n) for n in re.findall(r"\d+(?:\.\d+)?", text)]


def test_a_part_just_past_the_room_s_longer_side_reads_as_larger_than_it(tmp_path):
    """Read against the room's shorter side, the part's longer side was printed
    to as few places as it took to beat that, and so read as the room's longer
    side exactly."""
    slab = _box(tmp_path / "slab.stl", (0, 0, 0), (100, 196.8001, 10))

    why = _one_plate([slab], ["slab"], BED, str(tmp_path / "plate.3mf"))

    assert why is not None and why.startswith("slab is ")
    _, depth, most_width, *_ = _numbers(why)
    assert depth > most_width


def test_a_part_over_the_room_s_shorter_side_both_ways_reads_so(tmp_path):
    """Each side reads as more than every side of the room it is over: read only
    against the longer, one would read as the shorter, and the part as one that
    fits turned."""
    square = _box(tmp_path / "square.stl", (0, 0, 0), (186.84, 186.84, 10))

    why = _one_plate([square], ["square"], BED, str(tmp_path / "plate.3mf"))

    assert why is not None
    width, depth, _, most_depth, *_ = _numbers(why)
    assert min(width, depth) > most_depth


def test_two_parts_that_fill_the_bed_side_by_side_are_refused_for_the_skirt(tmp_path):
    """Laid out at 205 x 190 they took the slicer's one skirt round the block off
    a 210 mm bed, and it said nothing."""
    paths = [_box(tmp_path / f"p{i}.stl", (0, 0, 0), (100, 190, 10)) for i in range(2)]
    out = tmp_path / "plate.3mf"

    why = _one_plate(paths, ["a", "b"], BED, str(out))

    assert why is not None and "skirt" in why
    assert not out.exists()


def test_a_block_of_the_room_s_size_leaves_the_skirt_its_reach_on_every_side(tmp_path):
    """One skirt runs round the whole block, 6.6 mm out, so nothing is laid nearer
    the bed's edge than that."""
    paths = [_box(tmp_path / f"p{i}.stl", (0, 0, 0), (95.9, 186.8, 10)) for i in range(2)]
    out = str(tmp_path / "plate.3mf")

    assert _one_plate(paths, ["a", "b"], BED, out) is None

    for x0, y0, _, x1, y1, _ in (_extent(p) for p in _objects(out).values()):
        assert x0 >= 6.6 - 1e-4 and x1 <= BED.width - 6.6 + 1e-4
        assert y0 >= 6.6 - 1e-4 and y1 <= BED.depth - 6.6 + 1e-4


def test_a_part_whose_last_layer_ends_above_the_printer_is_refused_saying_where(tmp_path):
    post = _box(tmp_path / "post.stl", (0, 0, 0), (20, 20, 195))

    why = _one_plate([post], ["post"], BED, str(tmp_path / "plate.3mf"))

    assert why == (
        "post is 195 mm tall, and sliced in layers its last one would end at 195.1 mm, "
        "above the 195 mm the printer builds."
    )


def test_a_part_refused_for_its_last_layer_reads_to_the_build_height_s_places(tmp_path):
    """Rounded to a tenth, a part as tall as a 195.05 mm printer read as 195.1."""
    tall = BuildVolume(width=210.0, depth=200.0, height=195.05)
    post = _box(tmp_path / "post.stl", (0, 0, 0), (20, 20, 195.05))

    why = _one_plate([post], ["post"], tall, str(tmp_path / "plate.3mf"))

    assert why is not None and why.startswith("post is 195.05 mm tall,")
    assert "above the 195.05 mm the printer builds" in why


def test_the_plate_said_on_a_bed_given_to_hundredths_is_never_rounded_up(tmp_path):
    """The room is 206.86 x 186.86 mm there; rounded, it read as 206.9 x 186.9."""
    wide = BuildVolume(width=220.06, depth=200.06, height=195.0)
    paths = [_box(tmp_path / f"p{i}.stl", (0, 0, 0), (100, 90, 10)) for i in range(6)]

    why = _one_plate(paths, [f"panel {i}" for i in range(6)], wide, str(tmp_path / "plate.3mf"))

    assert why is not None and "one plate holds at most 206.8 x 186.8 mm" in why


def test_a_part_s_height_read_from_its_mesh_is_said_as_modelled(tmp_path):
    """195.04 is 195.0399933 in a mesh; cut without easing, it read as 195.03."""
    tall = BuildVolume(width=210.0, depth=200.0, height=195.05)
    post = _box(tmp_path / "post.stl", (0, 0, 0), (20, 20, 195.04))

    why = _one_plate([post], ["post"], tall, str(tmp_path / "plate.3mf"))

    assert why is not None and why.startswith("post is 195.04 mm tall,")


def test_a_side_within_the_room_does_not_read_as_over_it(tmp_path):
    """The room is 206.86 mm wide; rounded, a side of exactly that read as 206.9."""
    wide = BuildVolume(width=220.06, depth=200.06, height=195.0)
    part = _box(tmp_path / "p.stl", (0, 0, 0), (206.86, 190, 10))

    why = _one_plate([part], ["p"], wide, str(tmp_path / "plate.3mf"))

    assert why is not None and why.startswith("p is 206.8 x 190 mm,")


def test_a_side_past_the_room_reads_as_modelled(tmp_path):
    """196.87 is 196.8699951 in a mesh; cut without easing, it read as 196.869."""
    wide = BuildVolume(width=210.06, depth=200.0, height=195.0)
    part = _box(tmp_path / "p.stl", (0, 0, 0), (196.87, 190, 10))

    why = _one_plate([part], ["p"], wide, str(tmp_path / "plate.3mf"))

    assert why is not None and why.startswith("p is 196.87 x 190 mm,")


def test_a_block_as_wide_as_the_room_does_not_read_as_wider(tmp_path):
    """Two parts fill the 206.86 mm room's width; rounded, the block read as 206.9."""
    wide = BuildVolume(width=220.06, depth=200.06, height=195.0)
    paths = [_box(tmp_path / f"p{i}.stl", (0, 0, 0), (100.93, 100, 10)) for i in range(4)]

    why = _one_plate(paths, [f"panel {i}" for i in range(4)], wide, str(tmp_path / "plate.3mf"))

    assert why is not None and "they take 206.8 x 205 mm" in why


def test_the_plate_names_the_bed_by_its_own_size(tmp_path):
    wide = BuildVolume(width=220.06, depth=200.06, height=195.0)
    paths = [_box(tmp_path / f"p{i}.stl", (0, 0, 0), (100, 90, 10)) for i in range(6)]

    why = _one_plate(paths, [f"panel {i}" for i in range(6)], wide, str(tmp_path / "plate.3mf"))

    assert why is not None and "of the 220.06 x 200.06 mm bed" in why


def test_a_part_a_hair_taller_than_a_bed_given_to_a_hundredth_reads_as_taller(tmp_path):
    """The bed's own number is printed to as many places as the part's, or the
    two read as one."""
    tall = BuildVolume(width=210.0, depth=200.0, height=195.06)
    post = _box(tmp_path / "post.stl", (0, 0, 0), (20, 20, 195.08))

    why = _one_plate([post], ["post"], tall, str(tmp_path / "plate.3mf"))

    assert why is not None
    part, bed = _numbers(why)
    assert part > bed


@pytest.mark.parametrize(
    ("content", "said"),
    [
        pytest.param(
            b"\0" * 80 + struct.pack("<I", 2) + b"\0" * 50,
            "is not a binary STL",
            id="shorter-than-its-count",
        ),
        pytest.param(b"\0" * 84, "holds no triangles", id="no-triangles"),
        pytest.param(b"solid part\nendsolid part\n", "is not a binary STL", id="ascii"),
        pytest.param(
            # A finite triangle beside one with a point that is not a number: the
            # sentence has to say that, not report a size made of it.
            b"\0" * 80
            + struct.pack("<I", 2)
            + struct.pack("<12fH", 0, 0, 0, 0, 0, 0, 10, 0, 0, 0, 10, 0, 0)
            + struct.pack("<12fH", 0, 0, 0, 0, 0, 0, 10, 0, 0, *[float("nan")] * 3, 0),
            "is not a number",
            id="not-a-number",
        ),
    ],
)
def test_an_unreadable_part_is_refused_by_name(tmp_path, content, said):
    good = _box(tmp_path / "good.stl", (0, 0, 0), (10, 10, 10))
    bad = tmp_path / "bad.stl"
    bad.write_bytes(content)
    out = tmp_path / "plate.3mf"

    why = _one_plate([good, str(bad)], ["good", "wing"], BED, str(out))

    assert why is not None and why.startswith("The mesh of wing") and said in why
    assert not out.exists()


def test_a_part_that_is_a_pipe_is_refused_without_waiting_on_it(tmp_path, not_waited_on):
    good = _box(tmp_path / "good.stl", (0, 0, 0), (10, 10, 10))
    pipe = tmp_path / "pipe.stl"
    os.mkfifo(pipe)
    out = tmp_path / "plate.3mf"

    with not_waited_on():
        why = _one_plate([good, str(pipe)], ["good", "wing"], BED, str(out))

    assert why is not None and why.startswith("The mesh of wing is not a binary STL")
    assert not out.exists()


@pytest.mark.parametrize("target", ["a mesh past the limit", "nothing"])
def test_a_part_reached_through_a_link_is_refused(tmp_path, monkeypatch, target):
    """A link where a part's mesh should be is refused rather than followed, to be
    read or to be weighed: it would reach whatever it points at."""
    # The box holds 12 triangles: weighed through the link, it is refused as too
    # large, and a link to nothing is refused as unreadable.
    monkeypatch.setattr(print_plate, "MOST_TRIANGLES", 5)
    real = tmp_path / "real.stl"
    if target != "nothing":
        _box(real, (0, 0, 0), (10, 10, 10))
    (tmp_path / "linked.stl").symlink_to(real)
    out = tmp_path / "plate.3mf"

    why = _one_plate([str(tmp_path / "linked.stl")], ["lid"], BED, str(out))

    assert why is not None and why.startswith("The mesh of lid is not a binary STL")
    assert not out.exists()


def test_parts_past_the_triangle_limit_are_refused_before_reading(tmp_path, monkeypatch):
    monkeypatch.setattr(print_plate, "MOST_TRIANGLES", 20)
    # Unreadable and first: reached only if the meshes are read before the count.
    unreadable = tmp_path / "bad.stl"
    unreadable.write_bytes(b"solid part\nendsolid part\n")
    paths = [str(unreadable)]
    paths += [_box(tmp_path / f"p{i}.stl", (0, 0, 0), (10, 10, 10)) for i in range(2)]
    out = tmp_path / "plate.3mf"

    why = _one_plate(paths, ["wing", "a", "b"], BED, str(out))

    assert why is not None and "24" in why and "20" in why and "wing" not in why
    assert not out.exists()


def test_parts_past_the_limit_as_read_are_refused(tmp_path, monkeypatch):
    """A file replaced after its size was taken is held to the cap as read."""
    monkeypatch.setattr(print_plate, "MOST_TRIANGLES", 20)
    monkeypatch.setattr(print_plate, "_listed_triangles", lambda _path: 0)
    paths = [_box(tmp_path / f"p{i}.stl", (0, 0, 0), (10, 10, 10)) for i in range(2)]
    out = tmp_path / "plate.3mf"

    why = _one_plate(paths, ["a", "b"], BED, str(out))

    assert why is not None and "more than 20 triangles" in why
    assert not out.exists()


def test_one_mesh_past_the_limit_is_refused_by_name(tmp_path, monkeypatch):
    monkeypatch.setattr(print_plate, "MOST_TRIANGLES", 10)
    box = _box(tmp_path / "p.stl", (0, 0, 0), (10, 10, 10))

    with pytest.raises(print_plate.PlateError, match="lid.*larger than one print takes.*10"):
        print_plate.read_stl(box, "lid")


def test_a_part_gone_from_disk_is_a_sentence_not_an_error(tmp_path):
    out = tmp_path / "plate.3mf"

    why = _one_plate([str(tmp_path / "gone.stl")], ["lid"], BED, str(out))

    assert why is not None and "Slice it again" in why
    assert not out.exists()


def test_a_name_with_markup_characters_stays_one_readable_name(tmp_path):
    part = _box(tmp_path / "p.stl", (0, 0, 0), (10, 10, 10))
    out = str(tmp_path / "plate.3mf")
    name = 'gear <"left"> & spacer'

    assert _one_plate([part], [name], BED, out) is None

    assert list(_objects(out)) == [name]


def test_a_name_xml_cannot_carry_goes_by_its_number(tmp_path):
    parts = [_box(tmp_path / f"p{i}.stl", (0, 0, 0), (10, 10, 10)) for i in range(2)]
    out = str(tmp_path / "plate.3mf")

    assert _one_plate(parts, ["base", "lid\ufffe"], BED, out) is None

    assert list(_objects(out)) == ["base", "part 2"]


def test_a_part_reaching_past_what_the_slicer_fills_is_refused_and_named(tmp_path):
    """On a 2000 mm bed the room takes it, and the slicer would exit on it naming
    no part."""
    huge = BuildVolume(width=2000.0, depth=2000.0, height=195.0)
    deck = _box(tmp_path / "deck.stl", (0, 0, 0), (1600, 1400, 10))

    why = _one_plate([deck], ["deck"], huge, str(tmp_path / "plate.3mf"))

    assert why is not None and why.startswith("deck is 1600 x 1400 mm")
    assert "its corners lie 1063 mm from its middle" in why
    assert "more than 1052 mm" in why


def _plates(tmp_path, paths, names, volume=BED):
    made = print_plate.make_plates(paths, names, volume, lambda k: str(tmp_path / f"plate-{k}.3mf"))
    return made, sorted(tmp_path.glob("plate-*.3mf"))


def test_parts_that_overflow_one_plate_are_packed_over_several_each_once(tmp_path):
    paths = [_box(tmp_path / f"p{i}.stl", (300 * i, 0, 0), (100, 90, 10)) for i in range(6)]
    names = [f"panel {i}" for i in range(6)]

    made, files = _plates(tmp_path, paths, names)

    assert not isinstance(made, str) and len(made) == len(files) == 3
    assert sorted(i for plate in made for i in plate) == list(range(6))
    seen = []
    for plate, file in zip(made, files, strict=True):
        placed = _objects(str(file))
        assert sorted(placed) == sorted(names[i] for i in plate)
        seen += list(placed)
        boxes = [_extent(points) for points in placed.values()]
        for x0, y0, z0, x1, y1, _ in boxes:
            assert x0 >= 6.6 - 1e-4 and x1 <= BED.width - 6.6 + 1e-4
            assert y0 >= 6.6 - 1e-4 and y1 <= BED.depth - 6.6 + 1e-4
            assert z0 == pytest.approx(0)
        for a in range(len(boxes)):
            for b in range(a + 1, len(boxes)):
                (ax0, ay0, _, ax1, ay1, _), (bx0, by0, _, bx1, by1, _) = boxes[a], boxes[b]
                assert max(bx0 - ax1, ax0 - bx1, by0 - ay1, ay0 - by1) >= 5.0 - 1e-6
    assert sorted(seen) == sorted(names)


def test_a_kit_placing_one_solid_many_times_prints_every_copy(tmp_path):
    """Twelve copies of one brick, more than one plate holds: each copy is printed."""
    paths = [_box(tmp_path / f"p{i}.stl", (0, 40 * i, 0), (90, 80, 10)) for i in range(12)]
    names = [f"brick {i}" for i in range(12)]

    made, files = _plates(tmp_path, paths, names)

    assert not isinstance(made, str) and len(made) > 1
    assert sum(len(_objects(str(f))) for f in files) == 12


def test_parts_that_share_one_plate_are_laid_out_as_on_one_plate(tmp_path):
    paths = [_box(tmp_path / f"p{i}.stl", (0, 0, 0), (40, 30, 10)) for i in range(5)]
    names = [f"part {i}" for i in range(5)]

    made, files = _plates(tmp_path, paths, names)
    assert _one_plate(paths, names, BED, tmp_path / "one.3mf") is None

    assert made == [[0, 1, 2, 3, 4]] and len(files) == 1
    assert _objects(str(files[0])) == _objects(str(tmp_path / "one.3mf"))


def test_packing_takes_the_turning_rule_that_needs_fewer_plates(tmp_path):
    """As modelled each 180 x 60 rail takes a row of its own, two to a plate;
    shorter side along the width, three stand side by side on each plate."""
    paths = [_box(tmp_path / f"p{i}.stl", (0, 0, 0), (180, 60, 10)) for i in range(6)]

    made, files = _plates(tmp_path, paths, [f"rail {i}" for i in range(6)])

    assert not isinstance(made, str) and len(made) == 2
    rail = _extent(_objects(str(files[0]))["rail 0"])
    assert rail[3] - rail[0] == pytest.approx(60)


def test_a_part_no_plate_takes_still_refuses_the_whole_print(tmp_path):
    paths = [_box(tmp_path / f"p{i}.stl", (0, 0, 0), (100, 90, 10)) for i in range(6)]
    paths.append(_box(tmp_path / "slab.stl", (0, 0, 0), (260, 230, 10)))

    made, files = _plates(tmp_path, paths, [*(f"panel {i}" for i in range(6)), "slab"])

    assert isinstance(made, str) and made.startswith("slab is ")
    assert files == []


def test_parts_needing_more_plates_than_a_print_takes_are_refused(tmp_path):
    """Two 100 x 90 panels to a plate, so 33 of them need 17 plates."""
    paths = [_box(tmp_path / f"p{i}.stl", (0, 0, 0), (100, 90, 10)) for i in range(33)]

    made, files = _plates(tmp_path, paths, [f"panel {i}" for i in range(33)])

    assert made == "The 33 parts need 17 plates laid out in rows, and one print takes at most 16."
    assert files == []


def test_parts_keep_their_order_on_a_plate(tmp_path):
    """Set in rows deepest first, but listed on the plate in the model's order."""
    depths = [20, 50, 35]
    paths = [_box(tmp_path / f"p{i}.stl", (0, 0, 0), (40, d, 10)) for i, d in enumerate(depths)]
    names = ["shallow", "deep", "middling"]

    made, files = _plates(tmp_path, paths, names)

    assert made == [[0, 1, 2]]
    assert list(_objects(str(files[0]))) == names


def test_parts_keep_their_order_on_each_of_several_plates(tmp_path):
    """On a 100 mm bed each plate holds one 80 mm-deep part and the shallow ones."""
    small = BuildVolume(width=100.0, depth=100.0, height=195.0)
    depths = [10, 80, 15, 70]
    paths = [_box(tmp_path / f"p{i}.stl", (0, 0, 0), (20, d, 10)) for i, d in enumerate(depths)]

    made, files = _plates(tmp_path, paths, ["a", "b", "c", "d"], volume=small)

    assert not isinstance(made, str)
    assert all(plate == sorted(plate) for plate in made)
    assert [list(_objects(str(f))) for f in files] == [["abcd"[i] for i in p] for p in made]
