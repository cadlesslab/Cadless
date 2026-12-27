"""Assembly measurement tests. Marked build123d: these execute the OCCT kernel.

The policy that reads these numbers is tested in ``tests/test_assembly_check.py``
against synthetic values; here the numbers themselves come from real solids.
"""

import dataclasses
import json
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from build123d import (
    Align,
    Bezier,
    Box,
    Circle,
    Compound,
    Cone,
    Cylinder,
    Face,
    GeomType,
    Line,
    Plane,
    Pos,
    Rectangle,
    RegularPolygon,
    Rot,
    Solid,
    Sphere,
    Spline,
    Torus,
    Vector,
    extrude,
    fillet,
    loft,
    make_face,
    revolve,
    scale,
)

from cadless.assembly_check import AssemblyMeasurements, evaluate_assembly, read_check_request
from cadless.assembly_measure import _BLOCKED as BLOCKED
from cadless.assembly_measure import _FREE as FREE
from cadless.assembly_measure import _UNDECIDED as UNDECIDED
from cadless.assembly_measure import measure_assembly
from cadless.printer_profile import AssemblySpec, BuildVolume

pytestmark = pytest.mark.build123d

CLEARANCE = 0.2


def _mated_pair():
    """Two blocks sharing a face, separated by the joint clearance."""
    return [Box(20, 20, 10), Pos(20 + CLEARANCE, 0, 0) * Box(20, 20, 10)]


def _touching_pair():
    """Two blocks meeting face to face, so their boxes meet and every probe is asked."""
    return [Box(20, 20, 10), Pos(20, 0, 0) * Box(20, 20, 10)]


def _caged(wall=4.0):
    """A block sealed inside a hollow shell -- assemblable in no order.

    Two disjoint solids with the joint clearance between them, so what stops the
    search is enclosure and nothing else. Two earlier versions were wrong in
    opposite ways and both are worth naming, because each passed the trapping
    assertions for a reason that had nothing to do with caging: six
    interpenetrating plates blocked every part at rest, so any interfering pile
    would have passed; six *disjoint* plates are not a cage at all, because each
    plate simply slides away on its own and frees the block behind it.
    """
    inner = 6.0
    cavity = inner + 2 * CLEARANCE
    shell = Box(cavity + 2 * wall, cavity + 2 * wall, cavity + 2 * wall) - Box(
        cavity, cavity, cavity
    )
    return [Box(inner, inner, inner), shell]


def _gap_between(measurements, first, second):
    for i, j, distance in measurements.gaps:
        if {i, j} == {first, second}:
            return distance
    raise AssertionError(f"no gap recorded for {first} and {second}")


# --- the boxes ------------------------------------------------------------


def test_each_part_reports_its_own_box_not_the_union():
    m = measure_assembly(_mated_pair())
    assert len(m.part_bboxes) == 2
    for box in m.part_bboxes:
        assert box == pytest.approx([20.0, 20.0, 10.0], rel=1e-6)


# --- overlap --------------------------------------------------------------


def test_a_correctly_cleared_joint_records_no_overlap():
    m = measure_assembly(_mated_pair())
    assert m.overlaps == []


def test_touching_parts_record_no_overlap():
    m = measure_assembly([Box(20, 20, 10), Pos(20, 0, 0) * Box(20, 20, 10)])
    assert m.overlaps == []


def test_interpenetrating_parts_record_the_shared_volume():
    # 1 mm of a 20 x 10 face -> 200 mm^3.
    m = measure_assembly([Box(20, 20, 10), Pos(19, 0, 0) * Box(20, 20, 10)])
    assert len(m.overlaps) == 1
    first, second, shared = m.overlaps[0]
    assert {first, second} == {0, 1}
    assert shared == pytest.approx(200.0, rel=1e-3)


def test_interpenetrating_parts_record_where_they_share_volume():
    # One spans x -10..10, the other 9..29: they share x 9..10 across y and z.
    m = measure_assembly([Box(20, 20, 10), Pos(19, 0, 0) * Box(20, 20, 10)])
    assert len(m.overlap_boxes) == 1
    first, second, *box = m.overlap_boxes[0]
    assert {first, second} == {0, 1}
    assert box == pytest.approx([9.0, -10.0, -5.0, 10.0, 10.0, 5.0], abs=1e-6)


def test_parts_that_only_touch_are_not_asked_where_they_overlap(monkeypatch):
    # Where two parts share volume costs another intersection, so a pair that
    # shares none never pays for one.
    import cadless.assembly_measure as module

    asked = []
    real = module._shared_box

    def counted(*args):
        asked.append(1)
        return real(*args)

    monkeypatch.setattr(module, "_shared_box", counted)
    m = measure_assembly([Box(20, 20, 10), Pos(20, 0, 0) * Box(20, 20, 10)])
    assert m.overlap_boxes == []
    assert asked == []


def test_a_pair_sharing_only_rounding_noise_is_not_asked_where():
    # A sub-micron cube inside a box shares a volume below the kernel's noise
    # floor: it is measured, never reported, so it is not placed either.
    m = measure_assembly([Box(20, 20, 10), Box(0.0005, 0.0005, 0.0005)])
    assert [pair[:2] for pair in m.overlaps] == [[0, 1]]
    assert m.overlap_boxes == []


def test_where_parts_overlap_is_charged_to_the_measurement_s_budget():
    # Two probes for the pair, and none left for its box: the overlap is still
    # recorded, and where it sits is not.
    m = measure_assembly([Box(20, 20, 10), Pos(19, 0, 0) * Box(20, 20, 10)], probe_budget=2)
    assert len(m.overlaps) == 1
    assert m.overlap_boxes == []


def test_a_budget_spent_mid_pairs_keeps_where_the_measured_pairs_overlap():
    # The first pair overlaps and is placed; the budget runs out on the next, which
    # sits 2 mm above the first part and so still has to be measured.
    parts = [Box(20, 20, 10), Pos(19, 0, 0) * Box(20, 20, 10), Pos(0, 0, 12) * Box(10, 10, 10)]
    m = measure_assembly(parts, probe_budget=3)
    assert any("ran out of budget" in reason for reason in m.unchecked)
    assert [entry[:2] for entry in m.overlap_boxes] == [[0, 1]]


def test_only_overlaps_past_the_kernel_s_noise_let_a_pair_pass_through(monkeypatch):
    # A shared volume at rounding noise is no overlap and blocks nothing, so only
    # the real one is let pass in the second search.
    import cadless.assembly_measure as module

    seen = {}

    def capture(parts, budget, scene=None, labels=None, ignoring=None):
        seen["ignoring"] = ignoring
        return None, [0, 1], [], []

    monkeypatch.setattr(module, "_disassembly_order", capture)
    module._freed_without_overlaps(
        [Box(1, 1, 1)] * 3, None, None, None, [[0, 1, 200.0], [1, 2, 1e-12]]
    )
    assert seen["ignoring"] == {0: {1}, 1: {0}}


def test_where_parts_overlap_is_said_in_the_script_s_own_units():
    # Measured in millimetres from a script written in centimetres: the script
    # places them, and reads where they meet, ten times smaller.
    m = measure_assembly([Box(200, 200, 100), Pos(190, 0, 0) * Box(200, 200, 100)], scale=10.0)
    _first, _second, *box = m.overlap_boxes[0]
    assert box == pytest.approx([9.0, -10.0, -5.0, 10.0, 10.0, 5.0], abs=1e-6)


def test_an_axle_through_two_walls_overlaps_in_one_box_spanning_both():
    # A bracket's two walls, joined by its floor, and an axle through both with no
    # hole: the volume shared is two pieces, and where it sits is around both.
    bracket = Box(30, 44, 30) - Pos(0, 0, 4) * Box(40, 36, 30)
    axle = Rot(90, 0, 0) * Cylinder(3, 60)
    m = measure_assembly([bracket, axle])
    _first, _second, *box = m.overlap_boxes[0]
    assert box == pytest.approx([-3.0, -22.0, -3.0, 3.0, 22.0, 3.0], abs=1e-6)


# --- gaps -----------------------------------------------------------------


def test_the_gap_of_a_cleared_joint_is_the_clearance():
    m = measure_assembly(_mated_pair())
    assert _gap_between(m, 0, 1) == pytest.approx(CLEARANCE, abs=1e-6)


def test_a_nearby_part_records_its_real_distance():
    m = measure_assembly([Box(10, 10, 10), Pos(15, 0, 0) * Box(10, 10, 10)])
    assert _gap_between(m, 0, 1) == pytest.approx(5.0, abs=1e-6)


def test_a_distant_part_records_the_distance_between_the_boxes():
    # Past the largest mating tolerance a pair is not measured: its gap is how far
    # apart the two enclosing boxes sit, which their margins put a little under
    # the 50 mm the parts are apart.
    m = measure_assembly([Box(10, 10, 10), Pos(60, 0, 0) * Box(10, 10, 10)])
    assert 49.9 < _gap_between(m, 0, 1) < 49.99


def test_every_pair_appears_in_the_gap_table():
    # One pair near enough to be measured, two settled by their boxes.
    m = measure_assembly(
        [Box(10, 10, 10), Pos(15, 0, 0) * Box(10, 10, 10), Pos(40, 0, 0) * Box(10, 10, 10)]
    )
    pairs = {frozenset((int(i), int(j))) for i, j, _ in m.gaps}
    assert pairs == {frozenset((0, 1)), frozenset((0, 2)), frozenset((1, 2))}


# --- pairs settled by their boxes -----------------------------------------


@pytest.fixture
def pair_probes(monkeypatch):
    """How often the kernel was asked what two parts share and how far apart they are."""
    import cadless.assembly_measure as module

    asked = {"shared": 0, "distance": 0}
    shared, distance = module._shared_volume, module._distance

    def counted_shared(*args):
        asked["shared"] += 1
        return shared(*args)

    def counted_distance(*args):
        asked["distance"] += 1
        return distance(*args)

    monkeypatch.setattr(module, "_shared_volume", counted_shared)
    monkeypatch.setattr(module, "_distance", counted_distance)
    return asked


def _pairs_line(measurements):
    return [
        reason
        for reason in measurements.unchecked
        if reason.startswith("overlap and gap between every pair")
    ]


def _two_boxes(gap):
    """Two 10 mm cubes ``gap`` apart along x."""
    return [Box(10, 10, 10), Pos(10 + gap, 0, 0) * Box(10, 10, 10)]


def test_a_pair_whose_boxes_sit_far_apart_is_settled_with_no_probe_to_spend():
    m = measure_assembly(_two_boxes(50.0), probe_budget=0)
    assert _pairs_line(m) == []
    assert [entry[:2] for entry in m.gaps] == [[0, 1]]
    assert m.overlaps == []


def test_a_pair_settled_by_its_boxes_counts_among_the_pairs_measured():
    # The second cube is far from the first and the third is near it: the far pair
    # is settled, and the budget runs out on the near one that follows.
    parts = [Box(10, 10, 10), Pos(60, 0, 0) * Box(10, 10, 10), Pos(15, 0, 0) * Box(10, 10, 10)]
    m = measure_assembly(parts, probe_budget=0)
    assert any("ran out of budget after 1 of 3 pairs" in reason for reason in _pairs_line(m))
    assert [entry[:2] for entry in m.gaps] == [[0, 1]]


def test_two_hundred_parts_far_apart_are_measured_without_a_pair_probe(pair_probes):
    # 19,900 pairs, and the kernel is asked about none of them.
    grid = [Pos(30 * (i % 20), 30 * (i // 20), 0) * Box(10, 10, 10) for i in range(200)]
    m = measure_assembly(grid, time_budget=600.0)
    assert pair_probes == {"shared": 0, "distance": 0}
    assert len(m.gaps) == 19_900
    assert m.unchecked == []
    assert sorted(m.order) == list(range(200))


def test_a_pair_a_hair_past_the_largest_tolerance_is_measured(pair_probes):
    # 8 mm is the largest mating tolerance. The boxes of a pair a hair past it
    # still sit within it, their margins counted, so the kernel says how far.
    # Their boxes do not meet, so what they share is known without asking.
    m = measure_assembly(_two_boxes(8.015), probe_budget=2)
    assert pair_probes == {"shared": 0, "distance": 1}
    assert _gap_between(m, 0, 1) == pytest.approx(8.015, abs=1e-6)


def test_a_pair_just_past_the_largest_tolerance_is_settled_by_its_boxes(pair_probes):
    m = measure_assembly(_two_boxes(8.5), probe_budget=2)
    assert pair_probes == {"shared": 0, "distance": 0}
    assert 8.0 < _gap_between(m, 0, 1) <= 8.5


def test_boxes_exactly_the_largest_tolerance_apart_settle_nothing(monkeypatch, pair_probes):
    # A gap of exactly the tolerance still joins, so a pair read at exactly that
    # from its boxes is one the kernel has to measure.
    from OCP.Bnd import Bnd_Box

    monkeypatch.setattr(Bnd_Box, "Distance", lambda self, other: 8.0)
    measure_assembly(_two_boxes(50.0), probe_budget=2)
    assert pair_probes == {"shared": 0, "distance": 1}


def test_a_turned_pair_is_recorded_at_the_distance_between_its_boxes():
    # Two bars turned 45 degrees: their boxes are wider than they are, so the
    # boxes sit closer together than the bars do.
    first = Rot(0, 0, 45) * Box(40, 4, 4)
    second = Pos(60, 0, 0) * Rot(0, 0, 45) * Box(40, 4, 4)
    recorded = _gap_between(measure_assembly([first, second], probe_budget=0), 0, 1)
    assert 8.0 < recorded < first.distance_to(second) - 1.0


def test_a_part_with_no_box_is_measured_by_the_kernel(monkeypatch, pair_probes):
    import cadless.assembly_measure as module

    monkeypatch.setattr(module, "_enclosing_box", lambda shape: None)
    m = measure_assembly(_two_boxes(50.0), probe_budget=2)
    assert pair_probes == {"shared": 1, "distance": 1}
    assert _gap_between(m, 0, 1) == pytest.approx(50.0, abs=1e-6)


@pytest.mark.parametrize("distance", [math.nan, math.inf], ids=["nan", "inf"])
def test_a_distance_between_boxes_that_is_no_measurement_settles_nothing(
    distance, monkeypatch, pair_probes
):
    from OCP.Bnd import Bnd_Box

    monkeypatch.setattr(Bnd_Box, "Distance", lambda self, other: distance)
    m = measure_assembly(_two_boxes(50.0), probe_budget=2)
    assert pair_probes == {"shared": 0, "distance": 1}
    assert _gap_between(m, 0, 1) == pytest.approx(50.0, abs=1e-6)


def _refusing(*args):
    raise RuntimeError("the kernel refused")


@pytest.mark.parametrize("refused", ["the distance between two boxes", "a part's faces"])
def test_box_work_the_kernel_refuses_leaves_the_pair_to_be_measured(
    refused, monkeypatch, pair_probes
):
    # A box that cannot be had settles nothing and stops nothing: the pair is
    # measured as it was before there were boxes.
    from OCP.Bnd import Bnd_Box

    import cadless.assembly_measure as module

    if refused == "a part's faces":
        monkeypatch.setattr(module, "_surfaces", _refusing)
    else:
        monkeypatch.setattr(Bnd_Box, "Distance", _refusing)
    m = measure_assembly(_two_boxes(50.0), probe_budget=2)
    # With no box nothing is known of the pair; with boxes that do not meet, what
    # it shares is.
    shared = 1 if refused == "a part's faces" else 0
    assert pair_probes == {"shared": shared, "distance": 1}
    assert _gap_between(m, 0, 1) == pytest.approx(50.0, abs=1e-6)


def test_a_spent_clock_stops_the_pairs_though_none_of_them_needs_a_probe():
    row = [Pos(30 * index, 0, 0) * Box(10, 10, 10) for index in range(4)]
    m = measure_assembly(row, time_budget=0.0)
    assert any("ran out of budget after 0 of 6 pairs" in reason for reason in _pairs_line(m))
    assert m.gaps == []


@pytest.fixture
def stopping_short_of(monkeypatch):
    """Stand a kernel box that stops short of a part in the kernel's own place.

    Answers a function taking a part and where the kernel's tight box of it is to
    start along X. The kernel finds the bound of a free-form face by a search,
    and whether that search stops short of the face depends on the build the
    kernel runs on: the same version stopped short of a B-spline ball on one
    machine and reached it on another. The tests that use this show what the
    measurement does about a box that stops short, whichever they run on.
    """
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib

    real = BRepBndLib.AddOptimal_s
    starts: list[tuple[object, float]] = []

    def stand_in(shape, box, *flags):
        found = Bnd_Box()
        real(shape, found, *flags)
        if found.IsVoid():
            return
        corners = list(found.Get())
        for held, start in starts:
            if shape.IsSame(held):
                corners[0] = start
        box.Update(*corners)

    monkeypatch.setattr(BRepBndLib, "AddOptimal_s", staticmethod(stand_in))

    def shorten(part, start):
        starts.append((part.wrapped, start))
        tight = Bnd_Box()
        BRepBndLib.AddOptimal_s(part.wrapped, tight, False, False)
        assert tight.Get()[0] == start
        return part

    return shorten


def test_a_free_form_ball_is_not_read_farther_off_than_it_is(stopping_short_of, pair_probes):
    # The block stands 7.5 mm off the side the kernel's tight box stops short on.
    # Read from that box the two sit past the largest tolerance, and they do not.
    ball = stopping_short_of(_as_nurbs(Sphere(120)), -118.9)
    block = Pos(-132.5, 0, 0) * Box(10, 10, 10)
    m = measure_assembly([ball, block], probe_budget=2)
    assert pair_probes == {"shared": 1, "distance": 1}
    assert _gap_between(m, 0, 1) == pytest.approx(7.5, abs=1e-6)


def _spline_plate():
    """A plate with a spline down one side: free-form edges, and walls drawn along a line."""
    outline = Spline((0, 0), (10, 6), (20, 0)) + Line((20, 0), (0, 0))
    return extrude(make_face(outline), 5)


def _vase():
    """A solid turned about an axis from a spline, a face no control points of its own bound."""
    profile = Plane.XZ * (
        Spline((5, 0), (9, 6), (4, 12))
        + Line((4, 12), (0, 12))
        + Line((0, 12), (0, 0))
        + Line((0, 0), (5, 0))
    )
    return revolve(make_face(profile))


def _offset_sketch_plate():
    """A plate drawn round a spline and offset a millimetre: its curved sides run along offset curves."""
    from build123d import BuildLine, BuildSketch, offset

    with BuildSketch() as sketch:
        with BuildLine():
            Spline((0, 0), (5, 4), (10, 0))
            Line((10, 0), (0, 0))
        make_face()
        offset(amount=1)
    return extrude(sketch.sketch, 5)


def _chamfered_nut():
    """A hexagon cut by a cone: each flat meets the cone along an arc of a hyperbola."""
    hexagon = extrude(RegularPolygon(10, 6), 8)
    return hexagon & Pos(0, 0, -2) * Cone(14, 6, 12, align=(Align.CENTER, Align.CENTER, Align.MIN))


def _conic_plate(conic, first, last):
    """A plate whose curved side is the arc of ``conic`` between two parameters."""
    from build123d import Edge, Wire
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge

    side = Edge(BRepBuilderAPI_MakeEdge(conic, first, last).Edge())
    start, end = side.position_at(0), side.position_at(1)
    return extrude(Face(Wire([side, Edge.make_line(end, start)])), 3)


def _parabolic_plate():
    """A plate whose curved side is an arc of a parabola."""
    from OCP.gp import gp_Ax2, gp_Dir, gp_Parab, gp_Pnt

    frame = gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1), gp_Dir(0, 1, 0))
    return _conic_plate(gp_Parab(frame, 2.0), -6.0, 6.0)


def _hyperbolic_plate():
    """A plate whose curved side is an arc of a hyperbola."""
    from OCP.gp import gp_Ax2, gp_Dir, gp_Hypr, gp_Pnt

    frame = gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1), gp_Dir(1, 0, 0))
    return _conic_plate(gp_Hypr(frame, 4.0, 2.0), -1.2, 1.2)


def _offset_patch():
    """A face offset thirty millimetres up from a Bezier patch, kept as an offset surface."""
    from build123d import Face
    from OCP.BRep import BRep_Tool
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.Geom import Geom_OffsetSurface

    patch = _raised_patch()
    offset = Geom_OffsetSurface(BRep_Tool.Surface_s(patch.wrapped), -30.0)
    return Face(BRepBuilderAPI_MakeFace(offset, 1e-7).Face())


def _loft():
    return loft([Circle(10), Pos(0, 0, 20) * Rectangle(8, 14)])


def _bezier_plate():
    """A plate whose one side is a Bezier curve, pulled out by a control point it never reaches."""
    outline = Bezier((0, 0), (10, 15), (20, 0)) + Line((20, 0), (0, 0))
    return extrude(make_face(outline), 5)


def _raised_patch():
    """A Bezier face whose middle stands above the four straight edges round it."""
    return Face.make_bezier_surface(
        [
            [(0, 0, 0), (5, 0, 0), (10, 0, 0)],
            [(0, 5, 0), (5, 5, 12), (10, 5, 0)],
            [(0, 10, 0), (5, 10, 0), (10, 10, 0)],
        ]
    )


def _together(*shapes):
    """The kernel's shapes in one compound, as they are."""
    from OCP.BRep import BRep_Builder
    from OCP.TopoDS import TopoDS_Compound

    both = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(both)
    for shape in shapes:
        builder.Add(both, shape)
    return both


# Most stand away from the origin and turned, so a bound taken where the surface
# was drawn rather than where the part stands does not hold them.
_HELD = {
    "a bar turned off the axes": lambda: Rot(10, 20, 30) * Box(30, 4, 4),
    "a cone to a point": lambda: Rot(40, 0, 25) * Cone(10, 0, 20),
    "a ring": lambda: Pos(-15, 25, 10) * Rot(20, 40, 0) * Torus(20, 3),
    "a ball cut by a block": lambda: (
        Pos(40, 30, -20) * (Sphere(10) & (Pos(5, 0, 0) * Box(10, 30, 30)))
    ),
    "a cylinder cut aslant": lambda: (
        Cylinder(5, 30) - Rot(0, 30, 0) * Pos(0, 0, 25) * Box(60, 60, 20)
    ),
    "a rounded block": lambda: fillet(Box(20, 20, 20).edges(), 3),
    "a spline plate": lambda: Rot(25, 35, 10) * _spline_plate(),
    "a Bezier plate": lambda: Rot(25, 35, 10) * _bezier_plate(),
    "a loft": lambda: Pos(-30, 12, 5) * Rot(15, 0, 40) * _loft(),
    "a raised Bezier patch": lambda: Pos(8, -4, 3) * Rot(0, 30, 0) * _raised_patch(),
    "a free-form ball": lambda: _as_nurbs(Sphere(6)),
    # Tilted off every axis and moved well off the origin, so a bound that read
    # the axis of turning wrongly, or not where the part is placed, leaves some
    # of the bulge outside it.
    "a turned free-form face": lambda: Pos(60, -40, 7) * Rot(30, 50, 10) * _vase(),
    # The patch's middle stands three millimetres up under a control point at
    # twelve, and offset thirty up it stands at thirty-three: past the offset
    # face's edges, which reach thirty, and past the patch's control points
    # grown by any less than seven tenths of the offset.
    "a face offset from a Bezier patch": lambda: _offset_patch(),
    "a face offset from a Bezier patch, moved and tilted": lambda: (
        Pos(-25, 15, 40) * Rot(35, -20, 50) * _offset_patch()
    ),
    "a plate with offset sides": lambda: Pos(5, 9, -3) * Rot(25, 40, 15) * _offset_sketch_plate(),
    "a chamfered nut": lambda: Pos(30, -20, 9) * Rot(25, 40, 15) * _chamfered_nut(),
    "a plate with a parabolic side": lambda: Pos(-7, 3, 2) * Rot(25, 40, 15) * _parabolic_plate(),
    "a plate with a hyperbolic side": lambda: Pos(4, -6, 1) * Rot(25, 40, 15) * _hyperbolic_plate(),
}


def _sticks_out(box, part):
    """How far the most outlying point of ``part``'s mesh lies past ``box``; at most zero when held."""
    low = box.Get()
    return max(
        max(low[axis] - value, value - low[axis + 3])
        for point in part.tessellate(0.05)[0]
        for axis, value in enumerate((point.X, point.Y, point.Z))
    )


@pytest.mark.parametrize("name", sorted(_HELD))
def test_the_box_that_settles_a_pair_holds_every_point_of_the_part(name):
    import cadless.assembly_measure as module

    part = _HELD[name]()
    assert _sticks_out(module._enclosing_box(part.wrapped), part) <= 0.0


def test_far_pairs_of_curved_and_free_form_parts_need_no_probe():
    parts = [
        fillet(Box(20, 20, 20).edges(), 3),
        Pos(80, 0, 0) * Torus(20, 3),
        Pos(0, 80, 0) * _spline_plate(),
        Pos(0, 0, 80) * _loft(),
    ]
    m = measure_assembly(parts, probe_budget=0)
    assert _pairs_line(m) == []
    assert len(m.gaps) == 6


def test_a_free_form_edge_is_bounded_by_its_control_points():
    # By its control points, not by the mesh or a search over the curve: the
    # plate's free-form edge reaches up towards a control point at fifteen, and
    # the box reaches that point whatever the kernel's searches find.
    import cadless.assembly_measure as module

    assert module._enclosing_box(_bezier_plate().wrapped).Get()[4] >= 15.0


def test_a_face_with_no_edge_leaves_the_shape_without_a_box():
    # A plane with no edge runs on for ever, so nothing drawn from the cube
    # beside it bounds the two together.
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.gp import gp_Pln

    import cadless.assembly_measure as module

    both = _together(Box(10, 10, 10).wrapped, BRepBuilderAPI_MakeFace(gp_Pln()).Face())
    assert module._enclosing_box(both) is None


def test_an_edge_that_runs_on_without_end_leaves_the_shape_without_a_box():
    # A straight edge with no ends runs on for ever, so nothing drawn from the
    # cube beside it bounds the two together.
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
    from OCP.gp import gp_Lin

    import cadless.assembly_measure as module

    line = BRepBuilderAPI_MakeEdge(gp_Lin()).Edge()
    assert module._enclosing_box(_together(Box(10, 10, 10).wrapped, line)) is None


def test_a_shape_with_nothing_in_it_has_no_box():
    import cadless.assembly_measure as module

    assert module._enclosing_box(_together()) is None


def test_a_point_standing_loose_in_a_shape_is_held_too():
    # No edge ends on it, and the kernel measures a distance to it all the same.
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.gp import gp_Pnt

    import cadless.assembly_measure as module

    both = _together(Box(10, 10, 10).wrapped, BRepBuilderAPI_MakeVertex(gp_Pnt(50, 0, 0)).Vertex())
    assert Compound(both).distance_to(Pos(55, 0, 0) * Box(1, 1, 1)) < 5.0
    assert module._enclosing_box(both).Get()[3] >= 50.0


@pytest.mark.parametrize(
    "held", ["alone", "after a sound solid", "after the same solid the right way out"]
)
def test_a_solid_turned_inside_out_is_not_settled_by_its_boxes(held, pair_probes):
    # To the kernel such a solid is everything outside its shell, so it shares
    # the whole of a cube standing well clear of that shell, and the build is
    # refused for it. No box holds what it takes the solid to be, whether the
    # part is that solid or holds it behind another -- the same solid the right
    # way out among them, which a look at each distinct solid passes over.
    from OCP.TopoDS import TopoDS

    cube = Box(10, 10, 10).solid().wrapped
    part = Solid(TopoDS.Solid_s(cube.Reversed()))
    if held == "after a sound solid":
        part = Compound(_together((Pos(0, 20, 0) * Box(5, 5, 5)).wrapped, part.wrapped))
    elif held == "after the same solid the right way out":
        part = Compound(_together(cube, part.wrapped))
    m = measure_assembly([part, Pos(60, 0, 0) * Box(10, 10, 10)], probe_budget=3)
    assert pair_probes == {"shared": 1, "distance": 1}
    assert [entry[:2] for entry in m.overlaps] == [[0, 1]]


def test_a_shape_loose_about_one_edge_gets_a_box_that_much_wider():
    # The kernel lets an edge sit as far off its face as the edge's tolerance, so
    # a box drawn from the edges has to reach as far as the loosest of them.
    from OCP.ShapeFix import ShapeFix_ShapeTolerance

    import cadless.assembly_measure as module

    cube = Box(10, 10, 10)
    ShapeFix_ShapeTolerance().SetTolerance(cube.edges()[0].wrapped, 0.5)
    assert module._enclosing_box(cube.wrapped).Get()[0] <= -5.5


def test_a_part_with_nothing_in_it_is_reported_rather_than_raised():
    m = measure_assembly([Box(10, 10, 10), Solid()])
    assert any("the distance could not be computed" in reason for reason in m.unchecked)


def test_five_hundred_parts_have_their_pairs_measured():
    row = [Pos(30 * index, 0, 0) * Box(10, 10, 10) for index in range(500)]
    m = measure_assembly(row, probe_budget=0, time_budget=600.0)
    assert _pairs_line(m) == []
    assert len(m.gaps) == 124_750


def test_a_build_of_more_parts_than_that_is_said_before_any_pair_is_measured():
    row = [Pos(30 * index, 0, 0) * Box(10, 10, 10) for index in range(501)]
    m = measure_assembly(row)
    assert any("the build has 501 parts" in reason for reason in _pairs_line(m))
    assert m.gaps == []
    assert len(m.part_bboxes) == 501


def test_a_measurement_stopped_at_the_pairs_says_why_no_order_was_looked_for():
    # Without a line of its own the report read as though the order had been
    # looked for and nothing had come back.
    report = evaluate_assembly(measure_assembly(_caged(), probe_budget=1), _WIDEST_CLEARANCE)
    about_the_order = [line for line in report.unchecked if line.startswith("assembly order:")]
    assert about_the_order == ["assembly order: not looked for, as not every pair was measured"]


_WIDEST_CLEARANCE = AssemblySpec(volume=BuildVolume(210.0, 200.0, 195.0), clearance_mm=2.0)


@pytest.mark.parametrize(("gap", "joined"), [(7.9, True), (8.015, False), (8.5, False)])
def test_what_joins_at_the_largest_clearance_is_ruled_alike_either_side_of_the_boxes(gap, joined):
    # At a clearance of 2 mm parts join when they come within 8 mm. A pair a
    # hair past that is measured and one well past it is settled by its boxes,
    # and neither may read as joined.
    report = evaluate_assembly(measure_assembly(_two_boxes(gap)), _WIDEST_CLEARANCE)
    assert report.joints == ([[1], [0]] if joined else [[], []])


# --- the assembly order ---------------------------------------------------


def test_a_two_part_split_has_an_order():
    m = measure_assembly(_mated_pair())
    assert m.order is not None
    assert sorted(m.order) == [0, 1]
    assert m.trapped == []


def test_a_chain_of_four_has_an_order():
    chain = [Pos(i * (20 + CLEARANCE), 0, 0) * Box(20, 20, 10) for i in range(4)]
    m = measure_assembly(chain)
    assert m.order is not None
    assert sorted(m.order) == [0, 1, 2, 3]


def test_the_cage_fixture_holds_its_block_without_touching_it():
    # The trapping tests below are only about caging if the fixture is disjoint.
    # Asserted here rather than assumed, because an interpenetrating pile blocks
    # every part at rest and would pass them for the wrong reason.
    m = measure_assembly(_caged())
    assert m.overlaps == []


def test_a_caged_part_has_no_order_and_is_named():
    m = measure_assembly(_caged())
    assert m.order is None
    assert 0 in m.trapped


def _set_into_each_other():
    """Two blocks sharing 1 mm of their length, and a third standing free above."""
    return [Box(20, 20, 10), Pos(19, 0, 0) * Box(20, 20, 10), Pos(0, 0, 30) * Box(10, 10, 10)]


def test_an_order_lost_only_to_an_overlap_is_found_once_the_pair_ignores_itself():
    # A part sharing volume with another cannot move at all, so the pair is
    # trapped; let pass through each other, every part comes out.
    m = measure_assembly(_set_into_each_other())
    assert m.order is None
    assert sorted(m.trapped) == [0, 1]
    assert m.freed_without_overlaps is True


def test_an_order_the_overlaps_do_not_explain_is_not_put_down_to_them():
    # The cage holds its block whatever the overlapping pair beside it does.
    parts = [*_caged(), Pos(60, 0, 0) * Box(20, 20, 10), Pos(79, 0, 0) * Box(20, 20, 10)]
    m = measure_assembly(parts)
    assert m.order is None
    assert m.freed_without_overlaps is False


def test_no_overlap_means_no_second_search():
    assert measure_assembly(_caged()).freed_without_overlaps is None


def test_a_second_search_that_cannot_rule_makes_no_claim(monkeypatch):
    # Its reason is about a build that does not exist, so it is not reported either.
    import cadless.assembly_measure as module

    real = module._disassembly_order

    def spent_when_ignoring(parts, budget, scene=None, labels=None, ignoring=None):
        if ignoring:
            return (
                None,
                [],
                ["assembly order: the search ran out of budget before it could rule"],
                [],
            )
        return real(parts, budget, scene, labels)

    monkeypatch.setattr(module, "_disassembly_order", spent_when_ignoring)
    m = measure_assembly(_set_into_each_other())
    assert m.freed_without_overlaps is None
    assert not any("ran out of budget" in reason for reason in m.unchecked)


def test_a_blocker_thinner_than_a_coarse_step_is_not_jumped():
    # The failure this guards: a search that advances by a fixed step clears a
    # thin wall on both sides without ever sampling inside it, and reports a
    # sealed-in part as free. This shell is 0.4 mm thick against tens of
    # millimetres of travel, so only a search that rules the whole path catches
    # it -- sweeping it, or walking it by the measured separation.
    m = measure_assembly(_caged(wall=0.4))
    assert m.order is None
    assert 0 in m.trapped


def test_an_interlocking_joint_slides_apart_rather_than_pulling_apart():
    # A tab in a socket: the order search must find the slide axis. If it only
    # ever tried the face normal it would call this trapped.
    tab = Box(20, 20, 10) + Pos(12, 0, 0) * Box(6, 12, 6)
    socket = (Pos(26, 0, 0) * Box(20, 20, 10)) - (Pos(12, 0, 0) * Box(6, 12.4, 6.4))
    m = measure_assembly([tab, socket])
    assert m.overlaps == []
    assert m.order is not None


def _captive_tongue(angle):
    """A tongue in a blind pocket: it can leave along one direction and no other.

    Rotated, that direction stops being an axis, which is the case the six axes
    alone cannot answer.
    """
    tongue = Box(20, 20, 20) + Pos(14, 0, 0) * Box(8, 10, 10)
    body = Pos(20, 0, 0) * Box(20, 20, 20)
    pocket = Pos(14, 0, 0) * Box(8 + CLEARANCE, 10 + CLEARANCE, 10 + CLEARANCE)
    return [Rot(0, 0, angle) * tongue, Rot(0, 0, angle) * (body - pocket)]


def test_a_joint_whose_only_exit_is_an_axis_has_an_order():
    m = measure_assembly(_captive_tongue(0))
    assert m.order is not None


def test_a_joint_whose_only_exit_is_not_an_axis_still_has_an_order():
    # Measured: at this rotation not one of the six axes is free, so a search
    # trying only those refuses a joint that comes apart perfectly well. The
    # directions taken from the geometry are what stop that false refusal, and
    # this is the fixture that shows it -- the unrotated case above passes either
    # way, so it cannot.
    m = measure_assembly(_captive_tongue(45))
    assert m.order is not None
    assert m.trapped == []


# --- the travel test itself -----------------------------------------------


def test_a_grazing_contact_is_not_stepped_over():
    """The clash this catches lasts 0.69 mm of travel and is not near either end.

    Measured on this exact pair: sliding the first cube along (1,1,0) clips the
    corner of the second between t=14.150 and t=14.840. A search advancing by a
    fixed fraction of a part's size samples 14.02 and then 19.02 and reports the
    part free -- the interval a grazing contact occupies has nothing to do with
    how thick either part is, so no fraction of a part bounds it. Ruling the whole
    path -- sweeping it, or walking it by the measured separation -- is what
    closes this.
    """
    from build123d import Vector

    import cadless.assembly_measure as module

    first = Pos(5, 5, 5) * Box(10, 10, 10)
    second = Pos(25, 5.5, 5) * Box(10, 10, 10)
    parts = [first, second]
    scene = module._Scene(parts)
    heading = Vector(1, 1, 0).normalized()
    budget = module._Budget(10**6, 600.0)

    verdict = module._rule_heading(
        parts,
        module._spheres(scene, budget),
        0,
        [1],
        heading,
        module._look_ahead(parts),
        budget,
        scene,
    )
    assert verdict == BLOCKED, "the search walked past a real collision"


# --- failing closed -------------------------------------------------------


class _Awkward:
    """A part whose kernel operations raise, as a degenerate solid's can.

    Real enough for the measurement to get as far as calling them: it answers a
    bounding box and moves, and fails at exactly the two probes that matter.
    """

    def __init__(self, size=(10.0, 10.0, 10.0), centre=(0.0, 0.0, 0.0)):
        self._size = SimpleNamespace(X=size[0], Y=size[1], Z=size[2])
        self._centre = SimpleNamespace(X=centre[0], Y=centre[1], Z=centre[2])

    def bounding_box(self):
        return SimpleNamespace(size=self._size, center=lambda: self._centre)

    def intersect(self, other, include_touched=False):
        raise RuntimeError("OCCT boolean failed")

    def distance_to(self, other):
        raise RuntimeError("OCCT distance failed")

    def moved(self, location):
        return self


def test_an_overlap_probe_the_kernel_refuses_is_reported_not_assumed_away():
    m = measure_assembly([_Awkward(), _Awkward(centre=(30.0, 0.0, 0.0))])
    assert any("shared volume" in reason for reason in m.unchecked)


def test_a_distance_probe_the_kernel_refuses_is_reported_not_assumed_away():
    m = measure_assembly([_Awkward(), _Awkward(centre=(30.0, 0.0, 0.0))])
    assert any("gap" in reason for reason in m.unchecked)
    assert m.gaps == []


_SPEC = AssemblySpec(volume=BuildVolume(210.0, 200.0, 195.0), clearance_mm=CLEARANCE)


@pytest.fixture(params=[math.nan, math.inf], ids=["nan", "inf"])
def volumes_are_not_numbers(request, monkeypatch):
    """Every volume the kernel computes comes back as no measurement."""
    from OCP.GProp import GProp_GProps

    monkeypatch.setattr(GProp_GProps, "Mass", lambda self: request.param)


@pytest.fixture(params=[math.nan, math.inf], ids=["nan", "inf"])
def distances_are_not_numbers(request, monkeypatch):
    """Every distance the kernel computes comes back as no measurement."""
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape

    monkeypatch.setattr(BRepExtrema_DistShapeShape, "Value", lambda self: request.param)


def test_a_shared_volume_that_is_not_a_number_is_reported_not_dropped(volumes_are_not_numbers):
    m = measure_assembly([Box(20, 20, 10), Pos(19, 0, 0) * Box(20, 20, 10)])
    assert m.overlaps == []
    assert any(
        reason.startswith("shared volume between part 1 and part 2") for reason in m.unchecked
    )


def test_a_negative_shared_volume_is_no_answer(monkeypatch):
    # The kernel's volume is signed, and no intersection holds less than nothing.
    from OCP.GProp import GProp_GProps

    from cadless.assembly_measure import _shared_volume

    monkeypatch.setattr(GProp_GProps, "Mass", lambda self: -5.0)
    assert _shared_volume(Box(20, 20, 10), Pos(19, 0, 0) * Box(20, 20, 10)) is None


def test_interpenetrating_parts_measured_as_no_number_are_given_no_order(monkeypatch):
    # NaN alone: an infinite volume ends with no order whether it is refused or
    # read as a clash, so it could not tell the two apart.
    from OCP.GProp import GProp_GProps

    monkeypatch.setattr(GProp_GProps, "Mass", lambda self: math.nan)
    m = measure_assembly([Box(20, 20, 10), Pos(19, 0, 0) * Box(20, 20, 10)])
    assert m.order is None


def test_a_distance_that_is_not_a_number_is_reported_not_recorded(distances_are_not_numbers):
    m = measure_assembly([Box(10, 10, 10), Pos(15, 0, 0) * Box(10, 10, 10)])
    assert m.gaps == []
    assert any(reason.startswith("gap between part 1 and part 2") for reason in m.unchecked)


def test_a_sound_joint_whose_distance_was_not_measured_is_not_called_loose(
    distances_are_not_numbers,
):
    report = evaluate_assembly(measure_assembly(_mated_pair()), _SPEC)
    assert report.failures == []


def test_parts_the_budget_left_unmeasured_are_not_called_loose():
    chain = [Box(20, 20, 10), Pos(20.2, 0, 0) * Box(20, 20, 10), Pos(40.4, 0, 0) * Box(20, 20, 10)]
    report = evaluate_assembly(measure_assembly(chain, probe_budget=2), _SPEC)
    assert report.failures == []


def test_a_prism_volume_that_is_not_a_number_is_no_answer(volumes_are_not_numbers):
    from cadless.assembly_measure import _prism_overlap

    assert (
        _prism_overlap(Box(20, 20, 10).wrapped, (Pos(10, 0, 0) * Box(20, 20, 10)).wrapped) is None
    )


def test_a_cut_volume_that_is_not_a_number_is_no_answer(volumes_are_not_numbers):
    from cadless.assembly_measure import _cut_volume

    assert _cut_volume(Box(20, 20, 10), Pos(10, 0, 0) * Box(20, 20, 10)) is None


def test_a_prism_whose_volume_is_not_a_number_is_no_sweep(volumes_are_not_numbers):
    # Its sign says which way it faces, and a volume that is not finite says
    # nothing a finite sweep could enclose.
    from OCP.gp import gp_Vec

    from cadless.assembly_measure import _prism

    assert _prism(Box(10, 10, 10).faces()[0].wrapped, gp_Vec(0, 0, 5)) is None


def test_a_part_with_no_measurable_size_stops_the_order_search():
    m = measure_assembly([_Awkward(size=(0.0, 10.0, 10.0)), _Awkward(centre=(30.0, 0.0, 0.0))])
    assert m.order is None
    assert any("no measurable size" in reason for reason in m.unchecked)


_ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("position", ["nan", "inf", "1.7e308"])
def test_a_part_placed_at_no_number_is_measured_against_nothing(position):
    # Handed such a part, the kernel can stay inside one call past any budget, or
    # never come back, and a budget cannot interrupt a call already running. So
    # the measurement runs in an interpreter of its own here, where a hang fails
    # the test instead of holding the suite. The last position is a number, but
    # the middle of a box there is not.
    probe = (
        "import json, time\n"
        "from build123d import Box, Pos\n"
        "from cadless.assembly_measure import measure_assembly\n"
        f"first = Pos(float({position!r}), 0, 0) * Box(20, 20, 10)\n"
        "start = time.monotonic()\n"
        "m = measure_assembly([first, Pos(30, 0, 0) * Box(20, 20, 10)], time_budget=5.0)\n"
        "print(json.dumps([time.monotonic() - start, m.unchecked]))\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    seconds, unchecked = json.loads(done.stdout)
    assert seconds < 5.0
    assert any(r.startswith("overlap and gap between every pair: part 1") for r in unchecked)
    assert "assembly order: a part has no measurable size" in unchecked


def test_parts_that_cannot_meet_along_a_direction_are_not_stepped_through():
    # Their bounding spheres miss each other entirely perpendicular to every
    # travel direction, so the search skips straight past without probing. The
    # skip is exact rather than an approximation, which is why it is allowed to
    # short-circuit at all.
    m = measure_assembly([Box(10, 10, 10), Pos(0, 500, 0) * Box(10, 10, 10)])
    assert m.order is not None
    assert m.trapped == []


def _as_nurbs(part):
    """The same solid with every face rewritten as a B-spline surface.

    No exact sweep is built for a B-spline face, so a pair made of these is the
    one the search still walks.
    """
    from build123d import Solid
    from OCP.BRepBuilderAPI import BRepBuilderAPI_NurbsConvert
    from OCP.TopAbs import TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    converted = BRepBuilderAPI_NurbsConvert(part.solid().wrapped, True).Shape()
    solid = Solid(TopoDS.Solid_s(TopExp_Explorer(converted, TopAbs_SOLID).Current()))
    assert {face.geom_type for face in solid.faces()} == {GeomType.BSPLINE}
    return solid


def test_a_distance_probe_that_cannot_run_is_reported_rather_than_cleared(monkeypatch):
    # Where the search walks, it advances by the measured separation, so the
    # distance query is what it rests on. One the kernel could not answer must not
    # read as "nothing in the way" -- that frees a part on no evidence -- nor as a
    # trap nobody measured, which sends a repair after geometry that may be fine.
    import cadless.assembly_measure as module

    monkeypatch.setattr(module, "_distance", lambda first, second: None)
    m = measure_assembly([_as_nurbs(part) for part in _touching_pair()])
    assert m.order is None
    assert m.trapped == []
    assert any("could not measure part 1 and part 2" in reason for reason in m.unchecked)


def test_a_contact_the_walk_cannot_look_past_is_reported_rather_than_trapped(monkeypatch):
    # Blocks touching face to face, walked because neither can be swept: the
    # pairwise phase measures them where they stand, and every look the walk then
    # takes at the contact is refused. Nothing clashed, so nothing is trapped.
    import cadless.assembly_measure as module

    real = module._shared_volume
    calls = []

    def first_only(first, second):
        calls.append(1)
        return real(first, second) if len(calls) == 1 else None

    monkeypatch.setattr(module, "_shared_volume", first_only)
    pair = [_as_nurbs(Box(20, 20, 10)), _as_nurbs(Pos(20, 0, 0) * Box(20, 20, 10))]
    m = measure_assembly(pair)
    assert m.order is None
    assert m.trapped == []
    assert any("could not measure part 1 and part 2" in reason for reason in m.unchecked)


def test_a_clash_probe_that_cannot_run_is_reported_rather_than_cleared(monkeypatch):
    # The other half: where two parts stand touching, the shared volume is what
    # says whether they clash, so a refused volume query is reported the same way.
    import cadless.assembly_measure as module

    monkeypatch.setattr(module, "_shared_volume", lambda first, second: None)
    m = measure_assembly([Box(20, 20, 10), Pos(20, 0, 0) * Box(20, 20, 10)])
    assert m.order is None
    assert m.trapped == []
    assert any("could not measure part 1 and part 2" in reason for reason in m.unchecked)


def test_a_budget_spent_on_the_pairwise_phase_is_reported():
    # One budget covers the whole measurement, so a tiny one runs out on the very
    # first pair -- before the order search is ever reached.
    m = measure_assembly(_caged(), probe_budget=1)
    assert m.order is None
    assert any("pairs" in reason for reason in m.unchecked)


def test_a_budget_spent_on_the_order_search_is_reported_as_that():
    # Enough for the pairwise phase of the two-part fixture, which spends two
    # probes per pair, but not for the search that follows it.
    m = measure_assembly(_caged(), probe_budget=2 + 2)
    assert m.order is None
    assert any("order" in reason for reason in m.unchecked)


def test_a_spent_budget_does_not_masquerade_as_a_trapped_part():
    # "We ran out of budget" and "this part is walled in" are different answers
    # and the policy layer reports them differently, so they must not be conflated.
    assert measure_assembly(_caged(), probe_budget=1).trapped == []
    assert measure_assembly(_caged(), probe_budget=2 + 2).trapped == []


def test_a_spent_time_budget_stops_the_measurement():
    # The probe count bounds how many kernel calls run; the clock bounds how long
    # they take. A pathological solid can make one call slow, which counting
    # alone would never notice.
    m = measure_assembly(_caged(), time_budget=0.0)
    assert m.order is None
    assert m.unchecked


# --- degenerate inputs ----------------------------------------------------


def test_a_single_part_measures_no_relations():
    m = measure_assembly([Box(10, 10, 10)])
    assert m.part_bboxes == [pytest.approx([10.0, 10.0, 10.0], rel=1e-6)]
    assert m.overlaps == []
    assert m.gaps == []
    assert m.order == [0]


def test_no_parts_measures_nothing():
    m = measure_assembly([])
    assert m.part_bboxes == []
    assert m.order == []


# --- the swept volume -----------------------------------------------------

PIN_CLEARANCE = 0.05


def _bored_block():
    """A block with a round hole straight through it, and the pin standing in it.

    The pin runs out of both ends, so the block slides off it along the bore and
    is caught by it every other way. The gap is a running fit's, far below the
    smallest step a stepped search would take.
    """
    block = Box(30, 30, 20) - Cylinder(5 + PIN_CLEARANCE, 22)
    return [block, Cylinder(5, 40)]


def _pin_in_a_blind_hole():
    """A pin in a hole that stops short of the block's far face.

    The hole's floor is the one face of the block that stops it rising off the
    pin, and the pin sits wholly beyond where that face starts -- so only the
    face's prism reaches it, never the face read where it lies.
    """
    block = Box(30, 30, 20) - Pos(0, 0, 3) * Cylinder(5 + PIN_CLEARANCE, 15)
    pin = Pos(0, 0, 5.55) * Cylinder(5, 20)
    return [block, pin]


def _rule(parts, index, heading):
    """How the search rules one part sliding along ``heading``: free, blocked or undecided."""
    import cadless.assembly_measure as module

    scene = module._Scene(parts)
    others = [other for other in range(len(parts)) if other != index]
    budget = module._Budget(10**6, 600.0)
    return module._rule_heading(
        parts,
        module._spheres(scene, budget),
        index,
        others,
        Vector(*heading).normalized(),
        module._look_ahead(parts),
        budget,
        scene,
    )


def test_a_clash_shorter_than_the_smallest_step_is_not_jumped():
    # Measured on this pair: sliding the first cube along (1,1,0) clips the second
    # for t in [0.071, 0.183] mm of travel, up to 0.016 mm^3 deep. They start
    # 0.05 mm apart, so a search that steps by the larger of the gap and a floor
    # of 2% of a cube (0.2 mm) lands first at 0.2, past the clash.
    first = Box(10, 10, 10, align=(Align.MIN, Align.MIN, Align.MIN))
    second = Pos(10.05, -9.87, 0) * Box(10, 10, 10, align=(Align.MIN, Align.MIN, Align.MIN))
    assert _rule([first, second], 0, (1, 1, 0)) == BLOCKED, "stepped over a real collision"


def test_a_pin_in_a_close_bore_is_ruled_within_a_small_budget():
    # A stepped search pays one probe per floor step to slide the block along the
    # pin, a few hundred here; settling the pin inside the bore costs a handful.
    m = measure_assembly(_bored_block(), probe_budget=60)
    assert m.unchecked == []
    assert m.order is not None


def _vase_and_a_block_grazing_its_bulge(depth=0.03):
    """A revolved-spline vase, and a block whose path cuts ``depth`` into its bulge.

    A surface of revolution is the kind a quick bounding box only samples, and
    the bulge pokes out past such a box -- so a block passing that close is the
    case where a prefilter on loose boxes skips a boolean that clashes.
    """
    from build123d import (
        Axis,
        BuildLine,
        BuildPart,
        BuildSketch,
        Line,
        Plane,
        Spline,
        make_face,
        revolve,
    )
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepTools import BRepTools

    with BuildPart() as made:
        with BuildSketch(Plane.XZ):
            with BuildLine():
                Spline((0, 0), (24, 9), (15, 30), (27, 54), (0, 66))
                Line((0, 66), (0, 0))
            make_face()
        revolve(axis=Axis.Z)
    vase = made.part
    widest = (float("-inf"), 0.0)
    for face in vase.faces():
        umin, umax, vmin, vmax = BRepTools.UVBounds_s(face.wrapped)
        surface = BRepAdaptor_Surface(face.wrapped)
        for step in range(4001):
            point = surface.Value(umin, vmin + (vmax - vmin) * step / 4000)
            widest = max(widest, (point.X(), point.Z()))
    reach, height = widest
    return [Pos(reach - depth + 2.5, -60, height) * Box(5, 2, 4), vase]


def test_a_block_grazing_a_curved_bulge_is_stopped_by_it():
    from build123d import Location

    from cadless.assembly_check import OVERLAP_EPSILON_MM3
    from cadless.assembly_measure import _shared_volume

    block, vase = _vase_and_a_block_grazing_its_bulge()
    crossing = block.moved(Location(Vector(0, 60, 0)))
    assert _shared_volume(crossing, vase) > OVERLAP_EPSILON_MM3, "the fixture lost its clash"
    assert _rule([block, vase], 0, (0, 1, 0)) == BLOCKED


def test_a_lid_resting_on_its_box_lifts_straight_off():
    box = Box(20, 20, 10)
    lid = Pos(0, 0, 6) * Box(20, 20, 2)
    assert _rule([box, lid], 1, (0, 0, 1)) == FREE


def test_a_block_slides_along_the_face_it_rests_on():
    # Contact along a whole face, the case where a boolean on coplanar faces can
    # leave a sliver of volume that is not there and refuse a free part.
    base = Box(20, 20, 10)
    block = Pos(0, 0, 10) * Box(20, 20, 10)
    assert _rule([base, block], 1, (1, 0, 0)) == FREE


def test_a_block_cannot_rise_off_a_pin_that_bottoms_in_its_hole():
    assert _rule(_pin_in_a_blind_hole(), 0, (0, 0, 1)) == BLOCKED


def test_a_block_drops_off_a_pin_that_leaves_its_hole():
    assert _rule(_pin_in_a_blind_hole(), 0, (0, 0, -1)) == FREE


def _channel_and_bar():
    """An open channel and a bar lying loose in its slot, longer than the channel.

    The channel slides off along the slot, and the prism of its end face reaches
    over the bar's protruding end on the way -- so ruling it free takes a boolean
    that comes back empty, rather than a box test that never needed one.
    """
    channel = Box(40, 20, 10) - Pos(0, 0, 2) * Box(42, 10.4, 10)
    return [channel, Box(60, 10, 4)]


@pytest.mark.parametrize("heading, verdict", [((1, 0, 0), FREE), ((0, 0, 1), BLOCKED)])
def test_a_prism_boolean_the_kernel_refuses_has_the_pair_ruled_another_way(
    monkeypatch, heading, verdict
):
    # A refused boolean is neither a clash nor a clear path, so the pair is ruled
    # another way: along the slot, by the bar swept back against the channel; up,
    # by walking the channel until its floor meets the bar.
    import cadless.assembly_measure as module

    monkeypatch.setattr(module, "_prism_overlap", lambda prism, other: None)
    assert _rule(_channel_and_bar(), 0, heading) == verdict


def test_a_sweep_the_kernel_will_not_build_leaves_the_pair_to_the_walk(monkeypatch):
    # A refused sweep is no clash, so blocking on it refuses a part that comes
    # out freely; the pair is walked instead, which measures it another way.
    import cadless.assembly_measure as module

    monkeypatch.setattr(module, "_sweep_pieces", lambda part, direction, length: None)
    assert _rule(_channel_and_bar(), 0, (1, 0, 0)) == FREE


def test_a_pair_that_can_be_neither_swept_nor_measured_is_left_undecided(monkeypatch):
    import cadless.assembly_measure as module

    monkeypatch.setattr(module, "_sweep_pieces", lambda part, direction, length: None)
    monkeypatch.setattr(module, "_distance", lambda first, second: None)
    assert _rule(_channel_and_bar(), 0, (1, 0, 0)) == UNDECIDED


def _swept_volume(part, heading, length):
    """The volume of the part fused with the pieces of its sweep."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    import cadless.assembly_measure as module

    pieces = module._sweep_pieces(part, Vector(*heading).normalized(), length)
    assert pieces is not None
    shape = part.wrapped
    for prism, _ in pieces:
        shape = BRepAlgoAPI_Fuse(shape, prism).Shape()
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, props)
    return props.Mass()


def _shadow_area(rims, heading):
    """The area of the convex hull of ``rims`` seen along ``heading``.

    For a convex solid the volume it sweeps over a straight travel ``L`` is its
    own volume plus ``L`` times that area -- an answer that owes nothing to the
    kernel, which is what makes it an oracle for the sweep.
    """
    import numpy as np

    d = np.asarray(heading, dtype=float)
    d /= np.linalg.norm(d)
    first = np.cross(d, [0.0, 0.0, 1.0] if abs(d[2]) < 0.9 else [1.0, 0.0, 0.0])
    first /= np.linalg.norm(first)
    second = np.cross(d, first)
    flat = sorted({(float(p @ first), float(p @ second)) for p in np.asarray(rims)})

    def half(points):
        hull = []
        for p in points:
            while (
                len(hull) > 1
                and (
                    (hull[-1][0] - hull[-2][0]) * (p[1] - hull[-2][1])
                    - (hull[-1][1] - hull[-2][1]) * (p[0] - hull[-2][0])
                )
                <= 0
            ):
                hull.pop()
            hull.append(p)
        return hull

    ring = half(flat)[:-1] + half(flat[::-1])[:-1]
    xs, ys = np.array([p[0] for p in ring]), np.array([p[1] for p in ring])
    return 0.5 * abs(float(np.dot(xs, np.roll(ys, -1)) - np.dot(ys, np.roll(xs, -1))))


def _rim(radius, z, samples=4000):
    import numpy as np

    angles = np.linspace(0.0, 2.0 * np.pi, samples, endpoint=False)
    return np.stack([radius * np.cos(angles), radius * np.sin(angles), np.full(samples, z)], 1)


@pytest.mark.parametrize("heading", [(1, 0, 0), (0, 0, 1), (1, 0, 1), (0.3, -0.5, 0.8)])
def test_a_cylinder_sweeps_exactly_the_volume_it_passes_over(heading):
    import math

    import numpy as np

    length = 20.0
    expected = math.pi * 25 * 10 + length * _shadow_area(
        np.concatenate([_rim(5, -5), _rim(5, 5)]), heading
    )
    assert _swept_volume(Cylinder(5, 10), heading, length) == pytest.approx(expected, rel=1e-4)


@pytest.mark.parametrize("heading", [(1, 0, 0), (0, 0, 1), (0, 0, -1), (1, 0, 1), (0.3, -0.5, 0.8)])
def test_a_cone_sweeps_exactly_the_volume_it_passes_over(heading):
    # The oblique headings are the ones that cut a cone off its axis-square
    # silhouette: a cut placed as for a cylinder folds the prism and still
    # builds a solid, only with the wrong volume.
    import math

    import numpy as np

    length = 20.0
    frustum = math.pi * 10 / 3 * (6 * 6 + 6 * 3 + 3 * 3)
    expected = frustum + length * _shadow_area(np.concatenate([_rim(6, -5), _rim(3, 5)]), heading)
    swept = _swept_volume(Cone(6, 3, 10), heading, length)
    assert swept == pytest.approx(expected, rel=1e-4)


@pytest.mark.parametrize("heading", [(1, 0, 0), (1, 1, 0)])
def test_a_sphere_sweeps_exactly_the_volume_it_passes_over(heading):
    # Headings the oracle's own fuse can take: at some oblique ones the kernel
    # fuses the two halves' prisms to nothing, though each is right on its own.
    import math

    length = 20.0
    expected = 4 / 3 * math.pi * 5**3 + length * math.pi * 5**2
    assert _swept_volume(Sphere(5), heading, length) == pytest.approx(expected, rel=1e-4)


def _halves_built_inside_out(heading):
    """How many halves of a ball the kernel prisms inside out along ``heading``."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepGProp import BRepGProp
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCP.gp import gp_Vec
    from OCP.GProp import GProp_GProps

    import cadless.assembly_measure as module

    path = Vector(*heading).normalized()
    face = Sphere(5).faces()[0].wrapped
    halves = module._cut_by_planes(face, module._silhouette_planes(BRepAdaptor_Surface(face), path))
    inside_out = 0
    for half in halves:
        props = GProp_GProps()
        prism = BRepPrimAPI_MakePrism(half, gp_Vec(path.X * 20, path.Y * 20, path.Z * 20))
        BRepGProp.VolumeProperties_s(prism.Shape(), props)
        inside_out += props.Mass() < 0
    return inside_out


BALL_HEADINGS = [(-0.639, 0.739, -0.213), (0.576, 0.694, 0.432)]


@pytest.mark.parametrize("heading", BALL_HEADINGS)
def test_a_ball_passes_a_block_beside_its_path(heading):
    # At these headings the kernel builds one half's prism inside out. Read as it
    # comes, it holds everything outside the ball's path, so the block beside the
    # path reads as a clash.
    assert _halves_built_inside_out(heading) > 0, "the kernel no longer does this here"
    path = Vector(*heading).normalized()
    beside = path.cross(Vector(0, 0, 1)).normalized()
    block = Pos(*(path * 10 + beside * 8)) * Box(2, 2, 2)
    assert _rule([Sphere(5), block], 0, heading) == FREE


@pytest.mark.parametrize("heading", BALL_HEADINGS)
def test_a_ball_is_stopped_by_a_block_in_its_path(heading):
    path = Vector(*heading).normalized()
    block = Pos(*(path * 10)) * Box(2, 2, 2)
    assert _rule([Sphere(5), block], 0, heading) == BLOCKED


def test_a_torus_sweeps_exactly_the_volume_it_passes_over_along_its_axis():
    # Every line along the axis meets the ring in one stretch at most, so the
    # sweep is the ring plus the travel times the annulus it shades.
    import math

    major, minor, length = 10.0, 3.0, 20.0
    ring = 2 * math.pi**2 * major * minor**2
    expected = ring + length * math.pi * ((major + minor) ** 2 - (major - minor) ** 2)
    swept = _swept_volume(Torus(major, minor), (0, 0, 1), length)
    assert swept == pytest.approx(expected, rel=1e-4)


@pytest.mark.parametrize("heading", [(1, 0, 0), (1, 1, 0)])
def test_a_torus_sweeps_exactly_the_volume_it_passes_over_across_its_axis(heading):
    # A line across the axis can meet the ring twice, either side of the hole.
    # Travelling further than the hole is wide fills the hole in, so the sweep is
    # the ring with its hole filled -- revolve R + sqrt(r^2 - z^2) about the axis --
    # plus the travel times the shadow, 4Rr + pi r^2.
    import math

    major, minor, length = 10.0, 3.0, 20.0
    assert length >= 2 * major  # wide enough to close the hole's widest chord
    filled = math.pi * (2 * minor * major**2 + math.pi * major * minor**2 + 4 / 3 * minor**3)
    expected = filled + length * (4 * major * minor + math.pi * minor**2)
    swept = _swept_volume(Torus(major, minor), heading, length)
    assert swept == pytest.approx(expected, rel=1e-4)


def _block_with_curved_skin():
    """The bored block with B-spline outer faces round a true cylindrical bore.

    Neither it nor a B-spline pin can be swept, so only the bore can settle the
    pair without walking it.
    """
    return _as_nurbs(Box(30, 30, 20)) - Cylinder(5 + PIN_CLEARANCE, 22)


def test_a_pin_inside_a_bore_is_settled_by_the_bore_alone():
    pin = _as_nurbs(Cylinder(5, 40))
    m = measure_assembly([pin, _block_with_curved_skin()], probe_budget=60)
    assert m.unchecked == []
    assert m.order is not None


def test_the_bore_test_spans_each_part_by_the_box_that_holds_it_for_certain(monkeypatch):
    # The rod that proves a pin inside its bore runs the length the boxes span
    # along the axis, so a box short of an end leaves that end unchecked.
    import cadless.assembly_measure as module

    spanned = []
    real = module._one_inside_the_other

    def recorded(parts, boxes, first, second, line, budget):
        spanned.append(dict(boxes))
        return real(parts, boxes, first, second, line, budget)

    monkeypatch.setattr(module, "_one_inside_the_other", recorded)
    parts = [_as_nurbs(Cylinder(5, 40)), _block_with_curved_skin()]
    scene = module._Scene(parts)
    scene.nested(0, 1, Vector(0, 0, 1), module._Budget(10**6, 600.0))
    assert spanned
    assert all(boxes[index] is scene.box(index) for boxes in spanned for index in boxes)


def test_a_thin_slanted_prism_keeps_its_sweep():
    # The tilted cylinder's end disc swept aslant makes a thin leaning prism,
    # which the kernel's test for a solid turned inside out reads as one. The
    # prism is built the right way out, so its box asks nothing of that test, and
    # the sweep is kept rather than left to the walk.
    import cadless.assembly_measure as module

    slanted = Rot(10, 20, 0) * Cylinder(5, 12)
    assert module._sweep_pieces(slanted, Vector(1, 2, 0).normalized(), 20.0) is not None


def test_a_sweep_s_pieces_are_each_boxed_round_the_prism_whatever_the_kernel_s_search_gives(
    monkeypatch,
):
    # A piece is skipped when its box misses the other part's, so its box has to
    # hold it. Here the kernel's search for a box stops a millimetre short of
    # every shape it is asked about.
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib

    import cadless.assembly_measure as module

    real = BRepBndLib.AddOptimal_s

    def short(shape, box, *flags):
        found = Bnd_Box()
        real(shape, found, *flags)
        if not found.IsVoid():
            corners = list(found.Get())
            corners[0] = min(corners[0] + 1.0, corners[3])
            box.Update(*corners)

    monkeypatch.setattr(BRepBndLib, "AddOptimal_s", staticmethod(short))
    slanted = Rot(10, 20, 0) * Cylinder(5, 12)
    pieces = module._sweep_pieces(slanted, Vector(1, 2, 0).normalized(), 20.0)
    assert max(_sticks_out(box, Solid(prism)) for prism, box in pieces) <= 0.0


def test_a_pin_with_a_head_wider_than_its_bore_is_not_settled_by_the_bore():
    # The head reaches past the bore's radius, so the pin is not inside the bore
    # and the bore must not answer for it: pushed further in, the head meets the
    # block.
    pin = _as_nurbs(Cylinder(5, 40) + Pos(0, 0, 20) * Cylinder(8, 4))
    assert _rule([pin, _block_with_curved_skin()], 0, (0, 0, -1)) == BLOCKED


def test_a_part_of_two_solids_is_not_settled_by_a_bore_one_of_them_sits_in():
    # The second solid sits outside the bore's cylinder, so the part is not inside
    # the bore though one of its solids is -- and pushed down, it lands on the block.
    from build123d import Compound

    pin = Compound([Cylinder(5, 40), Pos(12, 0, 15) * Box(2, 2, 2)])
    assert _rule([pin, _block_with_curved_skin()], 0, (0, 0, -1)) == BLOCKED


def _pin_bulging_past_its_bore():
    """A lofted pin whose middle bulges 0.01 mm past its bore, above a bored block.

    The pin's faces are B-splines, and at this orientation a distance query
    between it and the bore's cylinder misses where its face crosses the cylinder
    away from every edge -- reporting a gap of about 0.015 mm that is not there.
    Returns the pin, the block and the heading that pushes the pin into the bore.
    """
    from build123d import BuildPart, BuildSketch, Circle, Locations, Plane, loft

    bore = 5 + PIN_CLEARANCE
    turn = Rot(16.178, 258.639, 119.143)
    with BuildPart() as made:
        for level in range(5):
            plane = Plane.XY.offset(-20 + 10 * level).rotated((0, 0, 221.232))
            with BuildSketch(plane):
                with Locations((0, bore + 0.01 - 5 if level == 2 else 0)):
                    Circle(5)
        loft()
    pin = turn * (Pos(0, 0, 31) * made.part)
    block = turn * (Box(30, 30, 20) - Cylinder(bore, 22))
    down = Vector((turn * Pos(0, 0, -1)).position).normalized()
    return pin, block, down


def test_a_pin_bulging_past_its_bore_is_not_settled_by_the_bore():
    from build123d import Location

    from cadless.assembly_check import OVERLAP_EPSILON_MM3
    from cadless.assembly_measure import _shared_volume

    pin, block, down = _pin_bulging_past_its_bore()
    deepest = max(_shared_volume(pin.moved(Location(down * t)), block) for t in (21, 25, 31))
    assert deepest > OVERLAP_EPSILON_MM3, "the fixture lost its clash"
    assert _rule([pin, block], 0, (down.X, down.Y, down.Z)) == BLOCKED


def test_a_bore_whose_floor_the_distance_misses_does_not_settle_its_pin(monkeypatch):
    # Make the distance to the axis report the blind hole as an open 5.05 mm bore,
    # as a search that misses the hole's floor would. The floor still sits inside
    # the test cylinder, so the volume proof refuses the pair, and the pin pushed
    # down into the floor is still stopped by it.
    from build123d import Edge

    import cadless.assembly_measure as module

    block, pin = _pin_in_a_blind_hole()
    real = module._distance

    def missing_the_floor(first, second):
        if first is block and isinstance(second, Edge):
            return 5 + PIN_CLEARANCE
        return real(first, second)

    monkeypatch.setattr(module, "_distance", missing_the_floor)
    assert _rule([block, pin], 1, (0, 0, -1)) == BLOCKED


def test_a_part_no_box_holds_for_certain_stops_the_order_search(monkeypatch):
    # The channel rising meets the bar. With no box that holds the bar, no sphere
    # about it can say a heading misses it, and the box the bar gives of itself
    # is not one to prune by.
    import cadless.assembly_measure as module

    channel, bar = _channel_and_bar()
    real = module._enclosing_box
    monkeypatch.setattr(
        module, "_enclosing_box", lambda shape: None if shape is bar.wrapped else real(shape)
    )
    order, _, unchecked, _ = module._disassembly_order(
        [channel, bar], module._Budget(10**6, 600.0), labels=["channel", "bar"]
    )
    assert order is None
    assert unchecked == ["assembly order: nothing bounds bar for certain, so no heading was ruled"]


def test_a_part_s_box_is_taken_once_however_many_headings_ask_for_it(monkeypatch):
    # Taking it walks every face and edge of the part, and the search asks for
    # the same part's at each heading it rules: a caged block and its shell are
    # each ruled against the other along every one.
    import cadless.assembly_measure as module

    pair = _caged()
    taken = {id(part.wrapped): 0 for part in pair}
    real = module._enclosing_box

    def counted(shape):
        if id(shape) in taken:
            taken[id(shape)] += 1
        return real(shape)

    monkeypatch.setattr(module, "_enclosing_box", counted)
    measure_assembly(pair)
    assert set(taken.values()) == {1}


def test_a_box_short_of_a_free_form_solid_does_not_free_a_part_that_clashes(stopping_short_of):
    # The block rises past the side the kernel's tight box stops short on, and
    # shaves it on the way. Skipped on that box, the boolean that sees the clash
    # is never made.
    import cadless.assembly_measure as module

    ball = stopping_short_of(_as_nurbs(Sphere(120)), -118.9)
    block = Pos(-129.75, 0, -175) * Box(20.5, 10, 50)
    assert module._shared_volume(ball, Pos(0, 0, 175) * block) > 1.0
    assert _rule([ball, block], 1, (0, 0, 1)) == BLOCKED


def test_a_box_short_of_a_turned_free_form_face_does_not_free_a_part_that_clashes(
    stopping_short_of,
):
    # The vase's bulge is turned from a spline, a face with no control points of
    # its own to hold a box out to it, and its profile edge lies on the +X side:
    # nothing stops a box that falls short on the -X side. The block slides
    # through the bulge there, nine millimetres out where the box gives four.
    import cadless.assembly_measure as module

    vase = stopping_short_of(_vase(), -4.0)
    block = Pos(-8.5, -30, 6) * Box(0.5, 0.5, 0.5)
    assert module._shared_volume(vase, Pos(0, 30, 0) * block) > 0.1
    assert _rule([vase, block], 1, (0, 1, 0)) == BLOCKED


def test_a_sphere_about_a_box_short_of_a_free_form_solid_does_not_free_a_part_that_clashes(
    stopping_short_of,
):
    # A ball stretched sixteen times along X, reaching -240. The box it gives of
    # itself stops short of that tip, so a sphere about that box leaves the tip
    # outside, and a cube rising through the tip is never in that sphere's way.
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib

    import cadless.assembly_measure as module

    def kernel_box(part):
        box = Bnd_Box()
        BRepBndLib.AddOptimal_s(part.wrapped, box, False, False)
        return box

    long = stopping_short_of(scale(Sphere(15), (16, 1, 1)), -237.5)
    cube = Pos(-239.8, 0, -20) * Box(1, 1, 1)
    own = [*module._sphere(cube, kernel_box(cube)), *module._sphere(long, kernel_box(long))]
    assert module._window(*own, (0.0, 0.0, 1.0)) is None
    assert module._shared_volume(long, Pos(0, 0, 20) * cube) > 0.1
    assert _rule([long, cube], 1, (0, 0, 1)) == BLOCKED


def test_the_sphere_a_pair_is_pruned_by_holds_every_corner_of_the_box_it_is_handed():
    # The box reaches four times as far one way from the part's own middle as the
    # other, so its far corners lie well past half its diagonal.
    from OCP.Bnd import Bnd_Box

    import cadless.assembly_measure as module

    reach = Bnd_Box()
    reach.Update(-40.0, -5.0, -5.0, 10.0, 5.0, 5.0)
    centre, radius = module._sphere(Box(10, 10, 10), reach)
    corners = [(x, y, z) for x in (-40.0, 10.0) for y in (-5.0, 5.0) for z in (-5.0, 5.0)]
    assert all(math.dist(centre, corner) <= radius + 1e-9 for corner in corners)


def test_a_spent_clock_stops_the_search_before_a_part_s_sphere_is_taken(monkeypatch):
    # Taking a part's sphere walks all its faces and edges, and a build of many
    # such parts would spend its time there with the clock unread.
    import cadless.assembly_measure as module

    def unwanted(part, reach):
        raise AssertionError("a sphere was taken with the clock already out")

    monkeypatch.setattr(module, "_sphere", unwanted)
    pair = [Box(10, 10, 10), Pos(-60, 0, 0) * Box(10, 10, 10)]
    order, _, unchecked, _ = module._disassembly_order(pair, module._Budget(10**6, 0.0))
    assert order is None
    assert any("ran out of budget" in reason for reason in unchecked)


def test_a_spent_clock_stops_the_search_at_a_heading_that_needs_no_probe():
    # The first cube leaves along +X with the other behind it, which no probe is
    # spent on, so only the clock can stop the search there. The clock runs out
    # once it has been read for the two spheres, so it is the reading at the
    # heading that finds it out.
    import cadless.assembly_measure as module

    class _OutAfterTwoReadings:
        left = 2

        def check(self):
            if self.left == 0:
                raise module._BudgetSpent
            self.left -= 1

        def spend(self):
            raise AssertionError("a probe was spent on a heading with nothing in the way")

    pair = [Box(10, 10, 10), Pos(-60, 0, 0) * Box(10, 10, 10)]
    order, _, unchecked, _ = module._disassembly_order(pair, _OutAfterTwoReadings())
    assert order is None
    assert any("ran out of budget" in reason for reason in unchecked)


def test_a_walk_never_steps_over_a_clash_shorter_than_the_smallest_step():
    # The same clip as the plain cubes', on cubes neither of which can be swept,
    # so the walk alone rules it: it may stop short at the contact, never pass it.
    first = Box(10, 10, 10, align=(Align.MIN, Align.MIN, Align.MIN))
    second = Pos(10.05, -9.87, 0) * Box(10, 10, 10, align=(Align.MIN, Align.MIN, Align.MIN))
    assert _rule([_as_nurbs(first), _as_nurbs(second)], 0, (1, 1, 0)) != FREE


def test_parts_the_walk_cannot_see_past_are_named_rather_than_called_trapped():
    # Two blocks touching face to face, with no exact sweep on either: every way
    # one moves either meets the other or stops at a contact nothing measured
    # past. That is not a trapped part, and the line says which parts and why.
    pair = [_as_nurbs(Box(20, 20, 10)), _as_nurbs(Pos(20, 0, 0) * Box(20, 20, 10))]
    m = measure_assembly(pair, time_budget=_UNHURRIED_SECS)
    assert m.order is None
    assert m.trapped == []
    assert any("part 1 and part 2 touch" in reason for reason in m.unchecked)


def test_a_heading_away_from_a_part_that_is_already_an_axis_is_tried_once():
    # The hinge's case: the leaf sits straight along -X from the pin, so leading
    # away from it is +X, which the axes already hold.
    import cadless.assembly_measure as module

    spheres = [((0.0, 0.0, 0.0), 1.0), ((-5.0, 0.0, 0.0), 1.0)]
    headings = module._candidate_directions(spheres, 0, [1])
    assert sum(1 for heading in headings if (heading - Vector(1, 0, 0)).length < 1e-9) == 1


def test_the_headings_leading_away_are_worked_out_only_after_the_axes_are_handed_out():
    # A part that leaves along an axis never needs them, and listing them for
    # every part first costs the square of the part count before the search has
    # ruled anything or read its clock.
    import cadless.assembly_measure as module

    class _NotToBeRead:
        def __getitem__(self, item):
            raise AssertionError("read before the axes had been handed out")

    headings = module._candidate_directions({0: ((0.0, 0.0, 0.0), 1.0), 1: _NotToBeRead()}, 0, [1])
    axes = [next(headings) for _ in range(6)]
    assert [(axis.X, axis.Y, axis.Z) for axis in axes] == [
        (1, 0, 0),
        (-1, 0, 0),
        (0, 1, 0),
        (0, -1, 0),
        (0, 0, 1),
        (0, 0, -1),
    ]


def test_the_order_search_does_not_ask_again_what_the_pairwise_phase_measured(monkeypatch):
    # Two blocks that sweep exactly: their shared volume where they stand is asked
    # once, by the pairwise phase, and not again for every heading tried.
    import cadless.assembly_measure as module

    asked = []
    real = module._shared_volume

    def counted(first, second):
        asked.append(1)
        return real(first, second)

    monkeypatch.setattr(module, "_shared_volume", counted)
    assert measure_assembly(_touching_pair()).order is not None
    assert len(asked) == 1


def _curved_bar_in_a_channel():
    """The channel and bar with the bar's faces all B-splines: it cannot be swept.

    The channel can, and has no round face to settle the pair as a bore, so the
    bar is ruled on the channel swept back against it.
    """
    channel, bar = _channel_and_bar()
    return [_as_nurbs(bar), channel]


def test_a_part_that_cannot_be_swept_lifts_out_on_the_other_swept_back():
    assert _rule(_curved_bar_in_a_channel(), 0, (0, 0, 1)) == FREE


def test_a_part_that_cannot_be_swept_meets_what_the_other_swept_back_reaches():
    # Down, the bar lands on the slot's floor a millimetre below it.
    assert _rule(_curved_bar_in_a_channel(), 0, (0, 0, -1)) == BLOCKED


def test_a_part_that_cannot_be_swept_is_ruled_within_a_small_budget():
    # Walking the bar along its slot, 0.2 mm from each wall, would take hundreds of
    # probes; sweeping the channel back takes a handful.
    m = measure_assembly(_curved_bar_in_a_channel(), probe_budget=60)
    assert m.unchecked == []
    assert m.order is not None


def test_a_declared_order_with_a_part_no_box_holds_is_not_established(monkeypatch):
    # The declared order is ruled with the same spheres the search prunes by, so a
    # part no box holds stops it the same way, never ruled free by default.
    import cadless.assembly_measure as module

    channel, bar = _channel_and_bar()
    real = module._enclosing_box
    monkeypatch.setattr(
        module, "_enclosing_box", lambda shape: None if shape is bar.wrapped else real(shape)
    )
    m = measure_assembly([channel, bar], order=[0, 1])
    assert m.declared == {"binds": True, "outcome": "unreached"}


def test_what_the_measurement_could_not_establish_names_the_parts():
    """The same sentence a reader is shown, so the same names."""
    m = measure_assembly([_Awkward(), _Awkward(centre=(30.0, 0.0, 0.0))], names=["base", "lid"])
    assert len(m.unchecked) >= 2
    assert all("base and lid" in reason for reason in m.unchecked)


def test_a_clash_probe_that_cannot_run_names_the_parts(monkeypatch):
    import cadless.assembly_measure as module

    monkeypatch.setattr(module, "_shared_volume", lambda first, second: None)
    m = measure_assembly([Box(20, 20, 10), Pos(20, 0, 0) * Box(20, 20, 10)], names=["base", "lid"])
    assert any("could not measure base and lid" in reason for reason in m.unchecked)


def test_parts_the_walk_cannot_see_past_are_named_by_their_build():
    pair = [_as_nurbs(Box(20, 20, 10)), _as_nurbs(Pos(20, 0, 0) * Box(20, 20, 10))]
    m = measure_assembly(pair, time_budget=_UNHURRIED_SECS, names=["base", "lid"])
    assert any("base and lid touch" in reason for reason in m.unchecked)


# --- an order the caller declares -------------------------------------------

_TILT = 30.0
_ALONG_A_KEY = [math.sin(math.radians(_TILT)), 0.0, math.cos(math.radians(_TILT))]
_UP = [0.0, 0.0, 1.0]


def _tilted_keys():
    """A base, two keys in pockets tilted off Z, and a bridge standing over the keys.

    A key leaves along its pocket and no other way, and that heading is neither
    an axis nor one leading away from another part's middle. The bridge crosses
    both keys' way out, so the order that works is base, the keys, the bridge.
    """

    def placed(x, shape):
        return Pos(x, 0, 12) * Rot(0, _TILT, 0) * shape

    wide = 10 + 2 * CLEARANCE
    pocket = Pos(0, 0, 12.5 - CLEARANCE / 2) * Box(wide, wide, 55 + CLEARANCE)
    base = Box(60, 40, 30) - placed(-12, pocket) - placed(14, pocket)
    legs = [Pos(0, y, 22.5 + CLEARANCE / 2) * Box(60, 6, 15 - CLEARANCE) for y in (15, -15)]
    bridge = Pos(0, 0, 33) * Box(60, 36, 6) + legs[0] + legs[1]
    return [base, placed(-12, Box(10, 10, 30)), placed(14, Box(10, 10, 30)), bridge]


def _capped_peg():
    """A base, a peg standing on it, and a cap over the peg.

    The cap lifts off and the base drops away, but the peg goes nowhere while
    both are there: the order base, cap, peg does not work.
    """
    peg = Pos(0, 0, 10 + CLEARANCE) * Box(10, 10, 10)
    hollow = Pos(0, 0, 10.3) * Box(10 + 2 * CLEARANCE, 10 + 2 * CLEARANCE, 10 + CLEARANCE)
    cap = Pos(0, 0, 12 + CLEARANCE) * Box(20, 20, 14) - hollow
    return [Box(40, 40, 10), peg, cap]


@pytest.fixture
def rulings(monkeypatch):
    """The part each heading ruling moved, in the order the rulings were made."""
    import cadless.assembly_measure as module

    real, ruled = module._rule_heading, []

    def counted(parts, spheres, index, *rest):
        ruled.append(index)
        return real(parts, spheres, index, *rest)

    monkeypatch.setattr(module, "_rule_heading", counted)
    return ruled


@pytest.fixture
def stopped_clock(monkeypatch):
    """The measurement's clock held at one reading, so the seconds a budget says
    it spent are none whatever the machine is doing: read from the real clock,
    a tenth of a second passes on a busy one and the figure asserted moves."""
    import cadless.assembly_measure as module

    monkeypatch.setattr(module.time, "monotonic", lambda: 489.5)


@pytest.fixture
def no_search(monkeypatch):
    import cadless.assembly_measure as module

    def searched(*args, **kwargs):
        raise AssertionError("an order was searched for")

    monkeypatch.setattr(module, "_disassembly_order", searched)


def test_the_tilted_keys_are_parts_the_search_finds_no_order_for():
    # What the tests below confirm an order for is a build the search refuses:
    # confirmed for one the search orders anyway, they would show nothing.
    m = measure_assembly(_tilted_keys())
    assert m.overlaps == []
    assert m.order is None
    assert m.trapped == [0, 1, 2]


def test_a_declared_order_is_confirmed_with_one_ruling_a_part_and_no_search(rulings, no_search):
    m = measure_assembly(
        _tilted_keys(), order=[0, 1, 2, 3], releases=[[], _ALONG_A_KEY, _ALONG_A_KEY, _UP]
    )
    assert m.declared == {"binds": True, "outcome": "confirmed"}
    assert m.order == [0, 1, 2, 3]
    assert m.releases == [[], pytest.approx(_ALONG_A_KEY), pytest.approx(_ALONG_A_KEY), _UP]
    assert rulings == [1, 2, 3]
    assert m.trapped == []
    assert m.unchecked == []


def test_a_declared_order_that_does_not_hold_stops_at_the_first_part_in_the_way(rulings, no_search):
    # The bridge placed before the keys stands in the way of both: the first of
    # them is where an assembler would stop, and the second is never tried.
    m = measure_assembly(
        _tilted_keys(), order=[0, 3, 1, 2], releases=[[], _ALONG_A_KEY, _ALONG_A_KEY, _UP]
    )
    assert m.declared == {
        "binds": True,
        "outcome": "blocked",
        "part": 1,
        "heading": pytest.approx(_ALONG_A_KEY),
        "blockers": [3],
    }
    assert rulings == [3, 1]
    assert m.order is None
    assert m.releases == []
    assert m.trapped == []
    assert m.unchecked == []


def test_a_declared_order_that_fails_is_reported_in_its_own_words():
    spec = AssemblySpec(volume=BuildVolume(210.0, 200.0, 195.0), clearance_mm=CLEARANCE)
    names = ["base", "key A", "key B", "bridge"]
    m = measure_assembly(
        _tilted_keys(),
        names=names,
        order=[0, 3, 1, 2],
        releases=[[], _ALONG_A_KEY, _ALONG_A_KEY, _UP],
    )
    report = evaluate_assembly(m, spec, names=names)
    assert report.failures == [
        "the declared assembly order fails at key A: along its declared heading "
        "(0.5, 0, 0.866) it passes through bridge, which the order places before it"
    ]
    assert report.unchecked == []
    assert report.order is None


def test_an_order_the_search_found_is_confirmed_when_it_is_handed_back(rulings):
    chain = [Pos(i * (20 + CLEARANCE), 0, 0) * Box(20, 20, 10) for i in range(4)]
    searched = measure_assembly(chain)
    rulings.clear()
    again = measure_assembly(chain, order=searched.order, releases=searched.releases)
    assert again.declared == {"binds": True, "outcome": "confirmed"}
    assert again.order == searched.order
    assert again.releases == searched.releases
    assert len(rulings) == 3


@pytest.mark.parametrize(
    "build", [lambda: [Box(10, 10, 10)], lambda: _capped_peg()], ids=["a lone part", "three parts"]
)
def test_what_a_measurement_hands_back_is_a_request_as_it_stands(build):
    # Through the reader a request comes in by, with nothing added or taken
    # away. A lone part is the one whose headings come back with no slot at all.
    parts = build()
    measured = measure_assembly(parts)
    request = read_check_request({"order": measured.order, "releases": measured.releases})

    again = measure_assembly(parts, order=request.order, releases=request.releases)

    assert again.declared == {"binds": True, "outcome": "confirmed"}
    assert (again.order, again.releases) == (measured.order, measured.releases)


def test_a_heading_declared_for_the_first_part_is_neither_ruled_nor_handed_back(rulings):
    m = measure_assembly(_capped_peg(), order=[0, 1, 2], releases=[_UP, _UP, _UP])
    assert m.declared == {"binds": True, "outcome": "confirmed"}
    assert m.releases == [[], _UP, _UP]
    assert rulings == [1, 2]


def test_a_part_with_no_declared_heading_is_tried_along_the_search_s_own(no_search):
    m = measure_assembly(_capped_peg(), order=[0, 1, 2])
    assert m.declared == {"binds": True, "outcome": "confirmed"}
    assert m.order == [0, 1, 2]
    # the cap leaves the peg one way only, and the base, first, has no heading
    assert m.releases[0] == []
    assert len(m.releases[1]) == 3
    assert m.releases[2] == _UP


def test_a_part_no_heading_frees_names_everything_that_stood_in_its_way(no_search):
    m = measure_assembly(_capped_peg(), order=[0, 2, 1])
    assert m.declared == {
        "binds": True,
        "outcome": "blocked",
        "part": 1,
        "heading": [],
        "blockers": [0, 2],
    }
    assert m.order is None
    assert m.trapped == []


def test_an_order_that_is_only_a_hint_is_searched_past(rulings):
    m = measure_assembly(_capped_peg(), order=[0, 2, 1], releases=[[], _UP, _UP], binds=False)
    assert m.declared == {
        "binds": False,
        "outcome": "blocked",
        "part": 1,
        "heading": _UP,
        "blockers": [2],
    }
    assert m.order is not None
    assert sorted(m.order) == [0, 1, 2]
    assert m.order != [0, 2, 1]
    assert m.unchecked == []
    assert len(rulings) > 2


def test_a_hint_that_holds_is_confirmed_with_no_search(no_search):
    m = measure_assembly(_capped_peg(), order=[0, 1, 2], releases=[[], _UP, _UP], binds=False)
    assert m.declared == {"binds": False, "outcome": "confirmed"}
    assert m.order == [0, 1, 2]


def test_a_contact_a_declared_heading_cannot_be_followed_past_is_not_called_a_clash(no_search):
    pair = [_as_nurbs(Box(20, 20, 10)), _as_nurbs(Pos(20, 0, 0) * Box(20, 20, 10))]
    m = measure_assembly(pair, order=[0, 1], releases=[[], [1.0, 0.0, 0.0]])
    assert m.declared == {"binds": True, "outcome": "undecided", "part": 1}
    assert m.order is None
    assert m.trapped == []
    assert any("part 1 and part 2 touch" in reason for reason in m.unchecked)


def test_a_declared_order_of_other_parts_is_not_ruled(rulings, no_search):
    m = measure_assembly(_mated_pair(), order=[0, 1, 2])
    assert m.declared == {"binds": True, "outcome": "mismatch"}
    assert m.order is None
    assert rulings == []
    assert m.unchecked == [
        "assembly order: the declared order does not describe the build: the order names "
        "3 parts where there are 2"
    ]


def test_a_hint_of_other_parts_leaves_the_search_to_rule():
    m = measure_assembly(_mated_pair(), order=[0, 1, 2], binds=False)
    assert m.declared == {"binds": False, "outcome": "mismatch"}
    assert m.order is not None
    assert m.unchecked == []


def test_a_budget_spent_on_a_declared_order_is_reported_as_that(no_search, stopped_clock):
    # Enough for the one pair, and nothing for the sweep the heading needs.
    m = measure_assembly(_touching_pair(), probe_budget=2, order=[0, 1], releases=[[], [1, 0, 0]])
    assert m.declared == {"binds": True, "outcome": "unreached"}
    assert m.order is None
    assert m.trapped == []
    assert m.unchecked == [
        "assembly order: the check ran out of budget before it could confirm the declared order "
        "(2 of 2 probes and 0.0 of 10.0 s spent)"
    ]
    assert m.search["ending"] == "out_of_budget"


def test_a_declared_order_is_not_reached_when_the_pairs_were_not_all_measured(no_search):
    m = measure_assembly(_touching_pair(), probe_budget=1, order=[0, 1])
    assert m.declared == {"binds": True, "outcome": "unreached"}
    assert m.order is None
    assert "assembly order: not looked for, as not every pair was measured" in m.unchecked


def test_a_heading_given_long_is_ruled_as_the_direction_it_names(no_search):
    # Ruled as given, a long heading puts every other part out of the moving
    # part's way, and the peg under its cap reads as free.
    m = measure_assembly(_capped_peg(), order=[0, 2, 1], releases=[[], [0, 0, 300], [0, 0, 5]])
    assert m.declared is not None
    assert m.declared["outcome"] == "blocked"
    assert m.declared["heading"] == _UP


def test_nothing_declared_leaves_no_record():
    assert measure_assembly(_mated_pair()).declared is None


def test_what_one_part_met_is_not_reported_of_the_next(monkeypatch):
    # The scene holds what the part being ruled met. Left there, the pairs an
    # earlier part stopped at before it was freed would be read as the reasons
    # the next one failed.
    import cadless.assembly_measure as module

    rulings = {
        # tried along the search's own headings: three that do not free it, then one that does
        1: [(BLOCKED, 0), (UNDECIDED, 0), ("refused", 0), (FREE, None)],
        # ruled once, along its declared heading
        2: [(BLOCKED, 1)],
    }

    def scripted(parts, spheres, index, others, direction, look_ahead, budget, scene):
        verdict, other = rulings[index].pop(0)
        if verdict == BLOCKED:
            scene.blocking.add((index, other))
        elif verdict == UNDECIDED:
            scene.undecided.add((index, other))
        elif verdict == "refused":
            scene.refused.add((index, other))
            verdict = UNDECIDED
        return verdict

    monkeypatch.setattr(module, "_rule_heading", scripted)
    row = [Pos(30 * index, 0, 0) * Box(10, 10, 10) for index in range(3)]

    m = measure_assembly(row, order=[0, 1, 2], releases=[[], [], [1, 0, 0]])

    assert m.declared == {
        "binds": True,
        "outcome": "blocked",
        "part": 2,
        "heading": [1.0, 0.0, 0.0],
        "blockers": [1],
    }
    assert m.unchecked == []


def test_a_part_that_shares_volume_with_one_placed_before_it_is_blocked_by_it(no_search):
    spec = AssemblySpec(volume=BuildVolume(210.0, 200.0, 195.0), clearance_mm=CLEARANCE)
    overlapping = [Box(20, 20, 10), Pos(15, 0, 0) * Box(20, 20, 10)]

    m = measure_assembly(overlapping, order=[0, 1], releases=[[], [1, 0, 0]])

    assert m.declared == {
        "binds": True,
        "outcome": "blocked",
        "part": 1,
        "heading": [1.0, 0.0, 0.0],
        "blockers": [0],
    }
    assert (
        "the declared assembly order fails at part 2: it shares volume with part 1 where it "
        "stands, so it cannot move at all; fix the shared volume first"
    ) in evaluate_assembly(m, spec).failures


def test_a_clash_found_by_walking_names_the_part_it_was_found_with(no_search):
    # Neither can be swept, so the pair is walked: the first closes the gap to
    # the second and clashes with it a look past the contact.
    pair = [_as_nurbs(Box(10, 10, 10)), _as_nurbs(Pos(15, 0, 0) * Box(10, 10, 10))]

    m = measure_assembly(pair, order=[1, 0], releases=[[1, 0, 0], []])

    assert m.declared == {
        "binds": True,
        "outcome": "blocked",
        "part": 0,
        "heading": [1.0, 0.0, 0.0],
        "blockers": [1],
    }


def test_a_pair_the_kernel_would_not_measure_leaves_a_declared_order_undecided(
    monkeypatch, no_search
):
    import cadless.assembly_measure as module

    monkeypatch.setattr(module, "_shared_volume", lambda first, second: None)
    pair = [Box(20, 20, 10), Pos(20, 0, 0) * Box(20, 20, 10)]

    m = measure_assembly(pair, order=[0, 1], releases=[[], [1, 0, 0]])

    assert m.declared == {"binds": True, "outcome": "undecided", "part": 1}
    assert m.trapped == []
    assert any("could not measure part 1 and part 2" in reason for reason in m.unchecked)


def test_a_declared_order_is_not_reached_past_a_part_with_no_measurable_size(no_search):
    parts = [_Awkward(size=(0.0, 10.0, 10.0)), _Awkward(centre=(30.0, 0.0, 0.0))]

    m = measure_assembly(parts, order=[0, 1])

    assert m.declared == {"binds": True, "outcome": "unreached"}
    assert m.order is None
    assert any("no measurable size" in reason for reason in m.unchecked)


def test_an_order_declared_for_a_lone_part_is_confirmed_as_it_stands(no_search):
    m = measure_assembly([Box(10, 10, 10)], order=[0])

    assert m.declared == {"binds": True, "outcome": "confirmed"}
    assert m.order == [0]
    assert m.releases == []


# --- sweeps kept across the rounds of a search ---------------------------------


def _block_in_a_cup_under_a_lid():
    """A block in an open cup with a lid over it: the block is ruled in two rounds."""
    inner, wall = 6.0, 3.0
    cavity = inner + 2 * CLEARANCE
    outer = cavity + 2 * wall
    cup = Box(outer, outer, cavity + wall) - Pos(0, 0, wall / 2) * Box(cavity, cavity, cavity)
    block = Pos(0, 0, wall / 2) * Box(inner, inner, inner)
    lid = Pos(0, 0, (cavity + wall) / 2 + CLEARANCE + 1.5) * Box(outer, outer, 3)
    return [block, cup, lid]


def _block_in_a_cup_before_a_frame():
    """The block, cup and lid, and a frame the block passes through once the cup is out.

    The frame stands across the block's path along x, so its box is in the way
    of every round that rules the block along x, where the lid's is in none.
    """
    inner, wall = 6.0, 3.0
    frame = Pos(16, 0, wall / 2) * (Box(4, 20, 20) - Box(4, inner + 1, inner + 1))
    return [*_block_in_a_cup_under_a_lid(), frame]


def _counting_sweeps(monkeypatch):
    import cadless.assembly_measure as module

    built: list[tuple] = []
    real = module._sweep_pieces

    def counting(part, direction, length):
        built.append((id(part), direction.X, direction.Y, direction.Z, length))
        return real(part, direction, length)

    monkeypatch.setattr(module, "_sweep_pieces", counting)
    return built


def test_a_search_builds_each_part_s_sweep_along_a_heading_once(monkeypatch):
    # The block is ruled again once the cup is out, along headings it was
    # ruled along before; nothing moved, so the sweep it already has still
    # answers.
    import cadless.assembly_measure as module

    built = _counting_sweeps(monkeypatch)
    asked: list[tuple] = []
    real = module._Scene.swept

    def asking(scene, index, direction, length, budget):
        asked.append((index, direction.X, direction.Y, direction.Z))
        return real(scene, index, direction, length, budget)

    monkeypatch.setattr(module._Scene, "swept", asking)
    order, trapped, unchecked, _ = module._disassembly_order(
        _block_in_a_cup_before_a_frame(), module._Budget(10**6, 600.0)
    )
    assert (trapped, unchecked) == ([], [])
    assert order[-2:] == [0, 1]
    assert len(asked) > len(set(asked))
    headings = [entry[:4] for entry in built]
    assert len(headings) == len(set(headings))


def _scene_and_budget():
    import cadless.assembly_measure as module

    return module._Scene(_block_in_a_cup_under_a_lid()), module._Budget(10**6, 600.0)


def test_a_kept_sweep_answers_a_shorter_travel(monkeypatch):
    # The travel is out to the farthest part still in the way, so a sweep built
    # longer differs only where no part it is tested against can be met.
    built = _counting_sweeps(monkeypatch)
    scene, budget = _scene_and_budget()
    first = scene.swept(0, Vector(0, 0, 1), 20.0, budget)
    assert scene.swept(0, Vector(0, 0, 1), 12.0, budget) is first
    assert [entry[4] for entry in built] == [20.0]


def test_a_longer_travel_builds_the_sweep_again_and_keeps_that_one(monkeypatch):
    built = _counting_sweeps(monkeypatch)
    scene, budget = _scene_and_budget()
    for length in (20.0, 30.0, 25.0):
        scene.swept(0, Vector(0, 0, 1), length, budget)
    assert [entry[4] for entry in built] == [20.0, 30.0]


def test_a_heading_and_its_reverse_keep_a_sweep_each(monkeypatch):
    built = _counting_sweeps(monkeypatch)
    scene, budget = _scene_and_budget()
    scene.swept(0, Vector(0, 0, 1), 20.0, budget)
    scene.swept(0, Vector(0, 0, -1), 12.0, budget)
    assert [entry[4] for entry in built] == [20.0, 12.0]


def test_a_kept_sweep_costs_no_probe(monkeypatch):
    scene, budget = _scene_and_budget()
    scene.swept(0, Vector(0, 0, 1), 20.0, budget)
    monkeypatch.setattr(budget, "spend", lambda: pytest.fail("a kept sweep spent a probe"))
    scene.swept(0, Vector(0, 0, 1), 20.0, budget)


def test_past_the_bound_a_sweep_is_used_and_not_kept_and_the_first_ones_stay(monkeypatch):
    import cadless.assembly_measure as module

    monkeypatch.setattr(module, "_SWEEPS_KEPT_MOST", 1)
    built = _counting_sweeps(monkeypatch)
    scene, budget = _scene_and_budget()
    up = Vector(0, 0, 1)
    scene.swept(0, up, 20.0, budget)
    assert scene.swept(1, up, 20.0, budget) is not None
    scene.swept(1, up, 20.0, budget)
    scene.swept(0, up, 20.0, budget)
    assert [entry[0] for entry in built] == [id(scene.parts[0])] + [id(scene.parts[1])] * 2


def test_a_full_store_still_keeps_the_longer_of_a_sweep_it_holds(monkeypatch):
    # The bound stops new headings being kept, not a kept one being lengthened.
    import cadless.assembly_measure as module

    monkeypatch.setattr(module, "_SWEEPS_KEPT_MOST", 1)
    built = _counting_sweeps(monkeypatch)
    scene, budget = _scene_and_budget()
    up = Vector(0, 0, 1)
    for length in (20.0, 30.0, 25.0):
        scene.swept(0, up, length, budget)
    assert [entry[4] for entry in built] == [20.0, 30.0]


# --- what the boxes rule out along a heading ---------------------------------


def test_a_part_off_the_side_of_a_heading_is_ruled_free_without_a_sweep(monkeypatch):
    # The two blocks' spheres meet, so a sphere alone keeps the other block in
    # the way of a slide along y; their boxes stand side by side and never meet.
    built = _counting_sweeps(monkeypatch)
    assert _rule(_mated_pair(), 0, (0, 1, 0)) == FREE
    assert built == []


def test_a_part_behind_the_moving_one_is_ruled_free_without_a_sweep(monkeypatch):
    built = _counting_sweeps(monkeypatch)
    assert _rule(_mated_pair(), 0, (-1, 0, 0)) == FREE
    assert built == []


def test_a_pin_beside_a_bored_block_spends_no_probe_on_the_bore(monkeypatch):
    # Both have axes along z, and their spheres meet; the block's bore is
    # nowhere near the pin's path, which the boxes alone show.
    import cadless.assembly_measure as module

    asked = []
    real = module._one_inside_the_other

    def recorded(*args):
        asked.append(args[2:4])
        return real(*args)

    monkeypatch.setattr(module, "_one_inside_the_other", recorded)
    block = Box(30, 30, 20) - Cylinder(5 + PIN_CLEARANCE, 22)
    pin = Pos(25, 0, 0) * Cylinder(5, 40)
    assert _rule([pin, block], 0, (0, 0, 1)) == FREE
    assert asked == []


def test_a_row_of_close_parts_is_ruled_without_a_sweep_or_asking_what_it_shares(
    monkeypatch, pair_probes
):
    # Each part comes off the end of the row, along -x, once the one past it has
    # been seen in the way along +x: in the way through its middle, so no sweep is
    # needed to show it, and nothing stands in the way along -x. Neighbours 0.2 mm
    # apart have boxes that do not meet, so what each pair shares is known
    # without asking.
    built = _counting_sweeps(monkeypatch)
    row = [Pos(10.2 * index, 0, 0) * Box(10, 10, 10) for index in range(100)]
    m = measure_assembly(row, time_budget=600.0)
    assert m.unchecked == []
    assert m.order == list(range(99, -1, -1))
    assert built == []
    assert pair_probes == {"shared": 0, "distance": 99}


def _meet_exactly(moving, other, heading) -> bool:
    """Whether the moving box meets the other at some distance on: per axis, the
    distances where the two overlap along it, all taken together."""
    start, stop = 0.0, math.inf
    for axis, lean in enumerate(heading):
        low, high = other[axis] - moving[axis + 3], other[axis + 3] - moving[axis]
        if lean == 0.0:
            if low > 0.0 or high < 0.0:
                return False
            continue
        first, last = sorted((low / lean, high / lean))
        start, stop = max(start, first), min(stop, last)
    return start <= stop


def test_two_boxes_are_said_never_to_meet_exactly_where_they_never_do():
    import random

    import cadless.assembly_measure as module

    rng = random.Random(346)
    headings = [(1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0)]
    for _ in range(40):
        x, y, z = (rng.uniform(-1.0, 1.0) for _ in range(3))
        size = math.sqrt(x * x + y * y + z * z)
        headings.append((x / size, y / size, z / size))
        headings.append((x / math.hypot(x, y), y / math.hypot(x, y), 0.0))

    def box():
        low = [rng.uniform(-30.0, 30.0) for _ in range(3)]
        return (*low, *(value + rng.uniform(0.5, 20.0) for value in low))

    seen = {True: 0, False: 0}
    for _ in range(4000):
        moving, other, heading = box(), box(), rng.choice(headings)
        expected = _meet_exactly(moving, other, heading)
        assert module._box_can_meet(moving, other, heading) == expected, (moving, other, heading)
        seen[expected] += 1
    assert min(seen.values()) > 200


def test_the_walk_asks_nothing_of_two_parts_where_they_stand_that_the_pairs_asked(monkeypatch):
    # Touching blocks that cannot be swept are walked from the contact along
    # every heading tried; where they stand, the kernel was asked once already.
    import cadless.assembly_measure as module

    pair = [_as_nurbs(part) for part in _touching_pair()]
    standing = [part.bounding_box().center() for part in pair]
    asked = {"shared": 0, "distance": 0}

    def counting(name, real):
        def probe(first, second):
            # The part asked about, moved by nothing or not moved at all.
            if any((first.bounding_box().center() - at).length < 1e-9 for at in standing):
                asked[name] += 1
            return real(first, second)

        return probe

    monkeypatch.setattr(module, "_shared_volume", counting("shared", module._shared_volume))
    monkeypatch.setattr(module, "_distance", counting("distance", module._distance))
    m = measure_assembly(pair, time_budget=600.0)
    assert any("touch where the check cannot follow" in reason for reason in m.unchecked)
    assert asked == {"shared": 1, "distance": 1}


def test_a_part_run_into_through_its_middle_is_ruled_blocking_without_a_sweep(monkeypatch):
    built = _counting_sweeps(monkeypatch)
    assert _rule(_mated_pair(), 0, (1, 0, 0)) == BLOCKED
    assert built == []


@pytest.mark.parametrize(
    ("depth", "shown"), [(0.011, True), (0.009, False)], ids=["deep enough", "too shallow"]
)
def test_a_clash_is_shown_on_the_line_only_as_deep_inside_as_the_margin(monkeypatch, depth, shown):
    import cadless.assembly_measure as module

    monkeypatch.setattr(module, "_depth", lambda solid, point: depth)
    parts = _mated_pair()
    scene, budget = module._Scene(parts), module._Budget(10**6, 600.0)
    spheres = module._spheres(scene, budget)
    assert scene.meets_on_the_line(0, 1, (1.0, 0.0, 0.0), spheres, budget) is shown


def test_a_part_whose_middle_is_hollow_is_swept_rather_than_shown_in_the_way(monkeypatch):
    # The frame's middle is the hole the block passes through: nothing is shown
    # on the line, and the sweep finds the path clear.
    built = _counting_sweeps(monkeypatch)
    inner, wall = 6.0, 3.0
    block = Pos(0, 0, wall / 2) * Box(inner, inner, inner)
    frame = Pos(16, 0, wall / 2) * (Box(4, 20, 20) - Box(4, inner + 1, inner + 1))
    assert _rule([block, frame], 0, (1, 0, 0)) == FREE
    assert len(built) == 1


def test_a_point_is_as_deep_inside_a_solid_as_its_nearest_surface_and_no_deeper():
    import cadless.assembly_measure as module

    hollow = (Box(30, 30, 30) - Box(10, 10, 10)).solid().wrapped
    assert module._depth(hollow, (10.0, 0.0, 0.0)) == pytest.approx(5.0)
    assert module._depth(hollow, (8.0, 0.0, 0.0)) == pytest.approx(3.0)
    assert module._depth(hollow, (0.0, 0.0, 0.0)) == 0.0
    assert module._depth(hollow, (40.0, 0.0, 0.0)) == 0.0


# --- a hint that does not hold costs time, never a verdict -------------------


def _cups_plugs_and_lids(modules=3):
    """Cups, each with a plug in it and a lid over it, side by side."""
    parts = []
    for module in range(modules):
        x = 30 * module
        cup = Pos(x, 0, 0) * (Box(20, 20, 20) - Pos(0, 0, 2) * Box(12, 12, 20))
        parts += [cup, Pos(x, 0, 2) * Box(10, 10, 10), Pos(x, 0, 11.5) * Box(22, 22, 3)]
    return parts


def _verdict(m):
    return m.order, m.trapped, m.unchecked, m.releases


@pytest.mark.parametrize("probes", [78, 84, 90])
def test_a_hint_in_the_wrong_order_leaves_the_search_its_whole_budget(probes):
    # Each lid placed before its plug: the hint fails at the first plug, and
    # what trying it spent once left the search short of an order it finds.
    parts = _cups_plugs_and_lids()
    lid_first = [
        index for module in range(3) for index in (3 * module, 3 * module + 2, 3 * module + 1)
    ]
    searched = measure_assembly(parts, probe_budget=probes, time_budget=600.0)
    hinted = measure_assembly(
        parts, probe_budget=probes, time_budget=600.0, order=lid_first, binds=False
    )
    assert searched.order is not None
    assert hinted.declared["outcome"] != "confirmed"
    assert _verdict(hinted) == _verdict(searched)


def test_a_hint_with_a_stale_heading_leaves_the_search_its_whole_budget():
    # The order the search finds, with the last part's heading turned round.
    row = [Rot(0, 0, 30) * Pos(10.2 * index, 0, 0) * Box(10, 10, 10) for index in range(40)]
    found = measure_assembly(row, time_budget=600.0)
    stale = [list(heading) for heading in found.releases]
    last = found.order[-1]
    stale[last] = [-value for value in stale[last]] if stale[last] else [1.0, 0.0, 0.0]
    searched = measure_assembly(row, probe_budget=195, time_budget=600.0)
    hinted = measure_assembly(
        row, probe_budget=195, time_budget=600.0, order=found.order, releases=stale, binds=False
    )
    assert searched.order is not None
    assert hinted.declared["outcome"] != "confirmed"
    assert _verdict(hinted) == _verdict(searched)


def test_free_form_parts_touching_along_the_face_the_heading_slides_over_are_ruled_blocking():
    # The block rests on the plate and slides along it into the plate's raised
    # end. Touching at rest, a walk cannot follow the free-form faces and once
    # left the heading undecided; the middles meeting on the line rule it.
    low = (Align.MIN,) * 3
    block = _as_nurbs(Box(10, 10, 10, align=low))
    plate = _as_nurbs(
        Pos(0, 0, -5) * Box(40, 10, 5, align=low) + Pos(15, 0, 0) * Box(25, 10, 10, align=low)
    )
    assert _rule([block, plate], 0, (1, 0, 0)) == BLOCKED
    m = measure_assembly(
        [block, plate], time_budget=600.0, order=[1, 0], releases=[[1, 0, 0], []], binds=True
    )
    assert m.declared["outcome"] == "blocked"
    assert m.declared["blockers"] == [1]


def test_a_stale_hint_never_runs_the_measurement_past_its_time_budget(monkeypatch):
    # The search after a hint that fails gets probes of its own, not a clock of
    # its own: the time is a share of the worker's clock the export follows on.
    # So once ruling the hint has used up the clock, the search spends nothing
    # and says it ran out, where a clock of its own would have ruled an order.
    import cadless.assembly_measure as module

    clock = [0.0]
    monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    confirm, spend = module._confirm_order, module._Budget.spend
    late: list = []

    def confirming(*args, **kwargs):
        ruled = confirm(*args, **kwargs)
        clock[0] = 1e9
        return ruled

    def spending(self):
        spend(self)
        if clock[0] >= 1e9:
            late.append(self)

    monkeypatch.setattr(module, "_confirm_order", confirming)
    monkeypatch.setattr(module._Budget, "spend", spending)
    base, lid = Box(10, 10, 10), Pos(0, 0, 10) * Box(10, 10, 10)

    # The lid is declared to come off downwards, into the base.
    m = measure_assembly([base, lid], order=[0, 1], releases=[[0, 0, 1], [0, 0, -1]], binds=False)

    assert m.declared["outcome"] != "confirmed"
    assert late == []
    assert m.order is None
    assert any("the search ran out of budget" in reason for reason in m.unchecked)


def test_a_walk_measures_the_gap_afresh_once_it_has_moved():
    # A free-form block 5 mm short of a free-form frame, declared to come off
    # through it: the frame's middle is its hole, so the line test shows nothing,
    # and neither has a sweep, so the pair is walked. The gap measured at rest
    # is good for the first step only. Stepped by it again, the walk would pass
    # through the frame's wall and call a blocked heading free.
    block = _as_nurbs(Pos(-5, 0, 0) * Box(10, 10, 10))
    frame = _as_nurbs(Pos(7.5, 0, 0) * Box(5, 40, 40) - Pos(7.5, 0, 0) * Box(5, 4, 4))

    m = measure_assembly([block, frame], order=[1, 0], releases=[[1, 0, 0], [0, 0, 1]], binds=True)

    assert m.declared["outcome"] == "blocked"


#: A budget no measurement of a test's few parts comes near: given to a test of
#: what a line says, where the 10 s default ran out under the suite's four shards
#: and the line said the clock ended it instead.
_UNHURRIED_SECS = 600.0


# --- how the order search ended ---------------------------------------------


def test_the_time_allowed_is_the_figure_that_was_set_whatever_the_clock_reads(monkeypatch):
    # Worked back out of two clock readings, sixty seconds came to
    # 59.99999999999994 from a start at this reading.
    import cadless.assembly_measure as measure

    start = 489.65510899028465
    assert (start + 60.0) - start != 60.0
    monkeypatch.setattr(measure.time, "monotonic", lambda: start)

    found = measure_assembly(_mated_pair(), probe_budget=500, time_budget=60.0)

    assert found.search["allowed"] == {"probes": 500, "seconds": 60.0}
    budget = measure._Budget(7, 60.0)
    assert budget.with_probes(3).figures()["allowed"] == {"probes": 3, "seconds": 60.0}
    assert budget.said() == "0 of 7 probes and 0.0 of 60.0 s spent"


def test_a_search_that_ruled_says_so_with_what_it_spent():
    found = measure_assembly(_mated_pair(), probe_budget=500, time_budget=60.0).search
    assert found["ending"] == "ruled"
    assert found["allowed"] == {"probes": 500, "seconds": 60.0}
    assert 0 < found["spent"]["probes"] <= 500
    assert 0.0 <= found["spent"]["seconds"] < 60.0
    assert measure_assembly(_caged()).search["ending"] == "ruled"


def test_a_search_out_of_budget_says_what_it_spent_of_what_it_was_allowed(stopped_clock):
    # Probes for the one pair, and none for the sweep its first heading needs.
    m = measure_assembly(_touching_pair(), probe_budget=2, time_budget=60.0)
    assert m.order is None
    assert m.search["ending"] == "out_of_budget"
    assert m.search["spent"]["probes"] == m.search["allowed"]["probes"] == 2
    (line,) = [reason for reason in m.unchecked if reason.startswith("assembly order:")]
    assert line.startswith("assembly order: the search ran out of budget before it could rule (")
    assert "2 of 2 probes and 0.0 of 60.0 s spent" in line


def test_a_measurement_out_of_budget_at_the_pairs_ends_the_order_as_out_of_budget():
    m = measure_assembly(_caged(), probe_budget=1)
    assert m.search["ending"] == "out_of_budget"
    assert m.search["allowed"]["probes"] == 1
    assert evaluate_assembly(m, _WIDEST_CLEARANCE).search == m.search


def test_a_build_of_too_many_parts_ends_the_order_as_an_error_of_its_own_kind():
    row = [Pos(30 * index, 0, 0) * Box(10, 10, 10) for index in range(501)]
    assert measure_assembly(row).search == {"ending": "error", "kind": "pairs_unmeasured"}


def test_an_ending_survives_the_payload_it_is_sent_in():
    m = measure_assembly(_touching_pair(), probe_budget=2)
    sent = json.loads(json.dumps(dataclasses.asdict(m)))
    assert AssemblyMeasurements.from_payload(sent).search == m.search


# --- the pose each step is built at -------------------------------------------


def _peg_under_a_gate():
    """A base, a gate held over it, and a peg standing on the base under the gate."""
    return [Box(40, 40, 10), Pos(0, 0, 30) * Box(10, 10, 10), Pos(0, 0, 10) * Box(10, 10, 10)]


_GATE_ASIDE = [1.0, 0.0, 0.0, 30.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]
_GOING_UP = [[], [0, 0, 1], [0, 0, 1]]


def test_a_part_is_confirmed_at_the_pose_declared_for_its_step(no_search):
    # With the gate where it was built the peg cannot come down onto the base.
    as_built = measure_assembly(_peg_under_a_gate(), order=[0, 1, 2], releases=_GOING_UP)
    assert as_built.declared["outcome"] == "blocked"
    assert (as_built.declared["part"], as_built.declared["blockers"]) == (2, [1])
    assert "posed" not in as_built.declared

    # The peg goes on while the gate is swung aside, and the gate before it.
    posed = measure_assembly(
        _peg_under_a_gate(),
        order=[0, 1, 2],
        releases=_GOING_UP,
        poses=[[], [], [[1, *_GATE_ASIDE]]],
    )
    # Said of a confirmed order too: a caller that sent poses has to tell an
    # order confirmed at them from one a worker confirmed with the parts as built.
    assert posed.declared == {"binds": True, "outcome": "confirmed", "posed": True}
    assert posed.order == [0, 1, 2]
    assert posed.releases[2] == [0.0, 0.0, 1.0]


def test_a_binding_order_that_was_blocked_is_an_order_ruled(no_search):
    # Blocked is a ruling: the check ran to its end and found the part in the way.
    m = measure_assembly(_peg_under_a_gate(), order=[0, 1, 2], releases=_GOING_UP)
    assert m.declared["outcome"] == "blocked"
    assert m.search["ending"] == "ruled"
    assert "kind" not in m.search


@pytest.mark.parametrize("centre", [(math.inf, 0.0, 0.0), (math.nan, 0.0, 0.0)])
def test_a_part_whose_box_is_not_finite_has_no_placed_box(centre):
    # A corner that is not a number is one no payload can carry.
    m = measure_assembly([_Awkward(), _Awkward(centre=centre)])
    assert m.placed_boxes == [[-5.0, -5.0, -5.0, 5.0, 5.0, 5.0], []]


def _gate_lifted(by):
    return [[], [], [[1, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, by]]]


def test_a_part_in_the_way_is_not_cleared_by_moving_it_past_what_the_kernel_can_rule(no_search):
    # Lifted straight up the gate is still over the peg, however far. Past
    # 1e15 mm the kernel called the peg free; such a move is no build's.
    near = measure_assembly(
        _peg_under_a_gate(), order=[0, 1, 2], releases=_GOING_UP, poses=_gate_lifted(1e5)
    )
    assert near.declared["outcome"] == "blocked"
    for far in (1e18, 1e100, 1e200, 1e308):
        m = measure_assembly(
            _peg_under_a_gate(), order=[0, 1, 2], releases=_GOING_UP, poses=_gate_lifted(far)
        )
        assert m.declared == {"binds": True, "outcome": "mismatch"}, far
        assert m.order is None
        assert any("farther than" in reason for reason in m.unchecked)


def test_a_pose_the_kernel_cannot_build_leaves_the_order_not_established(no_search):
    # A part the kernel fails to stand where the pose puts it: said as an order
    # that could not be ruled, where it raised and the whole build was lost.
    parts = _peg_under_a_gate()
    gate = parts[1]
    placed = gate.moved

    def moved(location):
        if abs(location.position.X - 30.0) < 1e-9:
            raise RuntimeError("Standard_ConstructionError")
        return placed(location)

    gate.moved = moved

    m = measure_assembly(
        parts, order=[0, 1, 2], releases=_GOING_UP, poses=[[], [], [[1, *_GATE_ASIDE]]]
    )

    assert m.declared == {"binds": True, "outcome": "unreached"}
    assert m.order is None
    (why,) = [reason for reason in m.unchecked if reason.startswith("assembly order:")]
    assert "could not be ruled at the pose declared for part 3" in why
    assert m.search["ending"] == "error"


def test_a_part_blocked_at_its_declared_pose_names_the_part_the_heading_and_what_it_met(
    no_search,
):
    # Built with the gate aside, and the peg's step declared with the gate over it.
    base, gate, peg = _peg_under_a_gate()
    parts = [base, Pos(30, 0, 0) * gate, peg]
    assert (
        measure_assembly(parts, order=[0, 1, 2], releases=_GOING_UP).declared["outcome"]
        == "confirmed"
    )

    back = [1.0, 0.0, 0.0, -30.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    m = measure_assembly(parts, order=[0, 1, 2], releases=_GOING_UP, poses=[[], [], [[1, *back]]])
    assert m.declared == {
        "binds": True,
        "outcome": "blocked",
        "part": 2,
        "heading": [0.0, 0.0, 1.0],
        "blockers": [1],
        "posed": True,
    }
    assert m.order is None
    report = evaluate_assembly(m, _SPEC, names=["base", "gate", "peg"])
    assert any(
        "fails at peg, at the pose declared for it: along its declared heading (0, 0, 1) it "
        "passes through gate" in failure
        for failure in report.failures
    )


def test_a_pose_turns_a_part_as_well_as_moving_it(no_search):
    # The gate turned a quarter about the base's edge stands beside the peg's path.
    turned = [0.0, 0.0, 1.0, -50.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 30.0]
    m = measure_assembly(
        _peg_under_a_gate(), order=[0, 1, 2], releases=_GOING_UP, poses=[[], [], [[1, *turned]]]
    )
    assert m.declared["outcome"] == "confirmed"


def test_poses_that_do_not_describe_the_build_are_a_mismatch(no_search):
    m = measure_assembly(_mated_pair(), order=[0, 1], poses=[[], [], []])
    assert m.declared == {"binds": True, "outcome": "mismatch"}
    assert any("poses are given for 3 parts where there are 2" in line for line in m.unchecked)


def test_the_pairs_are_measured_where_the_parts_were_built_whatever_pose_a_step_has():
    plain = measure_assembly(_peg_under_a_gate())
    posed = measure_assembly(
        _peg_under_a_gate(),
        order=[0, 1, 2],
        releases=_GOING_UP,
        poses=[[], [], [[1, *_GATE_ASIDE]]],
    )
    assert posed.gaps == plain.gaps and posed.overlaps == plain.overlaps


# --- where each part stands ---------------------------------------------------


def test_the_measurement_says_where_each_part_stands_as_well_as_its_size():
    m = measure_assembly(_mated_pair())
    assert m.part_bboxes == [[20.0, 20.0, 10.0], [20.0, 20.0, 10.0]]
    first, second = m.placed_boxes
    assert first == pytest.approx([-10, -10, -5, 10, 10, 5], abs=1e-6)
    assert second == pytest.approx([10 + CLEARANCE, -10, -5, 30 + CLEARANCE, 10, 5], abs=1e-6)
    sent = json.loads(json.dumps(dataclasses.asdict(m)))
    assert AssemblyMeasurements.from_payload(sent).placed_boxes == m.placed_boxes
