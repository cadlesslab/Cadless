"""Assembly post-condition policy tests.

These exercise the pure evaluation function with synthetic measurements (part
boxes, pairwise overlap volumes and gaps, an assembly order), so they need no
live OCCT. The geometry that produces those numbers is tested in
``tests/test_assembly_measure.py``.
"""

import dataclasses
import json
import math

import numpy as np
import pytest

from cadless.assembly_check import (
    CONTACT_CHECK,
    MATING_TOLERANCE_MOST_MM,
    ORDER_ENDINGS,
    ORDER_ERROR_KINDS,
    PARTS_CHECKS,
    POSE_MOVE_MOST_MM,
    POSED_ENTRIES_MOST,
    AssemblyMeasurements,
    AssemblyReport,
    CheckRequest,
    declared_headings,
    declared_poses,
    evaluate_assembly,
    evaluate_lone_part,
    evaluate_requested_size,
    mating_graph,
    mating_tolerance,
    read_check_request,
)
from cadless.printer_profile import AssemblySpec, BuildVolume

SPEC = AssemblySpec(volume=BuildVolume(210.0, 200.0, 195.0), clearance_mm=0.2)


def _m(**kw) -> AssemblyMeasurements:
    """A two-part assembly that passes every check, overridable per test."""
    base = dict(
        part_bboxes=[[100.0, 100.0, 50.0], [100.0, 100.0, 50.0]],
        overlaps=[],
        gaps=[[0, 1, 0.2]],
        order=[0, 1],
        trapped=[],
        unchecked=[],
    )
    base.update(kw)
    return AssemblyMeasurements(**base)


# --- nothing to check -----------------------------------------------------


def test_no_measurements_passes_with_no_signal():
    report = evaluate_assembly(None, SPEC)
    assert report.ok
    assert report.repair_signal() is None


def test_single_part_is_not_an_assembly_and_is_never_checked():
    # A one-part result has no relation to check. Its box is deliberately far too
    # big for the bed: even so, nothing here may fire -- judging a single part
    # against the build volume is evaluate_lone_part's job on a turn that asked
    # and print_fit's otherwise, not evaluate_assembly's.
    report = evaluate_assembly(_m(part_bboxes=[[9999.0, 9999.0, 9999.0]], gaps=[], order=[0]), SPEC)
    assert report.ok
    assert report.failures == []


def test_a_good_split_passes_and_carries_its_order():
    report = evaluate_assembly(_m(), SPEC)
    assert report.ok
    assert report.failures == []
    assert report.order == [0, 1]
    assert report.repair_signal() is None


# --- every part fits the build volume -------------------------------------


def test_a_part_too_big_for_the_bed_is_refused_and_named():
    report = evaluate_assembly(_m(part_bboxes=[[100.0, 100.0, 50.0], [250.0, 40.0, 30.0]]), SPEC)
    assert not report.ok
    assert len(report.failures) == 1
    # The repair signal has to say which part and give the two sizes, or the model
    # cannot act on it.
    assert "part 2" in report.failures[0]
    assert "250" in report.failures[0]
    assert "210" in report.failures[0]


def test_a_part_that_fits_only_turned_on_the_bed_is_accepted():
    # 180 x 190 does not fit the 196.8 x 186.8 a part can take as it stands but
    # does turned a quarter, and the slicer may place it either way. Refusing it
    # would be the stricter answer.
    report = evaluate_assembly(_m(part_bboxes=[[100.0, 100.0, 50.0], [180.0, 190.0, 30.0]]), SPEC)
    assert report.ok


def test_a_part_taller_than_the_bed_is_refused():
    report = evaluate_assembly(_m(part_bboxes=[[100.0, 100.0, 50.0], [100.0, 100.0, 400.0]]), SPEC)
    assert not report.ok
    assert "part 2" in report.failures[0]


def test_a_refusal_for_size_names_the_cuts_each_exceeded_axis_needs():
    # A 12 x 250 x 400 panel on a 210 x 200 x 195 bed: the depth needs two pieces
    # and the height three, the width none. "Split the model into more parts" left
    # the model free to cut the axis it had already cut.
    report = evaluate_assembly(_m(part_bboxes=[[100.0, 100.0, 50.0], [12.0, 250.0, 400.0]]), SPEC)
    assert not report.ok
    why = report.failures[0]
    assert "2 along its depth" in why
    assert "3 along its height" in why
    assert "along its width" not in why


def test_a_refusal_for_size_says_not_to_shrink():
    # The other answer the old wording left open: a smaller model that fits.
    report = evaluate_assembly(_m(part_bboxes=[[100.0, 100.0, 50.0], [12.0, 250.0, 400.0]]), SPEC)
    assert "do not shrink" in report.failures[0]


def test_the_cuts_count_the_quarter_turn_the_fit_check_allows():
    # 150 x 190 x 400 fits the footprint turned a quarter, so only the height needs
    # cutting; counted as it stands it would be told to cut the depth as well, a
    # cut the fit it is held to never asked for.
    report = evaluate_assembly(_m(part_bboxes=[[100.0, 100.0, 50.0], [150.0, 190.0, 400.0]]), SPEC)
    why = report.failures[0]
    assert "3 along its height" in why
    assert "along its depth" not in why
    assert "turned a quarter" in why


def test_a_side_exactly_the_room_needs_no_cut_and_no_turn():
    # 196.8 wide where a part can take 196.8 as it stands; turned it would be 196.8
    # against 186.8.
    report = evaluate_assembly(_m(part_bboxes=[[100.0, 100.0, 50.0], [196.8, 12.0, 400.0]]), SPEC)
    why = report.failures[0]
    assert "3 along its height" in why
    assert "along its width" not in why
    assert "turned" not in why


def test_the_cuts_count_the_joint_every_seam_adds_to_a_piece():
    # Each seam's tabs stand 12 mm past the cut on the piece behind it, so two
    # pieces where a part can take 196.8 mm make at most 2 x 196.8 - 12 = 381.6 mm,
    # not 393.6.
    two = evaluate_lone_part((381.5, 100.0, 10.0), SPEC).failures[0]
    three = evaluate_lone_part((381.7, 100.0, 10.0), SPEC).failures[0]
    assert "2 along its width" in two
    assert "3 along its width" in three


def test_a_side_no_longer_than_the_joint_is_counted_by_the_ratio_alone():
    # No piece on a 10 mm side can carry a 12 mm joint; the count stays the plain
    # ratio rather than one divided by a negative room.
    narrow = AssemblySpec(volume=BuildVolume(10.0, 200.0, 195.0), clearance_mm=0.2)
    assert "3 along its width" in evaluate_lone_part((25.0, 100.0, 10.0), narrow).failures[0]


def test_a_refusal_for_size_says_the_joint_counts_in_the_half_that_carries_it():
    # A 400 mm plate cut in the middle comes back as a 212 mm half: its tabs.
    report = evaluate_assembly(_m(part_bboxes=[[100.0, 100.0, 50.0], [212.0, 160.0, 10.0]]), SPEC)
    why = report.failures[0]
    assert "the half behind a seam's plane carries its tabs or pegs" in why
    assert "12 mm past the cut" in why


# --- a build that came back as one solid ------------------------------------


def test_a_lone_part_larger_than_the_bed_is_refused_with_its_cuts():
    # A model the turn asked to split, returned whole: 300 x 250 x 18 needs two
    # pieces along its width and two along its depth, turned or not.
    report = evaluate_lone_part((300.0, 250.0, 18.0), SPEC)
    assert not report.ok
    why = report.failures[0]
    assert "one part" in why
    assert "300 x 250 x 18" in why
    assert "2 along its width and 2 along its depth" in why
    assert "do not shrink" in why


def test_a_lone_part_s_refusal_says_where_its_seams_joints_go():
    why = evaluate_lone_part((300.0, 250.0, 18.0), SPEC).failures[0]
    assert "the half behind a seam's plane carries its tabs or pegs" in why
    assert "12 mm past the cut" in why


def test_a_lone_part_that_fits_passes():
    assert evaluate_lone_part((100.0, 100.0, 50.0), SPEC).ok


def test_a_lone_part_with_an_unreadable_box_is_unchecked_rather_than_passed():
    report = evaluate_lone_part(None, SPEC)
    assert not report.ok
    assert report.failures == []
    assert report.unchecked


# Scales that bring no box to millimetres. Multiplied through, each turned a part
# five times the bed into one that fits, one with no readable box, or a size
# nothing measured.
_NOT_A_SCALE = [math.nan, math.inf, 0.0, -1.0]
_NOT_A_SCALE_IDS = ["nan", "inf", "zero", "negative"]


@pytest.mark.parametrize("scale", _NOT_A_SCALE, ids=_NOT_A_SCALE_IDS)
def test_a_lone_part_at_a_scale_that_is_no_length_is_unchecked_rather_than_passed(scale):
    # Unchecked over the scale, not the box: the box is sound, and a repair told
    # otherwise goes after the wrong thing.
    report = evaluate_lone_part((1000.0, 1000.0, 1000.0), SPEC, export_scale=scale)
    assert report.failures == []
    assert ["the scale to millimetres" in reason for reason in report.unchecked] == [True]


def test_a_box_past_a_float_once_scaled_is_unchecked_rather_than_passed():
    # Multiplied through, the side became infinite, which the fit passes in silence.
    report = evaluate_lone_part((1e306, 10.0, 10.0), SPEC, export_scale=1000.0)
    assert report.failures == []
    assert report.unchecked


@pytest.mark.parametrize(
    "bad_box",
    [
        [100.0, 100.0],  # short
        ["wide", 100.0, 50.0],  # not a number
        [float("nan"), 100.0, 50.0],  # not finite
        [float("inf"), 100.0, 50.0],
        ["300", "300", "300"],  # text that spells a number is still text
        "123",  # text where the box should be, read a letter to a side
        [True, 100.0, 50.0],  # a flag is no length
        [-100.0, 100.0, 50.0],  # no measured side is below zero
    ],
)
def test_an_unreadable_part_box_refuses_rather_than_passing(bad_box):
    # print_fit answers "" for a box it cannot read, and every caller there reads
    # that as silence. Here silence would present an unchecked assembly as a
    # checked one, so it has to fail closed instead.
    report = evaluate_assembly(_m(part_bboxes=[[100.0, 100.0, 50.0], bad_box]), SPEC)
    assert not report.ok
    assert report.unchecked
    assert "part 2" in report.unchecked[0]


# --- the whole build keeps the size the request gave ------------------------

SIZED = AssemblySpec(
    volume=BuildVolume(210.0, 200.0, 195.0), clearance_mm=0.2, requested_mm=(300.0, 250.0, 18.0)
)


def test_a_build_shrunk_from_the_requested_size_is_refused():
    # A board asked for at 300 x 250 x 18, handed back as one part that fits the
    # bed: every check of the parts passes it, and it is not what was asked for.
    report = evaluate_requested_size((200.0, 200.0, 18.0), SIZED)
    assert not report.ok
    why = report.failures[0]
    assert "200 x 200 x 18" in why
    assert "300 x 250 x 18" in why
    assert "never by shrinking or enlarging" in why


def test_a_build_thicker_than_the_request_is_refused():
    assert not evaluate_requested_size((300.0, 250.0, 36.0), SIZED).ok


def test_the_requested_size_is_kept_in_any_orientation():
    # Which way the model lies is the split's business; the size is not.
    assert evaluate_requested_size((18.0, 300.0, 250.0), SIZED).ok


@pytest.mark.parametrize(
    "bbox, kept",
    [
        ((300.0, 250.0, 18.9), True),
        ((300.0, 250.0, 19.1), False),
        ((302.9, 250.0, 18.0), True),
        ((303.1, 250.0, 18.0), False),
    ],
    ids=[
        "a thin side within a millimetre",
        "a thin side past it",
        "a long side within one percent",
        "a long side past it",
    ],
)
def test_the_slack_is_a_millimetre_or_one_percent_whichever_is_larger(bbox, kept):
    assert evaluate_requested_size(bbox, SIZED).ok is kept


def test_the_requested_size_is_judged_in_millimetres():
    # The worker's box is in authoring units; the same board authored in metres.
    assert evaluate_requested_size((0.3, 0.25, 0.018), SIZED, export_scale=1000.0).ok


def test_a_build_whose_box_cannot_be_read_is_unchecked_rather_than_passed():
    report = evaluate_requested_size((300.0, float("nan"), 18.0), SIZED)
    assert not report.ok
    assert report.failures == []
    assert report.unchecked


def test_the_requested_size_at_a_scale_that_is_no_length_is_unchecked():
    report = evaluate_requested_size((300.0, 250.0, 18.0), SIZED, export_scale=0.0)
    assert report.failures == []
    assert ["the scale to millimetres" in reason for reason in report.unchecked] == [True]


def _asked_for(*sides: float) -> AssemblySpec:
    return AssemblySpec(volume=SPEC.volume, clearance_mm=0.2, requested_mm=sides)


def test_one_requested_side_is_kept_by_any_side_of_the_build():
    # "An RC car, 400 mm long": the request gives one side, and which way the car
    # lies on the bed is still the split's business.
    assert evaluate_requested_size((192.0, 70.0, 400.0), _asked_for(400.0)).ok


def test_a_build_with_no_side_at_the_one_requested_length_is_refused():
    report = evaluate_requested_size((300.0, 192.0, 70.0), _asked_for(400.0))
    assert not report.ok
    why = report.failures[0]
    assert "300 x 192 x 70" in why
    assert "400 mm along one side" in why


@pytest.mark.parametrize(
    "bbox, kept",
    [((400.0, 400.0, 70.0), True), ((400.0, 200.0, 70.0), False)],
    ids=["two sides at the length", "one side at the length"],
)
def test_two_requested_sides_are_two_different_sides_of_the_build(bbox, kept):
    # A square base 400 mm on each side is not kept by one 400 mm side used twice.
    assert evaluate_requested_size(bbox, _asked_for(400.0, 400.0)).ok is kept


@pytest.mark.parametrize("requested", [(300.0, 0.0, 18.0), (300.0, 250.0, 18.0, 5.0), ()])
def test_a_requested_size_that_cannot_be_read_is_unchecked_rather_than_passed(requested):
    spec = AssemblySpec(volume=SPEC.volume, clearance_mm=0.2, requested_mm=requested)
    report = evaluate_requested_size((300.0, 250.0, 18.0), spec)
    assert not report.ok
    assert report.failures == []
    assert report.unchecked


def test_a_turn_that_gave_no_size_is_held_to_none():
    report = evaluate_requested_size((1.0, 1.0, 1.0), SPEC)
    assert (report.failures, report.unchecked) == ([], [])


# --- no two parts share interior volume -----------------------------------


def test_overlapping_parts_are_caught():
    report = evaluate_assembly(_m(overlaps=[[0, 1, 12.5]]), SPEC)
    assert not report.ok
    assert "part 1" in report.failures[0] and "part 2" in report.failures[0]
    assert "12.5" in report.failures[0]


def test_parts_that_merely_touch_are_not_caught():
    # Touching faces intersect at zero volume. The measurement side reports the
    # number it found; the line between touching and interpenetrating is drawn
    # here, and it must not move onto touching.
    report = evaluate_assembly(_m(overlaps=[[0, 1, 0.0]], gaps=[[0, 1, 0.0]]), SPEC)
    assert report.ok


def test_a_shared_volume_of_pure_boolean_noise_is_not_an_overlap():
    report = evaluate_assembly(_m(overlaps=[[0, 1, 1e-12]], gaps=[[0, 1, 0.0]]), SPEC)
    assert report.ok


def test_a_tab_s_worth_of_shared_volume_is_blamed_on_the_socket():
    # A thousand cubic millimetres is a whole tab sitting in solid material: the
    # socket was cut outside the receiving part, on the wrong face, or not at
    # all. Telling the model to widen a clearance there sent it the wrong way.
    report = evaluate_assembly(_m(overlaps=[[0, 1, 1000.0]]), SPEC)
    why = report.failures[0]
    assert "a tab sitting in solid material" in why
    assert why.endswith(
        "subtract the socket, the tab's shape enlarged by the clearance on every side, "
        "from the receiving part at the place the tab occupies when assembled"
    )
    assert "widen" not in why


def test_a_tab_in_solid_material_sends_a_seam_back_to_split_and_join():
    # A seam the helper makes cannot hold a tab in solid material, so the fix for
    # a seam is to make it with the helper rather than to cut its socket by hand.
    why = evaluate_assembly(_m(overlaps=[[0, 1, 1000.0]]), SPEC).failures[0]
    assert "re-make a seam with split_and_join along the axis its part goes in on" in why


def test_a_sliver_of_shared_volume_is_blamed_on_a_socket_that_does_not_clear_its_tab():
    # A socket cut to the tab's exact size only touches it, and touching measures
    # zero: a sliver is a socket narrower than the tab or off its place, and the
    # fix is the same construction as for a whole tab, not a wider clearance.
    report = evaluate_assembly(_m(overlaps=[[0, 1, 5.0]]), SPEC)
    why = report.failures[0]
    assert "narrower than its tab or off its place" in why
    assert "subtract the socket" in why
    assert "sitting in solid material" not in why


def test_the_line_between_a_sliver_and_a_tab_is_fifty_cubic_millimetres():
    at_the_line = evaluate_assembly(_m(overlaps=[[0, 1, 50.0]]), SPEC).failures[0]
    just_below = evaluate_assembly(_m(overlaps=[[0, 1, 49.9]]), SPEC).failures[0]
    assert "a tab sitting in solid material" in at_the_line
    assert "narrower than its tab" in just_below


def test_a_large_overlap_names_a_part_set_into_the_other_before_a_tab():
    # A generated assembly's overlaps are parts laid into their neighbours -- a
    # wheel in the chassis, an axle with no hole -- more often than tabs without
    # sockets, and a sentence about tabs alone sent the repair to the joints.
    why = evaluate_assembly(_m(overlaps=[[0, 1, 1000.0]]), SPEC).failures[0]
    assert "that much is a part set into the other, or a tab sitting in solid material" in why
    assert "move the part out of the other there" in why


def test_a_sliver_of_overlap_names_a_part_grazing_the_other_before_a_socket():
    why = evaluate_assembly(_m(overlaps=[[0, 1, 5.0]]), SPEC).failures[0]
    assert "a part grazing the other, or a socket narrower than its tab" in why
    assert "move the part clear of the other there" in why


def test_an_overlap_s_refusal_says_where_the_parts_share_volume():
    m = _m(overlaps=[[0, 1, 200.0]], overlap_boxes=[[0, 1, 9.0, -10.0, -5.0, 10.0, 10.0, 5.0]])
    why = evaluate_assembly(m, SPEC).failures[0]
    assert "within x 9 to 10, y -10 to 10, z -5 to 5 in the script's coordinates" in why


def test_where_an_overlap_sits_is_said_to_the_scale_of_the_script():
    # A script written in metres places a 52 x 45 mm overlap at fractions of a unit.
    m = _m(overlaps=[[0, 1, 200.0]], overlap_boxes=[[0, 1, 0.0, -0.026, 0.0, 0.052, 0.026, 0.045]])
    why = evaluate_assembly(m, SPEC).failures[0]
    assert "within x 0 to 0.052, y -0.026 to 0.026, z 0 to 0.045" in why


def test_a_coordinate_rounded_to_nothing_is_never_said_as_minus_zero():
    m = _m(overlaps=[[0, 1, 200.0]], overlap_boxes=[[0, 1, -0.004, -10.0, -5.0, 10.0, 10.0, 5.0]])
    why = evaluate_assembly(m, SPEC).failures[0]
    assert "within x 0 to 10," in why


def test_where_an_overlap_sits_is_said_for_a_build_nobody_asked_to_join():
    m = _m(overlaps=[[0, 1, 200.0]], overlap_boxes=[[0, 1, 9.0, -10.0, -5.0, 10.0, 10.0, 5.0]])
    why = evaluate_assembly(m, SPEC, checks=PARTS_CHECKS).failures[0]
    assert "within x 9 to 10" in why


@pytest.mark.parametrize(
    "boxes",
    [
        [],
        [[0, 1, 9.0, -10.0, -5.0]],
        [[0, 1, "9", -10.0, -5.0, 10.0, 10.0, 5.0]],
        [[0.0, 1, 9.0, -10.0, -5.0, 10.0, 10.0, 5.0]],
        [[0, 1, 10.0, -10.0, -5.0, 9.0, 10.0, 5.0]],
        [[0, 2, 9.0, -10.0, -5.0, 10.0, 10.0, 5.0]],
    ],
)
def test_an_overlap_with_no_readable_box_is_refused_without_saying_where(boxes):
    # A worker of an earlier release sends none; a box that cannot be read --
    # an index that is no integer among them -- is turned inside out, or names
    # another pair is no place to send the model.
    why = evaluate_assembly(_m(overlaps=[[0, 1, 200.0]], overlap_boxes=boxes), SPEC).failures[0]
    assert why.startswith("part 1 and part 2 share 200 mm^3 of interior volume;")


# --- the parts mate into one connected assembly ---------------------------


def test_a_floating_part_is_caught():
    report = evaluate_assembly(
        _m(
            part_bboxes=[[50.0, 50.0, 50.0]] * 3,
            gaps=[[0, 1, 0.2], [0, 2, 80.0], [1, 2, 90.0]],
            order=[0, 1, 2],
        ),
        SPEC,
    )
    assert not report.ok
    assert any("part 3" in f for f in report.failures)


def test_a_split_into_two_independent_groups_is_caught():
    report = evaluate_assembly(
        _m(
            part_bboxes=[[50.0, 50.0, 50.0]] * 4,
            gaps=[[0, 1, 0.2], [2, 3, 0.2], [0, 2, 70.0], [0, 3, 70.0], [1, 2, 70.0], [1, 3, 70.0]],
            order=[0, 1, 2, 3],
        ),
        SPEC,
    )
    assert not report.ok
    assert any("two groups" in f or "separate groups" in f for f in report.failures)


def test_a_joint_sitting_at_exactly_the_clearance_is_mated():
    # The prompt tells the model to leave the clearance on every fit but a seam the
    # split helper makes, so a correct joint's closest approach can be the
    # clearance itself. A threshold at or below it would refuse every such split.
    report = evaluate_assembly(_m(gaps=[[0, 1, SPEC.clearance_mm]]), SPEC)
    assert report.ok


def test_the_report_carries_the_joint_graph_it_judged_connectivity_from():
    report = evaluate_assembly(
        _m(
            part_bboxes=[[50.0, 50.0, 50.0]] * 3,
            gaps=[[0, 1, 0.2], [1, 2, 0.2], [0, 2, 60.0]],
            order=[0, 1, 2],
        ),
        SPEC,
    )
    assert report.ok
    assert report.joints == [[1], [0, 2], [1]]


def test_the_joints_and_the_verdict_move_together_when_a_pair_drifts_apart():
    # The guide states which parts join which, and the refusal states that a part
    # joins nothing. Both must read one answer: if widening the gap removed the
    # edge without producing the failure, or the reverse, the two have drifted.
    far = mating_tolerance(SPEC.clearance_mm) * 2
    joined = evaluate_assembly(_m(gaps=[[0, 1, SPEC.clearance_mm]]), SPEC)
    apart = evaluate_assembly(_m(gaps=[[0, 1, far]]), SPEC)

    assert joined.joints == [[1], [0]]
    assert joined.ok
    assert apart.joints == [[], []]
    assert not apart.ok


@pytest.mark.parametrize(
    ("clearance", "tolerance"),
    [(0.2, 1.0), (0.5, 2.0), (2.0, 8.0), (math.inf, 8.0)],
)
def test_the_mating_tolerance_stops_at_what_the_largest_clearance_gives(clearance, tolerance):
    # The measurement settles a pair whose boxes sit farther apart than this
    # without measuring it, so no reader may ask for more: a clearance past the
    # largest a printer profile holds, which only a spec built by hand can carry,
    # gets that profile's tolerance.
    assert mating_tolerance(clearance) == tolerance


def test_a_gap_of_exactly_the_tolerance_joins():
    # The measurement leaves a pair whose boxes sit exactly the largest tolerance
    # apart to the kernel for this reason: at that distance two parts still join.
    neighbours, _ = mating_graph([[0, 1, 8.0]], 2, 8.0)
    assert neighbours == {0: {1}, 1: {0}}


def test_no_tolerance_past_the_largest_reads_a_gap_as_a_joint():
    # Past 8 mm a gap may be the distance between two parts' boxes, which their
    # own is never less than. Asked at 9, a pair recorded 8.5 apart may stand
    # farther off than that, so it is read at 8 and left apart.
    neighbours, problems = mating_graph([[0, 1, 8.5]], 2, 9.0)
    assert neighbours == {0: set(), 1: set()}
    assert problems == []


def test_each_part_s_neighbours_come_back_in_order():
    # The guide names a part's neighbours in the order they are listed, so an
    # unsorted list makes a sentence's wording depend on set iteration. Nine
    # parts, because that is where the two disagree: a small-int set iterates in
    # value order until the table grows, so `list({1, 8})` is `[8, 1]` while a
    # smaller pair would come back sorted either way and prove nothing.
    ring = _m(
        part_bboxes=[[10.0, 10.0, 10.0]] * 9,
        gaps=[[i, i + 1, 0.2] for i in range(8)] + [[0, 8, 0.2]],
        order=list(range(9)),
    )
    report = evaluate_assembly(ring, SPEC)

    assert report.ok
    assert report.joints is not None
    assert report.joints[0] == [1, 8]


def test_the_joints_survive_the_trip_to_the_model_unchanged():
    # The verdict is handed to the orchestrator as JSON, and json.dumps turns an
    # integer key into a string without saying so. A graph keyed by part index
    # would therefore come back a different type on the side that reads it.
    report = evaluate_assembly(_m(), SPEC)
    assert report.joints is not None
    assert json.loads(json.dumps(report.joints)) == report.joints


def test_a_single_part_has_no_joint_graph():
    # Fewer than two parts leaves the evaluation before any check runs, so there
    # is no graph -- which is not the same as an assembly whose parts turned out
    # to touch nothing, and that one reports an empty edge list per part.
    report = evaluate_assembly(_m(part_bboxes=[[10.0, 10.0, 10.0]], gaps=[], order=[0]), SPEC)
    assert report.joints is None


# --- an assembly order exists ---------------------------------------------


def test_a_trapped_part_is_caught_and_named():
    report = evaluate_assembly(_m(order=None, trapped=[1]), SPEC)
    assert not report.ok
    assert any("part 2" in f for f in report.failures)


def test_no_order_and_no_named_trapped_part_still_refuses():
    report = evaluate_assembly(_m(order=None, trapped=[]), SPEC)
    assert not report.ok


def _order_failure(**kw) -> str:
    report = evaluate_assembly(_m(order=None, trapped=[0, 1], **kw), SPEC)
    return next(failure for failure in report.failures if "no assembly order" in failure)


def test_an_order_lost_only_to_overlaps_sends_the_repair_to_the_overlaps():
    # Overlapping parts cannot move, so overlaps alone can leave no order; told to
    # reorient a joint there, the repair changed what was never wrong.
    why = _order_failure(overlaps=[[0, 1, 1000.0]], freed_without_overlaps=True)
    assert "no assembly order exists while parts share volume" in why
    assert "fix the shared volume first" in why
    assert "reorient the joint" not in why


@pytest.mark.parametrize(
    "overlaps",
    [[], [[0, 1, 0.0]], [[0, 0, 1000.0]], [[0, 7, 1000.0]], [[0, 1, math.inf]]],
)
def test_a_ruling_on_overlaps_nobody_measured_is_not_believed(overlaps):
    # The payload is whatever the script printed: with no readable overlap in it,
    # "while parts share volume" would send the repair to geometry that
    # was never measured.
    why = _order_failure(overlaps=overlaps, freed_without_overlaps=True)
    assert "reorient the joint so it slides in along one axis" in why


@pytest.mark.parametrize("freed", [False, None])
def test_an_order_the_overlaps_do_not_explain_keeps_its_own_sentence(freed):
    why = _order_failure(overlaps=[[0, 1, 1000.0]], freed_without_overlaps=freed)
    assert "reorient the joint so it slides in along one axis" in why
    assert "while parts share volume" not in why


# --- fail closed ----------------------------------------------------------


def test_an_unchecked_entry_alone_makes_the_report_not_ok():
    report = evaluate_assembly(_m(unchecked=["assembly order (work budget spent)"]), SPEC)
    assert not report.ok
    assert report.failures == []
    signal = report.repair_signal()
    assert signal is not None
    assert "could not be established" in signal


def test_the_signal_distinguishes_a_failed_check_from_an_unrunnable_one():
    report = evaluate_assembly(
        _m(overlaps=[[0, 1, 5.0]], unchecked=["assembly order (work budget spent)"]), SPEC
    )
    signal = report.repair_signal()
    assert signal is not None
    assert "could not be established" in signal
    # The overlap finding is a check that ran and failed, so its line must not be
    # dressed as one that could not run.
    assert len(report.failures) == 1
    finding = report.failures[0]
    finding_line = next(line for line in signal.splitlines() if finding in line)
    assert "could not be established" not in finding_line


def test_every_failure_reaches_the_signal():
    report = evaluate_assembly(
        _m(part_bboxes=[[100.0, 100.0, 50.0], [250.0, 40.0, 30.0]], overlaps=[[0, 1, 5.0]]),
        SPEC,
    )
    signal = report.repair_signal()
    assert signal is not None
    for failure in report.failures:
        assert failure in signal


# --- the payload adapter --------------------------------------------------


def test_measurements_from_a_missing_payload_is_none():
    assert AssemblyMeasurements.from_payload(None) is None


def test_measurements_from_a_payload_missing_keys_does_not_raise():
    m = AssemblyMeasurements.from_payload({})
    assert m is not None
    assert m.part_bboxes == []
    assert m.order is None


def test_measurements_from_a_payload_with_an_unknown_key_does_not_raise():
    # Unpacked into the dataclass, a key it does not know raises TypeError, which
    # turns an api/worker version skew into a broken call rather than a degraded read.
    m = AssemblyMeasurements.from_payload({"order": [0, 1], "invented_later": 7})
    assert m is not None
    assert m.order == [0, 1]


def test_measurements_from_a_payload_missing_releases_degrades_to_empty():
    # A worker too old to record them is the ordinary case for one deploy, and it
    # must read as "not measured" rather than break the call.
    m = AssemblyMeasurements.from_payload({"order": [0, 1]})
    assert m is not None
    assert m.releases == []


def test_measurements_from_a_payload_missing_the_overlap_readings_degrade_to_none():
    # A worker of an earlier release records neither: read as nothing measured,
    # and nothing said about it.
    m = AssemblyMeasurements.from_payload({"order": [0, 1]})
    assert m is not None
    assert m.overlap_boxes == []
    assert m.freed_without_overlaps is None
    assert m.unchecked == []


def test_measurements_carry_where_overlaps_sit_and_whether_they_alone_trap():
    box = [0, 1, 9.0, -10.0, -5.0, 10.0, 10.0, 5.0]
    m = AssemblyMeasurements.from_payload({"overlap_boxes": [box], "freed_without_overlaps": True})
    assert m is not None
    assert m.overlap_boxes == [box]
    assert m.freed_without_overlaps is True


@pytest.mark.parametrize("sent", [1, "yes", [True]])
def test_a_ruling_on_the_overlaps_that_is_no_yes_or_no_is_read_as_none(sent):
    m = AssemblyMeasurements.from_payload({"freed_without_overlaps": sent})
    assert m is not None
    assert m.freed_without_overlaps is None


def test_overlap_boxes_that_are_no_list_are_dropped_unsaid():
    # They decide no verdict, only a sentence, so they are judged by nothing.
    m = AssemblyMeasurements.from_payload({"overlap_boxes": "a table"})
    assert m is not None
    assert m.overlap_boxes == []
    assert m.unchecked == []


def test_measurements_carry_one_release_direction_per_part():
    m = AssemblyMeasurements.from_payload(
        {"order": [1, 0], "releases": [[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]]}
    )
    assert m is not None
    assert m.releases == [[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]]


def test_report_defaults_are_a_passing_report():
    assert AssemblyReport().ok


# --- entries that cannot be read ------------------------------------------


def test_an_unreadable_overlap_entry_refuses_rather_than_being_skipped():
    report = evaluate_assembly(_m(overlaps=[["first", 1, 5.0]]), SPEC)
    assert not report.ok
    assert any("overlap" in reason for reason in report.unchecked)


def test_an_unreadable_gap_entry_refuses_rather_than_being_skipped():
    report = evaluate_assembly(_m(gaps=[[0, 1, 0.2], [0, "second", 1.0]]), SPEC)
    assert not report.ok
    assert any("gap" in reason for reason in report.unchecked)


def test_a_short_pair_entry_is_unreadable_too():
    report = evaluate_assembly(_m(overlaps=[[0, 1]]), SPEC)
    assert not report.ok
    assert report.unchecked


def test_a_gap_naming_a_part_that_does_not_exist_refuses():
    # Out of range rather than unreadable: the entry parses, it just refers to
    # nothing. That means the gaps table disagrees with the part list, which is
    # the same corruption the unreadable case refuses -- ignoring it would let a
    # table that is short or misaligned read as fully measured.
    report = evaluate_assembly(_m(gaps=[[0, 1, 0.2], [0, 99, 0.2]]), SPEC)
    assert not report.ok
    assert any("does not exist" in reason for reason in report.unchecked)


def test_an_overlap_naming_a_part_that_does_not_exist_refuses():
    report = evaluate_assembly(_m(overlaps=[[0, 99, 5.0]]), SPEC)
    assert not report.ok
    assert any("does not exist" in reason for reason in report.unchecked)


# --- values that are not measurements -------------------------------------
#
# No intersection or distance the kernel measures is negative or unbounded, so
# such a value was never measured, whoever sent it. Held to a threshold, NaN
# and the infinities read as a pass or a fault that no measurement gave.

_NOT_MEASURED = [math.nan, math.inf, -1.0]
_NOT_MEASURED_IDS = ["nan", "inf", "negative"]


def _only(reasons, prefix):
    return [reason for reason in reasons if reason.startswith(prefix)]


@pytest.mark.parametrize("volume", _NOT_MEASURED, ids=_NOT_MEASURED_IDS)
def test_a_shared_volume_that_was_not_measured_is_unchecked_naming_the_pair(volume):
    report = evaluate_assembly(_m(overlaps=[[0, 1, volume]]), SPEC)
    assert report.failures == []
    assert len(_only(report.unchecked, "shared volume between part 1 and part 2")) == 1


def test_a_build_nobody_asked_to_join_is_held_to_the_same_overlap_rule():
    report = evaluate_assembly(_m(overlaps=[[0, 1, math.nan]]), SPEC, checks=PARTS_CHECKS)
    assert report.failures == []
    assert len(_only(report.unchecked, "shared volume between part 1 and part 2")) == 1


@pytest.mark.parametrize("distance", _NOT_MEASURED, ids=_NOT_MEASURED_IDS)
def test_a_gap_that_was_not_measured_is_unchecked_naming_the_pair(distance):
    # Not a part that "comes no closer" to the others: that sends the repair
    # after a joint that may be sound, and a negative distance read as joined.
    report = evaluate_assembly(_m(gaps=[[0, 1, distance]]), SPEC)
    assert report.failures == []
    assert len(_only(report.unchecked, "gap between part 1 and part 2")) == 1


@pytest.mark.parametrize(
    "table, prefix",
    [("overlaps", "shared volume between shelf and leg"), ("gaps", "gap between shelf and leg")],
)
def test_a_value_that_was_not_measured_names_the_parts_as_their_build_did(table, prefix):
    report = evaluate_assembly(_m(**{table: [[0, 1, math.nan]]}), SPEC, names=["shelf", "leg"])
    assert _only(report.unchecked, prefix)


def test_the_joints_described_are_the_measured_ones_only():
    # A build nobody asked to join is not judged on its joints, so what it
    # describes is the whole of it: a distance never measured is no joint.
    report = evaluate_assembly(_m(gaps=[[0, 1, -math.inf]]), SPEC, checks=PARTS_CHECKS)
    assert report.joints == [[], []]


def test_a_pair_missing_from_the_gap_table_is_not_measured_rather_than_far_apart():
    report = evaluate_assembly(_m(gaps=[]), SPEC)
    assert report.failures == []
    assert _only(report.unchecked, "parts mating into one assembly")


def test_a_part_whose_only_unmeasured_gap_could_join_it_is_not_called_loose():
    report = evaluate_assembly(
        _m(
            part_bboxes=[[50.0, 50.0, 50.0]] * 3,
            gaps=[[0, 1, 0.2], [1, 2, math.nan], [0, 2, 80.0]],
            order=[0, 1, 2],
        ),
        SPEC,
    )
    assert report.failures == []


def test_the_distance_that_could_join_the_parts_is_named_as_not_measured():
    report = evaluate_assembly(
        _m(
            part_bboxes=[[50.0, 50.0, 50.0]] * 3,
            gaps=[[0, 1, 0.2], [1, 2, math.nan], [0, 2, 80.0]],
            order=[0, 1, 2],
        ),
        SPEC,
    )
    assert _only(report.unchecked, "parts mating into one assembly") == [
        "parts mating into one assembly: no distance was measured between part 2 and part 3"
    ]


@pytest.mark.parametrize(
    "gaps, line",
    [([], "shelf and leg, and 2 other pairs"), ([[0, 1, 0.2]], "shelf and top, and 1 other pair")],
    ids=["several", "one-other"],
)
def test_the_line_counts_the_other_unmeasured_pairs_in_the_build_s_names(gaps, line):
    report = evaluate_assembly(
        _m(part_bboxes=[[50.0, 50.0, 50.0]] * 3, gaps=gaps, order=[0, 1, 2]),
        SPEC,
        names=["shelf", "leg", "top"],
    )
    assert _only(report.unchecked, "parts mating into one assembly") == [
        f"parts mating into one assembly: no distance was measured between {line}"
    ]


def test_the_joints_described_on_a_judged_build_are_the_measured_ones():
    # A negative distance, which reads as a joint when taken at its word.
    report = evaluate_assembly(
        _m(
            part_bboxes=[[50.0, 50.0, 50.0]] * 3,
            gaps=[[0, 1, 0.2], [1, 2, -math.inf], [0, 2, 80.0]],
            order=[0, 1, 2],
        ),
        SPEC,
    )
    assert report.joints == [[1], [0], []]


def test_parts_measured_apart_from_each_other_may_still_join_through_the_rest():
    # Only parts 1 and 2 were measured, far apart; part 3 could join either.
    report = evaluate_assembly(
        _m(part_bboxes=[[50.0, 50.0, 50.0]] * 3, gaps=[[0, 1, 80.0]], order=[0, 1, 2]), SPEC
    )
    assert report.failures == []


def test_a_part_listed_against_itself_is_no_pair_between_groups():
    report = evaluate_assembly(_m(gaps=[[0, 1, 0.2], [0, 0, 0.0]]), SPEC)
    assert report.ok


def test_a_part_listed_against_itself_is_no_joint_of_its_own():
    report = evaluate_assembly(_m(gaps=[[0, 1, 0.2], [0, 0, 0.0]]), SPEC)
    assert report.joints == [[1], [0]]


def test_an_overlap_of_a_part_with_itself_is_unreadable_rather_than_a_fault():
    # Unlike the gaps, nothing checks the overlaps table for the pairs it leaves
    # out, so an entry that names no pair cannot be passed over the way a gap
    # entry is: it may be what is left of one that did.
    report = evaluate_assembly(_m(overlaps=[[0, 0, 5.0]]), SPEC)
    assert report.failures == []
    assert not report.ok


@pytest.mark.parametrize(
    "entry",
    [[0, 1, True], [True, False, 0.2], [0.9, 1.7, 0.2], "015", [0, 1, "0.2"]],
    ids=[
        "a flag for a distance",
        "flags for parts",
        "fractions for parts",
        "text for the entry",
        "text for a distance",
    ],
)
def test_an_entry_read_leniently_into_a_measurement_is_unreadable(entry):
    # Converted rather than checked, each of these became a pair nobody measured:
    # a flag became 0 or 1, a fraction the part below it, and text whatever it
    # spells -- a character to a field where the entry itself is text.
    neighbours, problems = mating_graph([entry], 2, 1.0)
    assert neighbours == {0: set(), 1: set()}
    assert len(problems) == 1


def test_an_entry_that_is_a_number_is_unreadable():
    assert len(mating_graph([5], 2, 1.0)[1]) == 1


def _one_loose_one_unknown():
    # Parts 1 and 3 joined; part 2 measured far from every other; part 4 never
    # measured against 1 or 3, so it may yet join them.
    return evaluate_assembly(
        _m(
            part_bboxes=[[50.0, 50.0, 50.0]] * 4,
            gaps=[[0, 2, 0.2], [0, 1, 80.0], [1, 2, 80.0], [1, 3, 80.0]],
            order=[0, 1, 2, 3],
        ),
        SPEC,
    )


def test_a_part_measured_apart_beside_one_nobody_measured_is_still_loose():
    report = _one_loose_one_unknown()
    assert [f.split(" comes no closer")[0] for f in report.failures] == ["part 2"]


def test_the_unmeasured_pair_is_named_beside_a_loose_part():
    report = _one_loose_one_unknown()
    assert _only(report.unchecked, "parts mating into one assembly") == [
        "parts mating into one assembly: no distance was measured between part 1 and part 4, "
        "and 1 other pair"
    ]


def test_an_unmeasured_gap_inside_a_joined_group_leaves_the_mating_established():
    report = evaluate_assembly(
        _m(
            part_bboxes=[[50.0, 50.0, 50.0]] * 3,
            gaps=[[0, 1, 0.2], [1, 2, 0.2], [0, 2, math.nan]],
            order=[0, 1, 2],
        ),
        SPEC,
    )
    assert _only(report.unchecked, "parts mating into one assembly") == []


def test_a_part_measured_far_from_every_other_is_still_loose():
    report = evaluate_assembly(
        _m(
            part_bboxes=[[50.0, 50.0, 50.0]] * 3,
            gaps=[[0, 1, math.nan], [0, 2, 80.0], [1, 2, 90.0]],
            order=[0, 1, 2],
        ),
        SPEC,
    )
    assert [f.split(" comes no closer")[0] for f in report.failures] == ["part 3"]


def test_groups_an_unmeasured_gap_could_join_are_not_called_separate():
    report = evaluate_assembly(
        _m(
            part_bboxes=[[50.0, 50.0, 50.0]] * 4,
            gaps=[[0, 1, 0.2], [2, 3, 0.2], [1, 2, math.inf], [0, 2, 70.0], [0, 3, 70.0]]
            + [[1, 3, 70.0]],
            order=[0, 1, 2, 3],
        ),
        SPEC,
    )
    assert report.failures == []


def test_groups_no_unmeasured_gap_could_join_are_still_separate():
    # The pair left unmeasured sits inside one group; every pair across the
    # two was measured far apart.
    report = evaluate_assembly(
        _m(
            part_bboxes=[[50.0, 50.0, 50.0]] * 4,
            gaps=[[0, 1, math.nan], [2, 3, 0.2], [0, 2, 80.0], [0, 3, 80.0]]
            + [[1, 2, 80.0], [1, 3, 80.0]],
            order=[0, 1, 2, 3],
        ),
        SPEC,
    )
    assert any("separate groups" in f for f in report.failures)


def test_the_joint_graph_still_answers_the_joints_and_what_could_not_be_read():
    # A public name: its answer keeps its two parts.
    neighbours, problems = mating_graph([[0, 1, 0.2], [0, 1, math.nan]], 2, 1.0)
    assert (neighbours, len(problems)) == ({0: {1}, 1: {0}}, 1)


@pytest.mark.parametrize("table", ["overlaps", "gaps"])
def test_a_part_index_that_is_infinite_is_an_unreadable_entry_not_a_raise(table):
    entries = {"overlaps": [[math.inf, 1, 5.0]], "gaps": [[0, 1, 0.2], [0, math.inf, 0.2]]}
    report = evaluate_assembly(_m(**{table: entries[table]}), SPEC)
    assert any("unreadable entry" in reason for reason in report.unchecked)


def test_a_box_too_large_to_be_a_number_is_unchecked_not_a_raise():
    report = evaluate_assembly(_m(part_bboxes=[[10**400, 10.0, 10.0], [10.0, 10.0, 10.0]]), SPEC)
    assert _only(report.unchecked, "build volume fit for part 1")


# --- the payload shapes a version skew can produce ------------------------


@pytest.mark.parametrize("bad_order", ["unknown", {"a": 1}, [0, "one"], [True, False]])
def test_an_order_that_is_not_a_list_of_indices_refuses(bad_order):
    # Every other field is normalised through list(...); order was taken verbatim
    # and a string read as "an order was found", which is a fail-open on exactly
    # the skew from_payload exists to survive.
    m = AssemblyMeasurements.from_payload(
        {
            "part_bboxes": [[10.0, 10.0, 10.0], [10.0, 10.0, 10.0]],
            "gaps": [[0, 1, 0.2]],
            "order": bad_order,
        }
    )
    report = evaluate_assembly(m, SPEC)
    assert not report.ok


def test_an_order_that_is_not_every_part_refuses():
    report = evaluate_assembly(_m(order=[]), SPEC)
    assert not report.ok
    assert report.order is None
    report = evaluate_assembly(_m(order=[0]), SPEC)
    assert not report.ok


def test_a_trapped_list_of_the_wrong_shape_does_not_raise():
    # evaluate_assembly is documented as never raising, and it is called
    # unguarded from the pipeline -- so a malformed payload must refuse the build
    # rather than take the whole turn down with it.
    m = AssemblyMeasurements.from_payload(
        {
            "part_bboxes": [[10.0, 10.0, 10.0], [10.0, 10.0, 10.0]],
            "gaps": [[0, 1, 0.2]],
            "trapped": ["left"],
        }
    )
    report = evaluate_assembly(m, SPEC)
    assert not report.ok


def test_an_unrunnable_order_search_is_not_reported_as_a_definite_no():
    # A completed search that finds nothing always names the parts it could not
    # free, so no trapped set means the search never finished. Saying "no
    # assembly order exists" there sends the model to fix geometry that was never
    # measured -- and it was the first line of the repair prompt.
    report = evaluate_assembly(
        _m(order=None, trapped=[], unchecked=["assembly order: the search ran out of budget"]),
        SPEC,
    )
    assert not report.ok
    assert report.failures == []
    signal = report.repair_signal()
    assert "no assembly order exists" not in signal


def test_no_order_no_reason_still_refuses():
    report = evaluate_assembly(_m(order=None, trapped=[]), SPEC)
    assert not report.ok
    assert any("no reason" in reason for reason in report.unchecked)


def test_a_reason_that_is_not_text_leaves_the_order_unruled_rather_than_raising():
    # The order check reads every reason as text to find one of its own.
    report = evaluate_assembly(_m(order=None, unchecked=[5]), SPEC)
    assert not report.ok
    assert _only(report.unchecked, "assembly order:")


def test_a_reason_that_is_not_text_reaches_the_report_as_text():
    # The report goes on to the model and to the panel as text.
    report = evaluate_assembly(_m(unchecked=[{"code": 7}]), SPEC)
    [reason] = report.unchecked
    assert isinstance(reason, str)
    assert "{'code': 7}" in reason


def test_a_trapped_part_that_does_not_exist_leaves_the_order_unruled():
    # Named, it sent the repair after a part 8 of a two-part build.
    report = evaluate_assembly(_m(order=None, trapped=[0, 7]), SPEC)
    assert report.failures == []
    assert _only(report.unchecked, "assembly order:")


@pytest.mark.parametrize(
    "slot, said, bears_on_overlap",
    [
        ("part_bboxes", "the parts' bounding boxes:", True),
        ("overlaps", "shared volume between the parts:", True),
        ("gaps", "gap between the parts:", False),
        ("unchecked", "which measurements could not be taken:", True),
    ],
)
def test_a_table_that_is_not_a_list_refuses_the_checks_it_bears_on(slot, said, bears_on_overlap):
    # A table nobody can read measured nothing, so it says so in the words of
    # what it would have measured: every check, for the parts or for what could
    # not be established; the overlap check, for the overlaps; the mating check,
    # for the gaps.
    payload = {"part_bboxes": [[10.0, 10.0, 10.0]] * 2, "gaps": [[0, 1, 0.2]], "order": [0, 1]}
    payload[slot] = -1e308
    m = AssemblyMeasurements.from_payload(payload)
    assert len(_only(m.unchecked, said)) == 1
    assert not evaluate_assembly(m, SPEC).ok
    assert evaluate_assembly(m, SPEC, checks=PARTS_CHECKS).ok is not bears_on_overlap


def test_parts_given_as_text_are_not_read_a_letter_to_a_part():
    m = AssemblyMeasurements.from_payload({"part_bboxes": "ab", "order": [0, 1]})
    assert m.part_bboxes == []
    assert not evaluate_assembly(m, SPEC).ok


@pytest.mark.parametrize(
    "payload",
    [
        {"gaps": "x" * 100_000},
        {"gaps": [["x" * 100_000, 1, 0.2]]},
        {"unchecked": [{"x": "y" * 100_000}]},
        {"order": list(range(100_000))},
    ],
    ids=["a table", "an entry", "a reason", "an order"],
)
def test_what_a_payload_sent_is_quoted_short(payload):
    # Quoted whole, each went into the repair prompt as long as it was sent.
    m = AssemblyMeasurements.from_payload(
        {"part_bboxes": [[10.0, 10.0, 10.0]] * 2, "order": [0, 1], **payload}
    )
    assert len(evaluate_assembly(m, SPEC).repair_signal()) < 1_000


def test_releases_that_are_not_a_list_are_no_headings():
    # Nothing is judged on them, so nothing is refused: the build plays as one
    # from a worker too old to record them.
    m = AssemblyMeasurements.from_payload({"order": [0, 1], "releases": -1e308})
    assert (m.releases, m.unchecked) == ([], [])


def test_unchecked_survives_a_payload_with_nothing_measured():
    m = AssemblyMeasurements.from_payload(
        {"part_bboxes": [], "unchecked": ["nothing was measured"]}
    )
    report = evaluate_assembly(m, SPEC)
    assert not report.ok


# --- the coupling this module's guard exists for --------------------------


def test_print_fit_still_stays_silent_on_a_box_it_cannot_read():
    # Not a test of this module, but of the reason it guards its own call site:
    # too_big_for answers "" both for "fits" and for "unreadable", so reading its
    # silence as a pass would present an unchecked part as a checked one. Should
    # print_fit ever stop failing open -- it is a known follow-up -- this goes red
    # and points at the guard that can then be simplified.
    from cadless.print_fit import too_big_for

    assert too_big_for(["not a number", 10.0, 10.0], SPEC.volume) == ""
    assert too_big_for([float("nan"), 10.0, 10.0], SPEC.volume) == ""
    assert too_big_for(None, SPEC.volume) == ""


# --- the parts checks: a build that did not ask to be an assembly -----------


def test_the_parts_checks_do_not_hold_a_part_to_the_bed():
    """Fitting the bed is print_fit's question for a build nobody asked to split."""
    report = evaluate_assembly(
        _m(part_bboxes=[[999.0, 100.0, 50.0], [100.0, 100.0, 50.0]]), SPEC, checks=PARTS_CHECKS
    )
    assert report.ok


def test_the_parts_checks_note_a_part_that_touches_no_other_and_do_not_fail_it():
    # A top left 50 mm clear of its legs: worth saying, whatever the printer, and
    # no fault in a build nobody asked to join -- parts may be meant to stand apart.
    names = ["leg_a", "leg_b", "top"]
    m = _m(
        part_bboxes=[[40.0, 40.0, 430.0]] * 2 + [[400.0, 400.0, 20.0]],
        gaps=[[0, 1, 0.0], [0, 2, 50.0], [1, 2, 50.0]],
        order=[0, 1, 2],
    )
    report = evaluate_assembly(m, SPEC, checks=PARTS_CHECKS, names=names)
    assert report.ok
    assert report.repair_signal() is None
    assert report.failures == [] and report.unchecked == []
    (why,) = report.notes
    assert why.startswith("top touches no other part: it comes no closer than 1 mm to any")
    assert "no fault" in why
    assert "leg_a" not in why and "leg_b" not in why


def test_the_parts_checks_are_overlap_alone():
    assert PARTS_CHECKS == frozenset({"overlap"})


def test_the_parts_checks_note_every_part_that_stands_apart_in_one_sentence():
    report = evaluate_assembly(_m(gaps=[[0, 1, 30.0]]), SPEC, checks=PARTS_CHECKS)
    (why,) = report.notes
    assert why.startswith("part 1 and part 2 touch no other part: each comes no closer than 1 mm")


@pytest.mark.parametrize("gap", [0.0, 0.2, 1.0])
def test_the_parts_checks_report_nothing_of_parts_that_meet(gap):
    # Touching, or as near as a joint that moves is left: the same for every
    # printer, so not the clearance one printer's profile happens to hold.
    wide = AssemblySpec(volume=SPEC.volume, clearance_mm=2.0)
    assert evaluate_assembly(_m(gaps=[[0, 1, gap]]), wide, checks=PARTS_CHECKS).notes == []
    assert evaluate_assembly(_m(gaps=[[0, 1, gap]]), SPEC, checks=PARTS_CHECKS).notes == []
    named = frozenset({CONTACT_CHECK})
    assert evaluate_assembly(_m(gaps=[[0, 1, gap]]), wide, checks=named).ok


def test_the_parts_checks_hold_touching_to_the_same_distance_for_every_printer():
    # Within a wide clearance's mating tolerance, and still apart.
    wide = AssemblySpec(volume=SPEC.volume, clearance_mm=2.0)
    report = evaluate_assembly(_m(gaps=[[0, 1, 3.0]]), wide, checks=PARTS_CHECKS)
    assert len(report.notes) == 1
    named = evaluate_assembly(_m(gaps=[[0, 1, 3.0]]), wide, checks=frozenset({CONTACT_CHECK}))
    assert len(named.failures) == 1


@pytest.mark.parametrize("gaps", [[], [[0, 1, math.nan]], [["x"]]])
def test_a_part_is_not_said_to_touch_nothing_over_a_distance_nobody_measured(gaps):
    m = _m(
        part_bboxes=[[10.0, 10.0, 10.0]] * 3,
        gaps=[[0, 2, 0.0], *gaps],
        order=[0, 1, 2],
    )
    # Part 2's distance to part 1 was never measured, so nothing calls it apart;
    # and a build nobody asked to join is not refused over a joint's measurement.
    for checks in (PARTS_CHECKS, frozenset({CONTACT_CHECK})):
        report = evaluate_assembly(m, SPEC, checks=checks)
        assert report.failures == []
        assert report.unchecked == []
        assert report.notes == []


def test_a_captive_part_that_touches_nothing_is_not_said_to_float():
    # A ball in a cage: clear of the cage all round, and neither comes off the
    # other. A third part standing off from both is still named.
    caged = _m(
        part_bboxes=[[30.0, 30.0, 30.0], [10.0, 10.0, 10.0], [5.0, 5.0, 5.0]],
        gaps=[[0, 1, 2.0], [0, 2, 40.0], [1, 2, 52.0]],
        order=None,
        trapped=[0, 1],
    )
    report = evaluate_assembly(caged, SPEC, checks=PARTS_CHECKS, names=["cage", "ball", "cap"])
    (why,) = report.notes
    assert why.startswith("cap touches no other part")


def test_a_turn_that_asked_says_a_loose_part_once_in_the_mating_check_s_words():
    report = evaluate_assembly(_m(gaps=[[0, 1, 30.0]]), SPEC)
    assert report.notes == []
    assert [f for f in report.failures if "touch" in f] == []
    assert sum("mates with nothing" in f for f in report.failures) == 1


def test_the_contact_check_is_one_a_caller_may_name():
    report = evaluate_assembly(_m(gaps=[[0, 1, 30.0]]), SPEC, checks=frozenset({CONTACT_CHECK}))
    assert report.unchecked == []
    assert report.notes == []
    (why,) = report.failures
    assert "must meet it" in why
    assert not report.ok


def test_the_parts_checks_still_describe_the_joints():
    report = evaluate_assembly(_m(), SPEC, checks=PARTS_CHECKS)
    assert report.joints == [[1], [0]]


def test_the_parts_checks_catch_two_parts_in_one_space():
    report = evaluate_assembly(_m(overlaps=[[0, 1, 40.0]]), SPEC, checks=PARTS_CHECKS)
    assert not report.ok
    assert any("share" in f for f in report.failures)


@pytest.mark.parametrize("shared", [1000.0, 5.0])
def test_the_parts_checks_tell_a_build_nobody_asked_to_join_only_to_trim_the_parts_apart(shared):
    # No seam, tab or clearance was ever named to such a build, so the sentence
    # can lean on none of them, on either side of the line.
    report = evaluate_assembly(_m(overlaps=[[0, 1, shared]]), SPEC, checks=PARTS_CHECKS)
    why = report.failures[0]
    assert "so they only touch" in why
    assert "socket" not in why and "clearance" not in why


def test_the_parts_checks_let_a_captive_part_stay():
    """A chain link or a ball in a cage cannot come out, and is meant not to."""
    report = evaluate_assembly(_m(order=None, trapped=[0, 1]), SPEC, checks=PARTS_CHECKS)
    assert report.ok


def test_an_unreadable_gap_entry_does_not_fail_the_parts_checks():
    report = evaluate_assembly(_m(gaps=[["x"]]), SPEC, checks=PARTS_CHECKS)
    assert report.ok


@pytest.mark.parametrize(
    "reason",
    [
        "gap between part 1 and part 2: the distance could not be computed",
        "assembly order: the search ran out of budget after 9 probes",
    ],
)
def test_a_measurement_of_a_check_not_faced_does_not_fail_the_parts_checks(reason):
    report = evaluate_assembly(_m(unchecked=[reason]), SPEC, checks=PARTS_CHECKS)
    assert report.ok
    assert not evaluate_assembly(_m(unchecked=[reason]), SPEC).ok


@pytest.mark.parametrize(
    "reason",
    [
        "shared volume between part 1 and part 2: the intersection could not be computed",
        "overlap and gap between every pair: the measurement ran out of budget after 0 of 1 pairs",
        "something the measurement did not say the check of",
    ],
)
def test_a_measurement_bearing_on_overlap_or_on_nothing_named_fails_the_parts_checks(reason):
    report = evaluate_assembly(_m(unchecked=[reason]), SPEC, checks=PARTS_CHECKS)
    assert not report.ok
    assert report.unchecked == [reason]


def test_a_check_named_wrongly_is_reported_rather_than_skipped():
    report = evaluate_assembly(_m(overlaps=[[0, 1, 40.0]]), SPEC, checks=frozenset({"overlaps"}))
    assert not report.ok
    assert any("overlaps" in reason for reason in report.unchecked)


def test_a_reason_that_is_not_text_counts_against_the_report_and_never_raises():
    report = evaluate_assembly(_m(unchecked=[None]), SPEC)
    assert not report.ok


@pytest.mark.parametrize("checks", [PARTS_CHECKS, None])
def test_an_order_of_other_parts_is_withheld_whatever_is_judged(checks):
    kwargs = {} if checks is None else {"checks": checks}
    report = evaluate_assembly(_m(order=[0, 0]), SPEC, **kwargs)
    assert report.order is None


# --- the parts by the names their build gave them ---------------------------

_NAMES = ["chassis", "wheel_fl"]


def test_a_failure_names_the_part_its_build_named():
    report = evaluate_assembly(_m(order=None, trapped=[1]), SPEC, names=_NAMES)
    assert any("wheel_fl" in f for f in report.failures)
    assert not any("part 2" in f for f in report.failures)


def test_a_shared_volume_names_both_parts():
    report = evaluate_assembly(_m(overlaps=[[0, 1, 40.0]]), SPEC, names=_NAMES)
    assert any("chassis and wheel_fl share" in f for f in report.failures)


def test_a_part_its_build_left_unnamed_is_numbered_from_one():
    report = evaluate_assembly(_m(order=None, trapped=[1]), SPEC, names=["chassis", "part1"])
    assert any("part 2" in f for f in report.failures)


def test_naming_the_parts_changes_the_words_and_nothing_else():
    named = evaluate_assembly(
        _m(overlaps=[[0, 1, 40.0]], order=None, trapped=[1]), SPEC, names=_NAMES
    )
    numbered = evaluate_assembly(_m(overlaps=[[0, 1, 40.0]], order=None, trapped=[1]), SPEC)
    assert (named.ok, named.order, named.joints, len(named.failures)) == (
        numbered.ok,
        numbered.order,
        numbered.joints,
        len(numbered.failures),
    )


def test_two_parts_with_one_name_are_told_apart_by_their_numbers():
    report = evaluate_assembly(_m(overlaps=[[0, 1, 40.0]]), SPEC, names=["wheel", "wheel"])
    assert any("wheel (part 1) and wheel (part 2) share" in f for f in report.failures)


def test_a_part_too_big_for_the_bed_is_named():
    report = evaluate_assembly(
        _m(part_bboxes=[[999.0, 100.0, 50.0], [100.0, 100.0, 50.0]]), SPEC, names=_NAMES
    )
    assert any(f.startswith("chassis is") for f in report.failures)


def test_a_part_that_touches_nothing_is_named():
    report = evaluate_assembly(_m(gaps=[[0, 1, 30.0]]), SPEC, names=_NAMES)
    assert any("chassis, wheel_fl comes no closer" in f for f in report.failures)


def test_a_name_that_reads_as_another_part_s_number_is_told_apart():
    report = evaluate_assembly(_m(overlaps=[[0, 1, 40.0]]), SPEC, names=["part 2", "part1"])
    assert any("part 2 (part 1) and part 2 share" in f for f in report.failures)


@pytest.mark.parametrize("blank", ["   ", "\n"])
def test_a_blank_label_is_no_name(blank):
    report = evaluate_assembly(_m(overlaps=[[0, 1, 40.0]]), SPEC, names=[blank, "lid"])
    assert any(f.startswith("part 1 and lid share") for f in report.failures)


def test_a_label_over_several_lines_is_put_on_one():
    report = evaluate_assembly(_m(overlaps=[[0, 1, 40.0]]), SPEC, names=["front\nwheel", "lid"])
    assert any(f.startswith("front wheel and lid share") for f in report.failures)


def test_a_name_holding_a_bidi_override_is_numbered():
    report = evaluate_assembly(_m(overlaps=[[0, 1, 40.0]]), SPEC, names=["a\u202eb", "lid"])
    assert any(f.startswith("part 1 and lid share") for f in report.failures)


def test_a_name_written_with_a_joiner_is_used():
    name = "\u06a9\u062a\u0627\u0628\u200c\u062e\u0627\u0646\u0647"
    report = evaluate_assembly(_m(overlaps=[[0, 1, 40.0]]), SPEC, names=[name, "lid"])
    assert any(f.startswith(f"{name} and lid share") for f in report.failures)


def test_a_name_with_nothing_visible_is_numbered():
    report = evaluate_assembly(_m(overlaps=[[0, 1, 40.0]]), SPEC, names=["\u200b\u200d", "lid"])
    assert any(f.startswith("part 1 and lid share") for f in report.failures)


# --- the names the measurement took with it -------------------------------


def test_the_names_that_moved_to_the_measurement_still_resolve_here():
    """The public names that moved; code built against an earlier release may still import them from here."""
    from cadless import assembly_check, assembly_measure

    for name in (
        "measure_assembly",
        "ORDER_PROBE_BUDGET",
        "MEASUREMENT_TIME_SHARE",
        "MEASUREMENT_TIME_BUDGET_SECONDS",
    ):
        assert getattr(assembly_check, name) is getattr(assembly_measure, name)
    assert not hasattr(assembly_check, "no_such_name")


# --- a request for the check ------------------------------------------------


def test_nothing_asked_is_no_request():
    assert read_check_request(None) is None


def test_a_request_is_read_with_its_headings_made_unit_length():
    request = read_check_request(
        {
            "order": [1, 0, 2],
            "releases": [[0, 0, 5], [], [3.0, 0.0, 4.0]],
            "binds": False,
            "time_budget": 12,
            "probe_budget": 500,
        }
    )
    assert request is not None
    assert request.order == [1, 0, 2]
    assert request.releases == [[0.0, 0.0, 1.0], [], pytest.approx([0.6, 0.0, 0.8])]
    assert request.binds is False
    assert request.time_budget == 12.0
    assert request.probe_budget == 500


def test_a_declared_order_binds_unless_the_request_says_otherwise():
    request = read_check_request({"order": [0, 1]})
    assert request == CheckRequest(order=[0, 1], releases=None, binds=True)


def test_a_request_may_ask_for_budgets_and_no_order():
    request = read_check_request({"time_budget": 3.5, "probe_budget": 7})
    assert request == CheckRequest(time_budget=3.5, probe_budget=7)


def test_a_key_the_request_reader_does_not_know_is_ignored():
    request = read_check_request({"order": [0, 1], "invented_later": 7})
    assert request == CheckRequest(order=[0, 1])


def test_a_heading_of_numbers_too_large_to_square_still_gives_its_direction():
    request = read_check_request({"order": [0, 1], "releases": [[], [1e200, 0, 1e200]]})
    assert request is not None
    assert request.releases is not None
    assert request.releases[1] == pytest.approx([math.sqrt(0.5), 0.0, math.sqrt(0.5)])


@pytest.mark.parametrize(
    "sent, named",
    [
        ([0, 1], "request"),
        ({"order": "0,1"}, "order"),
        ({"order": []}, "order"),
        ({"order": [True, False]}, "order"),
        ({"order": [0.0, 1.0]}, "order"),
        ({"order": [0, 2]}, "order"),
        ({"order": [0, 0]}, "order"),
        ({"releases": [[0, 0, 1]]}, "no order"),
        ({"order": [0, 1], "releases": "up"}, "headings"),
        ({"order": [0, 1], "releases": [[]]}, "headings"),
        ({"order": [0, 1], "releases": [[], [0, 1]]}, "slot 1"),
        ({"order": [0, 1], "releases": [[0, 0, math.nan], []]}, "slot 0"),
        # the two a heading's own arithmetic would take: an infinite one divides
        # to no number at all, and text that spells a number converts to one
        ({"order": [0, 1], "releases": [[], [0, 0, math.inf]]}, "three finite numbers"),
        ({"order": [0, 1], "releases": [[], [0, 0, "1"]]}, "three finite numbers"),
        ({"order": [0, 1], "releases": [[], [0, 0, 0]]}, "slot 1"),
        ({"order": [0, 1], "binds": 1}, "binds"),
        ({"time_budget": 0}, "time budget"),
        ({"time_budget": math.nan}, "time budget"),
        ({"time_budget": "3"}, "time budget"),
        ({"time_budget": True}, "time budget"),
        ({"probe_budget": 0}, "probe budget 0 is not a positive whole number"),
        ({"probe_budget": 2.5}, "probe budget 2.5 is not a positive whole number"),
        # a flag is no count, though Python counts it a whole number
        ({"probe_budget": True}, "probe budget True is not a positive whole number"),
        # a whole number, and past what a number sent between processes may be
        ({"probe_budget": 10**400}, "probe budget is too large"),
    ],
)
def test_a_request_that_cannot_be_used_is_refused_with_its_field_named(sent, named):
    with pytest.raises(ValueError, match=named):
        read_check_request(sent)


def test_no_slots_at_all_declares_no_heading_for_any_part():
    # What a measurement hands back for a lone part: read as slots that are
    # missing, the order it was measured with could not be declared.
    assert read_check_request({"order": [0], "releases": []}) == CheckRequest(order=[0])
    assert read_check_request({"releases": []}) == CheckRequest()
    assert declared_headings([1, 0], [], 2) == [None, None]


def test_a_declared_order_is_held_to_the_parts_there_are():
    assert declared_headings([1, 0], None, 2) == [None, None]
    assert declared_headings((1, 0), [[0, 0, 2], ()], 2) == [(0.0, 0.0, 1.0), None]
    with pytest.raises(ValueError, match="names 2 parts where there are 3"):
        declared_headings([1, 0], None, 3)
    with pytest.raises(ValueError, match="given for 3 parts where there are 2"):
        declared_headings([1, 0], [[], [], []], 2)


# --- how a declared order came out -------------------------------------------

_BLOCKED_AT_KEY = {
    "binds": True,
    "outcome": "blocked",
    "part": 1,
    "heading": [0.5, 0.0, 0.8660254037844386],
    "blockers": [0],
}


def test_how_a_declared_order_came_out_is_read_from_a_payload():
    m = AssemblyMeasurements.from_payload({"declared": dict(_BLOCKED_AT_KEY)})
    assert m is not None
    assert m.declared == _BLOCKED_AT_KEY


def test_a_payload_that_declares_nothing_reads_as_no_record():
    m = AssemblyMeasurements.from_payload({"order": [0, 1]})
    assert m is not None
    assert m.declared is None


def test_a_record_is_rebuilt_from_the_keys_it_is_read_by():
    m = AssemblyMeasurements.from_payload(
        {"declared": {"binds": False, "outcome": "confirmed", "invented_later": 7, "part": 4}}
    )
    assert m is not None
    assert m.declared == {"binds": False, "outcome": "confirmed"}


@pytest.mark.parametrize(
    "record",
    [
        "confirmed",
        {"outcome": "confirmed"},
        {"binds": 1, "outcome": "confirmed"},
        {"binds": True, "outcome": "passed"},
        {"binds": True, "outcome": ["confirmed"]},
        {"binds": True, "outcome": "undecided"},
        {**_BLOCKED_AT_KEY, "part": True},
        {**_BLOCKED_AT_KEY, "part": -1},
        {**_BLOCKED_AT_KEY, "heading": [0.0, 0.0]},
        {**_BLOCKED_AT_KEY, "blockers": "0"},
        {**_BLOCKED_AT_KEY, "blockers": []},
    ],
)
def test_a_record_that_cannot_be_read_is_no_record(record):
    m = AssemblyMeasurements.from_payload({"declared": record})
    assert m is not None
    assert m.declared is None


def _declared(record, **kw) -> AssemblyReport:
    measured = {"order": None, "trapped": [], "declared": record, **kw}
    return evaluate_assembly(_m(**measured), SPEC, names=["bridge", "key A"])


def test_a_binding_order_that_is_blocked_fails_in_a_sentence_of_its_own():
    report = _declared(_BLOCKED_AT_KEY)
    assert report.failures == [
        "the declared assembly order fails at key A: along its declared heading "
        "(0.5, 0, 0.866) it passes through bridge, which the order places before it"
    ]
    assert report.unchecked == []
    assert report.order is None


@pytest.mark.parametrize(
    "found",
    [
        {"trapped": [1]},
        {"trapped": [1], "overlaps": [[0, 1, 30.0]], "freed_without_overlaps": True},
    ],
    ids=["trapped parts", "trapped parts their overlaps explain"],
)
def test_a_declared_order_that_fails_is_never_called_no_order_at_all(found):
    # Set beside what a search's verdict would be read from. No search ran for
    # an order that binds, so what a search would say is not said of it.
    report = _declared(_BLOCKED_AT_KEY, **found)
    about_the_order = [failure for failure in report.failures if "assembly order" in failure]
    assert len(about_the_order) == 1
    assert about_the_order[0].startswith("the declared assembly order fails at key A")


def test_a_part_with_no_declared_heading_that_is_blocked_says_what_was_tried():
    report = _declared({**_BLOCKED_AT_KEY, "heading": []})
    assert report.failures == [
        "the declared assembly order fails at key A: no heading was declared for it, and "
        "along every heading the check tries it passes through a part the order places "
        "before it (bridge); declare the heading it comes off along"
    ]


def test_a_part_blocked_by_one_it_shares_volume_with_is_sent_to_the_overlap():
    report = _declared(_BLOCKED_AT_KEY, overlaps=[[0, 1, 30.0]])
    order = [failure for failure in report.failures if "declared assembly order" in failure]
    assert order == [
        "the declared assembly order fails at key A: it shares volume with bridge where it "
        "stands, so it cannot move at all; fix the shared volume first"
    ]


@pytest.mark.parametrize(
    "overlaps", [[[0, 1, 0.0]], [[0, 1, math.inf]]], ids=["only touching", "no measurement"]
)
def test_an_overlap_nobody_measured_does_not_reword_a_blocked_order(overlaps):
    report = _declared(_BLOCKED_AT_KEY, overlaps=overlaps)
    assert any("along its declared heading (0.5, 0, 0.866)" in f for f in report.failures)


@pytest.mark.parametrize(
    "record",
    [{**_BLOCKED_AT_KEY, "part": 2}, {**_BLOCKED_AT_KEY, "blockers": [0, 9]}],
)
def test_a_blocked_order_naming_a_part_that_is_not_there_is_not_established(record):
    report = _declared(record)
    assert report.failures == []
    assert any(
        reason.startswith("assembly order:") and "not all among the 2 parts" in reason
        for reason in report.unchecked
    )


@pytest.mark.parametrize("outcome", ["undecided", "mismatch", "unreached"])
def test_a_binding_order_that_was_not_ruled_reads_as_not_established(outcome):
    record = {"binds": True, "outcome": outcome}
    if outcome == "undecided":
        record["part"] = 1
    why = "assembly order: bridge and key A touch where the check cannot follow them"
    # Beside trapped parts, which a search that ran would be believed about: none
    # ran for an order that binds, so they are no failure here.
    report = _declared(record, trapped=[0, 1], unchecked=[why])
    assert report.failures == []
    assert report.unchecked == [why]
    # and with no reason beside it, the record alone is no pass
    silent = _declared(record, trapped=[0, 1])
    assert silent.failures == []
    assert silent.unchecked == ["assembly order: no result and no reason was given"]


@pytest.mark.parametrize("outcome", ["blocked", "undecided", "mismatch", "unreached"])
def test_a_binding_order_that_was_not_confirmed_is_never_handed_on_as_an_order(outcome):
    record = {**_BLOCKED_AT_KEY, "outcome": outcome}
    report = evaluate_assembly(_m(order=[0, 1], declared=record), SPEC)
    assert not report.ok
    assert report.order is None


def test_a_declared_order_that_was_a_hint_changes_no_verdict():
    hint = {**_BLOCKED_AT_KEY, "binds": False}
    assert evaluate_assembly(_m(declared=hint), SPEC).ok
    trapped = evaluate_assembly(_m(order=None, trapped=[1], declared=hint), SPEC)
    assert any("no assembly order exists" in failure for failure in trapped.failures)


def test_a_confirmed_order_passes_as_any_order_does():
    report = evaluate_assembly(_m(declared={"binds": True, "outcome": "confirmed"}), SPEC)
    assert report.ok
    assert report.order == [0, 1]


def test_a_confirmed_record_beside_no_order_is_no_pass():
    report = evaluate_assembly(
        _m(order=None, declared={"binds": True, "outcome": "confirmed"}), SPEC
    )
    assert report.unchecked == ["assembly order: no result and no reason was given"]


def test_a_build_not_held_to_its_order_is_not_refused_over_a_declared_one():
    report = evaluate_assembly(_m(order=None, declared=_BLOCKED_AT_KEY), SPEC, checks=PARTS_CHECKS)
    assert report.ok


def test_a_lone_part_laid_to_the_bed_s_size_is_told_the_room_it_can_take():
    """The fit is held to what the slicer prints in full, so the part is told that
    size: told only the bed's, it is cut to the bed and refused again."""
    why = evaluate_lone_part((205.0, 100.0, 10.0), SPEC).failures[0]

    assert "the 196.8 x 186.8 x 194.9 mm a part can take of the printer's 210 x 200 x 195" in why


def test_a_half_carrying_a_seam_s_joint_is_told_to_fit_the_room():
    why = evaluate_lone_part((205.0, 100.0, 10.0), SPEC).failures[0]

    assert "so that half must fit the room with them" in why


def test_a_height_the_fit_passes_asks_for_no_cut_along_it():
    """194.95 mm is under the middle of the layer above 194.9, so it prints whole."""
    why = evaluate_lone_part((300.0, 100.0, 194.95), SPEC).failures[0]

    assert "cut it into 2 along its width," in why
    assert "along its height" not in why


def test_the_check_names_the_printer_the_brief_names():
    spec = AssemblySpec(volume=BuildVolume(220.06, 200.0, 195.0), clearance_mm=0.2)

    why = evaluate_lone_part((300.0, 100.0, 10.0), spec).failures[0]

    assert "of the printer's 220.06 x 200 x 195 mm build volume" in why


def test_a_part_s_side_within_the_room_does_not_read_as_over_it():
    """Rounded, a side as wide as the 196.86 mm room read as 196.9 beside 196.8."""
    spec = AssemblySpec(volume=BuildVolume(210.06, 200.0, 195.0), clearance_mm=0.2)

    why = evaluate_lone_part((196.86, 250.0, 10.0), spec).failures[0]

    assert "196.8 x 250 x 10 mm, and does not fit" in why


def test_a_part_s_side_within_the_wider_room_side_does_not_read_as_over_it():
    """The room is 220 x 220.05; beside a width cut to 220, 220.04 read as over both."""
    spec = AssemblySpec(volume=BuildVolume(233.2, 233.25, 191.3), clearance_mm=0.2)

    why = evaluate_lone_part((230.0, 220.046, 10.0), spec).failures[0]

    assert "230 x 220.04 x 10 mm, and does not fit the 220 x 220.05 x" in why


def test_a_part_as_tall_as_the_room_holds_does_not_read_as_taller():
    """194.96 fits the room's 194.999; rounded, it read as 195 beside 194.9."""
    why = evaluate_lone_part((300.0, 100.0, 194.96), SPEC).failures[0]

    assert "300 x 100 x 194.9 mm, and does not fit the 196.8 x 186.8 x 194.9 mm" in why


def test_a_part_past_the_room_s_height_reads_as_over_the_room_s_height():
    """194.9995 is under the printer's 195 but over the room's 194.999."""
    why = evaluate_lone_part((300.0, 100.0, 194.9995), SPEC).failures[0]

    assert "300 x 100 x 194.9995 mm, and does not fit the 196.8 x 186.8 x 194.999 mm" in why


def test_each_part_s_side_within_the_room_does_not_read_as_over_it():
    """The per-part check, beside the 196.86 mm room's width rounded to 196.9."""
    spec = AssemblySpec(volume=BuildVolume(210.06, 200.0, 195.0), clearance_mm=0.2)
    report = evaluate_assembly(_m(part_bboxes=[[100.0, 100.0, 50.0], [196.86, 250.0, 10.0]]), spec)

    assert (
        "part 2 is 196.8 x 250 x 10 mm and does not fit the 196.8 x 186.8 x" in report.failures[0]
    )


def test_a_part_wider_than_a_room_of_a_millionth_can_count_is_refused_without_raising():
    """1e303 over a 0.000001 mm room overflowed to infinity before it was counted."""
    spec = AssemblySpec(volume=BuildVolume(13.200001, 200.0, 195.0), clearance_mm=0.2)

    assert evaluate_lone_part((1e303, 10.0, 10.0), spec).failures


def test_a_part_reaching_past_what_the_slicer_fills_is_cut():
    """It fits the room of a 2000 mm bed, so the room's sentence would call it one
    that fits; the slicer still cannot fill it."""
    huge = AssemblySpec(volume=BuildVolume(2000.0, 2000.0, 195.0), clearance_mm=0.2)

    report = evaluate_assembly(_m(part_bboxes=[[100.0, 100.0, 50.0], [1600.0, 1400.0, 30.0]]), huge)

    (failure,) = report.failures
    assert failure.startswith("part 2 is 1600 x 1400 x 30 mm and its corners lie 1063 mm")
    assert "more than 1052 mm from its middle" in failure
    assert "cut it into 2 along its width" in failure


def test_a_lone_part_reaching_past_what_the_slicer_fills_is_told_so():
    """It fits the room, so the room's sentence would say it does not fit a room
    its own sides fit."""
    huge = AssemblySpec(volume=BuildVolume(2000.0, 2000.0, 195.0), clearance_mm=0.2)

    (failure,) = evaluate_lone_part((1600.0, 1400.0, 30.0), huge).failures

    assert "1600 x 1400 x 30 mm, and its corners lie 1063 mm from its middle" in failure
    assert "does not fit the" not in failure


def test_a_part_whose_room_cuts_leave_pieces_within_reach_is_cut_no_further():
    """Its pieces are about 1000 x 1500 mm, well within the slicer's reach."""
    huge = AssemblySpec(volume=BuildVolume(2000.0, 2000.0, 195.0), clearance_mm=0.2)

    report = evaluate_assembly(_m(part_bboxes=[[100.0, 100.0, 50.0], [2000.0, 3000.0, 30.0]]), huge)

    (failure,) = report.failures
    assert "cut it into 2 along its width and 2 along its depth" in failure


def test_a_part_whose_joints_carry_its_pieces_past_the_reach_is_cut_once_more():
    """Halved each way, a 2970 mm square's pieces lie within the reach by their
    cuts alone, and past it once the joint each carries is counted."""
    huge = AssemblySpec(volume=BuildVolume(2000.0, 2000.0, 195.0), clearance_mm=0.2)

    report = evaluate_assembly(_m(part_bboxes=[[100.0, 100.0, 50.0], [2970.0, 2970.0, 30.0]]), huge)

    (failure,) = report.failures
    assert "cut it into 2 along its width and 3 along its depth" in failure


def test_a_long_narrow_part_is_cut_as_the_room_needs():
    """Each half of a 3100 mm rail lies well within the slicer's reach."""
    huge = AssemblySpec(volume=BuildVolume(2000.0, 2000.0, 195.0), clearance_mm=0.2)

    report = evaluate_assembly(_m(part_bboxes=[[100.0, 100.0, 50.0], [3100.0, 10.0, 10.0]]), huge)

    (failure,) = report.failures
    assert "cut it into 2 along its width," in failure


# --- how the order search ended --------------------------------------------


def test_a_measurement_stopped_at_the_pairs_by_an_earlier_worker_says_how_the_order_ended():
    # What a worker sent before it wrote the order's own line: the pairs ran out
    # of budget, no order, nothing trapped, and no word on the order. Read as it
    # came, the report said "no result and no reason was given".
    stopped = AssemblyMeasurements.from_payload(
        {
            "part_bboxes": [[10.0, 10.0, 10.0]] * 3,
            "overlaps": [],
            "gaps": [[0, 1, 0.2]],
            "order": None,
            "trapped": [],
            "unchecked": [
                "overlap and gap between every pair: the measurement ran out of budget "
                "after 1 of 3 pairs"
            ],
        }
    )
    report = evaluate_assembly(stopped, SPEC)
    about_the_order = [line for line in report.unchecked if line.startswith("assembly order:")]
    assert about_the_order == ["assembly order: not looked for, as not every pair was measured"]
    assert report.search == {"ending": "out_of_budget"}


@pytest.mark.parametrize(
    ("measured", "ending"),
    [
        ({}, {"ending": "ruled"}),
        ({"order": None, "trapped": [1]}, {"ending": "ruled"}),
        (
            {
                "order": None,
                "unchecked": ["assembly order: the search ran out of budget before it could rule"],
            },
            {"ending": "out_of_budget"},
        ),
        (
            {"order": None, "unchecked": ["assembly order: a part has no measurable size"]},
            {"ending": "error", "kind": "no_size"},
        ),
        (
            {
                "order": None,
                "unchecked": [
                    "assembly order: bridge and key A touch where the check cannot follow "
                    "their surfaces exactly, so it could not prove they come apart; a small "
                    "gap between them lets it rule"
                ],
            },
            {"ending": "error", "kind": "contact"},
        ),
        (
            {"order": None, "unchecked": ["assembly order: something no release says"]},
            {"ending": "error", "kind": "other"},
        ),
        ({"order": None}, {"ending": "error", "kind": "no_result"}),
        ({"order": [0, 0]}, {"ending": "error", "kind": "unreadable"}),
    ],
)
def test_every_ending_of_the_order_search_is_one_of_a_closed_set(measured, ending):
    report = evaluate_assembly(_m(**measured), SPEC)
    assert report.search == ending
    assert report.search["ending"] in ORDER_ENDINGS
    assert report.search.get("kind", "no_size") in ORDER_ERROR_KINDS
    # and an ending that is no ruling is always said in a line of the order's own
    said = any(line.startswith("assembly order:") for line in report.unchecked)
    assert said == (ending["ending"] != "ruled")


def test_the_figures_a_search_spent_are_handed_on_with_its_ending():
    figures = {
        "ending": "out_of_budget",
        "spent": {"probes": 20000, "seconds": 3.5},
        "allowed": {"probes": 20000, "seconds": 10.0},
    }
    why = "assembly order: the search ran out of budget before it could rule"
    measured = AssemblyMeasurements.from_payload(
        {**dataclasses.asdict(_m(order=None, unchecked=[why])), "search": figures}
    )
    assert evaluate_assembly(measured, SPEC).search == figures


@pytest.mark.parametrize(
    "sent",
    [
        "ruled",
        {"ending": "gave up"},
        {"ending": "error", "kind": "tired"},
        {"ending": "out_of_budget", "spent": {"probes": True}, "allowed": {}},
        {"ending": "ruled"},  # beside no order and nothing trapped: not what the tables say
    ],
)
def test_an_ending_a_payload_claims_is_believed_only_where_the_tables_agree(sent):
    measured = AssemblyMeasurements.from_payload(
        {**dataclasses.asdict(_m(order=None)), "search": sent}
    )
    report = evaluate_assembly(measured, SPEC)
    assert report.search == {"ending": "error", "kind": "no_result"}
    assert not report.ok


def test_an_order_nobody_is_held_to_has_no_ending_to_report():
    report = evaluate_assembly(_m(order=None), SPEC, checks=PARTS_CHECKS)
    assert report.search is None


# --- a clearance of a pair's own ---------------------------------------------

_THREE = dict(part_bboxes=[[50.0, 50.0, 50.0]] * 3, order=[0, 1, 2])


def test_a_pair_declared_with_its_own_clearance_is_ruled_against_that_figure():
    # The step's 0.2 mm joins parts within 1 mm; the pair's own 0.5 mm, within 2.
    m = _m(**_THREE, gaps=[[0, 1, 1.5], [1, 2, 1.5], [0, 2, 60.0]])
    stepwide = evaluate_assembly(m, SPEC, names=["a", "b", "c"])
    assert stepwide.joints == [[], [], []]
    paired = evaluate_assembly(m, SPEC, names=["a", "b", "c"], clearances=[[0, 1, 0.5]])
    # The pair declared is joined, and every other pair is still held to the step's.
    assert paired.joints == [[1], [0], []]
    assert paired.unchecked == []
    (loose,) = [f for f in paired.failures if "mates with nothing" in f]
    assert loose.startswith("c comes no closer than")


def test_a_pair_s_own_clearance_can_be_tighter_than_the_step_s():
    wide = AssemblySpec(volume=SPEC.volume, clearance_mm=2.0)
    m = _m(gaps=[[0, 1, 3.0]])
    assert evaluate_assembly(m, wide).ok
    assert not evaluate_assembly(m, wide, clearances=[[1, 0, 0.2]]).ok


@pytest.mark.parametrize(
    ("clearances", "said"),
    [
        ("0-1", "rather than a list"),
        ([[0, 1]], "unreadable entry"),
        ([[0, 1, -0.5]], "not a clearance"),
        ([[0, 1, math.nan]], "not a clearance"),
        ([[0, 1, True]], "unreadable entry"),
        ([[0, 5, 0.5]], "names a part that does not exist"),
        ([[1, 1, 0.5]], "names one part twice"),
        ([[0, 1, 0.5], [1, 0, 0.3]], "is given twice"),
    ],
)
def test_a_clearance_that_cannot_be_read_is_said_and_never_passed_over(clearances, said):
    report = evaluate_assembly(_m(), SPEC, clearances=clearances)
    assert any(said in line and line.startswith("gap between") for line in report.unchecked)
    assert not report.ok
    # and it bears on mating alone: a build not held to mating is not refused over it
    assert evaluate_assembly(_m(), SPEC, checks=PARTS_CHECKS, clearances=clearances).ok


def test_the_mating_graph_takes_a_tolerance_of_a_pair_s_own():
    gaps = [[0, 1, 1.5], [1, 2, 1.5]]
    neighbours, problems = mating_graph(gaps, 3, 1.0, pair_tolerances={frozenset((1, 2)): 2.0})
    assert neighbours == {0: set(), 1: {2}, 2: {1}}
    assert problems == []


# --- the pose each step is built at ------------------------------------------

_ASIDE = [1.0, 0.0, 0.0, 30.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]


def test_a_request_carries_the_pose_each_part_goes_on_at():
    request = read_check_request({"order": [0, 1, 2], "poses": [[], [], [[1, *_ASIDE]]]})
    assert request.poses == [[], [], [[1, *_ASIDE]]]
    assert read_check_request({"order": [0, 1], "poses": []}).poses is None
    assert read_check_request({"order": [0, 1]}).poses is None


@pytest.mark.parametrize(
    ("poses", "said"),
    [
        ("aside", "rather than a list with a slot for each part"),
        ([[], []], "poses are given for 2 parts where there are 3"),
        ([[], [], [[1, 1.0]]], "slot 2"),
        ([[], [], [[7, *_ASIDE]]], "slot 2"),
        ([[], [], [[1.0, *_ASIDE]]], "slot 2"),
        ([[], [], [[1, *_ASIDE], [1, *_ASIDE]]], "places part 1 twice"),
        ([[], [], [[1, 2.0, *_ASIDE[1:]]]], "does more than turn and move"),
        ([[], [], [[1, -1.0, *_ASIDE[1:]]]], "does more than turn and move"),
        ([[], [], [[1, *_ASIDE[:3], math.inf, *_ASIDE[4:]]]], "slot 2"),
        # Finite, and past what their products can be summed at.
        ([[], [], [[1, *[1.3e154] * 12]]], "does more than turn and move"),
        ([[], [], [[1, *[-1.7e308] * 12]]], "does more than turn and move"),
        # A move no build is the size of: the kernel answers such a pose with
        # an error or with a wrong ruling, so it is refused before the run.
        (
            [[], [[2, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1e200]], []],
            "slot 1 moves part 2 farther than 1000000 mm",
        ),
        (
            [[], [], [[1, *_ASIDE[:3], -1000000.5, *_ASIDE[4:]]]],
            "slot 2 moves part 1 farther than 1000000 mm",
        ),
        # The part going on is ruled where it was built: moved aside for its
        # own step, a part that cannot go on would read as one that can.
        ([[], [], [[1, *_ASIDE], [2, *_ASIDE]]], "slot 2 places part 2, the part that goes on"),
    ],
)
def test_poses_that_cannot_be_used_are_refused_saying_which(poses, said):
    with pytest.raises(ValueError, match=said):
        read_check_request({"order": [0, 1, 2], "poses": poses})


def _every_part_moved(count, slots):
    """Poses for ``count`` parts whose first ``slots`` slots each move every other part."""
    return [
        [[part, *_ASIDE] for part in range(count) if part != slot] if slot < slots else []
        for slot in range(count)
    ]


def test_poses_may_move_ten_thousand_parts_between_them_and_no_more():
    # 101 others moved in each of 99 slots is 9,999 entries, and one more is the most.
    order = list(range(102))
    most = _every_part_moved(102, 99)
    most[99] = [[0, *_ASIDE]]
    assert sum(len(slot) for slot in most) == POSED_ENTRIES_MOST
    assert read_check_request({"order": order, "poses": most}).poses == most
    most[99].append([1, *_ASIDE])
    with pytest.raises(ValueError, match="move more than 10000 parts between them"):
        read_check_request({"order": order, "poses": most})


@pytest.mark.parametrize("kind", ["of no such kind", None, 7])
def test_an_error_ending_of_no_known_kind_is_read_as_no_record(kind):
    # A kind is what a reader branches on: one nobody defined is no ending.
    payload = {**dataclasses.asdict(_m()), "search": {"ending": "error", "kind": kind}}
    assert AssemblyMeasurements.from_payload(payload).search is None
    known = {**dataclasses.asdict(_m()), "search": {"ending": "error", "kind": "contact"}}
    assert AssemblyMeasurements.from_payload(known).search == {"ending": "error", "kind": "contact"}


def test_a_pair_s_own_tolerance_is_held_to_the_bound_every_tolerance_is():
    # Past the bound a gap may be the distance between two boxes, which read
    # against a wider tolerance would join parts that are not.
    gaps = [[0, 1, MATING_TOLERANCE_MOST_MM + 1.0]]
    wide = {frozenset((0, 1)): MATING_TOLERANCE_MOST_MM + 5.0}
    neighbours, problems = mating_graph(gaps, 2, 1.0, pair_tolerances=wide)
    assert problems == []
    assert neighbours == {0: set(), 1: set()}
    near = [[0, 1, MATING_TOLERANCE_MOST_MM]]
    assert mating_graph(near, 2, 1.0, pair_tolerances=wide)[0] == {0: {1}, 1: {0}}


def test_a_pose_may_move_a_part_as_far_as_the_bound_and_no_farther():
    at_most = [1, *_ASIDE[:3], POSE_MOVE_MOST_MM, *_ASIDE[4:7], -POSE_MOVE_MOST_MM, *_ASIDE[8:]]
    request = read_check_request({"order": [0, 1, 2], "poses": [[], [], [at_most]]})
    assert request.poses[2] == [at_most]


def _about_z(degrees, stored):
    """A turn about z by ``degrees``, each number as ``stored`` keeps it, and no move."""
    c, s = stored(math.cos(math.radians(degrees))), stored(math.sin(math.radians(degrees)))
    return [c, -s, 0.0, 0.0, s, c, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]


@pytest.mark.parametrize(
    "stored",
    [lambda value: float(np.float32(value)), lambda value: round(value, 7)],
    ids=["float32", "seven decimals"],
)
def test_a_turn_kept_at_the_precision_files_keep_is_a_turn_and_is_made_exact(stored):
    # A matrix read back from a file is a turn to seven figures, not to sixteen.
    for degrees in range(7, 360, 7):
        turn = _about_z(degrees, stored)
        (_, _, slot) = declared_poses([[], [], [[1, *turn]]], 3)
        ((part, numbers),) = slot
        rows = [numbers[at : at + 3] for at in (0, 4, 8)]
        for i, row in enumerate(rows):
            for j, other in enumerate(rows):
                dot = sum(a * b for a, b in zip(row, other, strict=True))
                assert abs(dot - (i == j)) < 1e-12, (degrees, i, j)
        assert numbers == pytest.approx(turn, abs=1e-6)


@pytest.mark.parametrize(
    "turn",
    [
        [1.00001, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        [1.0, 0.00001, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0],
    ],
    ids=["a scale", "a shear", "a mirror"],
)
def test_what_is_a_hundredth_of_a_thousandth_from_a_turn_is_still_refused(turn):
    with pytest.raises(ValueError, match="does more than turn and move"):
        declared_poses([[], [], [[1, *turn]]], 3)


def test_poses_are_given_for_no_order():
    with pytest.raises(ValueError, match="poses are given for no order"):
        read_check_request({"poses": [[], []]})


def test_a_part_blocked_at_its_declared_pose_is_said_at_that_pose():
    record = {**_BLOCKED_AT_KEY, "posed": True}
    # Where the parts stand as built says nothing of a pose they were moved to,
    # so an overlap measured as built is not what the part is said to be held by.
    report = _declared(record, overlaps=[[0, 1, 40.0]])
    (why,) = [f for f in report.failures if "declared assembly order" in f]
    assert why == (
        "the declared assembly order fails at key A, at the pose declared for it: along its "
        "declared heading (0.5, 0, 0.866) it passes through bridge, which the order places "
        "before it"
    )
    assert AssemblyMeasurements.from_payload({"declared": record}).declared == record
    assert (
        "posed"
        not in AssemblyMeasurements.from_payload({"declared": {**record, "posed": "yes"}}).declared
    )


def test_a_confirmed_order_s_record_keeps_that_it_was_ruled_at_its_poses():
    record = {"binds": True, "outcome": "confirmed", "posed": True}
    assert AssemblyMeasurements.from_payload({"declared": record}).declared == record
    for other in ({"posed": 1}, {}):
        read = AssemblyMeasurements.from_payload({"declared": {**record, **other, "posed": 1}})
        assert "posed" not in read.declared


# --- where each part stands ---------------------------------------------------


def test_the_placed_boxes_are_read_from_a_payload_and_judged_by_nothing():
    boxes = [[0.0, 0.0, 0.0, 10.0, 10.0, 10.0], [10.2, 0.0, 0.0, 20.2, 10.0, 10.0]]
    m = AssemblyMeasurements.from_payload({**dataclasses.asdict(_m()), "placed_boxes": boxes})
    assert m.placed_boxes == boxes
    assert evaluate_assembly(m, SPEC).ok
    odd = AssemblyMeasurements.from_payload({**dataclasses.asdict(_m()), "placed_boxes": "none"})
    assert odd.placed_boxes == []
    assert evaluate_assembly(odd, SPEC).ok


_BOX = [0.0, 0.0, 0.0, 10.0, 10.0, 10.0]


@pytest.mark.parametrize(
    "boxes",
    [
        [_BOX],
        [_BOX, _BOX, _BOX],
        [_BOX, [0.0, 0.0, 0.0]],
        [_BOX, [*_BOX[:5], math.nan]],
        [_BOX, [*_BOX[:5], "10"]],
        [_BOX, [*_BOX[:5], True]],
        [_BOX, {"min": [0, 0, 0]}],
        [_BOX, [[0.0] * 6]],
    ],
    ids=["too few", "too many", "three numbers", "nan", "text", "a flag", "an object", "nested"],
)
def test_placed_boxes_that_are_not_a_box_per_part_are_read_as_none(boxes):
    # Nothing judges them, so nothing else would stop a table of another shape
    # reaching whoever draws from it.
    m = AssemblyMeasurements.from_payload({**dataclasses.asdict(_m()), "placed_boxes": boxes})
    assert m.placed_boxes == []


def test_a_part_with_no_placed_box_keeps_its_empty_slot():
    boxes = [_BOX, []]
    m = AssemblyMeasurements.from_payload({**dataclasses.asdict(_m()), "placed_boxes": boxes})
    assert m.placed_boxes == boxes


def test_a_request_s_poses_come_after_the_fields_a_caller_may_pass_by_place():
    # CheckRequest is public and takes its fields by place: one put among them
    # would hand a caller's time budget to it.
    request = CheckRequest([0, 1], None, True, 4.0, 7)
    assert (request.time_budget, request.probe_budget, request.poses) == (4.0, 7, None)
