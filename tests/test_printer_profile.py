"""The printer the user actually has, and what the slicer is told about it.

A slicer profile is only worth configuring if something reads it, so what is
pinned here is the path from a saved measurement to a command-line flag: the
default when nobody has said, the saved value when they have, and the refusal
when the value could not be acted on.

Whether a model fits that printer is :mod:`tests.test_print_fit`.
"""

from __future__ import annotations

import json
import math

import pytest

from cadless import printer_profile, slicing, user_settings


class TestTheProfileFollowsTheSavedPrinter:
    def test_nothing_saved_slices_exactly_as_it_does_today(self):
        # The upgrade path. An install that has never opened Settings must not
        # start producing different G-code because this landed.
        assert printer_profile.profile_from_settings({}) == printer_profile.DEFAULT_PROFILE
        assert printer_profile.profile_from_settings(None) == printer_profile.DEFAULT_PROFILE

    def test_a_saved_bed_reaches_the_bed_shape(self):
        profile = printer_profile.profile_from_settings(
            {"printer_bed_width": 300, "printer_bed_depth": 250}
        )
        assert profile["bed-shape"] == "0x0,300x0,300x250,0x250"

    def test_a_saved_height_reaches_the_ceiling(self):
        profile = printer_profile.profile_from_settings({"printer_max_height": 400})
        assert profile["max-print-height"] == "400"

    def test_a_saved_nozzle_and_filament_reach_their_flags(self):
        profile = printer_profile.profile_from_settings(
            {"printer_nozzle_diameter": 0.6, "printer_filament_diameter": 2.85}
        )
        assert profile["nozzle-diameter"] == "0.6"
        assert profile["filament-diameter"] == "2.85"

    @pytest.mark.parametrize(
        ("nozzle", "first", "layer"),
        [(0.2, "0.2", "0.2"), (0.25, "0.25", "0.2"), (0.1, "0.1", "0.1")],
    )
    def test_a_nozzle_finer_than_a_layer_is_given_layers_it_can_lay(self, nozzle, first, layer):
        """PrusaSlicer refused every job past either: at 0.2 mm, "First layer
        height can't be greater than nozzle diameter"; at 0.1 mm, "Layer height
        can't be greater than nozzle diameter" too. It exited 0 doing it."""
        profile = printer_profile.profile_from_settings({"printer_nozzle_diameter": nozzle})
        assert (profile["first-layer-height"], profile["layer-height"]) == (first, layer)

    @pytest.mark.parametrize("nozzle", [0.3, 2.0])
    def test_a_nozzle_at_least_as_wide_as_the_first_layer_keeps_the_layers_it_had(self, nozzle):
        profile = printer_profile.profile_from_settings({"printer_nozzle_diameter": nozzle})
        assert (profile["first-layer-height"], profile["layer-height"]) == ("0.3", "0.2")

    def test_the_volume_carries_the_layers_the_slicer_is_given(self):
        volume = printer_profile.build_volume({"printer_nozzle_diameter": 0.25})
        assert (volume.first_layer, volume.layer) == (0.25, 0.2)

    @pytest.mark.parametrize("saved", [1200.5, 2000.0])
    def test_a_height_saved_past_what_the_slicer_takes_reads_as_the_most_it_takes(self, saved):
        """Settings took up to 2000 mm, and PrusaSlicer refuses every job past
        1200 ("Value out of range: max_print_height"), whatever the model. Such a
        printer is still that tall, so it is not read as the 195 mm default."""
        assert printer_profile.build_volume({"printer_max_height": saved}).height == 1200.0
        profile = printer_profile.profile_from_settings({"printer_max_height": saved})
        assert profile["max-print-height"] == "1200"

    @pytest.mark.parametrize(("nozzle", "width"), [(0.1, "0.2"), (0.25, "0.5"), (0.4, "0.6")])
    def test_the_first_layer_is_laid_twice_as_wide_as_it_is_thick(self, nozzle, width):
        """A fixed 0.6 mm bead laid a 0.1 mm nozzle's first layer six times as wide
        as the nozzle; the slicer's own default is twice the first layer."""
        profile = printer_profile.profile_from_settings({"printer_nozzle_diameter": nozzle})
        assert profile["first-layer-extrusion-width"] == width

    def test_a_height_no_release_accepted_still_falls_back(self):
        assert printer_profile.build_volume({"printer_max_height": 2000.5}).height == 195.0

    def test_a_density_reaches_the_argv_so_grams_are_not_zero(self):
        """The reason the confirmation has always read 0.00 g.

        Measured against the real binary: with no density PrusaSlicer reports
        `filament used [g] = 0.00`; with `--filament-density 1.24` the same
        washer is 2.07 g. It cannot convert a length into a weight without one.
        """
        assert printer_profile.DEFAULT_PROFILE["filament-density"] == "1.24"
        profile = printer_profile.profile_from_settings({"printer_filament_density": 1.27})
        assert profile["filament-density"] == "1.27"

    def test_the_cartridge_capacity_is_saved_but_never_reaches_the_slicer(self):
        # It exists so "needs 12 g" and "98% left" can be said in one unit. The
        # slicer has no use for it, and an unknown flag is a command that fails.
        profile = printer_profile.profile_from_settings({"printer_cartridge_grams": 700})
        assert profile == printer_profile.DEFAULT_PROFILE
        assert printer_profile.cartridge_grams({"printer_cartridge_grams": 700}) == 700.0

    def test_no_capacity_is_the_ordinary_answer(self):
        # And the honest one: guessing turns a helpful number into a confident
        # claim about whether a ten-hour print survives.
        assert printer_profile.cartridge_grams({}) is None
        assert printer_profile.cartridge_grams(None) is None
        assert printer_profile.cartridge_grams({"printer_cartridge_grams": "heavy"}) is None

    def test_the_first_layer_moves_with_the_temperature_it_follows(self):
        # The default profile runs the first layer hotter than the rest; saving
        # a hotter filament must keep that relationship rather than leaving the
        # first layer at the old constant.
        profile = printer_profile.profile_from_settings({"printer_nozzle_temperature": 240})
        assert profile["temperature"] == "240"
        assert int(profile["first-layer-temperature"]) > 240

    def test_a_saved_bed_temperature_reaches_both_flags(self):
        profile = printer_profile.profile_from_settings({"printer_bed_temperature": 100})
        assert profile["bed-temperature"] == "100"
        assert profile["first-layer-bed-temperature"] == "100"

    def test_every_default_key_survives_a_partial_profile(self):
        # A saved bed must not drop the temperatures. The argv's shape is what
        # keeps the output independent of which slicer build is installed.
        profile = printer_profile.profile_from_settings({"printer_bed_width": 300})
        assert set(profile) == set(printer_profile.DEFAULT_PROFILE)

    @pytest.mark.parametrize(
        "junk",
        ["not a number", "", None, [], True, float("nan"), float("inf"), 0, -5, 1e9],
    )
    def test_a_corrupted_value_falls_back_rather_than_breaking_the_argv(self, junk):
        # Fail closed at the point of use. Whatever is in settings.json -- hand
        # edited, half written, written by an older build -- the command that
        # reaches a printer stays a usable one. The range is part of that: a
        # hand-edited 1e9 is finite and positive and still not a bed.
        profile = printer_profile.profile_from_settings({"printer_bed_width": junk})
        assert profile["bed-shape"] == printer_profile.DEFAULT_PROFILE["bed-shape"]

    def test_an_out_of_range_nozzle_never_reaches_the_argv(self):
        # The measured shape of this: 1e-9 is finite and positive, and `_fmt`
        # renders it as "1e-09" -- scientific notation on a slicer's command
        # line, from a file the save path never approved.
        profile = printer_profile.profile_from_settings({"printer_nozzle_diameter": 1e-9})
        assert profile["nozzle-diameter"] == printer_profile.DEFAULT_PROFILE["nozzle-diameter"]
        assert "e-" not in profile["nozzle-diameter"]

    def test_a_cold_nozzle_is_not_a_temperature(self):
        # Zero is a real answer for a bed -- there are printers without a heated
        # one -- and nothing at all for a nozzle: it cannot extrude, and the
        # first layer would come out 5 degrees above nothing.
        profile = printer_profile.profile_from_settings({"printer_nozzle_temperature": 0})
        assert profile["temperature"] == printer_profile.DEFAULT_PROFILE["temperature"]

    def test_a_bed_at_zero_is_kept_because_that_is_a_real_printer(self):
        profile = printer_profile.profile_from_settings({"printer_bed_temperature": 0})
        assert profile["bed-temperature"] == "0"
        assert profile["first-layer-bed-temperature"] == "0"

    def test_the_first_layer_stays_inside_the_range_the_value_is_held_to(self):
        # Adding the bonus unconditionally put the first layer above the ceiling
        # the same guard calls unusable -- the rule contradicting itself one
        # line after enforcing it.
        ceiling = printer_profile.PRINTER_PROFILE_LIMITS["printer_nozzle_temperature"][1]
        profile = printer_profile.profile_from_settings({"printer_nozzle_temperature": ceiling})
        assert float(profile["first-layer-temperature"]) <= ceiling

    def test_the_bonus_matches_what_the_default_profile_actually_does(self):
        # The constant's reason for existing is that the defaults already run the
        # first layer hotter. Pinned rather than described, so changing one and
        # not the other goes red instead of quietly making a comment wrong.
        default = printer_profile.DEFAULT_PROFILE
        gap = float(default["first-layer-temperature"]) - float(default["temperature"])
        assert gap == printer_profile.FIRST_LAYER_BONUS_C


class TestWhatAnAssemblyTurnIsToldAboutThePrinter:
    """The two numbers a turn asking for parts has to carry, read as one.

    They travel together because either alone is misleading: a part sized to a
    bed it will not be printed on is as wrong as a joint cut to a clearance the
    printer does not hold.
    """

    def test_nothing_saved_gives_the_defaults(self):
        spec = printer_profile.assembly_spec({})
        assert spec.volume == printer_profile.build_volume({})
        assert spec.clearance_mm == printer_profile.DEFAULT_JOINT_CLEARANCE

    def test_a_saved_clearance_is_what_the_model_is_told(self):
        spec = printer_profile.assembly_spec({"printer_joint_clearance": 0.35})
        assert spec.clearance_mm == 0.35

    def test_a_saved_zero_clearance_survives_as_an_instruction(self):
        """Zero is an answer -- an exact fit, for somebody who would rather sand
        than shim -- and not an absence. Written with ``or``, `_or_default` would
        turn it into the default gap and the parts would come out loose, with
        nothing anywhere saying the saved value had been ignored."""
        spec = printer_profile.assembly_spec({"printer_joint_clearance": 0})
        assert spec.clearance_mm == 0.0

    @pytest.mark.parametrize("saved", ["wide", 99.0, -1, float("nan"), True, None])
    def test_a_clearance_that_cannot_be_acted_on_falls_back(self, saved):
        """The same fail-closed read the bed dimensions get, and for the same
        reason: `settings.json` can be hand-edited or left by an older build, and
        a gap of `nan` is not a gap. ``True`` is in the list because `bool` is an
        `int` and would otherwise be a 1 mm joint."""
        spec = printer_profile.assembly_spec({"printer_joint_clearance": saved})
        assert spec.clearance_mm == printer_profile.DEFAULT_JOINT_CLEARANCE


class TestSavingTheProfile:
    @pytest.fixture(autouse=True)
    def _isolated(self, tmp_path, monkeypatch):
        monkeypatch.setattr(user_settings.settings, "data_dir", tmp_path)
        monkeypatch.setattr(user_settings.settings, "require_identity", False)

    def test_a_sane_profile_is_saved_and_read_back(self):
        user_settings.save({"printer_bed_width": 300.0, "printer_nozzle_diameter": 0.6})
        saved = user_settings.load()
        assert saved["printer_bed_width"] == 300.0
        assert saved["printer_nozzle_diameter"] == 0.6

    @pytest.mark.parametrize(
        "patch",
        [
            {"printer_bed_width": 0},
            {"printer_bed_depth": -1},
            {"printer_max_height": 100_000},
            {"printer_nozzle_diameter": 0.0},
            {"printer_nozzle_diameter": 50},
            {"printer_filament_diameter": 0.01},
            {"printer_nozzle_temperature": 1000},
            {"printer_nozzle_temperature": 0},
            {"printer_nozzle_temperature": 20},
            {"printer_bed_temperature": -5},
            {"printer_bed_width": "wide"},
            {"printer_bed_width": float("nan")},
        ],
    )
    def test_an_unusable_value_is_refused_at_save_time(self, patch):
        # Refused where it is entered, not discovered at slice time after the
        # reader has waited for a slicer to run.
        with pytest.raises(ValueError):
            user_settings.save(patch)

    def test_a_height_past_what_the_slicer_takes_is_refused_at_save_time(self):
        user_settings.save({"printer_max_height": 1200.0})
        with pytest.raises(ValueError, match=r"to 1200\.0$"):
            user_settings.save({"printer_max_height": 1200.5})
        assert user_settings.load()["printer_max_height"] == 1200.0

    def test_a_height_saved_past_the_ceiling_is_shown_as_it_is_read(self):
        """Settings sends every box back when it saves. Shown as the file holds it,
        an earlier release's 1500 had every later save refused, a nozzle included."""
        user_settings._settings_path().write_text(json.dumps({"printer_max_height": 1500.0}))

        shown = user_settings.status()["printer_max_height"]
        user_settings.save({"printer_max_height": shown, "printer_nozzle_diameter": 0.25})

        assert shown == 1200.0
        assert user_settings.load()["printer_nozzle_diameter"] == 0.25

    def test_a_height_too_large_for_a_float_falls_back_rather_than_raising(self):
        """Raised, it failed every print and the Settings panel that corrects it."""
        user_settings._settings_path().write_text('{"printer_max_height": 1' + "0" * 400 + "}")

        user_settings.status()

        assert printer_profile.build_volume(user_settings.load()).height == 195.0

    def test_a_number_too_large_for_a_float_is_refused_as_too_large(self):
        with pytest.raises(ValueError, match="printer_max_height is too large a number"):
            user_settings.save({"printer_max_height": 10**400})

    def test_a_refused_patch_writes_nothing(self):
        user_settings.save({"printer_bed_width": 300.0})
        with pytest.raises(ValueError):
            user_settings.save({"printer_bed_width": 0})
        assert user_settings.load()["printer_bed_width"] == 300.0

    def test_no_profile_value_is_exported_to_the_environment(self, monkeypatch):
        # The reason these sit beside `printer_address` rather than among the
        # plain fields: `cadless/worker.py` hands its environment to generated
        # code, so anything exported there is readable by it.
        #
        # Compared whole rather than by name. Looking only for new keys spelled
        # "PRINTER" would pass a field wired to CADLESS_BED_WIDTH, and would pass
        # one that overwrote a variable that already existed.
        import os

        before = dict(os.environ)
        user_settings.save(
            {
                "printer_bed_width": 300.0,
                "printer_bed_temperature": 100.0,
                "printer_nozzle_temperature": 240.0,
            }
        )
        assert dict(os.environ) == before

    def test_a_numeric_string_is_stored_as_a_number(self):
        # A Python caller can pass "300". Stored as text it goes onto the wire
        # against a typed field, renders as an empty box, and is used by the
        # slicer anyway -- the panel saying nothing is set while the printer is
        # cut for 300 mm.
        user_settings.save({"printer_bed_width": "300"})
        stored = user_settings.load()["printer_bed_width"]
        assert stored == 300.0
        assert isinstance(stored, float)

    def test_the_profile_can_be_cleared(self):
        user_settings.save({"printer_bed_width": 300.0})
        user_settings.clear("printer_bed_width")
        assert "printer_bed_width" not in user_settings.load()

    def test_the_status_reports_the_profile(self):
        user_settings.save({"printer_bed_width": 300.0})
        assert user_settings.status()["printer_bed_width"] == 300.0


class TestKnowingWhatAJobWasSlicedUnder:
    """The profile stopped being a constant, so "the mesh is unchanged" stopped
    meaning "this job suits this printer"."""

    def test_the_same_profile_fingerprints_the_same(self):
        first = printer_profile.profile_from_settings({"printer_bed_width": 300})
        second = printer_profile.profile_from_settings({"printer_bed_width": 300})
        assert slicing.profile_fingerprint(first) == slicing.profile_fingerprint(second)

    def test_key_order_does_not_change_the_fingerprint(self):
        # A property of the values, not of dict construction order.
        forward = {"a": "1", "b": "2"}
        backward = {"b": "2", "a": "1"}
        assert slicing.profile_fingerprint(forward) == slicing.profile_fingerprint(backward)

    def test_a_different_bed_fingerprints_differently(self):
        default = printer_profile.profile_from_settings({})
        wider = printer_profile.profile_from_settings({"printer_bed_width": 300})
        assert slicing.profile_fingerprint(default) != slicing.profile_fingerprint(wider)

    def test_a_job_with_no_fingerprint_beside_it_reports_none(self, tmp_path):
        # What an older build left behind. The caller decides what that means;
        # refusing every one of them would make an upgrade re-slice everything.
        job = tmp_path / "print.gcode"
        job.write_text("G28\\n")
        assert slicing.sliced_under(str(job)) == ""


def test_the_skirt_the_fit_leaves_room_for_is_the_one_the_slicer_is_told():
    """The room a model leaves the skirt is worked out from these two. Left to the
    slicer's own defaults, that room would hold only for the build installed."""
    profile = printer_profile.profile_from_settings({"printer_nozzle_diameter": 0.6})

    assert (profile["skirt-distance"], profile["first-layer-extrusion-width"]) == ("6", "0.6")


@pytest.mark.parametrize("field", ["first_layer", "layer"])
@pytest.mark.parametrize("value", [0.0, -0.2, math.nan, math.inf])
def test_a_build_volume_refuses_a_layer_no_print_is_sliced_in(field, value):
    # A layer of nought divided the height by zero, and a negative one counted
    # layers up for ever.
    with pytest.raises(ValueError, match="layer"):
        printer_profile.BuildVolume(220.0, 220.0, 250.0, **{field: value})
