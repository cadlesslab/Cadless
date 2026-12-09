"""Whether a model fits the printer, and what is offered when it does not.

"Too big for the bed" is only worth saying if the bed is the reader's own rather
than a constant somebody chose once, so these run against a build volume built
from saved settings.

The numbers in the refusal cases are the ones measured on the real failure: a
1100 x 600 x 450 mm desk against the 210 x 200 x 195 mm default bed, where
PrusaSlicer exits 0, writes nothing, and says "All objects are outside of the
print volume." on stderr. The scaling cases are the shipped dining table,
1600 x 900 x 750 mm.

The last class here is about the flags a fit decision becomes, which is where
this stops being arithmetic and starts being an argv.
"""

from __future__ import annotations

import math

import pytest

from cadless import print_fit, printer_profile, slicing


class TestWhetherItCouldFitAtAll:
    def default(self):
        return printer_profile.build_volume({})

    def test_the_default_volume_is_the_default_profile_s(self):
        volume = self.default()
        assert (volume.width, volume.depth, volume.height) == (210.0, 200.0, 195.0)

    def test_a_saved_bed_moves_the_volume(self):
        volume = printer_profile.build_volume(
            {"printer_bed_width": 300, "printer_bed_depth": 250, "printer_max_height": 400}
        )
        assert (volume.width, volume.depth, volume.height) == (300.0, 250.0, 400.0)

    def test_a_model_within_the_bed_is_not_refused(self):
        assert print_fit.too_big_for([70.0, 70.3, 12.0], self.default()) == ""

    def test_the_measured_desk_is_refused_with_both_sets_of_numbers(self):
        # The case that produced the useless message. Both sizes belong in the
        # sentence: one of them is the thing the reader can change.
        why = print_fit.too_big_for([1100.0, 600.0, 450.0], self.default())
        assert why
        assert "1100" in why and "600" in why and "450" in why
        assert "210" in why and "200" in why and "195" in why

    def test_a_model_that_would_fit_turned_is_not_refused(self):
        # This check exists to produce a better message than the slicer's, so
        # refusing something that could be printed is the worse error. In the
        # 196.8 x 186.8 the default bed leaves a model, 180 x 190 overruns the
        # 186.8 as given and clears both once turned a quarter turn -- which
        # costs the operator nothing.
        assert print_fit.too_big_for([180.0, 190.0, 10.0], self.default()) == ""

    def test_a_model_that_fits_in_no_orientation_is_refused(self):
        # The other side of the same rule: 250 exceeds the longer bed axis, so
        # turning it does not help and the refusal is correct.
        assert print_fit.too_big_for([250.0, 150.0, 10.0], self.default()) != ""

    def test_a_model_taller_than_the_ceiling_is_refused_whatever_its_footprint(self):
        why = print_fit.too_big_for([10.0, 10.0, 500.0], self.default())
        assert why
        assert "500" in why

    def test_a_bbox_filed_in_metres_is_not_refused_and_that_is_known(self):
        """The case this check cannot see, pinned so it cannot be forgotten.

        A version's size is filed in millimetres, but a copy made of an item in
        metres before items were filed that way, or an item whose catalogue entry
        predates content hashing, still carries the item's own numbers: the demo
        house's first step is 12 x 8 x 0.3, twelve metres, and this returns
        "fits".

        It fails **open**, which is why it is recorded rather than guarded: the
        reader gets the slicer's own message instead of this one.
        """
        assert print_fit.too_big_for([12.0, 8.0, 0.3], self.default()) == ""
        # The same object in millimetres is refused, which is what shows the
        # check works and the units are the whole of the gap.
        assert print_fit.too_big_for([12000.0, 8000.0, 300.0], self.default()) != ""

    def test_the_sentence_does_not_read_out_floating_point_noise(self):
        why = print_fit.too_big_for([1100.0000000000002, 600.0, 450.0], self.default())
        assert "1100 x 600 x 450" in why

    def test_a_model_made_to_the_room_s_size_and_turned_by_its_script_fits(self):
        """Turned, a box made to the size it may take measures a hair over it,
        and was refused as the size it fits."""
        assert (
            print_fit.too_big_for([196.80000000000006, 186.80000000000006, 10.0], self.default())
            == ""
        )

    def test_a_model_just_past_the_room_reads_as_larger_than_it(self):
        why = print_fit.too_big_for([196.84, 100.0, 10.0], self.default())

        model = why.split("This model is ")[1].split(" mm")[0].split(" x ")
        most = why.split("it can take at most ")[1].split(" mm")[0].split(" x ")
        assert float(model[0]) > float(most[0])

    def test_a_side_within_the_allowance_does_not_read_as_over(self):
        """Refused for its height alone, it is no wider or deeper than it may be."""
        why = print_fit.too_big_for([196.80000000000006, 186.80000000000006, 300.0], self.default())

        assert "is 196.8 x 186.8 x 300 mm" in why

    def test_a_height_within_the_allowance_does_not_read_as_over(self):
        """On a printer whose height is a layer's top, refused for its footprint alone."""
        volume = printer_profile.build_volume({"printer_max_height": 100.5})
        why = print_fit.too_big_for([300.0, 100.0, 100.50001], volume)

        assert "is 300 x 100 x 100.5 mm" in why

    def test_a_model_refused_for_its_footprint_alone_says_nothing_of_its_layers(self):
        why = print_fit.too_big_for([300.0, 100.0, 194.90001], self.default())

        assert "is 300 x 100 x 194.9 mm" in why
        assert "last one" not in why

    def test_a_model_refused_for_its_height_alone_names_neither_skirt_nor_layer(self):
        why = print_fit.too_big_for([20.0, 20.0, 300.0], self.default())

        assert why != ""
        assert "skirt" not in why and "last one" not in why

    def test_a_model_taller_than_any_printer_is_refused_without_raising(self):
        assert print_fit.too_big_for([20.0, 20.0, 1e39], self.default()) != ""

    def test_a_model_wider_than_a_float_can_cut_is_refused_without_raising(self):
        """Cut to its places, 1e308 overflowed to infinity and the cut raised."""
        assert print_fit.too_big_for([1e308, 10.0, 10.0], self.default()) != ""
        assert print_fit.too_big_for([10.0, 10.0, 1e308], self.default()) != ""

    def test_a_split_past_a_room_of_a_millionth_is_offered_without_raising(self):
        """1e303 over a 0.000001 mm room overflowed to infinity before it was rounded up."""
        sliver = printer_profile.BuildVolume(13.200001, 200.0, 195.0)

        assert print_fit.split_offer([1e303, 10.0, 10.0], sliver) is None

    def test_a_volume_without_end_takes_any_model(self):
        """A volume without end stands for no printer at all."""
        endless = printer_profile.BuildVolume(math.inf, math.inf, math.inf)

        assert print_fit.too_big_for([900.0, 20.0, 30.0], endless) == ""

    def test_a_volume_without_end_takes_a_model_of_any_height(self):
        endless = printer_profile.BuildVolume(math.inf, math.inf, math.inf)

        assert print_fit.too_big_for([20.0, 20.0, 1e39], endless) == ""

    def test_a_printer_too_short_for_the_first_layer_leaves_no_height(self):
        assert print_fit.tallest(0.2, 0.3, 0.2) == 0

    def test_the_printer_is_named_by_its_own_size(self):
        """Rounded, a 220.06 mm bed read as 220.1 beside the room it leaves."""
        volume = printer_profile.BuildVolume(220.06, 200.0, 195.06)
        why = print_fit.too_big_for([300.0, 20.0, 300.0], volume)

        assert "build volume is 220.06 x 200 x 195.06 mm" in why

    def test_the_room_said_on_a_bed_given_to_hundredths_is_one_a_model_fits(self):
        """Rounded, 206.86 reads as 206.9, and a part made to that is refused."""
        volume = printer_profile.BuildVolume(220.06, 220.06, 195.0)
        why = print_fit.too_big_for([300.0, 100.0, 10.0], volume)
        most = why.split("it can take at most ")[1].split(" mm")[0].split(" x ")

        assert most == ["206.8", "206.8"]
        assert print_fit.too_big_for([206.8, 206.8, 10.0], volume) == ""

    def test_a_build_height_given_to_hundredths_reads_the_same_in_both_sentences(self):
        volume = printer_profile.BuildVolume(210.0, 200.0, 195.05)
        why = print_fit.too_big_for([20.0, 20.0, 195.05], volume)

        assert "This model is 20 x 20 x 195.05 mm" in why
        assert "build volume is 210 x 200 x 195.05 mm" in why
        assert "would end at 195.1 mm, above the 195.05 mm" in why

    def test_a_model_as_tall_as_a_printer_given_to_hundredths_reads_as_tall(self):
        """Refused for its footprint alone; cut to a tenth, it read as 194.9."""
        volume = printer_profile.BuildVolume(210.0, 200.0, 194.96)
        why = print_fit.too_big_for([300.0, 100.0, 194.96], volume)

        assert "This model is 300 x 100 x 194.96 mm" in why

    def test_a_side_within_the_room_does_not_read_as_over_it(self):
        """The room is 206.86 mm wide; rounded, a side of exactly that read as 206.9."""
        volume = printer_profile.BuildVolume(220.06, 200.0, 195.0)
        why = print_fit.too_big_for([206.86, 300.0, 10.0], volume)

        assert "This model is 206.8 x 300 x 10 mm" in why

    def test_a_side_within_the_wider_room_side_does_not_read_as_over_it(self):
        """The room is 186.86 x 186.8; beside a width cut to 186.8, 186.85 read as over it."""
        volume = printer_profile.BuildVolume(200.06, 200.0, 195.0)
        why = print_fit.too_big_for([186.85, 300.0, 10.0], volume)

        assert "This model is 186.85 x 300 x 10 mm" in why
        assert "at most 186.86 x 186.8 mm" in why

    def test_a_last_layer_reads_where_it_ends_beside_a_printer_given_to_millionths(self):
        """The top is a sum of layers; cut as summed, 195.1 read as 195.099999."""
        volume = printer_profile.BuildVolume(210.0, 200.0, 195.000001)
        why = print_fit.too_big_for([20.0, 20.0, 195.000001], volume)

        assert "its last one would end at 195.1 mm" in why

    def test_the_room_is_no_taller_than_a_printer_whose_height_is_a_layer_s_top(self):
        volume = printer_profile.build_volume({"printer_max_height": 180.3})

        assert print_fit.room(volume).height == 180.3

    def test_every_height_settings_accepts_is_replayed(self):
        most = printer_profile.PRINTER_PROFILE_LIMITS["printer_max_height"][1]

        assert print_fit.REPLAYED_MOST_MM > most

    def test_a_limit_cut_to_hundredths_keeps_its_last_digit(self):
        """1.15 x 100 is 114.99999999999999 in binary."""
        assert print_fit._cut(1.15, 2) == 1.15

    def test_the_room_s_height_is_just_under_the_middle_of_the_next_layer(self):
        """A model 195 mm tall gets a layer ending at 195.1; one a hair shorter does not."""
        height = print_fit.room(self.default()).height

        assert 194.9 < height < 195.0
        assert print_fit.too_big_for([20.0, 20.0, height], self.default()) == ""

    def test_the_slicer_is_told_the_room_to_six_places(self):
        argv = slicing.build_command(
            "prusa-slicer", "m.stl", "o.gcode", {}, fit_to=print_fit.scaled_target(self.default())
        )

        assert argv[argv.index("--scale-to-fit") + 1] == "196.8,186.8,194.999"

    def test_a_model_laid_to_the_bed_s_own_size_is_refused_for_its_skirt(self):
        """The slicer printed this one's skirt off the bed and said nothing."""
        why = print_fit.too_big_for([210.0, 200.0, 10.0], self.default())

        assert "skirt" in why and "at most 196.8 x 186.8 mm" in why

    def test_a_model_a_tenth_past_the_room_is_refused(self):
        assert print_fit.too_big_for([196.9, 186.8, 10.0], self.default()) != ""

    def test_the_skirt_s_room_covers_where_the_slicer_was_seen_to_end_it(self):
        """Measured with PrusaSlicer 2.9.2 and this profile: the skirt's bead ends
        6.568 mm past the model on every side, at nozzles 0.4, 0.6 and 1.0."""
        assert print_fit.SKIRT_REACH_MM >= 6.568

    def test_a_model_whose_last_layer_ends_above_the_printer_is_refused_saying_where(self):
        """The slicer refuses an exact 195 mm model on the 195 mm default, in words
        that name no size."""
        why = print_fit.too_big_for([20.0, 20.0, 195.0], self.default())

        assert "its last one would end at 195.1 mm, above the 195 mm" in why

    def test_a_model_whose_last_layer_ends_within_the_printer_is_not_refused(self):
        assert print_fit.too_big_for([20.0, 20.0, 194.99], self.default()) == ""

    def test_a_top_on_a_layer_s_middle_is_decided_as_the_slicer_decides_it(self):
        """Both are exact, both fall on a layer's middle, and the slicer printed one
        and refused the other: it adds each layer's height to the last top, and
        the sum's rounding decides."""
        tall = printer_profile.build_volume({"printer_max_height": 100})
        short = printer_profile.build_volume({"printer_max_height": 10})

        assert print_fit.too_big_for([20.0, 20.0, 100.0], tall) == ""
        assert print_fit.too_big_for([20.0, 20.0, 10.0], short) != ""

    @pytest.mark.parametrize(
        ("height", "top"),
        [
            (0.2, 0.3),
            (0.35, 0.3),
            (0.4, 0.5),
            (0.41, 0.5),
            (1.8, 1.7),
            (9.95, 9.9),
            (10.0, 10.1),
            (10.05, 10.1),
            (50.4, 50.5),
            (99.95, 99.9),
            (100.0, 99.9),
            (194.99, 194.9),
            (195.0, 195.1),
            (198.2, 198.1),
        ],
    )
    def test_the_last_layer_ends_where_the_slicer_was_seen_to_end_it(self, height, top):
        """Each pair measured with PrusaSlicer 2.9.2 on a box of that height. At
        0.4, 1.8, 50.4 and 198.2 the sum in double precision lands on the other
        side of the layer's middle than the single-precision mesh does."""
        assert print_fit.last_layer_top(height, 0.3, 0.2) == pytest.approx(top)

    def test_a_bed_too_small_for_the_skirt_takes_nothing(self):
        tiny = printer_profile.BuildVolume(10.0, 10.0, 195.0)

        assert "at most 0 x 0 mm" in print_fit.too_big_for([1.0, 1.0, 1.0], tiny)

    def test_a_bed_too_small_for_the_skirt_counts_no_split(self):
        tiny = printer_profile.BuildVolume(10.0, 10.0, 195.0)

        assert print_fit.split_offer([20.0, 20.0, 20.0], tiny) is None

    def test_a_bbox_that_is_not_three_numbers_is_not_refused(self):
        # An older version row, or one that never recorded a bbox. Refusing on
        # missing information would block prints that are perfectly printable.
        for bbox in (None, [], [1.0, 2.0], ["a", "b", "c"]):
            assert print_fit.too_big_for(bbox, self.default()) == ""

    def test_text_a_flag_or_a_negative_side_is_not_read_as_a_size(self):
        # Text is no number even where it spells one, a flag is no length, and no
        # measured side is below zero: each was refused with a size nobody measured.
        for bbox in (["300", "300", "300"], [True, 300.0, 300.0], [-300.0, 300.0, 10.0]):
            assert print_fit.too_big_for(bbox, self.default()) == ""


class TestTheLayersFollowTheNozzle:
    """A nozzle finer than a layer is sliced in layers held to its width, so
    where a model's last layer ends, and the height a model can take, move with
    the nozzle."""

    def fine(self):
        return printer_profile.build_volume({"printer_nozzle_diameter": 0.25})

    def test_the_last_layer_ends_on_the_nozzle_s_layers(self):
        """Seen with PrusaSlicer 2.9.2: a 2 mm box at a 0.25 mm nozzle ends at 2.05."""
        volume = self.fine()
        assert print_fit.last_layer_top(2.0, volume.first_layer, volume.layer) == pytest.approx(
            2.05
        )

    def test_the_room_s_height_is_on_the_nozzle_s_layers(self):
        assert print_fit.room(self.fine()).height == pytest.approx(194.949)
        assert print_fit.room(printer_profile.build_volume({})).height == pytest.approx(194.999)

    def test_a_nozzle_finer_than_a_layer_ends_the_last_layer_on_its_own_layers(self):
        """Seen with PrusaSlicer 2.9.2: a 195 mm box at a 0.1 mm nozzle ends at 195,
        where the default layers would end it at 195.1."""
        volume = printer_profile.build_volume({"printer_nozzle_diameter": 0.1})

        assert print_fit.last_layer_top(195.0, volume.first_layer, volume.layer) == pytest.approx(
            195.0
        )
        assert print_fit.too_big_for([20.0, 20.0, 195.0], volume) == ""

    def test_the_room_s_height_steps_by_the_nozzle_s_later_layers(self):
        volume = printer_profile.build_volume(
            {"printer_nozzle_diameter": 0.1, "printer_max_height": 195.07}
        )
        assert print_fit.room(volume).height == pytest.approx(195.049)

    def test_a_model_the_coarse_layers_fit_is_refused_on_the_fine_ones(self):
        why = print_fit.too_big_for([20.0, 20.0, 194.96], self.fine())

        assert "195.05" in why
        assert print_fit.too_big_for([20.0, 20.0, 194.96], printer_profile.build_volume({})) == ""


class TestOfferingToScaleItDown:
    """Turning "it will not fit" into a question.

    The numbers are the shipped dining table's, measured: 1600 x 900 x 750 mm
    against the default 210 x 200 x 195 bed.
    """

    TABLE = [1600.0, 900.0, 750.0]

    def default(self):
        return printer_profile.build_volume({})

    def test_a_model_that_fits_is_not_offered_anything(self):
        # There is no question to ask.
        assert print_fit.scale_offer([70.0, 70.0, 12.0], self.default()) is None

    def test_the_table_is_offered_a_scale_that_fits(self):
        offer = print_fit.scale_offer(self.TABLE, self.default())
        assert offer is not None
        assert 0 < offer.percent < 100
        # And what comes out is inside the bed, with room left for a skirt --
        # axis against axis, in the orientation it will be printed in, because
        # that is the comparison the slicer makes. Sorting the pair first would
        # pass a model laid the wrong way round.
        self._fits_as_it_will_be_laid(offer, print_fit.scaled_target(self.default()))

    @staticmethod
    def _fits_as_it_will_be_laid(offer, target):
        laid = (offer.size[1], offer.size[0]) if offer.turned else offer.size[:2]
        assert laid[0] <= target.width + 0.1, (offer, target)
        assert laid[1] <= target.depth + 0.1, (offer, target)
        assert offer.size[2] <= target.height + 0.1, (offer, target)

    def test_the_size_offered_is_the_size_that_gets_printed(self):
        # The slicer fits each axis against the matching one, so which way round
        # the model lies is part of the arithmetic rather than a detail left to
        # it. An offer that assumes a turn nobody takes is a number somebody is
        # shown and then does not get -- and they never find out, because the
        # confirmation afterwards reports time and grams and never dimensions.
        for bbox, saved in (
            ([1600.0, 900.0, 750.0], {}),
            ([900.0, 1600.0, 750.0], {}),
            ([100.0, 1000.0, 10.0], {"printer_bed_width": 400.0, "printer_bed_depth": 200.0}),
            ([1000.0, 100.0, 10.0], {"printer_bed_width": 200.0, "printer_bed_depth": 400.0}),
        ):
            volume = printer_profile.build_volume(saved)
            target = print_fit.scaled_target(volume)
            offer = print_fit.scale_offer(bbox, volume)
            assert offer is not None, bbox
            self._fits_as_it_will_be_laid(offer, target)

            # And it is not merely inside the bed but the size actually promised:
            # what `--scale-to-fit` will do to that box, turned first if the turn
            # is being asked for.
            width, depth, height = bbox
            if offer.turned:
                width, depth = depth, width
            factor = min(target.width / width, target.depth / depth, target.height / height)
            # Cut down to a tenth, never rounded up past what it will print at.
            assert offer.percent <= factor * 100 < offer.percent + 0.1, (bbox, offer)

    def test_nothing_is_offered_when_the_answer_rounds_away(self):
        # "About 0%", or a model one of whose sides is 0 mm, is not something a
        # person can agree to -- and the button beside it starts a print.
        volume = self.default()
        for bbox in ([1600.0, 900.0, 0.2], [0.001, 0.001, 300.0], [1.0, 1.0, 1e6]):
            assert print_fit.scale_offer(bbox, volume) is None, bbox

    def test_the_target_is_a_size_the_fit_check_passes(self):
        # A model scaled to the exact bed is a model whose skirt does not fit, and
        # one scaled to the exact height can end its last layer above it.
        volume = self.default()
        target = print_fit.scaled_target(volume)
        assert print_fit.too_big_for([target.width, target.depth, target.height], volume) == ""
        assert target.width < volume.width
        assert target.height < volume.height

    def test_the_offer_never_reads_as_the_size_its_refusal_turned_away(self):
        """Rounded, an exact 195 mm model, refused, was offered "about 100%, 195 mm"."""
        offer = print_fit.scale_offer([20.0, 20.0, 195.0], self.default())

        assert offer is not None and offer.percent == 99.9 and offer.size[2] == 194.9

    def test_a_model_laid_to_the_bed_s_size_is_offered_the_room_s(self):
        """186.8 of its 200 mm depth: the room's, where the old margin offered 95%."""
        offer = print_fit.scale_offer([210.0, 200.0, 10.0], self.default())

        assert offer is not None and offer.percent == 93.4

    def test_a_bigger_printer_changes_the_offer(self):
        # The offer is about this printer, not about this model.
        small = print_fit.scale_offer(self.TABLE, self.default())
        big = print_fit.scale_offer(
            self.TABLE,
            printer_profile.build_volume(
                {"printer_bed_width": 900, "printer_bed_depth": 900, "printer_max_height": 900}
            ),
        )
        assert big is not None and small is not None
        assert big.percent > small.percent

    def test_an_unusable_bounding_box_is_offered_nothing(self):
        # The same silence `too_big_for` keeps.
        for bbox in (None, [], [1.0, 2.0], ["a", "b", "c"], [0.0, 0.0, 0.0]):
            assert print_fit.scale_offer(bbox, self.default()) is None
        # A zero side with a usable height reaches further in than the others: it
        # is the positive-number guard that has to stop it, not the unpacking.
        assert print_fit.scale_offer([0.0, 0.0, 300.0], self.default()) is None

    def test_a_model_that_only_fits_turned_is_turned(self):
        # `too_big_for` allows the quarter turn, so something has to take it --
        # otherwise the allowance is a claim about a capability nothing has.
        volume = self.default()  # leaves a model 196.8 x 186.8
        assert print_fit.needs_quarter_turn([180.0, 190.0, 10.0], volume) is True
        assert print_fit.needs_quarter_turn([70.0, 70.0, 12.0], volume) is False
        assert print_fit.needs_quarter_turn(None, volume) is False

    def test_a_model_made_to_the_room_s_size_the_other_way_round_is_turned(self):
        """Passed as fitting, it has to be turned to fit, measured with the same allowance."""
        bbox = [186.80000000000006, 196.80000000000006, 10.0]
        assert print_fit.needs_quarter_turn(bbox, self.default()) is True


class TestWhatTheSlicerIsTold:
    def test_a_fit_target_reaches_the_argv(self):
        argv = slicing.build_command(
            "prusa-slicer",
            "m.stl",
            "out.gcode",
            printer_profile.DEFAULT_PROFILE,
            fit_to=printer_profile.BuildVolume(200.0, 190.0, 195.0),
        )
        assert "--scale-to-fit" in argv
        assert argv[argv.index("--scale-to-fit") + 1] == "200,190,195"

    def test_a_quarter_turn_reaches_the_argv(self):
        argv = slicing.build_command(
            "prusa-slicer", "m.stl", "out.gcode", printer_profile.DEFAULT_PROFILE, rotate_degrees=90
        )
        assert argv[argv.index("--rotate") + 1] == "90"

    def test_neither_appears_when_neither_was_asked_for(self):
        # An ordinary print must produce exactly the command it always did.
        argv = slicing.build_command(
            "prusa-slicer", "m.stl", "out.gcode", printer_profile.DEFAULT_PROFILE
        )
        assert "--scale-to-fit" not in argv
        assert "--rotate" not in argv

    def test_the_mesh_stays_the_final_positional(self):
        argv = slicing.build_command(
            "prusa-slicer",
            "m.stl",
            "out.gcode",
            printer_profile.DEFAULT_PROFILE,
            fit_to=printer_profile.BuildVolume(200.0, 190.0, 195.0),
            rotate_degrees=90,
        )
        assert argv[-1] == "m.stl"


class TestWhatSplittingWouldTake:
    """The third way out of a model that will not fit, beside scaling and turning.

    Scaling prints something smaller than was asked for and turning only helps
    once; cutting the model up is the answer for anything authored at real scale.
    What is computed here is only the count -- where the seams actually go is the
    model's decision, not arithmetic's.
    """

    def default(self):
        return printer_profile.build_volume({})

    def test_a_height_the_fit_passes_is_not_counted_as_a_cut(self):
        """195 is refused for its last layer; 194.95 is not, so it is no cut."""
        offer = print_fit.split_offer([300.0, 100.0, 194.95], self.default())

        assert offer is not None and offer.pieces == 2

    def test_a_model_that_fits_is_offered_no_split(self):
        assert print_fit.split_offer([70.0, 70.3, 12.0], self.default()) is None

    def test_a_model_just_past_the_bed_is_counted(self):
        # Against the room: 300/196.8 -> 2 across, 250/186.8 -> 2 deep, 200/194.999 -> 2 tall.
        offer = print_fit.split_offer([300.0, 250.0, 200.0], self.default())
        assert offer is not None
        assert offer.pieces == 8

    def test_the_count_is_measured_against_the_bed_less_its_skirt(self):
        """The same target the scale offer aims at, and for the same reason: each
        part is printed on its own, so each one needs the room a skirt takes.
        Against the full 210 mm bed this model would read as two parts, not four.
        """
        offer = print_fit.split_offer([205.0, 100.0, 250.0], self.default())
        assert offer is not None
        assert offer.pieces == 4

    def test_the_measured_desk_is_too_far_past_the_bed_to_be_worth_splitting(self):
        """The desk against the default bed lands far above the cap. Nobody
        assembles that many, so past the ceiling the count stops being said at
        all and the scale offer beside it is the answer. The count grows with
        volume rather than levelling off, which is what makes a ceiling
        necessary rather than tidy. The figure is deliberately not quoted here:
        it would be a number derived from constants in another module and
        asserted by nothing."""
        assert print_fit.split_offer([1100.0, 600.0, 450.0], self.default()) is None

    def test_an_unusable_bounding_box_is_offered_no_split(self):
        """The silence the rest of this module keeps, for the same reason."""
        assert print_fit.split_offer(None, self.default()) is None
        assert print_fit.split_offer(["wide", 10, 10], self.default()) is None

    def test_a_bigger_printer_needs_fewer_parts(self):
        model = [300.0, 250.0, 200.0]
        small = print_fit.split_offer(model, self.default())
        big = print_fit.split_offer(
            model,
            printer_profile.build_volume(
                {"printer_bed_width": 400, "printer_bed_depth": 400, "printer_max_height": 195}
            ),
        )
        assert small is not None and big is not None
        assert big.pieces < small.pieces

    def test_the_sentence_is_asserted_whole(self):
        """Substring checks let half of it be deleted and stay green, and this is
        a sentence a refused reader is shown -- what it says is the point. It is
        a measure rather than an offer, because this version is one piece and
        nothing here can promise its parts would share a plate."""
        offer = print_fit.split_offer([300.0, 250.0, 200.0], self.default())
        assert print_fit.split_sentence(offer) == (
            "It would take an assembly of at least 8 parts to fit. This model was "
            "built in one piece, so that is a measure of how far past what one "
            "print can take this is rather than a way to print this version."
        )


class TestTheSlicersReach:
    """PrusaSlicer fills a model along lines laid from its middle in more than one
    direction, counting in whole nanometres, and past a reach from that middle it
    exits with ``cannot create std::vector larger than max_size()``, which names no
    size. The fit check holds a footprint to that reach so the refusal names it
    instead, and what it offers lies within it."""

    def huge(self, height: float = 195.0):
        return printer_profile.build_volume(
            {"printer_bed_width": 2000, "printer_bed_depth": 2000, "printer_max_height": height}
        )

    def test_a_footprint_reaching_past_it_is_refused_saying_how_far(self):
        why = print_fit.too_big_for([1600.0, 1400.0, 10.0], self.huge())

        assert "Its corners lie 1063 mm from its middle" in why
        assert "more than 1052 mm from its middle" in why

    def test_a_footprint_within_it_is_passed(self):
        assert print_fit.too_big_for([1487.0, 1487.0, 10.0], self.huge()) == ""

    def test_a_long_narrow_model_the_room_takes_is_passed(self):
        """Held to a square within the reach instead, the check would refuse a rail
        the slicer prints."""
        assert print_fit.too_big_for([1900.0, 10.0, 10.0], self.huge()) == ""

    @pytest.mark.parametrize("size", [[1600.0, 1400.0, 10.0], [1600.0, 1400.0, 600.0]])
    def test_a_model_past_it_is_sent_only_to_a_smaller_model(self, size):
        """No printer setting moves the reach, whatever else is also true of it."""
        why = print_fit.too_big_for(size, self.huge(height=500.0))

        assert why.endswith("Ask for a smaller model.")

    def test_a_refusal_within_it_still_offers_settings(self):
        why = print_fit.too_big_for([1100.0, 600.0, 450.0], printer_profile.build_volume({}))

        assert why.endswith("Ask for a smaller model, or set your printer's real size in Settings.")
        assert "middle" not in why

    def test_a_model_past_it_is_scaled_into_its_own_box_within_it(self):
        """Aimed at the room, the slicer would scale it as far as the room allows,
        which is past the reach."""
        offer = print_fit.scale_offer([1600.0, 1400.0, 10.0], self.huge())

        assert offer is not None and offer.fit_to is not None
        box = offer.fit_to
        assert math.hypot(box.width, box.depth) / 2 <= 1052
        assert box.width / box.depth == pytest.approx(1600 / 1400)
        assert offer.percent == pytest.approx(100 * 1052 / (math.hypot(1600, 1400) / 2), abs=0.1)

    def test_the_offer_lies_within_it(self):
        offer = print_fit.scale_offer([3000.0, 3000.0, 10.0], self.huge())

        assert offer is not None
        assert math.hypot(offer.size[0], offer.size[1]) / 2 <= 1052

    def test_a_model_the_room_limits_is_aimed_at_the_room(self):
        """A model within the reach is scaled only as far as the room needs."""
        volume = self.huge(height=500.0)

        offer = print_fit.scale_offer([1900.0, 10.0, 600.0], volume)

        assert offer is not None
        assert offer.fit_to == print_fit.room(volume)
        assert offer.percent == pytest.approx(100 * print_fit.room(volume).height / 600, abs=0.1)

    def test_a_footprint_too_long_to_square_is_measured_in_no_pieces(self):
        """Its pieces, cut as far as a split goes, are past what a float squares."""
        assert print_fit.split_offer([1.7e308, 1500.0, 10.0], self.huge()) is None

    def test_a_model_past_it_is_measured_in_pieces_within_it(self):
        offer = print_fit.split_offer([1600.0, 1400.0, 10.0], self.huge())

        assert offer is not None and offer.pieces == 2

    def test_pieces_the_room_s_cuts_leave_within_it_are_cut_no_further(self):
        """Its pieces are 1000 x 1500 mm: counted as long as the room, each would
        reach past and be cut again."""
        offer = print_fit.split_offer([2000.0, 3000.0, 10.0], self.huge())

        assert offer is not None and offer.pieces == 4

    def test_pieces_reaching_past_are_cut_the_fewest_more_that_bring_them_within(self):
        """Four 1500 mm squares reach past; two across and three along lie within."""
        offer = print_fit.split_offer([3000.0, 3000.0, 10.0], self.huge())

        assert offer is not None and offer.pieces == 6

    def test_a_model_the_reach_scales_after_its_turn_is_aimed_at_its_turned_box(self):
        """Its box laid flat, the slicer would scale it to fit that box turned, at
        about half the size offered."""
        volume = printer_profile.build_volume(
            {"printer_bed_width": 2000, "printer_bed_depth": 1000, "printer_max_height": 195}
        )

        offer = print_fit.scale_offer([1000.0, 1900.0, 10.0], volume)

        assert offer is not None and offer.turned and offer.fit_to is not None
        assert offer.fit_to.width / offer.fit_to.depth == pytest.approx(1900 / 1000)

    def test_a_long_narrow_model_is_measured_in_the_pieces_the_room_needs(self):
        """Each half of a 3100 mm rail lies well within the reach."""
        offer = print_fit.split_offer([3100.0, 10.0, 10.0], self.huge())

        assert offer is not None and offer.pieces == 2

    def test_the_widest_nozzle_is_the_one_the_reach_was_measured_at(self):
        """Policy lock. The reach keeps the margin a 2 mm nozzle's lines take past a
        model; a wider nozzle allowed in Settings would pass footprints the slicer
        refuses in words that name no size."""
        assert printer_profile.PRINTER_PROFILE_LIMITS["printer_nozzle_diameter"][1] == 2.0
