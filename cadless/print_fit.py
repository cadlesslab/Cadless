"""Whether a model fits the machine, and what to offer when it does not.

Answered from the bounding box a version already carries, before any slicer
runs, so somebody hears "this model is 1600 x 900 x 750 mm and the printer's
build volume is 210 x 200 x 195 mm" immediately rather than waiting for a slice
to end in ``All objects are outside of the print volume``, which names neither
size.

Kept apart from :mod:`cadless.slicing` because nothing here runs anything. It is
arithmetic against a bounding box, and what it decides is what a person is
asked -- not what a subprocess is told.

**The orientation is part of the arithmetic, not a detail left to the slicer.**
PrusaSlicer fits each axis against the matching one, so a size worked out from
the better of the two orientations is only true if that orientation is taken.
:func:`scale_offer` therefore returns the one it chose, and the caller is
expected to ask for it.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from cadless.printer_profile import BuildVolume, fmt

#: How much of the bed to leave free around a scaled object, in millimetres.
#:
#: A skirt is drawn beside the part, not on it, so a model scaled to the exact
#: build volume is a model whose skirt does not fit. Split across both sides.
SCALE_MARGIN_MM = 10.0


#: How far past the bed a model may measure and still count as fitting: enough
#: for the rounding a size picks up near the origin -- single precision in a
#: mesh, a turn in a bounding box -- and deliberately no more. The slicer leaves
#: a part a fraction of a millimetre over off the plate without a word and
#: prints the rest, so a part over by more than rounding is over as printed.
#: Without this, one made to the bed's exact size was refused at the bed's own
#: size by rounding alone. Far from the origin single precision rounds by more,
#: and such a part is still refused rather than risk that. Refusing a model that
#: prints is otherwise the worse error, so a model that fits only turned and is
#: over by less than this is passed, and a refusal from the slicer once it is
#: turned comes in the slicer's own words.
SLACK_MM = 5e-5


def fits(width: float, depth: float, bed_width: float, bed_depth: float) -> bool:
    """Whether a footprint fits the bed laid as it is given."""
    return width <= bed_width + SLACK_MM and depth <= bed_depth + SLACK_MM


def mm(value: float) -> str:
    """A measurement for a sentence somebody reads, rather than for a flag.

    Rounded, because a bounding box carries whatever floating-point noise the
    geometry left in it and "1100.0000000000002 x 600 x 450 mm" reads as a bug in
    the tool. :func:`fmt` stays exact: it feeds the slicer, where a rounded
    nozzle diameter would be a different print.
    """
    return fmt(round(value, 1))


def _to_places(value: float, places: int) -> str:
    """``value`` to ``places`` decimal places, without the zeros that add nothing."""
    return f"{value:.{places}f}".rstrip("0").rstrip(".")


def _places_apart(value: float, limit: float) -> int:
    """The fewest decimal places at which ``value`` reads as more than ``limit``."""
    for places in range(1, 7):
        if float(_to_places(value, places)) > float(_to_places(limit, places)):
            return places
    return 6


def mm_against(value: float, limit: float) -> tuple[str, str]:
    """``value`` and ``limit`` in millimetres, for a refusal.

    Where ``value`` is over by more than :data:`SLACK_MM`, both go to as many
    places as make it read as more, the limit included, since a bed given to a
    hundredth and printed to a tenth can read as the part's own size. Otherwise
    both are rounded, so a size that counts as fitting does not read as over.
    """
    if value <= limit + SLACK_MM:
        return mm(value), mm(limit)
    places = _places_apart(value, limit)
    return _to_places(value, places), _to_places(limit, places)


def footprint_against(
    width: float, depth: float, bed_width: float, bed_depth: float
) -> tuple[tuple[str, str], tuple[str, str]]:
    """A footprint and the bed, each as two sides for a sentence, in their own order.

    Each side is printed to as many places as make it read as more than every
    bed side it is over, and each bed side as finely as the sides over it. A
    side that read as no more than a bed side it is over would describe a part
    that fits turned.
    """
    sides, bed = (width, depth), (bed_width, bed_depth)
    side_places, bed_places = [1, 1], [1, 1]
    for i, side in enumerate(sides):
        for j, limit in enumerate(bed):
            if side > limit + SLACK_MM:
                places = _places_apart(side, limit)
                side_places[i] = max(side_places[i], places)
                bed_places[j] = max(bed_places[j], places)
    return (
        (_to_places(width, side_places[0]), _to_places(depth, side_places[1])),
        (_to_places(bed_width, bed_places[0]), _to_places(bed_depth, bed_places[1])),
    )


def _number(value: object) -> float | None:
    """``value`` as a float where it is a number, or ``None``.

    Checked rather than converted: ``float`` takes text that spells a number and
    a flag as well, and each became a reading nobody measured. An integer too
    large to be a float is no number here either. NaN and the infinities are
    numbers, and are left to the caller to refuse.
    """
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        return None
    try:
        return float(value)
    except OverflowError:
        return None


def _finite(value: object) -> float | None:
    """``value`` as a float where it is a finite number, or ``None``.

    As :func:`_number`, with NaN and the infinities no number either.
    """
    number = _number(value)
    return number if number is not None and math.isfinite(number) else None


def _dimensions(bbox: Sequence[Any] | None) -> tuple[float, float, float] | None:
    """The bounding box as three usable lengths, or ``None``.

    ``None`` covers everything that is not three finite numbers none of them
    below zero: a missing box, a short one, text where the box or a number
    should be, a flag, a NaN, an integer too large to be a float, and a negative
    side, which no measured box has. Every caller here answers that the same way
    -- say nothing, and let the slicer be the one to speak -- which is why the
    unpacking is one piece of code rather than copies drifting apart.
    """
    try:
        width, depth, height = bbox  # type: ignore[misc]
    except (TypeError, ValueError):
        return None
    sides = (_number(width), _number(depth), _number(height))
    if not all(side is not None and math.isfinite(side) and side >= 0.0 for side in sides):
        return None
    return sides  # type: ignore[return-value]


@dataclass(frozen=True)
class ScaleOffer:
    """What scaling a too-big model down would give, as something to be asked.

    ``percent`` and ``size`` are worked out from the recorded bounding box and
    are therefore an estimate — the slicer does the real arithmetic against the
    mesh. They agree wherever this offer can appear at all, because the check
    that produces it reads the same box. Said as "about" for that reason.

    ``turned`` is the orientation those numbers assume, and it is here because
    they are only true if it is taken. The slicer scales each axis against the
    matching one, so a model laid the other way round comes out at a different
    size than the one that was agreed to.
    """

    percent: float
    size: tuple[float, float, float]
    turned: bool = False


def scaled_target(volume: BuildVolume) -> BuildVolume:
    """The volume to aim a scaled model at: the bed, less room for a skirt."""
    return BuildVolume(
        width=max(1.0, volume.width - SCALE_MARGIN_MM),
        depth=max(1.0, volume.depth - SCALE_MARGIN_MM),
        height=volume.height,
    )


def scale_offer(bbox: Sequence[Any] | None, volume: BuildVolume) -> ScaleOffer | None:
    """What to offer for a model that will not fit, or ``None`` when there is
    nothing to offer.

    ``None`` for a model that already fits — there is nothing to ask — and for a
    bounding box that is not three usable numbers, which is the same silence
    :func:`too_big_for` keeps.
    """
    if not too_big_for(bbox, volume):
        return None
    dimensions = _dimensions(bbox)
    if dimensions is None:
        return None
    width, depth, height = dimensions
    if not all(value > 0 for value in dimensions):
        return None

    target = scaled_target(volume)
    # Each axis against the matching one, because that is what the slicer does.
    # Both orientations are worked out and the better wins -- and which one won
    # is *returned*, because an offer that assumes a turn nobody takes is a
    # number the reader is shown and then does not get. Measured: PrusaSlicer
    # applies `--rotate` before `--scale-to-fit`, so the turn is the slicer's
    # own starting point and this arithmetic is the arithmetic it will do.
    flat = min(target.width / width, target.depth / depth, target.height / height)
    turned = min(target.width / depth, target.depth / width, target.height / height)
    factor, quarter_turn = (turned, True) if turned > flat else (flat, False)
    if factor >= 1:
        return None

    percent = round(factor * 100, 1)
    size = (round(width * factor, 1), round(depth * factor, 1), round(height * factor, 1))
    # Nothing to offer when the answer rounds away. "About 0%", or a model one of
    # whose sides is 0 mm, is not something a person can agree to, and the button
    # beside it would start a print of nothing.
    if percent <= 0 or any(value <= 0 for value in size):
        return None
    return ScaleOffer(percent=percent, size=size, turned=quarter_turn)


#: A quarter turn about Z, in degrees. The only rotation anything here asks for
#: -- both the allowance :func:`too_big_for` makes and the orientation
#: :func:`scale_offer` assumes are the footprint laid the other way round.
QUARTER_TURN = 90.0


def needs_quarter_turn(bbox: Sequence[Any] | None, volume: BuildVolume) -> bool:
    """Whether this model fits turned a quarter and does not fit as it stands.

    :func:`too_big_for` compares the footprint in both orientations, so it passes
    a model that only fits turned. Nothing was turning it, which made that
    allowance a claim the tool did not keep.
    """
    dimensions = _dimensions(bbox)
    if dimensions is None:
        return False
    width, depth, _height = dimensions
    fits_flat = fits(width, depth, volume.width, volume.depth)
    fits_turned = fits(depth, width, volume.width, volume.depth)
    return fits_turned and not fits_flat


def too_big_for(bbox: Sequence[Any] | None, volume: BuildVolume) -> str:
    """Why this model cannot fit, or ``""`` when it might.

    Answered from the bounding box the version already carries, so the reader
    hears it immediately instead of waiting for a slicer to run and then being
    told less. PrusaSlicer's own answer to this is ``All objects are outside of
    the print volume``, which names neither size.

    **Deliberately conservative.** This exists to say something more useful than
    the slicer would, so refusing a model that could be printed is the worse
    error. The footprint is therefore compared in both orientations, because the
    slicer may place a part either way and this check must never be the stricter
    of the two; and a bounding box that is not three usable numbers is not
    refused at all.

    **It reads ``bbox`` as millimetres, and cannot tell when it is not.** That is
    the unit a version's size is filed in and the exported STL is in. A size
    filed in another unit -- a copy made of an item in metres before items were
    filed in millimetres, or an item whose catalogue entry predates content
    hashing -- reads a thousand times too small here and is never refused. That
    fails **open**: the reader gets the slicer's own message instead of this
    one, which is worse copy and not a wrong answer.
    """
    dimensions = _dimensions(bbox)
    if dimensions is None:
        return ""
    width, depth, height = dimensions

    either_way = fits(width, depth, volume.width, volume.depth) or fits(
        depth, width, volume.width, volume.depth
    )
    if either_way and height <= volume.height + SLACK_MM:
        return ""
    model, bed = footprint_against(width, depth, volume.width, volume.depth)
    tall, high = mm_against(height, volume.height)
    return (
        f"This model is {model[0]} x {model[1]} x {tall} mm, and the printer's "
        f"build volume is {bed[0]} x {bed[1]} x {high} mm. "
        "Ask for a smaller model, or set your printer's real size in Settings."
    )


#: Above this many parts, splitting stops being worth saying at all.
#:
#: The count is what a straight cut would take, so it grows with volume rather
#: than levelling off: a car-sized model against a desktop bed comes out in four
#: figures. As a measure that is still true, and it is still useless -- past a
#: point the reader already knows the answer is "not on this printer", the scale
#: offer beside it says so in a unit they can act on, and another digit only
#: reads as the tool being facetious. The ceiling is where saying it stops
#: adding anything, not where the arithmetic stops working.
MAX_SPLIT_PIECES = 24


@dataclass(frozen=True)
class SplitOffer:
    """How many parts a too-big model would take, as something to be told.

    An estimate, like :class:`ScaleOffer`, and for a sharper reason: this counts a
    straight cut along each axis, while the model decides where its own seams
    actually go. A seam placed at a natural boundary may take more parts than a
    grid would, or fewer. So it is a floor, and it is said as "at least".
    """

    pieces: int


def split_offer(bbox: Sequence[Any] | None, volume: BuildVolume) -> SplitOffer | None:
    """What cutting a too-big model up would take, or ``None``.

    The third answer, beside scaling it down and turning it a quarter. Those two
    were the whole repertoire, and for anything authored at real scale neither is
    what was wanted: one prints something smaller than was asked for, and the
    other only ever helps once.

    ``None`` covers a model that already fits and a bounding box that is not three
    usable numbers -- the same silence the rest of this module keeps, and for the
    same reason. It is measured against :func:`scaled_target` rather than the bare
    bed because each part is printed on its own, so each one needs the room a
    skirt takes.
    """
    if not too_big_for(bbox, volume):
        return None
    dimensions = _dimensions(bbox)
    if dimensions is None:
        return None
    target = scaled_target(volume)
    pieces = 1
    for size, limit in zip(dimensions, (target.width, target.depth, target.height), strict=True):
        pieces *= max(1, math.ceil(size / limit))
    if pieces <= 1 or pieces > MAX_SPLIT_PIECES:
        return None
    return SplitOffer(pieces=pieces)


def split_sentence(offer: SplitOffer) -> str:
    """The split remedy, as a line to read beside the refusal.

    A sentence rather than a field because this reply's ``detail`` is shown to a
    reader by more than one panel and only one of them is in this tree. A remedy
    said here arrives wherever the refusal already does; one returned beside it
    arrives only after a client learns to read it.

    It is written as a measure rather than an offer, which is what separates it
    from the scale offer beside it. Scaling is something the reader can accept
    here and now; splitting is not. Cutting a model into parts is a new build,
    and a count worked out from one box promises nothing about how the parts of
    that build would print.

    So it names no control and promises no outcome: it says how far past the bed
    this model is, in the unit the reader is about to think in anyway.
    """
    return (
        f"It would take an assembly of at least {offer.pieces} parts to fit. "
        "This model was built in one piece, so that is a measure of how far past "
        "the build volume this is rather than a way to print this version."
    )
