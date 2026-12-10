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
import struct
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any

from cadless.printer_profile import (
    FIRST_LAYER_WIDTH,
    SKIRT_DISTANCE,
    SKIRT_LOOPS,
    BuildVolume,
    fmt,
)

#: The furthest past a model's edge the skirt reaches, in millimetres, on every
#: side.
#:
#: The skirt is drawn beside the model, not on it, so a model laid to the bed's
#: own size prints its skirt off the bed's edge, and the slicer says nothing.
#: The bead's centre runs the skirt distance out plus half its spacing, which is
#: narrower than the bead, so the bead ends within one bead's width past that
#: distance, and each further loop adds a bead. Round a plate the skirt runs once
#: round the whole block of parts.
SKIRT_REACH_MM = SKIRT_DISTANCE + SKIRT_LOOPS * FIRST_LAYER_WIDTH


#: How far over its limit a model may measure and still count as fitting: enough
#: for the rounding a size picks up near the origin -- single precision in a
#: mesh, a turn in a bounding box -- and deliberately no more. The slicer leaves
#: a part a fraction of a millimetre over off the plate without a word and
#: prints the rest, so a part over by more than rounding is over as printed.
#: Without this, one made to the exact size it may take was refused at that
#: size by rounding alone. Far from the origin single precision rounds by more,
#: and such a part is still refused rather than risk that. Refusing a model that
#: prints is otherwise the worse error, so a model that fits only turned and is
#: over by less than this is passed, and a refusal from the slicer once it is
#: turned comes in the slicer's own words.
SLACK_MM = 5e-5


def fits(width: float, depth: float, bed_width: float, bed_depth: float) -> bool:
    """Whether a footprint fits the bed laid as it is given."""
    return width <= bed_width + SLACK_MM and depth <= bed_depth + SLACK_MM


#: How far a model's footprint may reach from its middle and still be filled by
#: the slicer, in millimetres.
#:
#: PrusaSlicer counts in whole nanometres and lays its infill in lines from a
#: model's middle, in more than one direction. Past a reach of 2**30 nm along a
#: line, a little over 1073 mm, it exits naming no size. Its lines also run a
#: little past the model, further the wider the nozzle. This is held under that
#: reach by the margin the widest nozzle Settings accepts takes, so one constant
#: serves every nozzle; the cost is a sliver of footprints, on beds near the
#: largest, that a narrower nozzle would fill, and a wider nozzle allowed in
#: Settings needs it measured again. What is held to it is the footprint's
#: half-diagonal, which bounds its reach in every direction a line can take, so
#: turning a model never moves it past.
SLICER_REACH_MM = 1052.0


def reach(width: float, depth: float) -> float:
    """How far a footprint's corners lie from its middle: half its diagonal."""
    return math.hypot(width, depth) / 2


def within_reach(width: float, depth: float) -> bool:
    """Whether the slicer can fill a footprint of these sides, laid either way."""
    return reach(width, depth) <= SLICER_REACH_MM + SLACK_MM


def reach_said(width: float, depth: float) -> tuple[str, str]:
    """How far a footprint reaches, and :data:`SLICER_REACH_MM`, for a refusal."""
    return mm_against(reach(width, depth), SLICER_REACH_MM)


def _longest_beside(side: float) -> float:
    """The longest side a footprint can have beside one ``side`` long and still lie
    within :data:`SLICER_REACH_MM` as :func:`within_reach` holds it, or 0 where no
    side can."""
    diagonal = 2 * (SLICER_REACH_MM + SLACK_MM)
    if not side < diagonal:
        # Squared, a side this long can pass what a float holds.
        return 0.0
    return math.sqrt(diagonal**2 - side**2)


#: How many counts across :func:`reach_pieces` tries past the room's own before it
#: gives the room cut alike to the reach. Each costs a few sums; a part needing
#: more is thousands of rooms across, where the fewest pieces are not worth the
#: time and the count given still lies within the reach.
_REACH_RECOUNTS_MOST = 1000


def reach_pieces(
    width: float,
    depth: float,
    limits: tuple[float, float],
    along: Callable[[float, float], int],
    piece: Callable[[float, int], float],
) -> tuple[int, int]:
    """How many pieces a ``width`` x ``depth`` footprint is cut into across its
    width and across its depth, so that each fits ``limits`` -- the room's width
    and depth -- and lies within :data:`SLICER_REACH_MM`.

    ``along(extent, limit)`` counts the pieces an extent needs so that none is
    longer than ``limit``, and ``piece(extent, count)`` is how long the longest of
    ``count`` pieces of it is: the two ways a caller cuts. Counted against the
    room first, and taken where the pieces that count leaves lie within the
    reach. Where they do not, each count across from the room's upward is taken
    with the fewest across the depth that bring every piece within, and the pair
    of fewest pieces in all is given. The reach is held as a limit of its own
    rather than by cutting the room to it, which would cut a long, narrow part
    the room and the reach both take whole.
    """
    room_width, room_depth = limits
    across, deep = along(width, room_width), along(depth, room_depth)
    if within_reach(piece(width, across), piece(depth, deep)):
        return across, deep
    # Always within, so a count is always given: a room cut alike to the reach
    # lies within it, and so does every piece it bounds.
    room_reach = reach(room_width, room_depth)
    cut = 1.0 if room_reach <= SLICER_REACH_MM else SLICER_REACH_MM / room_reach
    best = (along(width, room_width * cut), along(depth, room_depth * cut))
    for more in range(across, across + _REACH_RECOUNTS_MOST):
        # No count across past here can do better: the depth is never cut less
        # than the room needs.
        if more * deep >= best[0] * best[1]:
            break
        beside = min(room_depth, _longest_beside(piece(width, more)))
        if beside <= 0:
            continue
        counts = (more, along(depth, beside))
        if counts[0] * counts[1] < best[0] * best[1] and within_reach(
            piece(width, counts[0]), piece(depth, counts[1])
        ):
            best = counts
    return best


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


def _cut(value: float, places: int) -> float:
    """``value`` cut down to ``places`` decimal places rather than rounded.

    A measured size, and a limit a part is held to, are cut for a sentence
    rather than rounded: rounded, a room of 206.86 mm reads as 206.9 and a part
    made to it is refused, and a side that fits reads as more than the limit
    beside it. The millionth added
    absorbs the binary error in the product, which can land just under a whole
    number of the last place -- 1.15 x 100 is 114.99999999999999.
    """
    scale = 10**places
    scaled = value * scale
    # A size this large has no fractional digits left to cut, and flooring one
    # that overflowed to infinity raises.
    if not abs(scaled) < 2**52:
        return value
    return math.floor(scaled + 1e-6) / scale


def _cut_to_places(value: float, places: int) -> str:
    """:func:`_cut` for a sentence, without the zeros that add nothing."""
    return _to_places(_cut(value, places), places)


def mm_within(value: float) -> str:
    """A limit for a sentence somebody reads: :func:`mm`, but never more than it is."""
    return _cut_to_places(value, 1)


def _places_apart(value: float, limit: float) -> int:
    """The fewest decimal places at which ``value`` reads as more than ``limit``."""
    for places in range(1, 7):
        if _cut(value, places) > _cut(limit, places):
            return places
    return 6


def _size_said(value: float, limit: float) -> float:
    """A measured size as it is cut for a sentence beside ``limit``.

    Eased up by :data:`SLACK_MM` first, the rounding a measured size picks up, so
    a 195.04 mm part read from a mesh as 195.0399933 is not cut to 195.03; and
    no more than ``limit`` where it counts as within it, so it never reads as over.
    """
    eased = value + SLACK_MM
    return eased if value > limit + SLACK_MM else min(eased, limit)


def _given_places(value: float) -> int:
    """The decimal places ``value`` is written to by :func:`fmt`, at most six."""
    return min(6, len(fmt(value).partition(".")[2]))


def mm_against(value: float, limit: float, *, exact: bool = False) -> tuple[str, str]:
    """``value`` and ``limit`` in millimetres, for a refusal.

    Where ``value`` is over by more than :data:`SLACK_MM`, both go to as many
    places as make it read as more, the limit included, since a bed given to a
    hundredth and printed to a tenth can read as the part's own size. Otherwise
    ``value`` is said as no more than ``limit``, so a size that counts as fitting
    does not read as over. ``exact`` is for a limit the sentence states as
    :func:`printer_size` does: ``value`` then goes to at least the places the
    limit is given to, so a model as tall as a 195.05 mm printer reads as 195.05.
    """
    said = _size_said(value, limit)
    least = max(1, _given_places(limit)) if exact else 1
    if value <= limit + SLACK_MM:
        return _cut_to_places(said, least), _cut_to_places(limit, least)
    places = max(_places_apart(said, limit), least)
    return _cut_to_places(said, places), _cut_to_places(limit, places)


def last_layer_against(height: float, volume: BuildVolume) -> tuple[str, str]:
    """A model's height and where its last layer ends in ``volume``'s layers, for
    a refusal.

    Both to the places that show the last layer over the build height, which the
    refusal states as the printer's own size; the height itself, which counts as
    within it, is said as no more than it.
    """
    limit = volume.height
    # Rounded to the last place first: the top is a sum of layer heights, and
    # the binary error in it would otherwise cut 195.1 to 195.099999.
    ends = round(last_layer_top(height, volume.first_layer, volume.layer), 6)
    places = max(_places_apart(ends, limit), _given_places(limit))
    return _cut_to_places(_size_said(height, limit), places), _cut_to_places(ends, places)


def printer_size(*sides: float) -> str:
    """The printer's own size for a sentence, as Settings holds it.

    Neither rounded nor cut down: it names the printer the brief names, while
    a limit a part is held to is said by :func:`mm_within`.
    """
    return " x ".join(fmt(side) for side in sides)


def footprint_against(
    width: float, depth: float, bed_width: float, bed_depth: float
) -> tuple[tuple[str, str], tuple[str, str]]:
    """A footprint and the bed, each as two sides for a sentence, in their own order.

    Each side reads as more than a bed side exactly where it is: it is printed
    to as many places as make it read as more than every bed side it is over,
    and is said as no more than the smallest bed side it fits. Each bed side is
    printed as finely as any side beside it, over it or not. A side that read
    as no more than a bed side it is over would describe a part that fits
    turned; one that read as more than a bed side it fits, a part that does not.
    """
    sides, bed = (width, depth), (bed_width, bed_depth)
    said = []
    for side in sides:
        held = [limit for limit in bed if side <= limit + SLACK_MM]
        said.append(_size_said(side, min(held) if held else min(bed)))
    side_places, bed_places = [1, 1], [1, 1]
    for i, side in enumerate(sides):
        for j, limit in enumerate(bed):
            if side > limit + SLACK_MM:
                places = _places_apart(said[i], limit)
                side_places[i] = max(side_places[i], places)
                bed_places[j] = max(bed_places[j], places)
    for i, side in enumerate(sides):
        for j, limit in enumerate(bed):
            if side <= limit + SLACK_MM:
                bed_places[j] = max(bed_places[j], side_places[i])
    return (
        (_cut_to_places(said[0], side_places[0]), _cut_to_places(said[1], side_places[1])),
        (_cut_to_places(bed_width, bed_places[0]), _cut_to_places(bed_depth, bed_places[1])),
    )


def size_beside_room(size: Sequence[float], volume: BuildVolume) -> tuple[str, str]:
    """A part's three sides and :func:`room`'s, for a sentence that names both.

    Each side reads as more than the room's beside it only where it is: the
    footprint either way round, as :func:`footprint_against` says it, and the
    height against the room's.
    """
    width, depth, height = size
    space = room(volume)
    footprint, taken = footprint_against(width, depth, space.width, space.depth)
    tall, high = mm_against(height, space.height)
    return (
        f"{footprint[0]} x {footprint[1]} x {tall}",
        f"{taken[0]} x {taken[1]} x {high}",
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
    #: The box the slicer is to scale the model into, in the orientation
    #: ``turned`` gives: the room, or the model's own box at the offer's scale
    #: where the slicer's reach rather than the room is what limits it.
    fit_to: BuildVolume | None = None


def last_layer_top(height: float, first_layer: float, layer: float) -> float:
    """Where the last layer the slicer prints of a model ``height`` tall ends, in
    layers of ``first_layer`` and then ``layer``.

    The slicer lays the first layer, then one more while the middle of the next
    lies below the model's top, adding each layer's height to the top before it.
    It is done the same way here, sum for sum, because whether a top that falls
    on a layer's middle gets that layer is decided by rounding: in the default
    layers (0.3 then 0.2), an exact 195 mm model ends at 195.1 mm, and an exact
    100 mm one at 99.9. The height is taken in single precision first, as the
    slicer reads a mesh whose base is on the bed, because a height on a layer's
    middle rounds there to one side of it or the other. A model above :data:`REPLAYED_MOST_MM` is taken to end at its own
    height: no printer Settings accepts is that tall, and the replay's cost grows
    with the height.
    """
    if not height <= REPLAYED_MOST_MM:
        return height
    (seen,) = struct.unpack("<f", struct.pack("<f", height))
    top = first_layer
    while top + layer / 2 < seen:
        top += layer
    return top


#: The tallest model whose last layer is replayed one layer at a time, in mm.
REPLAYED_MOST_MM = 10_000.0

#: How far under the middle of the layer above the highest one the room's height
#: stops, in mm: past the rounding single precision gives a height on any
#: printer Settings accepts, so a model made to the room is not given that layer.
LAYER_MIDDLE_MARGIN_MM = 1e-3


def highest_top(height: float, first_layer: float, layer: float) -> float:
    """The highest a whole number of layers reaches within ``height``, or 0 for none.

    Counted rather than walked, so its cost does not grow with the height, and a
    height without end -- a volume standing for no printer at all -- is its own.
    """
    if not math.isfinite(height):
        return height
    if first_layer > height + SLACK_MM:
        return 0.0
    layers = math.floor((height + SLACK_MM - first_layer) / layer)
    return first_layer + layers * layer


def tallest(height: float, first_layer: float, layer: float) -> float:
    """The tallest a model can stand within a build height of ``height``.

    Just under the middle of the layer above the highest one whole layers reach,
    since the slicer adds that layer once the model's top passes its middle, and
    never past ``height`` itself; 0 where not even the first layer fits. The fit
    passes heights up to that middle, so a model in the last thousandth of a
    millimetre below it fits and is still counted as one to cut.
    """
    top = highest_top(height, first_layer, layer)
    if top == 0:
        return 0.0
    return min(height, top + layer / 2 - LAYER_MIDDLE_MARGIN_MM)


def room(volume: BuildVolume) -> BuildVolume:
    """What a model can take of ``volume`` and still print in full.

    The bed less :data:`SKIRT_REACH_MM` on every side, and the :func:`tallest`
    a model can stand within the build height in the volume's layers, which the
    room keeps. A bed too small to leave anything has no room, rather than a
    room of a size it does not have. Each side is rounded to six decimal places,
    because it is also a flag the slicer is given and a sum's last digits are
    noise there.
    """
    return BuildVolume(
        width=round(max(0.0, volume.width - 2 * SKIRT_REACH_MM), 6),
        depth=round(max(0.0, volume.depth - 2 * SKIRT_REACH_MM), 6),
        height=round(tallest(volume.height, volume.first_layer, volume.layer), 6),
        first_layer=volume.first_layer,
        layer=volume.layer,
    )


def scaled_target(volume: BuildVolume) -> BuildVolume:
    """The volume to aim a scaled model at: :func:`room`, which a model fits."""
    return room(volume)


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
    # The reach is the same either way round, so it never decides the turn. A
    # footprint too small for its reach to be told from none lies within it.
    corners = reach(width, depth)
    reached = SLICER_REACH_MM / corners if corners > 0 else math.inf
    flat, turned = min(flat, reached), min(turned, reached)
    factor, quarter_turn = (turned, True) if turned > flat else (flat, False)
    if factor >= 1:
        return None
    # Where the reach rather than the room is what binds, the slicer is aimed at
    # the model's own box at that factor, laid as it will be: aimed at the room,
    # it would scale the model as far as the room allows, past the reach.
    fit_to = target
    if factor == reached:
        laid = (depth, width) if quarter_turn else (width, depth)
        fit_to = replace(
            target,
            width=_cut(laid[0] * factor, 6),
            depth=_cut(laid[1] * factor, 6),
            height=_cut(height * factor, 6),
        )

    # Cut down rather than rounded, so the offer never reads as the size the
    # refusal beside it turned away: 99.99% of a 195 mm model is not "about 100%".
    percent = _cut(factor * 100, 1)
    size = (_cut(width * factor, 1), _cut(depth * factor, 1), _cut(height * factor, 1))
    # Nothing to offer when the answer comes to nothing. "About 0%", or a model one of
    # whose sides is 0 mm, is not something a person can agree to, and the button
    # beside it would start a print of nothing.
    if percent <= 0 or any(value <= 0 for value in size):
        return None
    return ScaleOffer(percent=percent, size=size, turned=quarter_turn, fit_to=fit_to)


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
    space = room(volume)
    fits_flat = fits(width, depth, space.width, space.depth)
    fits_turned = fits(depth, width, space.width, space.depth)
    return fits_turned and not fits_flat


def _room_fit(
    width: float, depth: float, height: float, volume: BuildVolume
) -> tuple[bool, bool, bool]:
    """Whether a footprint fits :func:`room` either way round, whether its height
    is within the printer's, and whether its last layer ends within that height."""
    space = room(volume)
    either_way = fits(width, depth, space.width, space.depth) or fits(
        depth, width, space.width, space.depth
    )
    within = height <= volume.height + SLACK_MM
    # Only worked out for a model no taller than the printer: one taller is
    # refused for its height alone.
    layered = (
        within
        and last_layer_top(height, volume.first_layer, volume.layer) <= volume.height + SLACK_MM
    )
    return either_way, within, layered


def fits_room(size: Sequence[float], volume: BuildVolume) -> bool:
    """Whether a model of these three sides fits :func:`room`: all that
    :func:`too_big_for` asks but the reach."""
    either_way, _, layered = _room_fit(*size, volume)
    return either_way and layered


def too_big_for(bbox: Sequence[Any] | None, volume: BuildVolume) -> str:
    """Why this model cannot fit, or ``""`` when it might.

    Answered from the bounding box the version already carries, so the reader
    hears it immediately instead of waiting for a slicer to run and then being
    told less. PrusaSlicer's own answer to this is ``All objects are outside of
    the print volume``, which names neither size.

    **Deliberately conservative.** This exists to say something more useful than
    the slicer would, so refusing a model that could be printed is the worse
    error. The footprint is therefore compared in both orientations, because the
    slicer may place a part either way and this check must never be stricter than
    what the slicer prints in full; and a bounding box that is not three usable
    numbers is not refused at all.

    **It reads ``bbox`` as millimetres, and cannot tell when it is not.** That is
    the unit a version's size is filed in and the exported STL is in. A size
    filed in another unit -- a copy made of an item in metres before items were
    filed in millimetres, or an item whose catalogue entry predates content
    hashing -- reads a thousand times too small here and is never refused. That
    fails **open**: the reader gets the slicer's own message instead of this
    one, which is worse copy and not a wrong answer.

    **It is held to :func:`room`, not to the bare build volume**, because that
    is what the slicer prints in full: a model laid to the bed's own size prints
    its skirt off the bed without a word, and one whose last layer ends above
    the build height is refused by the slicer in words that name no size. Each
    of those is said in its own sentence, since the build volume alone would
    read as one the model fits.

    **And to :data:`SLICER_REACH_MM`**, which only the largest beds' rooms reach
    past, said in a sentence of its own for the same reason. It is the one place
    this refuses a footprint that may print, and why is said beside the constant.
    """
    dimensions = _dimensions(bbox)
    if dimensions is None:
        return ""
    width, depth, height = dimensions
    space = room(volume)
    either_way, within, layered = _room_fit(width, depth, height, volume)
    reached = within_reach(width, depth)
    if either_way and layered and reached:
        return ""
    model, taken = footprint_against(width, depth, space.width, space.depth)
    tall, _ = mm_against(height, volume.height, exact=True)
    if within and not layered:
        tall, ends = last_layer_against(height, volume)
    said = [
        f"This model is {model[0]} x {model[1]} x {tall} mm, and the printer's build "
        f"volume is {printer_size(volume.width, volume.depth, volume.height)} mm."
    ]
    if not either_way:
        said.append(
            f"With room for the skirt the slicer draws up to {mm(SKIRT_REACH_MM)} mm "
            f"round a model, it can take at most {taken[0]} x {taken[1]} mm of the bed."
        )
    if within and not layered:
        said.append(
            f"Sliced in layers, its last one would end at {ends} mm, above the "
            f"{fmt(volume.height)} mm the printer builds."
        )
    if not reached:
        far, most = reach_said(width, depth)
        said.append(
            f"Its corners lie {far} mm from its middle, and the slicer cannot fill a "
            f"model reaching more than {most} mm from its middle."
        )
    if not reached:
        # No printer of another size lets the slicer reach further, so the model
        # has to be smaller whatever else is also true of it.
        said.append("Ask for a smaller model.")
    else:
        said.append("Ask for a smaller model, or set your printer's real size in Settings.")
    return " ".join(said)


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
    skirt takes, and each is held to the slicer's reach (:func:`reach_pieces`).
    """
    if not too_big_for(bbox, volume):
        return None
    dimensions = _dimensions(bbox)
    if dimensions is None:
        return None
    target = scaled_target(volume)
    if min(target.width, target.depth, target.height) <= 0:
        return None

    def along(size: float, limit: float) -> int:
        # Held to one past the most before it is rounded: past a room of a
        # millionth, a size over the limit overflows to infinity.
        return max(1, math.ceil(min(size / limit, MAX_SPLIT_PIECES + 1)))

    width, depth, height = dimensions
    across, deep = reach_pieces(
        width, depth, (target.width, target.depth), along, lambda size, count: size / count
    )
    pieces = across * deep * along(height, target.height)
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

    So it names no control and promises no outcome: it says how far past what
    one print can take this model is, in the unit the reader is about to think in anyway.
    """
    return (
        f"It would take an assembly of at least {offer.pieces} parts to fit. "
        "This model was built in one piece, so that is a measure of how far past "
        "what one print can take this is rather than a way to print this version."
    )
