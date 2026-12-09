"""The printer somebody actually owns, as the slicer needs to hear it.

One place for the measurements a machine is described by -- bed, nozzle,
filament, temperatures -- and for turning them into the flags PrusaSlicer takes.
Kept apart from the running of the slicer because the two answer to different
things: this changes when somebody corrects their printer's dimensions, and
:mod:`cadless.slicing` changes when the way a job is produced does.

Every value is passed explicitly. Leaning on a slicer's built-in defaults would
make the output depend on which build is installed, and a print that silently
changes with a package upgrade is worse than one that fails.

The range table here is read at both ends and for different failures.
:mod:`cadless.user_settings` refuses a value outside it at save time, so the
reader is told at the input; :func:`_number` falls back to the default for one
that got in anyway, so a hand-edited file cannot put ``1e-09`` on a command
line. Two tables would drift, and the drift would be invisible until a printer
did something odd.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

#: The build volume assumed when the user has not said what they own, in
#: millimetres. Named rather than written into the profile string, because the
#: fit check below and the ``bed-shape`` flag have to be the same numbers -- two
#: copies would drift, and the one that drifts is the one telling somebody their
#: model does not fit.
DEFAULT_BED_WIDTH = 210.0

DEFAULT_BED_DEPTH = 200.0

DEFAULT_MAX_HEIGHT = 195.0

#: Grams per cubic centimetre of filament. PLA's figure, because that is what
#: the rest of this profile is written for.
#:
#: Without it PrusaSlicer cannot turn the length it extrudes into a weight, and
#: reports ``filament used [g] = 0.00`` — which is the number the confirmation
#: dialog has been showing since printing shipped. Measured on a washer: no
#: density gives 0.00 g, `--filament-density 1.24` gives 2.07 g.
DEFAULT_FILAMENT_DENSITY = 1.24

#: The gap left on each mating face of a printed joint, in millimetres.
#:
#: A joint that is exact in CAD does not go together in plastic: the extruded
#: bead is laid down a little wide of where it was asked for, and two faces that
#: touch in the model interfere in the part. The value is small on purpose --
#: enough to assemble, not enough to rattle -- and it is a *default* rather than
#: a constant because the right figure is a property of the printer and the
#: material, which is why it is saved beside the bed dimensions below.
DEFAULT_JOINT_CLEARANCE = 0.2

#: What each saved measurement has to be to be *usable*, in millimetres and
#: degrees Celsius. Not what is sensible -- what the slicer can act on.
#:
#: One table, read at both ends and for different failures. `cadless/user_settings.py`
#: refuses a value outside it at save time, so the reader is told at the input.
#: `_number` below falls back to the default for one that got in anyway, so a
#: hand-edited file cannot put `1e-09` where the value is used. For most of these
#: that place is a command line; two of them reach no flag at all and are checked
#: on the same terms anyway, because the input check is worth having wherever a
#: value leaves this process. Two tables would drift, and the drift would be
#: invisible until a printer did something odd.
PRINTER_PROFILE_LIMITS: dict[str, tuple[float, float]] = {
    "printer_bed_width": (1.0, 2000.0),
    "printer_bed_depth": (1.0, 2000.0),
    "printer_max_height": (1.0, 2000.0),
    "printer_nozzle_diameter": (0.1, 2.0),
    "printer_filament_diameter": (0.5, 5.0),
    # Roughly PLA at the bottom of the range and a filled filament at the top;
    # anything outside is not a thermoplastic.
    "printer_filament_density": (0.5, 3.0),
    # What a full cartridge holds. Read by nothing that reaches the slicer -- it
    # is here so "needs 12 g" and "98% left" can be said in one unit, and there
    # is deliberately no default, because a guessed capacity turns a helpful
    # number into a confident claim about whether a ten-hour print will survive.
    "printer_cartridge_grams": (1.0, 10000.0),
    # The floor is the physical one: an extruder refuses to move cold, and
    # nothing extrudes near room temperature. Zero is a real answer for a bed
    # (there are printers without a heated one) and not for a nozzle.
    "printer_nozzle_temperature": (150.0, 500.0),
    "printer_bed_temperature": (0.0, 200.0),
    # Reaches no slicer flag either, for the same reason `printer_cartridge_grams`
    # does not: it is told to the model that writes the part, not to the program
    # that slices it. Zero is a real answer -- an exact fit, for somebody who
    # would rather sand than shim -- so only a negative is a mistake. The ceiling
    # is where a joint stops being one: past a couple of millimetres the faces no
    # longer meet and the parts are held by glue alone, which is the joint this
    # setting exists to avoid.
    "printer_joint_clearance": (0.0, 2.0),
}

#: How much hotter the first layer runs than the rest. The default profile
#: already does this (205 then 210), and saving a different filament has to move
#: the first layer with it rather than leaving it on the old constant.
FIRST_LAYER_BONUS_C = 5.0


def fmt(value: float) -> str:
    """A number as a flag value: no trailing ``.0`` on a whole one."""
    whole = int(value)
    return str(whole) if value == whole else str(value)


def _bed_shape(width: float, depth: float) -> str:
    """The four corners PrusaSlicer wants, anticlockwise from the origin."""
    return f"0x0,{fmt(width)}x0,{fmt(width)}x{fmt(depth)},0x{fmt(depth)}"


#: The layers every print is sliced in, in millimetres: the first, then every one
#: after it. Named because the fit check works out where a model's last layer
#: ends from the same two numbers the slicer is told.
FIRST_LAYER_HEIGHT = 0.3

LAYER_HEIGHT = 0.2

#: How far out from a model the skirt is drawn and how wide the first layer's
#: bead is, in millimetres, and how many loops the skirt makes. Each equals the
#: slicer's own default -- the width only while the first layer is 0.3 mm, since
#: the default is 200% of that -- and is given explicitly for the reason every
#: value here is, and named because the room a model leaves the skirt on the bed
#: is worked out from them.
SKIRT_DISTANCE = 6.0

SKIRT_LOOPS = 1

FIRST_LAYER_WIDTH = 0.6

#: The print profile, as explicit flags. These are the values a first print on a
#: 210 x 200 x 195 mm FDM machine with a 0.4 mm nozzle and 1.75 mm PLA wants;
#: they are deliberately conservative rather than fast.
DEFAULT_PROFILE: dict[str, str] = {
    "layer-height": fmt(LAYER_HEIGHT),
    "first-layer-height": fmt(FIRST_LAYER_HEIGHT),
    "first-layer-extrusion-width": fmt(FIRST_LAYER_WIDTH),
    "nozzle-diameter": "0.4",
    "filament-diameter": "1.75",
    "filament-density": fmt(DEFAULT_FILAMENT_DENSITY),
    "temperature": "205",
    "first-layer-temperature": "210",
    "bed-temperature": "60",
    "first-layer-bed-temperature": "60",
    "fill-density": "20%",
    "perimeters": "2",
    "top-solid-layers": "4",
    "bottom-solid-layers": "3",
    "skirts": str(SKIRT_LOOPS),
    "skirt-distance": fmt(SKIRT_DISTANCE),
    "gcode-flavor": "marlin",
    "bed-shape": _bed_shape(DEFAULT_BED_WIDTH, DEFAULT_BED_DEPTH),
    "max-print-height": fmt(DEFAULT_MAX_HEIGHT),
}


@dataclass(frozen=True)
class BuildVolume:
    """What the printer can physically hold, in millimetres."""

    width: float
    depth: float
    height: float


def _number(saved: Mapping[str, Any] | None, field_name: str) -> float | None:
    """A saved value as a usable number, or ``None`` when it is not one.

    Fail closed at the point of use rather than trusting what was validated on
    the way in. ``settings.json`` can be hand-edited, half-written, or left by an
    older build, and the command that reaches a printer has to stay one the
    slicer can act on -- a bed of ``nan`` is not a bed, and a nozzle of ``1e-09``
    is a flag value in scientific notation.

    The range is :data:`PRINTER_PROFILE_LIMITS`, the same one the save path
    refuses on. Whether zero is allowed is a property of the field rather than of
    the caller, so it lives in that table too: a bed at 0 degrees is a printer
    without a heated bed, and a nozzle at 0 is nothing.
    """
    if not saved:
        return None
    raw = saved.get(field_name)
    # `bool` is an `int`, and `True` would otherwise become a 1 mm nozzle.
    if raw is None or isinstance(raw, bool):
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value):
        return None
    low, high = PRINTER_PROFILE_LIMITS[field_name]
    if not low <= value <= high:
        return None
    return value


def _or_default(value: float | None, fallback: float) -> float:
    """``value`` unless it is absent. Written out rather than ``or``.

    ``or`` would also replace a valid zero. When this was written no caller could
    pass one, so it was a trap being removed rather than a bug being fixed; the
    field that would have sprung it has since arrived. ``printer_joint_clearance``
    floors at zero, and zero there is an instruction -- an exact fit -- not an
    absence. Written out, it survives; under ``or`` it would silently become the
    default gap and the parts would come out loose.
    """
    return fallback if value is None else value


def build_volume(saved: Mapping[str, Any] | None = None) -> BuildVolume:
    """The printer's build volume: what the user saved, or the default."""
    return BuildVolume(
        width=_or_default(_number(saved, "printer_bed_width"), DEFAULT_BED_WIDTH),
        depth=_or_default(_number(saved, "printer_bed_depth"), DEFAULT_BED_DEPTH),
        height=_or_default(_number(saved, "printer_max_height"), DEFAULT_MAX_HEIGHT),
    )


@dataclass(frozen=True)
class AssemblySpec:
    """What a turn asking for an assembly has to tell the model about the machine.

    The bed and the clearance travel together because either alone is
    misleading: a part sized to a bed it will not be printed on is as wrong as a
    joint cut to a clearance the printer does not hold. Built once, where the
    turn is, so the prompt cannot end up describing one printer's bed and
    another's tolerance.

    ``requested_mm`` is the one fact here about the model rather than the
    machine: the overall sides the request gave, where it gave any -- one to
    three lengths, in no particular order, because a request may give only a
    length ("400 mm long") and leave the rest to the design. A side it did not
    give is not here at all, rather than filled in, since a filled-in side would
    hold the build to a number nobody asked for. :func:`assembly_spec` never sets
    it, since the machine is the same for every build of a turn and the size is
    stated with a build. It rides on this spec because everything that must know
    it already receives the spec: the brief, the repair the check forces, and the
    check itself.
    """

    volume: BuildVolume
    clearance_mm: float
    requested_mm: tuple[float, ...] | None = None


def requested_phrase(sides: tuple[float, ...]) -> str:
    """A requested size for a sentence: a box where it gives all three sides, else
    the sides it gives, so a brief and a refusal never word one size two ways.
    """
    shown = [fmt(round(side, 1)) for side in sides]
    if len(shown) == 3:
        return " x ".join(shown) + " mm"
    lengths = " and ".join(f"{length} mm" for length in shown)
    return f"{lengths} along {'one side' if len(shown) == 1 else 'two sides'}"


def requested_lengths(value: object) -> tuple[float, ...] | None:
    """``value`` as one to three positive finite lengths, or ``None``.

    The one reading of a requested size, for taking one and for judging a build
    against it: two readings could let a size be taken that cannot be judged,
    which holds a build to nothing while saying it holds it to something. A flag,
    text, an integer too large to be a float, or a fourth length is no size, and
    no error either: a size is an extra a build call may leave out, and a
    malformed one must neither hold the build to a wrong size nor stop it.
    """
    if not isinstance(value, (list, tuple)) or not 1 <= len(value) <= 3:
        return None
    lengths = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            return None
        try:
            length = float(item)
        except OverflowError:
            return None
        if not math.isfinite(length) or length <= 0:
            return None
        lengths.append(length)
    return tuple(lengths)


def assembly_spec(saved: Mapping[str, Any] | None = None) -> AssemblySpec:
    """The build volume and joint clearance the user saved, or the defaults."""
    return AssemblySpec(
        volume=build_volume(saved),
        clearance_mm=_or_default(
            _number(saved, "printer_joint_clearance"), DEFAULT_JOINT_CLEARANCE
        ),
    )


def profile_from_settings(saved: Mapping[str, Any] | None = None) -> dict[str, str]:
    """:data:`DEFAULT_PROFILE`, with whatever the user has saved about their printer.

    Every unset value keeps today's default, which is the whole upgrade path: an
    installation that has never opened Settings goes on producing exactly the
    G-code it produced before any of this existed.
    """
    profile = dict(DEFAULT_PROFILE)
    volume = build_volume(saved)
    profile["bed-shape"] = _bed_shape(volume.width, volume.depth)
    profile["max-print-height"] = fmt(volume.height)

    nozzle = _number(saved, "printer_nozzle_diameter")
    if nozzle is not None:
        profile["nozzle-diameter"] = fmt(nozzle)
    filament = _number(saved, "printer_filament_diameter")
    if filament is not None:
        profile["filament-diameter"] = fmt(filament)
    density = _number(saved, "printer_filament_density")
    if density is not None:
        profile["filament-density"] = fmt(density)
    hot = _number(saved, "printer_nozzle_temperature")
    if hot is not None:
        profile["temperature"] = fmt(hot)
        # Capped at the same ceiling the value itself is held to. Adding the
        # bonus unconditionally put the first layer above a limit the save path
        # calls unusable, which is the guard contradicting itself one line later.
        ceiling = PRINTER_PROFILE_LIMITS["printer_nozzle_temperature"][1]
        profile["first-layer-temperature"] = fmt(min(hot + FIRST_LAYER_BONUS_C, ceiling))
    bed = _number(saved, "printer_bed_temperature")
    if bed is not None:
        profile["bed-temperature"] = fmt(bed)
        profile["first-layer-bed-temperature"] = fmt(bed)
    return profile


def cartridge_grams(saved: Mapping[str, Any] | None = None) -> float | None:
    """What a full cartridge holds, or ``None`` when nobody has said.

    ``None`` is the ordinary answer and the honest one. The printer reports how
    much is left as a *percentage* and never says of what, so without this the
    only true sentence pairs a weight with a proportion; with it both become
    grams and "this print needs more than is left" becomes sayable.
    """
    return _number(saved, "printer_cartridge_grams")
