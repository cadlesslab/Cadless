"""What a build's child asks of the measurement of a finished build.

The child (:mod:`cadless._worker_child`) runs a recipe and bakes its solid, and
a leaf is keyed on that file's whole bytes. This is the part of its work that
does neither: reading the check a caller asks for, deciding how long the
measurement may take, and handing the measurement the parts the build already
made, with what was asked of it. Nothing here is handed the recipe, and what it
returns goes into the report beside the build, never into a solid. So this file
is not among ``cadless.item_key.RUN_AND_BAKE_FILES``, as the measurement and the
check it calls never were, and a change to what is asked of the check -- a new
field of the request handed on, another share of the clock -- moves no key.

It holds no state and reports nothing itself: the child runs as ``__main__``,
so anything here that reached back into the child's module would load a second
copy of it. Each function takes values and returns them, or raises.
"""

from __future__ import annotations

import json
from dataclasses import asdict


def measurement_budget(wall_secs: float, elapsed: float, asked: float | None = None) -> float:
    """How many seconds the assembly measurement may spend.

    A share of the time left rather than of the whole clock: the clock covers the
    build, the measurement and the export together, and a build that already ran
    long would otherwise be pushed past it by the measurement and return nothing.
    With no clock to divide, the fixed budget.

    ``asked`` is a figure the caller set for itself. It is kept where it is the
    smaller and never lengthens the share: the export comes after the
    measurement on the same clock, so a measurement let run past its share can
    leave the files unwritten and the whole build unreported, where one stopped
    at its share says what it did not establish and the files are written. A
    caller that wants longer lengthens the clock. With no clock there is
    nothing to stay inside, and the figure asked for stands.
    """
    from cadless import assembly_measure  # noqa: PLC0415 - lazy: the kernel's, once built

    if wall_secs <= 0:
        return assembly_measure.MEASUREMENT_TIME_BUDGET_SECONDS if asked is None else asked
    share = max(0.0, wall_secs - elapsed) * assembly_measure.MEASUREMENT_TIME_SHARE
    return share if asked is None else min(asked, share)


def read_request(check_file: str):
    """The check request the file at ``check_file`` holds.

    Raises ``OSError`` where the file cannot be read, and ``ValueError`` or
    ``RecursionError`` where what it holds is not a request anyone could act on.
    """
    from cadless.assembly_check import read_check_request  # noqa: PLC0415 - lazy, as above

    with open(check_file, encoding="utf-8") as fh:  # trusted path from parent
        return read_check_request(json.load(fh))


def assembly_measured(
    parts: tuple,
    names: list[str],
    *,
    request,
    check_assembly: bool,
    wall_secs: float,
    elapsed: float,
    scale: float,
) -> dict | None:
    """What the assembly measurement says of ``parts``, or ``None`` where none is made.

    A request asks for the measurement, whatever ``check_assembly`` says. A
    build of one part has no relation to measure and is left alone, unless an
    order was declared for it: whether that order is this build's is then for
    the measurement to say, where saying nothing would leave the caller to take
    silence for agreement. ``parts`` arrive as a tuple, which nothing here can
    add to or reorder: they are the child's, exported after this. ``names`` are the names the build's tree gave, so
    what the measurement could not establish is worded as everything else a
    reader is shown; ``elapsed`` is how long the child has run, and ``scale``
    what the parts were scaled by from the units overlaps are reported in.
    """
    declares = request is not None and request.order is not None
    if not ((check_assembly or request is not None) and (len(parts) > 1 or declares)):
        return None
    from cadless.assembly_measure import measure_assembly  # noqa: PLC0415 - lazy, as above

    budget = measurement_budget(
        wall_secs, elapsed, None if request is None else request.time_budget
    )
    # Handed on only where it was asked, so a measurement nothing was asked of
    # is called as it always was.
    asked: dict = {}
    if declares:
        asked.update(order=request.order, releases=request.releases, binds=request.binds)
        if request.poses is not None:
            asked["poses"] = request.poses
    if request is not None and request.probe_budget is not None:
        asked["probe_budget"] = request.probe_budget
    # A list of its own for the measurement, which takes one: the child's stays
    # as it was whatever is done to this one.
    measured = measure_assembly(list(parts), time_budget=budget, names=names, scale=scale, **asked)
    return asdict(measured)
