"""Cut a part at a plane and join the halves with a joint made by construction.

A part too large for the printer's bed is split into pieces that each fit, and
every seam needs a joint that holds the pieces together and comes apart only the
way the piece goes in. Written by hand, those joints failed in the same few ways:
buried in a pocket closed at both ends, swept across the way the piece goes in,
placed over a hole, built from an extrude read as centred. :func:`split_and_join`
builds the joint from the cut itself instead, so it runs along the axis the piece
goes in, sits only where both cut faces are solid, and fits with the clearance
the printer holds.

Scripts are handed :func:`split_and_join` in the globals :func:`script_namespace`
gives them rather than importing this module, so the import allow-list stays as
it is. Handing a name over is no wall around the module behind it, so this one
is written as if a script could reach whatever it holds: it imports nothing
beyond build123d, the standard library, the printer profile's limits and the
joint sizes it builds to.
"""

from __future__ import annotations

import math
from typing import NamedTuple

from build123d import (
    Align,
    Box,
    Cylinder,
    Edge,
    GeomType,
    Keep,
    Plane,
    Polygon,
    Pos,
    Solid,
    Vector,
    Vertex,
    extrude,
)

from cadless.joint_sizes import (
    DEPTH_PER_ROOT,
    EDGE_PRECISION_MM,
    FLANK_DEGREES,
    PEG_LEAST,
    PEG_MOST,
    ROOT_LEAST,
    ROOT_MOST,
    RUN_LEAST,
    dovetail_reach,
    margin_mm,
    stated_band_mm,
    stated_spot_mm,
)
from cadless.printer_profile import PRINTER_PROFILE_LIMITS

#: Where a peg's flat side stands from its axis, as a share of its radius: enough
#: to stop the halves turning about the peg, little enough to keep most of it.
_FLAT = 0.5
#: Joints per seam, at most: a second, as far from the first as the face allows,
#: shares the load and holds the seam closed at both ends.
_JOINTS_MOST = 2
#: The clearance a printer can hold, in mm: the range a printer profile accepts.
_CLEARANCE_LEAST, _CLEARANCE_MOST = PRINTER_PROFILE_LIMITS["printer_joint_clearance"]
#: Positions sampled across a cut face when looking for room for a joint.
_SAMPLES = 240
#: How far apart, in mm, two sampled runs' ends may be and still be the same run.
_SAME_RUN = 1e-3
#: Steps along each side of a cut face when looking for room for a peg.
_GRID = 24
#: The roomiest grid points moved on to the most room near them: enough for two
#: pegs apart from each other along a wall, without walking every point.
_SPOTS_REFINED = 8
#: Places tried along one band of the cut face, at most, half a joint's reach
#: apart: enough to find room between features near either end without trying
#: every sample.
_POSITIONS_MOST = 9
#: What a dovetail's root is multiplied by each time the half cannot hold it.
_SHRINK = 0.75
#: How far, in mm, a cut or a sampling line is carried past what it crosses --
#: behind the seam, past the half's ends -- so it never stops on a face.
_OVERCUT = 1.0
#: How far past the run it stands on, in mm, a socket may cut through the part as
#: its own opening: enough to come out through a surface a few degrees off square,
#: too little to groove a feature standing in its way, whatever the clearance.
_EXIT = 1.0
#: The share of a volume a boolean may miss or add without it counting.
_VOLUME_SHARE = 1e-6
_EPS = 1e-6


#: The halves ``keep`` may name, in the order the pair returns them.
_KEPT = ("behind", "ahead")


class JoineryError(ValueError):
    """A part could not be split and joined as asked; the message says what to change."""


def script_namespace() -> dict[str, object]:
    """The globals a generated script starts with: the helpers it is handed.

    A new dict on every call, so what one script does to its namespace never
    reaches the next script run in the same process.
    """
    return {"split_and_join": split_and_join}


def split_and_join(
    part,
    plane: Plane | None = None,
    insert_along=None,
    clearance: float | None = None,
    *,
    names: tuple[str, str] | None = None,
    keep: str | None = None,
) -> tuple[Solid, Solid] | Solid:
    """Cut ``part`` at ``plane`` into two solids joined by construction.

    ``insert_along`` is the axis the second half is put on along -- one of the six
    axis directions, the same one every other fit holding it uses. Lying in the
    plane, it gives dovetails swept along it right through the cut face, so their
    sockets are open at both ends; along the plane's normal, it gives pegs, each
    round with one flat side.
    Each joint sits where the cut face is solid along its whole run, its socket
    keeping a margin of ``max(1, 2 * clearance)`` mm from every edge and hole, and
    the socket is the tab grown by ``clearance`` on every side that meets it.

    Returns ``(behind, ahead)``: the half behind the plane's normal, which carries
    the tabs or pegs, and the half the normal points into, which carries the
    sockets. They are labelled from ``names``, or from the part's own label.
    ``keep`` set to ``"behind"`` or ``"ahead"`` returns that half alone, as it
    stands in the pair: how a seam is made as two members of a tree, each a
    recipe that cuts the same part and keeps its own half.

    ``plane``, ``insert_along`` and ``clearance`` are all required. They default
    to ``None`` only so that a call leaving one out is refused like any other
    mistake, with a :class:`JoineryError` naming what to pass: the brief sends a
    script to that message, and Python's own complaint names the argument and
    nothing about what it should be.

    Raises :class:`JoineryError`, saying what to change, when

    - ``part`` is not one solid, or ``plane`` is missing, is not a Plane or
      misses the part;
    - ``clearance`` is missing or outside what a printer holds;
    - ``keep`` is given and names neither half;
    - ``insert_along`` is missing, is not one of the six axis directions, or
      neither lies in the plane nor runs along its normal;
    - a side of the cut comes out in several pieces;
    - no place on the cut face holds a joint, or every socket that would fit
      would cut through the part beyond the cut face;
    - a joint would leave a half in several pieces.

    A failure inside the geometry kernel is not caught: it reaches the script as
    the kernel raised it.
    """
    _check_clearance(clearance)
    if keep is not None and keep not in _KEPT:
        raise JoineryError(f"keep must be 'behind' or 'ahead', or left out for both: got {keep!r}")
    if not isinstance(plane, Plane):
        raise JoineryError(
            "plane must be a Plane, such as Plane(origin=(x, 0, 0), z_dir=(1, 0, 0)) for a "
            f"cut at that x: got {plane!r}"
        )
    axis = _axis(insert_along)
    normal = Vector(plane.z_dir).normalized()
    where = _describe(plane)
    across = abs(axis.dot(normal))
    if _EPS < across < 1 - _EPS:
        raise JoineryError(
            f"{where}: insert_along {_name(axis)} neither lies in the plane nor runs along "
            "its normal; cut on a plane that contains the axis the part goes in along "
            "(for dovetails) or faces it (for pegs)"
        )
    behind, ahead = _halves(_one_solid(part), plane, where)
    section = _section(behind, ahead, plane)
    margin = margin_mm(clearance)
    blocked = placed = False
    if across <= _EPS:
        joints, blocked, placed = _dovetails(section, plane, axis, ahead, clearance, margin)
    else:
        joints = _pegs(section, plane, ahead, clearance, margin)
    if not joints and blocked:
        raise JoineryError(
            f"{where}: wherever a joint fits, its socket along {_name(axis)} would cut a "
            f"groove through the part beyond the cut face, more than {_EXIT:g} mm past "
            "it; insert along another axis, or move the seam"
        )
    if not joints:
        raise JoineryError(
            f"{where}: no place on the cut face is solid enough for a joint: "
            + _room_needed(across, axis, clearance)
            + "; otherwise move the seam, or insert along another axis"
            + ("" if placed else _pegs_instead(across, section, plane, ahead, clearance, margin))
        )
    for tab, socket in joints:
        behind = _single(behind.fuse(tab), where)
        ahead = _single(ahead.cut(socket), where)
    first, second = names or (f"{part.label or 'part'} 1", f"{part.label or 'part'} 2")
    behind.label, ahead.label = first, second
    if keep is not None:
        return behind if keep == "behind" else ahead
    return behind, ahead


def _room_needed(across: float, axis: Vector, clearance: float) -> str:
    """What a joint needs of the cut face, and how a part is made to give it.

    Stated as the whole joint's room -- its least root or diameter with the
    socket's flanks, clearance and margin -- because the root alone with its
    margin read as a far narrower wall than any joint fits, and shells were made
    that thin. Rounded up, so a part made to the figure takes the joint. A hollow
    part is told where its room can be: a wall that thick running along the axis,
    or, only where the part is open on one side, the top or floor opposite the
    opening -- a closed box's top and floor are two runs to a line along the
    axis, and no band.
    """
    along = _name(axis)
    if across <= _EPS:
        band = f"{stated_band_mm(clearance):g}"
        return (
            f"a dovetail along {along} needs a band of the cut face at least {band} mm "
            f"wide that a line along {along} crosses in one unbroken run of at least "
            f"{RUN_LEAST:g} mm, so make the part thicker there: a wall at least {band} mm "
            f"thick running along {along} where the seam crosses it, or, in a part open "
            "on one side, the top or floor opposite the opening, where a line along "
            f"{along} crosses it through its thickness, at least {RUN_LEAST:g} mm thick "
            "and kept whole across it"
        )
    spot = f"{stated_spot_mm(clearance):g}"
    return (
        f"a peg along {along} needs a solid spot of the cut face at least {spot} mm "
        f"across, clear of every edge and hole, so make the part at least {spot} mm "
        "thick there"
    )


def _pegs_instead(across, section, plane, ahead, clearance, margin) -> str:
    """What to add to a refusal of dovetails when pegs would join the same cut face.

    Live, the commonest refusal was a rod or an axle cut across its length but
    given an axis lying in the cut, and "insert along another axis" sent the model
    to the other axis in it. Its face offers no place for a dovetail at all, while
    a shell whose places found no room does, and a shell given the normal leaves
    its parts no order to assemble in -- so the caller asks only where no place
    was found. The axis that takes pegs is named only where pegs fit and the plane
    faces along an axis, and only for a part that goes in that way.
    """
    if across > _EPS:
        return ""
    try:
        normal = _axis(plane.z_dir)
    except JoineryError:
        return ""
    if not _pegs(section, plane, ahead, clearance, margin):
        return ""
    return (
        "; pegs fit this cut face, so if the part goes in along the plane's normal, as a "
        f"rod, an axle or a bar cut across its length does, insert along {_name(normal)}"
    )


def _check_clearance(clearance) -> None:
    if clearance is None:
        raise JoineryError(
            "clearance is missing: pass clearance= with the joint clearance the brief "
            "gives for this printer, in millimetres"
        )
    # A bool is an int to isinstance, and True would pass as a millimetre.
    number = isinstance(clearance, int | float) and not isinstance(clearance, bool)
    if not number or not _CLEARANCE_LEAST <= clearance <= _CLEARANCE_MOST:
        raise JoineryError(
            f"clearance must be a number of millimetres from {_CLEARANCE_LEAST:g} to "
            f"{_CLEARANCE_MOST:g}, the range a printer holds: got {clearance!r}"
        )


def _axis(insert_along) -> Vector:
    """``insert_along`` as a unit vector, refused unless it is one of the six axes."""
    direction = getattr(insert_along, "direction", insert_along)
    try:
        vector = Vector(direction)
    except (TypeError, ValueError):
        vector = None
    if vector is not None and vector.length > _EPS:
        vector = vector.normalized()
        if max(abs(vector.X), abs(vector.Y), abs(vector.Z)) > 1 - _EPS:
            return Vector(round(vector.X), round(vector.Y), round(vector.Z))
    raise JoineryError(
        "insert_along must be one of the six axis directions -- Axis.X, Axis.Y, Axis.Z "
        f"or one of them reversed: got {insert_along!r}"
    )


def _name(axis: Vector) -> str:
    sign = "-" if axis.X + axis.Y + axis.Z < 0 else "+"
    letter = "X" if abs(axis.X) > 0.5 else "Y" if abs(axis.Y) > 0.5 else "Z"
    return sign + letter


def _figure(value: float, places: int) -> str:
    """A coordinate or a length for a sentence: rounded, and never ``-0``."""
    return f"{round(value, places) + 0.0:g}"


def _describe(plane: Plane) -> str:
    origin, normal = Vector(plane.origin), Vector(plane.z_dir).normalized()
    at = ", ".join(_figure(v, 2) for v in (origin.X, origin.Y, origin.Z))
    facing = ", ".join(_figure(v, 2) for v in (normal.X, normal.Y, normal.Z))
    return f"the plane through ({at}) facing ({facing})"


def _one_solid(part) -> Solid:
    if not hasattr(part, "solids"):
        raise JoineryError(
            f"part must be a build123d shape, such as a Box or a Part: got {type(part).__name__}"
        )
    solids = part.solids()
    if len(solids) != 1:
        # Both ways a part comes apart were seen in generated scripts: a pedestal
        # built to stand just above its base, and axle holes wider than the plate
        # they cross. Cutting each solid on its own, as this once advised, leaves
        # such a piece floating, and only the solids' sizes and places say which
        # piece is the one cut off.
        raise JoineryError(
            f"split_and_join cuts one solid at a time, and this part is {len(solids)} "
            f"separate solids: {_solids(solids)}. Either pieces it was built from do not "
            "touch, so a union leaves them apart, or a cut -- a hole, a pocket, a window "
            "-- goes right through it and severs it. Make pieces that belong together "
            "overlap so they fuse into one solid, keep every cut short of severing the "
            "part, and make a piece meant to stay apart a part of its own"
        )
    return solids[0]


#: Solids a refusal describes one by one, the largest first; the rest are counted.
_SOLIDS_NAMED = 4


def _solids(solids) -> str:
    """The largest solids' sizes and centres, for a sentence, and how many more."""
    ranked = sorted(solids, key=lambda solid: solid.volume, reverse=True)
    named = []
    for solid in ranked[:_SOLIDS_NAMED]:
        box = solid.bounding_box()
        size = " x ".join(_figure(v, 1) for v in (box.size.X, box.size.Y, box.size.Z))
        middle = box.center()
        centre = ", ".join(_figure(v, 1) for v in (middle.X, middle.Y, middle.Z))
        named.append(f"{size} mm at ({centre})")
    more = len(ranked) - len(named)
    return "; ".join(named) + (f"; and {more} more" if more else "")


def _halves(solid: Solid, plane: Plane, where: str) -> tuple[Solid, Solid]:
    """The solid's pieces behind and ahead of ``plane``, one each or refused."""
    behind, ahead = [], []
    for found in _solids_in(solid.split(plane, keep=Keep.BOTH)):
        side = plane.to_local_coords(found.center()).Z
        (ahead if side > 0 else behind).append(found)
    if not behind or not ahead:
        raise JoineryError(f"{where} does not cut the part: move it to where the part is")
    for side in (behind, ahead):
        if len(side) > 1:
            raise JoineryError(
                f"{where} leaves one side in {len(side)} pieces; move the plane so each "
                "side stays one piece, or split the pieces apart first"
            )
    return behind[0], ahead[0]


def _solids_in(found):
    """Every solid in what a split returns: a shape, a list of them, or nothing."""
    if found is None:
        return
    if isinstance(found, list | tuple):
        for item in found:
            yield from _solids_in(item)
    else:
        yield from found.solids()


def _volume(shape) -> float:
    """The volume of a boolean's result, which is None where the shapes never meet."""
    return 0.0 if shape is None else shape.volume


def _section(behind: Solid, ahead: Solid, plane: Plane) -> list:
    """The cut face: where the halves meet in ``plane``, the only place a joint can stand.

    Taken from both halves rather than one, because a face of the part that only
    lies flush with the plane has material on one side of it alone, and a joint
    standing there would stand in the air.
    """
    common = []
    for face in _in_plane(behind, plane):
        for other in _in_plane(ahead, plane):
            shared = face & other  # None, an edge or a face, as the two meet
            common.extend(
                found
                for found in (shared.faces() if shared is not None else [])
                if found.area > _EPS
            )
    return common


def _in_plane(solid: Solid, plane: Plane) -> list:
    """The solid's flat faces lying in ``plane``."""
    normal = Vector(plane.z_dir).normalized()
    return [
        face
        for face in solid.faces()
        if face.geom_type == GeomType.PLANE
        and abs(abs(face.normal_at().dot(normal)) - 1) < _EPS
        and abs(plane.to_local_coords(face.center()).Z) < _EPS
    ]


def _single(shape, where: str) -> Solid:
    solids = shape.solids()
    if len(solids) != 1:
        raise JoineryError(
            f"{where}: the joint would leave a half in {len(solids)} pieces; move the seam "
            "to where the cut face is thicker"
        )
    return solids[0]


# --- dovetails: the axis lies in the plane --------------------------------------


class _Site(NamedTuple):
    """A place a dovetail may stand: its centre across the seam, how far its socket
    and margin reach to either side of it at full size, that size, and the run
    along the axis it is swept over."""

    centre: float
    half: float
    root: float
    low: float
    high: float


def _dovetails(section, plane, axis, ahead, clearance, margin):
    """Tabs and sockets for up to two dovetails swept along ``axis``; whether a
    place was given up because its socket would cut the part beyond the cut face;
    and whether the face offered any place at all.

    Positions across the cut face are sampled; where the line along ``axis``
    crosses the face in one run, unbroken by a hole, and the same run at
    neighbouring positions, the face is a band a dovetail can stand in. Places
    are spread along each band rather than kept to its ends, so a band whose
    ends the half cannot hold still takes a joint in between.
    """
    frame = Plane(origin=plane.origin, x_dir=axis, z_dir=Vector(plane.z_dir).normalized())
    sites = []
    for low, high, start, end in _bands(section, frame):
        root = _widest_root(end - start, clearance, margin)
        if root < ROOT_LEAST:
            continue
        half = dovetail_reach(root, clearance + margin)
        for centre in _positions(start + half, end - half, half / 2):
            sites.append(_Site(centre, half, root, low, high))
    extent = _extent(ahead, frame)
    blocked = []

    def make(site, shrunk):
        joint, in_the_way = _dovetail(frame, ahead, site, extent, clearance, margin, shrunk)
        blocked.append(in_the_way)
        return joint

    return _choose(sites, make), any(blocked), bool(sites)


def _widest_root(width: float, clearance: float, margin: float) -> float:
    """The widest dovetail root whose socket, grown by the margin, fits ``width``."""
    root = (width - 2 * dovetail_reach(0.0, clearance + margin)) / (2 * dovetail_reach(1.0, 0.0))
    return min(ROOT_MOST, root)


def _bands(section, frame) -> list[tuple[float, float, float, float]]:
    """Runs of the cut face along the frame's x, as ``(low, high, start, end)``.

    ``low``-``high`` is the run along the axis, the same at every sampled
    position from ``start`` to ``end`` across it. A band's two edges are then
    found by bisection between its last sample and the first one beyond it, so a
    band is as wide as the face it stands on rather than as the samples that
    landed in it: a wall inside a wide face lost up to two steps, and was refused
    at the very width the brief and the refusal state. Between its edges only the
    sampled positions are looked at, so a hole narrower than the step between
    them can lie inside a band: the room check still finds one that reaches into
    the half ahead, and a tab over one that does not bridges it. An edge is
    bisected from the band's last sample, so a gap narrower than a step lying
    between that sample and the edge is stepped over in the same way.
    """
    if not section:
        return []
    corners = [frame.to_local_coords(face).bounding_box() for face in section]
    x0, x1 = min(c.min.X for c in corners), max(c.max.X for c in corners)
    y0, y1 = min(c.min.Y for c in corners), max(c.max.Y for c in corners)
    step = (y1 - y0) / _SAMPLES

    def run_at(across):
        runs = _runs(section, frame, across, x0 - _OVERCUT, x1 + _OVERCUT)
        return runs[0] if len(runs) == 1 and runs[0][1] - runs[0][0] >= RUN_LEAST else None

    def same(run, band) -> bool:
        return (
            band is not None
            and run is not None
            and abs(run[0] - band[0]) < _SAME_RUN
            and abs(run[1] - band[1]) < _SAME_RUN
        )

    bands, current = [], None
    for k in range(_SAMPLES + 1):
        across = y0 + k * step
        run = run_at(across)
        if same(run, current):
            current[3] = across
        else:
            if current is not None:
                bands.append(tuple(current))
            current = [run[0], run[1], across, across] if run is not None else None
    if current is not None:
        bands.append(tuple(current))

    def edge(band, inside: float, outside: float) -> float:
        """The last position from ``inside``, a sample in ``band``, toward
        ``outside``, the next sample past it, where the run is still the band's."""
        while abs(outside - inside) > EDGE_PRECISION_MM:
            middle = (inside + outside) / 2
            if same(run_at(middle), band):
                inside = middle
            else:
                outside = middle
        return inside

    edged = []
    for low, high, start, end in bands:
        if start > y0:
            start = edge((low, high), start, start - step)
        if end < y1:
            end = edge((low, high), end, end + step)
        edged.append((low, high, start, end))
    return [band for band in edged if band[3] > band[2]]


def _runs(section, frame, across, start, end) -> list[tuple[float, float]]:
    """Where the line at ``across``, along the frame's x, lies on the cut face."""
    line = Edge.make_line(
        frame.from_local_coords(Vector(start, across, 0)),
        frame.from_local_coords(Vector(end, across, 0)),
    )
    runs = []
    for face in section:
        hit = face & line
        for edge in hit.edges() if hit is not None else []:
            ends = sorted(frame.to_local_coords(Vector(v)).X for v in edge.vertices())
            if ends[-1] - ends[0] > _EPS:
                runs.append((ends[0], ends[-1]))
    runs.sort()
    merged: list[tuple[float, float]] = []
    for low, high in runs:
        if merged and low <= merged[-1][1] + _EPS:
            merged[-1] = (merged[-1][0], max(high, merged[-1][1]))
        else:
            merged.append((low, high))
    return merged


def _positions(first: float, last: float, step: float) -> list[float]:
    """Centres from ``first`` to ``last``, both ends included, ``step`` or less apart
    until there are as many as a band is given."""
    if last - first <= _EPS:
        return [first]
    count = min(_POSITIONS_MOST - 1, math.ceil((last - first) / step))
    return [first + (last - first) * k / count for k in range(count + 1)]


def _choose(sites, make) -> list:
    """Up to two joints: the first as far out on the face as one can be made, the
    second as far from it as one can be made without their sockets and margins
    meeting -- each full size wherever some place takes one, and smaller only
    where none does.

    ``make(site, shrunk)`` builds a site's joint at full size, or ``shrunk`` below
    it, or returns None where the half cannot hold one; it is called only for the
    sites tried, and at most once for each site and size.
    """
    if not sites:
        return []
    made: dict = {}

    def first_made(candidates):
        for shrunk in (False, True):
            for site in candidates:
                if (site, shrunk) not in made:
                    made[site, shrunk] = make(site, shrunk)
                if made[site, shrunk] is not None:
                    return site, made[site, shrunk]
        return None

    middle = (min(site.centre for site in sites) + max(site.centre for site in sites)) / 2
    found = first_made(sorted(sites, key=lambda site: -abs(site.centre - middle)))
    if found is None:
        return []
    first, joint = found
    apart = [s for s in sites if abs(s.centre - first.centre) >= first.half + s.half]
    second = first_made(sorted(apart, key=lambda s: -abs(s.centre - first.centre)))
    return [joint] if second is None else [joint, second[1]]


def _extent(ahead, frame) -> tuple[float, float]:
    box = frame.to_local_coords(ahead).bounding_box()
    return box.min.X - _OVERCUT, box.max.X + _OVERCUT


def _dovetail(frame, ahead, site, extent, clearance, margin, shrunk):
    """A tab and its socket at ``site`` -- full size, or ``shrunk`` smaller and
    smaller below it -- or None; and whether a size the half held was given up
    for the socket's path.

    The socket runs right through the half along the axis, open at both ends so
    the tab can slide in from either. Just past the run the tab stands on, it
    comes out through the part's surface and cuts its own opening there; further
    on, nothing of the half may lie in its way, or it would cut a groove.
    """
    roots = [site.root]
    if shrunk:
        roots = []
        root = site.root * _SHRINK
        while root >= ROOT_LEAST:
            roots.append(root)
            root *= _SHRINK
    blocked = False
    for root in roots:
        depth = root * DEPTH_PER_ROOT
        outline = _trapezoid(site.centre, root, depth, clearance, _OVERCUT)
        grown = _trapezoid(site.centre, root, depth, clearance + margin, 0.0)
        if not _fills(ahead, _prism(frame, grown, site.low, site.high)):
            continue
        beyond = ((extent[0], site.low - _EXIT), (site.high + _EXIT, extent[1]))
        if any(_meets(ahead, _prism(frame, outline, *ends)) for ends in beyond if _apart(*ends)):
            blocked = True
            continue
        tab = _prism(frame, _trapezoid(site.centre, root, depth, 0.0, 0.0), site.low, site.high)
        return (tab, _prism(frame, outline, *extent)), blocked
    return None, blocked


def _apart(low: float, high: float) -> bool:
    """Whether a stretch from ``low`` to ``high`` has any length to build on."""
    return high - low > _EPS


def _fills(half, room) -> bool:
    """Whether ``room`` lies wholly inside ``half``'s material."""
    return _volume(half & room) >= room.volume * (1 - _VOLUME_SHARE)


def _meets(half, room) -> bool:
    """Whether any of ``half``'s material lies inside ``room``."""
    return _volume(half & room) > room.volume * _VOLUME_SHARE


def _trapezoid(centre: float, root: float, depth: float, grow: float, below: float):
    """A dovetail's outline across the seam: ``(across, into the half ahead)`` corners.

    Grown by ``grow`` on the flanks and the tip, and reaching ``below`` behind the
    seam so a socket cuts cleanly through the face it starts on. Each flank is one
    straight line, ``below`` the seam as much as past it, so a socket's flanks run
    parallel to its tab's and the gap between them is the same at every depth.
    """
    slope = math.tan(math.radians(FLANK_DEGREES))
    side = grow / math.cos(math.radians(FLANK_DEGREES))
    bottom, top = -below, depth + grow
    return [
        (centre - root / 2 - side - bottom * slope, bottom),
        (centre + root / 2 + side + bottom * slope, bottom),
        (centre + root / 2 + side + top * slope, top),
        (centre - root / 2 - side - top * slope, top),
    ]


def _prism(frame, outline, low, high) -> Solid:
    """``outline``, across the seam, swept along the frame's x from ``low`` to ``high``."""
    start = Plane(
        origin=frame.from_local_coords(Vector(low, 0, 0)), x_dir=frame.y_dir, z_dir=frame.x_dir
    )
    return extrude(start * Polygon(*outline, align=None), amount=high - low).solids()[0]


# --- pegs: the axis runs along the plane's normal --------------------------------


def _pegs(section, plane, ahead, clearance, margin):
    """Pegs and their sockets, at most two, where the cut face has room.

    Each peg is round with one flat side, so that one peg alone, all a small face
    may have room for, keeps the halves from turning about it, on no more room
    than a round peg of its size needs.

    Placed from the walked spots first. A first peg walked to a boss's middle can
    crowd out a second the grid points alone had room for, so where the walked
    spots place fewer than two, the grid's own placement is kept if it places
    more: walking never places fewer pegs than the grid did.
    """
    normal = Vector(plane.z_dir).normalized()
    frame = Plane(origin=plane.origin, x_dir=plane.x_dir, z_dir=normal)
    walked, grid = _roomy_spots(section, frame)
    joints = _placed_pegs(walked, frame, ahead, clearance, margin)
    if len(joints) < _JOINTS_MOST:
        from_grid = _placed_pegs(grid, frame, ahead, clearance, margin)
        if len(from_grid) > len(joints):
            joints = from_grid
    return joints


def _placed_pegs(spots, frame, ahead, clearance, margin):
    """Up to two pegs at ``spots``, roomiest first, each apart from those placed."""
    joints, taken = [], []
    for spot, edge in spots:
        radius = min(PEG_MOST / 2, edge - clearance - margin)
        if radius < PEG_LEAST / 2:
            break
        if any(
            (spot - other).length < radius + other_radius + 2 * clearance + margin
            for other, other_radius in taken
        ):
            continue
        made = _peg(frame, ahead, spot, radius, clearance, margin)
        if made is not None:
            joints.append(made)
            taken.append((spot, radius))
        if len(joints) == _JOINTS_MOST:
            break
    return joints


def _roomy_spots(section, frame):
    """Points on the cut face with how far each lies from the face's edge, farthest first.

    Returned twice: walked, and as the grid found them. Each face of the cut is
    sampled on a grid of its own, so a post too small for one grid across the
    whole cut still has points on it. In the walked list the roomiest points,
    and the roomiest of every face, are moved to the most room near them: a wall
    thinner than a grid step has no point on its middle, and was refused at the
    very thickness the brief and the refusal state for a peg.
    """
    found = []
    steps = {}
    for face in section:
        box = frame.to_local_coords(face).bounding_box()
        x0, x1, y0, y1 = box.min.X, box.max.X, box.min.Y, box.max.Y
        steps[id(face)] = max(x1 - x0, y1 - y0) / _GRID
        for i in range(_GRID + 1):
            for j in range(_GRID + 1):
                local = Vector(x0 + (x1 - x0) * i / _GRID, y0 + (y1 - y0) * j / _GRID, 0)
                room = _room_at(face, frame, local)
                if room is not None:
                    found.append((local, room, face))
    found.sort(key=lambda spot: -spot[1])
    seeds = found[:_SPOTS_REFINED]
    for face in section:
        best = next((spot for spot in found if spot[2] is face), None)
        if best is not None and all(best is not seed for seed in seeds):
            seeds.append(best)
    seeded = {id(seed) for seed in seeds}
    walked = [
        _roomiest(face, frame, local, room, steps[id(face)]) for local, room, face in seeds
    ] + [(spot[0], spot[1]) for spot in found if id(spot) not in seeded]
    walked.sort(key=lambda spot: -spot[1])
    return walked, [(local, room) for local, room, _face in found]


def _room_at(face, frame, local) -> float | None:
    """How far the point at ``local`` lies from ``face``'s edges, or None off the face."""
    at = frame.from_local_coords(local)
    point = Vertex(at.X, at.Y, at.Z)
    if point.distance_to(face) >= _EPS:
        return None
    return min(point.distance_to(edge) for edge in face.edges())


def _roomiest(face, frame, local, room, step):
    """The point near ``local`` with the most room on ``face``, and that room.

    Moved a step at a time to whichever neighbour has more room, the step halved
    when none has, down to :data:`EDGE_PRECISION_MM`: on a wall it walks across to
    the middle, and the room it reports is within that precision of the most the
    wall gives.
    """
    while step > EDGE_PRECISION_MM:
        for dx, dy in ((step, 0.0), (-step, 0.0), (0.0, step), (0.0, -step)):
            near = Vector(local.X + dx, local.Y + dy, 0)
            more = _room_at(face, frame, near)
            if more is not None and more > room:
                local, room = near, more
                break
        else:
            step /= 2
    return local, room


def _peg(frame, ahead, spot, radius, clearance, margin):
    """A peg ``radius`` round at ``spot`` and its socket, shortened until the half
    holds them, or None."""
    length = 2 * radius
    while length >= radius:
        peg = _flatted(frame, spot, radius, 0.0, 0.0, length)
        socket = _flatted(frame, spot, radius, clearance, -_OVERCUT, length + clearance)
        room = _flatted(frame, spot, radius, clearance + margin, 0.0, length + clearance + margin)
        if _fills(ahead, room):
            return peg, socket
        length /= 2
    return None


def _flatted(frame, spot, radius, grow, start, end) -> Solid:
    """A round peg ``radius`` round with its flat side toward the frame's +y, grown
    by ``grow`` all round, standing at ``spot`` from ``start`` to ``end`` along the
    frame's z.

    Grown, it is the round grown and the flat moved out by the same amount: a
    little more than the peg grown evenly, at the two corners of the flat only.
    """
    origin = frame.from_local_coords(Vector(spot.X, spot.Y, start))
    base = Plane(origin=origin, x_dir=frame.x_dir, z_dir=frame.z_dir)
    height, outer, flat = end - start, radius + grow, radius * _FLAT + grow
    round_ = Cylinder(outer, height, align=(Align.CENTER, Align.CENTER, Align.MIN))
    cutter = Box(2 * (outer + _OVERCUT), 2 * outer, height + 2 * _OVERCUT)
    past_flat = Pos(0, flat + outer, height / 2) * cutter
    return (base * (round_ - past_flat)).solids()[0]
