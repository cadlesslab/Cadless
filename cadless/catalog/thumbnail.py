"""Catalog item thumbnails: headless mesh-to-PNG rendering (#21).

This runs inside containers with no GL context guarantee, so the
primary in-process renderer is a pure-software rasterizer: it reads the
tessellated geometry straight from a baked STL/OBJ artifact, projects it with a
fixed orthographic isometric camera fitted to the model's bounding box, shades
each facet with a single directional light, and paints depth-sorted polygons
(painter's algorithm) onto a transparent canvas with Pillow. numpy + Pillow are
already runtime dependencies — no GL, no trimesh.

Renderers are chained through :data:`RENDERERS`: a GL-backed renderer can be
prepended later and :func:`render_thumbnail` will fall through to the software
path wherever a GL context is unavailable.
"""

from __future__ import annotations

import io
import struct
import time
from array import array
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from cadless.assembly_tree import MAX_PARTS
from cadless.binary_stl import COUNT, FACET, FACETS_AT, HEADER
from cadless.catalog.manifest import CatalogManifest, step_artifact_path
from cadless.held_files import held_dir, replace
from cadless.mesh_text import coordinates, face_corners, is_face, obj_lines, stl_vertices
from cadless.plain_file import open_plain

# A renderer takes (triangles (n,3,3) float64, out_path, size) and writes a PNG.
# Where the caller bounds the drawing's time it is also handed ``deadline=``, a
# reading of the thread's CPU clock, and stops with DrawingTooLarge past it.
Renderer = Callable[..., None]

DEFAULT_SIZE = 384

#: How many parts one drawing will put together before it refuses.
#:
#: The parts of a build arrive from a caller rather than from anything that
#: counts them, and each is read and placed on its own before any triangle is
#: drawn: a cost the bounds on triangles and time below do not count, which a
#: great many small parts stay within. So their number is held here.
#:
#: Well above what a split is meant to produce -- the generator is asked for the
#: fewest parts that each fit the bed -- so reaching it means something has gone
#: wrong rather than that somebody built an elaborate assembly.
#:
#: A build kept in solids reads each distinct solid once, however many parts
#: place it, and a placement is a copy of a solid read, counted in the triangles
#: drawn: so there it is the solids read that are held to this, and the parts to
#: :data:`~cadless.assembly_tree.MAX_PARTS`, the most a step kept in solids
#: places. A kit of many copies of a few solids is drawn whole. And where the
#: caller bounds what is read of the solids, the triangles drawn and the time,
#: those bounds hold the cost this count stands for, so a kit of more distinct
#: solids than this is drawn as well.
MAX_COMPOSITE_PARTS = 64

#: The most triangles one call draws from: the model's own, however many frames
#: or views draw them again.
#:
#: What the triangles cost that time does not bound is memory, and a call holds
#: the model's triangles once, with one frame's working arrays beside them; the
#: time each frame takes is :data:`DRAWN_MOST_SECONDS`'s. Counted over the frames
#: instead, it refused ordinary builds, a plate with embossed text among them. A
#: caller drawing what a stranger's code built, in a process that serves
#: everyone, passes this as ``most_drawn``.
DRAWN_MOST_TRIANGLES = 200_000

#: The most CPU seconds one call spends drawing, across every frame it draws.
#:
#: A bound on triangles does not bound all of the time: each costs in proportion
#: to the area it covers, which the code that built it chooses, so a few made to
#: fill the frame cost what a great many small ones do. The same caller passes
#: this as ``most_seconds``. Counted on the drawing thread's own CPU clock
#: rather than the wall's, so a busy machine does not refuse a drawing that
#: would have fit. It is read while painting and between frames, so a call can
#: run past it by what preparing one frame takes.
DRAWN_MOST_SECONDS = 20.0

#: How many triangles are painted between readings of the clock: few enough that
#: a drawing stops soon after its time, enough that reading costs nothing beside
#: the painting.
_CLOCK_EVERY = 64

_Z_AXIS = np.array([0.0, 0.0, 1.0])
_Y_AXIS = np.array([0.0, 1.0, 0.0])

# Camera directions, Z-up, each pointing from the model toward the camera. The
# names are shared with the interactive viewport's own view vocabulary so one
# word means one orientation across the product; the vectors are not, because
# that viewport works in a Y-up space. A mirror test holds the names together.
VIEW_EYES: dict[str, tuple[float, float, float]] = {
    "iso": (1.0, -1.0, 0.75),
    "front": (0.0, -1.0, 0.0),
    "back": (0.0, 1.0, 0.0),
    "left": (-1.0, 0.0, 0.0),
    "right": (1.0, 0.0, 0.0),
    "top": (0.0, 0.0, 1.0),
    "bottom": (0.0, 0.0, -1.0),
}

# The order a caller takes views in as its count rises: the three principal
# faces first, then the corner that shows how they meet, then the far sides,
# which repeat a silhouette already seen and only earn their cost on a part
# whose back differs from its front.
VIEW_ORDER: tuple[str, ...] = ("front", "right", "top", "iso", "back", "left", "bottom")

# Four is where this starts rather than a measured optimum — the count is a
# setting, and this is the prefix it selects by default.
DEFAULT_VIEWS: tuple[str, ...] = VIEW_ORDER[:4]

# Mesh artifact kinds the renderer can read, in preference order, and where an
# item's thumbnail lands relative to its own directory.
_THUMBNAIL_SOURCES = ("stl", "obj", "glb")
# The kind a step kept in solids keeps its meshes under, one file per solid.
_KEPT_KIND = "solid_glb"
_THUMBNAIL_REL = "artifacts/thumbnail.png"
_SUPERSAMPLE = 2  # draw at 2x then downscale for cheap antialiasing
_MARGIN = 0.08  # bbox-fit margin as a fraction of the canvas
_BASE_RGB = np.array([116, 150, 185], dtype=np.float64)  # steel blue-gray


# --------------------------------------------------------------------------- #
# mesh loading
# --------------------------------------------------------------------------- #


class MeshesTooLarge(ValueError):
    """Meshes past a bound on what is read of them, refused before any is read."""


class DrawingTooLarge(ValueError):
    """A drawing past a bound: on its triangles or on its parts, refused before
    any is drawn; on its CPU time, stopped part-way."""


def hold_drawn(count: int, most_drawn: int | None) -> None:
    """Raise :class:`DrawingTooLarge` where ``count`` triangles to draw are past ``most_drawn``."""
    if most_drawn is not None and count > most_drawn:
        raise DrawingTooLarge(f"{count} triangles to draw, past {most_drawn}")


def drawing_deadline(most_seconds: float | None) -> float | None:
    """The reading of this thread's CPU clock past which a drawing begun now stops,
    or ``None`` where ``most_seconds`` sets no bound."""
    return None if most_seconds is None else time.thread_time() + most_seconds


def hold_time(deadline: float | None, doing: str) -> None:
    """Raise :class:`DrawingTooLarge` where this thread's CPU clock is past ``deadline``."""
    if deadline is not None and time.thread_time() > deadline:
        raise DrawingTooLarge(f"past its time {doing}")


def load_meshes(
    paths: Sequence[Path | str],
    *,
    most_bytes: int | None = None,
    most_drawn: int | None = None,
    deadline: float | None = None,
) -> list[np.ndarray]:
    """The triangles of each of ``paths``, read as :func:`load_mesh` reads one.

    ``deadline``, given, is a reading of :func:`drawing_deadline`, held before
    each file is read.

    ``most_bytes``, given, is weighed before any is read: paths that list more
    than that between them raise :class:`MeshesTooLarge`. Each is then read to
    no more than it lists, since a file can hold more than it lists, so what is
    read is held to the bound weighed. ``most_drawn``, given, is held across
    them all, as :func:`load_mesh` holds it on one.
    """
    paths = [Path(path) for path in paths]
    listed: list[int | None] = [None] * len(paths)
    if most_bytes is not None:
        # Not through a link: :func:`_read` refuses one, and following it here would
        # raise before that refusal for a link that points nowhere.
        listed = [_listed(path) for path in paths]
        if sum(listed) > most_bytes:
            raise MeshesTooLarge(f"{len(paths)} meshes of {sum(listed)} bytes, past {most_bytes}")
    meshes: list[np.ndarray] = []
    for path, size in zip(paths, listed, strict=True):
        hold_time(deadline, "reading the meshes")
        left = None if most_drawn is None else most_drawn - sum(len(mesh) for mesh in meshes)
        meshes.append(load_mesh(path, most_bytes=size, most_drawn=left))
    return meshes


def load_placed_meshes(
    solids: Sequence[Path | str],
    placed: Sequence[tuple[int, Sequence[float]]],
    *,
    most_bytes: int | None = None,
    most_drawn: int | None = None,
    deadline: float | None = None,
) -> list[np.ndarray]:
    """The triangles of each part of a build kept in solids, placed as the build placed it.

    ``solids`` are the build's kept meshes in the solids' order; ``placed`` gives
    each part's solid and its twelve-number location, as
    :func:`~cadless.artifact_kinds.placements` reads them. Each solid is read
    once, as :func:`load_meshes` reads it, however many parts place it, and only
    the solids some part places. ``most_drawn``, given, is held over every
    placement, each a copy of its solid, before any copy is made: a few parts
    placing one large solid again and again would otherwise build far more than
    any file holds. Past :data:`~cadless.assembly_tree.MAX_PARTS` parts it
    raises :class:`DrawingTooLarge` before reading anything, and so it does past
    :data:`MAX_COMPOSITE_PARTS` distinct solids placed unless ``most_bytes``,
    ``most_drawn`` and ``deadline`` are all given: one left out leaves a cost
    of reading many solids open. ``deadline`` is a reading of
    :func:`drawing_deadline`, held before each solid is read and while the
    parts are placed, so reading and placing are on the clock the drawing is.
    """
    from cadless.mesh_files import placed as moved  # noqa: PLC0415 - as the glb reader

    if len(placed) > MAX_PARTS:
        raise DrawingTooLarge(f"too many parts to draw together: {len(placed)} > {MAX_PARTS}")
    used = sorted({solid for solid, _ in placed})
    bounded = most_bytes is not None and most_drawn is not None and deadline is not None
    if not bounded and len(used) > MAX_COMPOSITE_PARTS:
        raise DrawingTooLarge(
            f"too many solids to draw together: {len(used)} > {MAX_COMPOSITE_PARTS}"
        )
    if any(not 0 <= solid < len(solids) for solid in used):
        raise ValueError("a part places a solid that is not kept")
    read = dict(
        zip(
            used,
            load_meshes(
                [solids[solid] for solid in used],
                most_bytes=most_bytes,
                most_drawn=most_drawn,
                deadline=deadline,
            ),
            strict=True,
        )
    )
    hold_drawn(sum(len(read[solid]) for solid, _ in placed), most_drawn)
    meshes = []
    for number, (solid, location) in enumerate(placed):
        if number % _CLOCK_EVERY == 0:
            hold_time(deadline, "placing the parts")
        meshes.append(moved(read[solid].reshape(-1, 3), location).reshape(-1, 3, 3))
    return meshes


def load_mesh(
    path: Path, *, most_bytes: int | None = None, most_drawn: int | None = None
) -> np.ndarray:
    """Triangles of an STL, OBJ or GLB file as an ``(n, 3, 3)`` float array.

    Raises ``ValueError`` for a file past ``most_bytes``, having read at most a
    byte past it: the bound is held on what is read rather than on the size
    the file lists, which a file can hold more than. Raises it too for anything
    but a plain file, a link included, before reading any of it, and for a file
    that is not a mesh, naming the file by its name alone. Past ``most_drawn``
    triangles, or the corners that many could use, it raises
    :class:`DrawingTooLarge` as soon as the count passes, having built no more:
    a few bytes of text can make a great many triangles, so a bound on bytes
    does not bound what they make.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".stl":
        parse = _load_stl
    elif suffix == ".obj":
        parse = _load_obj
    elif suffix == ".glb":
        parse = _load_glb
    else:
        raise ValueError(f"unsupported mesh format for thumbnails: {path.name}")
    data = _read(path, most_bytes)
    try:
        return parse(data, most_drawn)
    except DrawingTooLarge:
        raise
    except (ValueError, IndexError, OverflowError, struct.error):
        # Not the parser's own words: they quote the text it could not read,
        # which is the built code's to choose and as long as the file.
        raise ValueError(f"{path.name} is not a mesh this can read") from None


def _listed(path: Path) -> int:
    try:
        return path.lstat().st_size
    except OSError as exc:
        raise ValueError(f"{path.name} cannot be read: {exc.strerror}") from None


def _read(path: Path, most_bytes: int | None) -> bytes:
    # A file that cannot be opened is named by its name, as every refusal here
    # is: the error's own words carry where it is.
    try:
        held = open_plain(path)
    except OSError as exc:
        raise ValueError(f"{path.name} cannot be read: {exc.strerror}") from None
    with held as mesh:
        data = mesh.read() if most_bytes is None else mesh.read(most_bytes + 1)
    if most_bytes is not None and len(data) > most_bytes:
        raise ValueError(f"{path.name} is past {most_bytes} bytes, too large to draw")
    return data


def _past(most_drawn: int) -> DrawingTooLarge:
    return DrawingTooLarge(f"more than {most_drawn} triangles to draw")


# The text formats' numbers are kept in flat arrays: held as lists of numbers, a
# file made objects many times its own size.


def _load_stl(data: bytes, most_drawn: int | None) -> np.ndarray:
    # ASCII STLs start with "solid" and actually contain facet syntax; binary
    # headers may also start with "solid", so require the keyword too.
    if data[:5].lower() == b"solid" and b"facet" in data:
        corners = array("d")
        for line in stl_vertices(data):
            if most_drawn is not None and len(corners) >= 9 * most_drawn:
                raise _past(most_drawn)
            corners.extend(coordinates(line))
        return np.frombuffer(corners, dtype=np.float64).reshape(-1, 3, 3)
    if len(data) < FACETS_AT:
        raise ValueError("shorter than an STL header")
    (count,) = COUNT.unpack_from(data, HEADER)
    hold_drawn(count, most_drawn)
    facets = np.frombuffer(data, dtype=FACET, count=count, offset=FACETS_AT)
    return facets["corners"].astype(np.float64)


def _load_glb(data: bytes, most_drawn: int | None) -> np.ndarray:
    # A stored mesh, read back into the build's frame as the other formats are in.
    from cadless.mesh_files import MeshTooLarge, glb_mesh  # noqa: PLC0415

    # Bounded whatever the caller asked: a stored file's claims are a stranger's.
    most = DRAWN_MOST_TRIANGLES if most_drawn is None else most_drawn
    try:
        points, triangles = glb_mesh(data, most_triangles=most)
    except MeshTooLarge:
        raise _past(most) from None
    return points[triangles]


def _load_obj(data: bytes, most_drawn: int | None) -> np.ndarray:
    verts = array("d")
    tris = array("q")
    for line in obj_lines(data):
        if not is_face(line):
            # No more corners than the triangles drawn could use.
            if most_drawn is not None and len(verts) >= 9 * most_drawn:
                raise _past(most_drawn)
            verts.extend(coordinates(line))
        else:
            # Fan-triangulated as the corners are read, so a face is counted
            # before it is built.
            count = len(verts) // 3
            corners = face_corners(data, line, count)
            first = next(corners, None)
            previous = next(corners, None)
            for corner in corners:
                if most_drawn is not None and len(tris) >= 3 * most_drawn:
                    raise _past(most_drawn)
                tris.extend((first, previous, corner))
                previous = corner
    if not tris:
        return np.empty((0, 3, 3), dtype=np.float64)
    points = np.frombuffer(verts, dtype=np.float64).reshape(-1, 3)
    return points[np.frombuffer(tris, dtype=np.int64).reshape(-1, 3)]


# --------------------------------------------------------------------------- #
# software renderer (the headless-safe primary path)
# --------------------------------------------------------------------------- #


def _view_basis(view: str) -> np.ndarray:
    """Rows: right / up / toward-camera for one named Z-up view."""
    try:
        eye = np.array(VIEW_EYES[view], dtype=np.float64)
    except KeyError:
        known = ", ".join(sorted(VIEW_EYES))
        raise ValueError(f"unknown view {view!r} (known: {known})") from None
    eye /= np.linalg.norm(eye)
    # cross(Z, eye) collapses to the zero vector when the camera looks straight
    # down the Z axis — precisely the top and bottom views. Swapping the
    # reference axis for those keeps the basis defined instead of dividing by
    # zero and rendering a frame of NaN.
    reference = _Y_AXIS if abs(float(eye @ _Z_AXIS)) > 0.999 else _Z_AXIS
    right = np.cross(reference, eye)
    right /= np.linalg.norm(right)
    return np.stack([right, np.cross(eye, right), eye])


def isometric_basis() -> np.ndarray:
    """The isometric basis — the camera a single-image render uses."""
    return _view_basis("iso")


# The light is fixed in **world** space, so a facet's shade is a property of the
# facet rather than of the camera. Held in view space it rotates with the eye:
# every view is then lit identically relative to its own camera, which strips
# the set of the one cue that tells two views apart when their silhouettes
# agree. The value is the view-space vector the single isometric render used,
# mapped back out through that view's own basis, so the isometric view keeps the
# same light direction it always had while every other view gains a cue. The
# mapping is exact in algebra and within a rounding step in floating point.
_WORLD_LIGHT = np.array([-0.25, 0.45, 0.86]) @ _view_basis("iso")
_WORLD_LIGHT /= np.linalg.norm(_WORLD_LIGHT)


# Lines along a model's creases, for a reader who has to find an edge. A flat-shaded
# facet takes its colour from its angle to the light alone, so faces that point the
# same way, such as a counterbore's floor and the face it is cut into, come out one
# colour and the step between them vanishes; a narrow strip such as a small chamfer
# can come out within a shade of the faces beside it. A crease is where two facets
# meet at more than this angle, read without regard to which way a facet is wound,
# as the shading is, so a fold sharper than this angle the other way, a knife edge,
# is left to the outline. The facets that tessellate a curved surface meet at far
# less, so a cylinder keeps its smooth look.
_CREASE_DEGREES = 35.0
_EDGE_RGBA = (40, 52, 66, 255)
# Corners are welded on a grid this many steps across the mesh's largest side: fine
# enough to keep a small feature's corners apart, coarse enough to join the copies of
# one corner that separate facets carry.
_WELD_STEPS = 1e6
# One pixel of line width per this many canvas pixels, so a line keeps about the
# same weight relative to the picture, down to a one-pixel floor at small sizes.
_CANVAS_PER_LINE_PIXEL = 512


def _creases(tris: np.ndarray, normals: np.ndarray) -> np.ndarray:
    """Which of each facet's three edges lies on a crease, as an ``(n, 3)`` mask.

    Edge ``k`` runs from corner ``k`` to corner ``(k + 1) % 3``. Facets are matched
    by the corners they share once coinciding corners are welded; an edge that no
    other facet shares, or more than one does, counts as a crease too. A facet with
    no area has no direction to compare, so it is left out of the matching and none
    of its edges is drawn: counted in, it would turn the flat edge it lies along
    into a crease.
    """
    lines = np.zeros((len(tris), 3), dtype=bool)
    kept = np.nonzero(np.linalg.norm(normals, axis=1) > 0)[0]
    if len(kept) == 0:
        return lines
    corners = tris[kept].reshape(-1, 3)
    span = max(float(np.ptp(corners, axis=0).max()), 1e-9)
    _, ids = np.unique(np.round(corners / span * _WELD_STEPS), axis=0, return_inverse=True)
    ids = ids.reshape(-1, 3)
    edges = np.sort(np.stack([ids[:, [0, 1]], ids[:, [1, 2]], ids[:, [2, 0]]], axis=1), axis=2)
    _, group, counts = np.unique(
        edges.reshape(-1, 2), axis=0, return_inverse=True, return_counts=True
    )
    group = group.reshape(-1)
    facet = np.repeat(kept, 3)
    order = np.argsort(group, kind="stable")
    starts = np.searchsorted(group[order], np.arange(len(counts)))
    crease = counts != 2
    pairs = np.nonzero(counts == 2)[0]
    first, second = facet[order[starts[pairs]]], facet[order[starts[pairs] + 1]]
    cosine = np.abs(np.einsum("ij,ij->i", normals[first], normals[second]))
    crease[pairs] = cosine < np.cos(np.radians(_CREASE_DEGREES))
    lines[kept] = crease[group].reshape(-1, 3)
    return lines


def projected_extent(tris: np.ndarray, basis: np.ndarray) -> float:
    """The larger screen-space side of the bbox this view projects onto."""
    return projected_window((tris,), basis)[0]


def projected_centre(tris: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """The middle of that bbox, as the screen-space point to centre on."""
    return projected_window((tris,), basis)[1]


def projected_window(
    drawings: Iterable[np.ndarray], basis: np.ndarray, *, deadline: float | None = None
) -> tuple[float, np.ndarray]:
    """:func:`projected_extent` and :func:`projected_centre` of ``drawings`` taken
    together, read one at a time so that only one is ever held.

    Past ``deadline``, as :func:`drawing_deadline` gives it, this raises
    :class:`DrawingTooLarge` after the drawing it was reading: fitting a window to
    many frames is part of drawing them, and costs as making each does.
    """
    lo = hi = None
    for tris in drawings:
        xy = (tris.reshape(-1, 3) @ basis.T)[:, :2]
        low, high = xy.min(axis=0), xy.max(axis=0)
        lo = low if lo is None else np.minimum(lo, low)
        hi = high if hi is None else np.maximum(hi, high)
        if deadline is not None and time.thread_time() > deadline:
            raise DrawingTooLarge("drawing stopped fitting its frames, past its time")
    if lo is None or hi is None:
        raise ValueError("no drawing to fit a window to")
    return float(max((hi - lo).max(), 1e-9)), (lo + hi) / 2


def _rasterize(
    tris: np.ndarray,
    size: int,
    basis: np.ndarray,
    extent: float,
    centre: np.ndarray | None = None,
    *,
    edges: bool = False,
    deadline: float | None = None,
) -> Image.Image:
    """Project, shade and paint the triangles at a caller-chosen scale.

    ``centre`` is the projected point the canvas is centred on. Left unset it is
    this drawing's own middle, which is right for a set of views of one object.
    Passing one shared across several drawings is what holds a *changing* subject
    still: a shared extent alone keeps each part the same size while letting the
    whole picture slide as the subject grows.

    ``edges`` draws each facet's creases with it, in the same far-to-near order,
    so a nearer facet paints over a crease behind it just as it does over a farther
    face. Facets are ordered by their centres, so in an oblique view a crease can
    show where that order is wrong, as a face can.

    ``deadline``, given, is the reading of this thread's CPU clock past which
    painting stops with :class:`DrawingTooLarge`.
    """
    view = (tris.reshape(-1, 3) @ basis.T).reshape(-1, 3, 3)
    xy, depth = view[..., :2], view[..., 2].mean(axis=1)

    lo, hi = xy.reshape(-1, 2).min(axis=0), xy.reshape(-1, 2).max(axis=0)
    canvas = size * _SUPERSAMPLE
    scale = canvas * (1 - 2 * _MARGIN) / extent
    screen = (xy - ((lo + hi) / 2 if centre is None else centre)) * scale
    screen[..., 1] *= -1  # image y grows downward
    screen += canvas / 2

    # flat Lambert shading from the facet normals (abs: no backface culling)
    a, b = tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]
    normals = np.cross(a, b)
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, lengths, out=np.zeros_like(normals), where=lengths > 0)
    shade = 0.35 + 0.65 * np.abs(normals @ _WORLD_LIGHT)
    colors = np.clip(_BASE_RGB * shade[:, None], 0, 255).astype(np.uint8)

    lines = _creases(tris, normals) if edges else None
    width = max(1, round(canvas / _CANVAS_PER_LINE_PIXEL))
    img = Image.new("RGBA", (canvas, canvas), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    for painted, i in enumerate(np.argsort(depth)):  # farthest first
        if deadline is not None and painted % _CLOCK_EVERY == 0 and time.thread_time() > deadline:
            raise DrawingTooLarge(
                f"drawing stopped {painted} triangles into a frame, past its time"
            )
        r, g, bl = colors[i]
        draw.polygon([tuple(p) for p in screen[i]], fill=(int(r), int(g), int(bl), 255))
        if lines is not None:
            for k in np.nonzero(lines[i])[0]:
                start, end = screen[i][k], screen[i][(k + 1) % 3]
                draw.line([tuple(start), tuple(end)], fill=_EDGE_RGBA, width=width)
    return img.resize((size, size), Image.LANCZOS)


def render_software(
    tris: np.ndarray,
    out_path: Path,
    size: int,
    *,
    basis: np.ndarray | None = None,
    extent: float | None = None,
    deadline: float | None = None,
) -> None:
    """Orthographic bbox-fitted shaded render via numpy + Pillow (no GL).

    ``basis``, ``extent`` and ``deadline`` are keyword-only with defaults so this
    keeps satisfying the three-argument :data:`Renderer` contract. Passing an
    ``extent`` measured across several views is what makes a set of frames
    share one scale instead of each filling its own.
    """
    drawn = render_bytes(tris, size, basis=basis, extent=extent, deadline=deadline)
    # The directory is the caller's, which may be one an operator named, a link
    # of theirs included, so it is resolved once and held; the picture's name
    # in it is replaced, never followed.
    out = Path(out_path)
    with held_dir(out.parent.resolve()) as held:
        replace(held, out.name, drawn)


def render_bytes(
    tris: np.ndarray,
    size: int,
    *,
    basis: np.ndarray | None = None,
    extent: float | None = None,
    centre: np.ndarray | None = None,
    edges: bool = False,
    deadline: float | None = None,
) -> bytes:
    """One orthographic frame as PNG bytes.

    The same render as :func:`render_software` without a file in the middle, for
    callers that hand the bytes on rather than keeping them. Both go through here
    so a frame written to disk and one sent onward cannot come out different.
    ``deadline`` is :func:`drawing_deadline`'s reading, shared by every frame of
    one drawing so that their time is held together.
    """
    if tris.size == 0:
        raise ValueError("mesh has no triangles")
    basis = isometric_basis() if basis is None else basis
    extent = projected_extent(tris, basis) if extent is None else extent
    buf = io.BytesIO()
    _rasterize(tris, size, basis, extent, centre, edges=edges, deadline=deadline).save(
        buf, format="PNG"
    )
    return buf.getvalue()


def render_views(
    mesh: Path | str | Sequence[Path | str],
    views: Sequence[str] = DEFAULT_VIEWS,
    size: int = DEFAULT_SIZE,
    *,
    edges: bool = False,
    most_bytes: int | None = None,
    most_drawn: int | None = None,
    most_seconds: float | None = None,
) -> list[tuple[str, bytes]]:
    """Render ``mesh`` once per named view, as ``(view, PNG bytes)``.

    Several paths are drawn as **one subject**, not one picture each. The parts
    of a multi-part build are exported in the positions they hold in the
    assembled model, so their triangles concatenated *are* that model and
    nothing here has to move any of them. That is also why this does not reach
    for the assembly guide's composer, which offsets each mesh: this is its
    zero-offset case, and that module is a consumer of this one.

    Every frame is fitted to one extent measured across the whole set, so a
    reader can compare them as one object; fitted per view each would fill its
    own frame and the same edge would appear at a different size in each. A set
    of parts shares that extent as well, so none is sized against its own bounds
    rather than the model's. With ``edges`` every frame also carries the creases
    as lines, found across all the parts together.
    ``most_bytes``, given, bounds what is read of the meshes, as
    :func:`load_meshes` holds it; ``most_drawn`` the triangles read, which every
    view draws from, as it is what drawing holds in memory however many views
    there are; and ``most_seconds`` the CPU time spent painting them: a caller
    drawing what a stranger's code built, in a process that serves others,
    passes all three.

    Raises ``ValueError`` for an unknown view name, an unloadable mesh, more
    parts than :data:`MAX_COMPOSITE_PARTS`, meshes past ``most_bytes``, or
    triangles past ``most_drawn``, before any frame is drawn, and for painting
    past ``most_seconds``, part-way; the bounds held as
    :class:`DrawingTooLarge` or :class:`MeshesTooLarge`. A caller that reads a
    refusal as "not drawn" rather than as a failure gets the right behaviour
    from every one.
    """
    if isinstance(mesh, str | Path):
        (tris,) = load_meshes([mesh], most_bytes=most_bytes, most_drawn=most_drawn)
    else:
        parts = list(mesh)
        if not parts:
            raise ValueError("no mesh to render")
        if len(parts) > MAX_COMPOSITE_PARTS:
            # Counted before loading: the point is not to read them either.
            raise DrawingTooLarge(
                f"too many parts to draw together: {len(parts)} > {MAX_COMPOSITE_PARTS}"
            )
        tris = np.concatenate(load_meshes(parts, most_bytes=most_bytes, most_drawn=most_drawn))
    if tris.size == 0:
        raise ValueError("no triangles to draw")
    bases = [(name, _view_basis(name)) for name in views]
    if not bases:
        return []
    extent = max(projected_extent(tris, basis) for _, basis in bases)
    deadline = drawing_deadline(most_seconds)
    return [
        (
            name,
            render_bytes(tris, size, basis=basis, extent=extent, edges=edges, deadline=deadline),
        )
        for name, basis in bases
    ]


# GL-capable renderers can be prepended here; the software one always works.
RENDERERS: list[Renderer] = [render_software]


def render_thumbnail(
    mesh_path: Path,
    out_path: Path,
    size: int = DEFAULT_SIZE,
    *,
    most_bytes: int | None = None,
    most_drawn: int | None = None,
    most_seconds: float | None = None,
) -> Path:
    """Render ``mesh_path`` to a ``size``x``size`` PNG at ``out_path``.

    Tries each renderer in :data:`RENDERERS` in order and returns on the first
    success; raises ``RuntimeError`` when every renderer fails (with each
    failure noted) and ``ValueError`` for unloadable/empty meshes, and for a
    file past ``most_bytes``, having read at most a byte past it, or one of more
    triangles than ``most_drawn``, before drawing any. Past ``most_seconds`` of
    painting it raises :class:`DrawingTooLarge` too, from the renderer, which is
    handed the deadline only where there is one: a renderer written to the
    three-argument contract is still called as it was wherever no time is
    bounded; where one is, it must take ``deadline=``, or it fails and the next
    renderer draws.
    """
    tris = load_mesh(Path(mesh_path), most_bytes=most_bytes, most_drawn=most_drawn)
    return _render_triangles(tris, out_path, size, most_seconds, mesh_path)


def _render_triangles(
    tris: np.ndarray,
    out_path: Path,
    size: int,
    most_seconds: float | None,
    what: object,
    *,
    deadline: float | None = None,
) -> Path:
    """Draw ``tris`` to ``out_path`` through the first renderer that can, as
    :func:`render_thumbnail` does; ``what`` names the drawing in a refusal.
    ``deadline``, given, is the clock already running for this drawing, held in
    place of one begun here from ``most_seconds``."""
    if tris.size == 0:
        raise ValueError(f"mesh has no triangles: {what}")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if deadline is None:
        deadline = drawing_deadline(most_seconds)
    bounded = {} if deadline is None else {"deadline": deadline}
    failures: list[str] = []
    for renderer in RENDERERS:
        try:
            renderer(tris, out_path, size, **bounded)
            return out_path
        except DrawingTooLarge:
            # Past its time, not failed: the next renderer would only take more.
            raise
        except Exception as exc:  # noqa: BLE001 — chain to the next renderer
            failures.append(f"{getattr(renderer, '__name__', renderer)}: {exc}")
    raise RuntimeError(f"every thumbnail renderer failed for {what}: {'; '.join(failures)}")


def render_item_thumbnail(
    item_dir: Path,
    manifest: CatalogManifest,
    *,
    most_bytes: int | None = None,
    most_drawn: int | None = None,
    most_seconds: float | None = None,
) -> str | None:
    """Render an item's thumbnail from its final step's mesh artifact (#21).

    Reads what an item already has rather than producing it: it is handed an
    item whose meshes are written, and never executes anything. That is why
    this survived the move of the authoring stack to the private pipeline — it
    belongs to the reading side.

    **A step kept in solids is drawn whole**: each part is its solid's kept
    mesh, placed where the part sits, within ``most_bytes`` read of the solids
    and ``most_drawn`` triangles over every placement, and with reading and
    placing them inside ``most_seconds`` as the painting is. ``None`` where any
    solid's file is missing.

    **Any other step draws one part.** A step built as several parts holds several meshes
    of a kind, and the picture is of the first of them: the part the kind's
    bare key names. A picture of one part still shows a reader something true
    about the model, where a size or a volume taken from one part would be wrong
    for the whole -- so a picture can answer where a measurement has to decline.
    A listing needs one, and refusing an item over its preview would be the
    worse failure.

    The renderer chain is headless-safe (software rasterizer primary), so this
    works in containers with no GL context. Returns the manifest-relative PNG
    path, or ``None`` when no stl, obj or glb of the final step has its
    first part's file present. Raises ``ValueError`` before reading anything
    when the mesh path the manifest names does not stay inside the item, and
    whatever :func:`render_thumbnail` raises when a file that is present cannot
    be drawn. ``most_bytes``, ``most_drawn`` and ``most_seconds`` reach
    :func:`render_thumbnail`.
    """
    if not manifest.steps:
        return None
    final = manifest.steps[-1]
    item = Path(item_dir).resolve()
    parts = final.artifact_parts()
    if final.placements is not None:
        # A step kept in solids holds no part of its own to stand for it: it is
        # drawn whole, each part its solid's mesh placed where the part sits.
        # The clock starts before the solids are looked for: there may be as
        # many as there are parts.
        deadline = drawing_deadline(most_seconds)
        solids = [step_artifact_path(item, final, key) for key in parts.get(_KEPT_KIND, [])]
        if not solids or not all(path.exists() for path in solids):
            return None
        tris = np.concatenate(
            load_placed_meshes(
                solids,
                [(placing.solid, placing.location) for placing in final.placements],
                most_bytes=most_bytes,
                most_drawn=most_drawn,
                deadline=deadline,
            )
        )
        _render_triangles(
            tris,
            item_dir / _THUMBNAIL_REL,
            DEFAULT_SIZE,
            most_seconds,
            "the parts",
            deadline=deadline,
        )
        return _THUMBNAIL_REL
    for kind in _THUMBNAIL_SOURCES:
        keys = parts.get(kind)
        if not keys:
            continue
        mesh = step_artifact_path(item, final, keys[0])
        if mesh.exists():
            render_thumbnail(
                mesh,
                item_dir / _THUMBNAIL_REL,
                most_bytes=most_bytes,
                most_drawn=most_drawn,
                most_seconds=most_seconds,
            )
            return _THUMBNAIL_REL
    return None
