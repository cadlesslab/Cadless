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
import os
import stat
import struct
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from cadless.catalog.manifest import CatalogManifest, step_artifact_path

# A renderer takes (triangles (n,3,3) float64, out_path, size) and writes a PNG.
Renderer = Callable[[np.ndarray, Path, int], None]

DEFAULT_SIZE = 384

#: How many parts one drawing will put together before it refuses.
#:
#: The rasterizer is a per-triangle Python loop with no clock on it, and the
#: parts of a build arrive from a caller rather than from anything that counts
#: them. What keeps that bounded today is incidental -- a part has to be exported
#: before it can be drawn, and exporting costs more per part than drawing does,
#: so the worker's own wall-clock caps both. Incidental is not stated: raise that
#: timeout, or make an export cheaper, and the ceiling moves with nothing saying
#: it did. This is the ceiling said out loud.
#:
#: Well above what a split is meant to produce -- the generator is asked for the
#: fewest parts that each fit the bed -- so reaching it means something has gone
#: wrong rather than that somebody built an elaborate assembly.
MAX_COMPOSITE_PARTS = 64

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
_THUMBNAIL_SOURCES = ("stl", "obj")
_THUMBNAIL_REL = "artifacts/thumbnail.png"
_SUPERSAMPLE = 2  # draw at 2x then downscale for cheap antialiasing
_MARGIN = 0.08  # bbox-fit margin as a fraction of the canvas
_BASE_RGB = np.array([116, 150, 185], dtype=np.float64)  # steel blue-gray

# 50-byte binary STL facet record: normal, 3 vertices, attribute byte count.
_STL_FACET = np.dtype(
    [
        ("normal", "<f4", (3,)),
        ("verts", "<f4", (3, 3)),
        ("attr", "<u2"),
    ]
)


# --------------------------------------------------------------------------- #
# mesh loading
# --------------------------------------------------------------------------- #


class MeshesTooLarge(ValueError):
    """Meshes past a bound on what is read of them, refused before any is read."""


def load_meshes(paths: Sequence[Path | str], *, most_bytes: int | None = None) -> list[np.ndarray]:
    """The triangles of each of ``paths``, read as :func:`load_mesh` reads one.

    ``most_bytes``, given, is weighed before any is read: paths that list more
    than that between them raise :class:`MeshesTooLarge`. Each is then read to
    no more than it lists, since a file can hold more than it lists, so what is
    read is held to the bound weighed.
    """
    paths = [Path(path) for path in paths]
    if most_bytes is None:
        return [load_mesh(path) for path in paths]
    listed = [path.stat().st_size for path in paths]
    if sum(listed) > most_bytes:
        raise MeshesTooLarge(f"{len(paths)} meshes of {sum(listed)} bytes, past {most_bytes}")
    return [load_mesh(path, most_bytes=size) for path, size in zip(paths, listed, strict=True)]


def load_mesh(path: Path, *, most_bytes: int | None = None) -> np.ndarray:
    """Triangles of an STL or OBJ file as an ``(n, 3, 3)`` float array.

    Raises ``ValueError`` for a file past ``most_bytes``, having read at most a
    byte past it: the bound is held on what is read rather than on the size
    the file lists, which a file can hold more than. Raises it too for anything
    but a plain file, before reading any of it.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".stl":
        return _load_stl(path, _read(path, most_bytes))
    if suffix == ".obj":
        return _load_obj(_read(path, most_bytes))
    raise ValueError(f"unsupported mesh format for thumbnails: {path.name}")


def _read(path: Path, most_bytes: int | None) -> bytes:
    # Opened without waiting, so a pipe or a device is refused rather than read
    # or waited on: only a plain file holds a mesh.
    held = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    if not stat.S_ISREG(os.fstat(held).st_mode):
        os.close(held)
        raise ValueError(f"{path.name} is not a plain file")
    with os.fdopen(held, "rb") as mesh:
        data = mesh.read() if most_bytes is None else mesh.read(most_bytes + 1)
    if most_bytes is not None and len(data) > most_bytes:
        raise ValueError(f"{path.name} is past {most_bytes} bytes, too large to draw")
    return data


def _load_stl(path: Path, data: bytes) -> np.ndarray:
    # ASCII STLs start with "solid" and actually contain facet syntax; binary
    # headers may also start with "solid", so require the keyword too.
    if data[:5].lower() == b"solid" and b"facet" in data:
        floats = []
        for line in data.decode(errors="replace").splitlines():
            parts = line.split()
            if parts[:1] == ["vertex"]:
                floats.append([float(x) for x in parts[1:4]])
        return np.array(floats, dtype=np.float64).reshape(-1, 3, 3)
    if len(data) < 84:
        raise ValueError(f"not a valid STL file: {path}")
    (count,) = struct.unpack_from("<I", data, 80)
    facets = np.frombuffer(data, dtype=_STL_FACET, count=count, offset=84)
    return facets["verts"].astype(np.float64)


def _load_obj(data: bytes) -> np.ndarray:
    verts: list[list[float]] = []
    tris: list[tuple[int, int, int]] = []
    for line in data.decode(errors="replace").splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "v":
            verts.append([float(x) for x in parts[1:4]])
        elif parts[0] == "f":
            # "f v", "f v/vt", "f v/vt/vn", "f v//vn"; negative = relative
            idx = [int(p.split("/")[0]) for p in parts[1:]]
            idx = [i - 1 if i > 0 else len(verts) + i for i in idx]
            for a, b in zip(idx[1:-1], idx[2:], strict=True):  # fan-triangulate
                tris.append((idx[0], a, b))
    if not tris:
        return np.empty((0, 3, 3), dtype=np.float64)
    return np.asarray(verts, dtype=np.float64)[np.array(tris)]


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
    xy = (tris.reshape(-1, 3) @ basis.T)[:, :2]
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    return float(max((hi - lo).max(), 1e-9))


def projected_centre(tris: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """The middle of that bbox, as the screen-space point to centre on."""
    xy = (tris.reshape(-1, 3) @ basis.T)[:, :2]
    return (xy.min(axis=0) + xy.max(axis=0)) / 2


def _rasterize(
    tris: np.ndarray,
    size: int,
    basis: np.ndarray,
    extent: float,
    centre: np.ndarray | None = None,
    *,
    edges: bool = False,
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
    for i in np.argsort(depth):  # farthest first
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
) -> None:
    """Orthographic bbox-fitted shaded render via numpy + Pillow (no GL).

    ``basis`` and ``extent`` are keyword-only with defaults so this keeps
    satisfying the three-argument :data:`Renderer` contract. Passing an
    ``extent`` measured across several views is what makes a set of frames
    share one scale instead of each filling its own.
    """
    Path(out_path).write_bytes(render_bytes(tris, size, basis=basis, extent=extent))


def render_bytes(
    tris: np.ndarray,
    size: int,
    *,
    basis: np.ndarray | None = None,
    extent: float | None = None,
    centre: np.ndarray | None = None,
    edges: bool = False,
) -> bytes:
    """One orthographic frame as PNG bytes.

    The same render as :func:`render_software` without a file in the middle, for
    callers that hand the bytes on rather than keeping them. Both go through here
    so a frame written to disk and one sent onward cannot come out different.
    """
    if tris.size == 0:
        raise ValueError("mesh has no triangles")
    basis = isometric_basis() if basis is None else basis
    extent = projected_extent(tris, basis) if extent is None else extent
    buf = io.BytesIO()
    _rasterize(tris, size, basis, extent, centre, edges=edges).save(buf, format="PNG")
    return buf.getvalue()


def render_views(
    mesh: Path | str | Sequence[Path | str],
    views: Sequence[str] = DEFAULT_VIEWS,
    size: int = DEFAULT_SIZE,
    *,
    edges: bool = False,
    most_bytes: int | None = None,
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
    :func:`load_meshes` holds it: a caller drawing what a stranger's code built,
    in a process that serves others, passes one.

    Raises ``ValueError`` for an unknown view name, an unloadable mesh, more
    parts than :data:`MAX_COMPOSITE_PARTS`, or meshes past ``most_bytes``. A
    caller that reads a refusal as "not drawn" rather than as a failure gets the
    right behaviour from every one of them.
    """
    if isinstance(mesh, str | Path):
        (tris,) = load_meshes([mesh], most_bytes=most_bytes)
    else:
        parts = list(mesh)
        if not parts:
            raise ValueError("no mesh to render")
        if len(parts) > MAX_COMPOSITE_PARTS:
            # Counted before loading: the point is not to read them either.
            raise ValueError(
                f"too many parts to draw together: {len(parts)} > {MAX_COMPOSITE_PARTS}"
            )
        tris = np.concatenate(load_meshes(parts, most_bytes=most_bytes))
    if tris.size == 0:
        raise ValueError(f"mesh has no triangles: {mesh}")
    bases = [(name, _view_basis(name)) for name in views]
    if not bases:
        return []
    extent = max(projected_extent(tris, basis) for _, basis in bases)
    return [
        (name, render_bytes(tris, size, basis=basis, extent=extent, edges=edges))
        for name, basis in bases
    ]


# GL-capable renderers can be prepended here; the software one always works.
RENDERERS: list[Renderer] = [render_software]


def render_thumbnail(
    mesh_path: Path, out_path: Path, size: int = DEFAULT_SIZE, *, most_bytes: int | None = None
) -> Path:
    """Render ``mesh_path`` to a ``size``x``size`` PNG at ``out_path``.

    Tries each renderer in :data:`RENDERERS` in order and returns on the first
    success; raises ``RuntimeError`` when every renderer fails (with each
    failure noted) and ``ValueError`` for unloadable/empty meshes, and for a
    file past ``most_bytes``, having read at most a byte past it. Drawing takes time and
    memory in proportion to the triangles, so a caller drawing a mesh somebody
    else's code wrote bounds it.
    """
    tris = load_mesh(Path(mesh_path), most_bytes=most_bytes)
    if tris.size == 0:
        raise ValueError(f"mesh has no triangles: {mesh_path}")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    failures: list[str] = []
    for renderer in RENDERERS:
        try:
            renderer(tris, out_path, size)
            return out_path
        except Exception as exc:  # noqa: BLE001 — chain to the next renderer
            failures.append(f"{getattr(renderer, '__name__', renderer)}: {exc}")
    raise RuntimeError(f"every thumbnail renderer failed for {mesh_path}: {'; '.join(failures)}")


def render_item_thumbnail(
    item_dir: Path, manifest: CatalogManifest, *, most_bytes: int | None = None
) -> str | None:
    """Render an item's thumbnail from its final step's mesh artifact (#21).

    Reads what an item already has rather than producing it: it is handed an
    item whose meshes are written, and never executes anything. That is why
    this survived the move of the authoring stack to the private pipeline — it
    belongs to the reading side.

    **It draws one part.** A step built as several parts holds several meshes
    of a kind, and the picture is of the first of them: the part the kind's
    bare key names. A picture of one part still shows a reader something true
    about the model, where a size or a volume taken from one part would be wrong
    for the whole -- so a picture can answer where a measurement has to decline.
    A listing needs one, and refusing an item over its preview would be the
    worse failure.

    The renderer chain is headless-safe (software rasterizer primary), so this
    works in containers with no GL context. Returns the manifest-relative PNG
    path, or ``None`` when neither an stl nor an obj of the final step has its
    first part's file present. Raises ``ValueError`` before reading anything
    when the mesh path the manifest names does not stay inside the item, and
    whatever :func:`render_thumbnail` raises when a file that is present cannot
    be drawn. ``most_bytes`` reaches :func:`render_thumbnail`.
    """
    if not manifest.steps:
        return None
    final = manifest.steps[-1]
    item = Path(item_dir).resolve()
    parts = final.artifact_parts()
    for kind in _THUMBNAIL_SOURCES:
        keys = parts.get(kind)
        if not keys:
            continue
        mesh = step_artifact_path(item, final, keys[0])
        if mesh.exists():
            render_thumbnail(mesh, item_dir / _THUMBNAIL_REL, most_bytes=most_bytes)
            return _THUMBNAIL_REL
    return None
