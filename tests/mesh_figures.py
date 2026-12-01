"""A mesh held against the solid it stands for.

A mesh of the right size can still be the wrong mesh: open along an edge two
faces meet on, wound inside out, or cut for another solid of the same extent.
What is measured here tells those apart, for a mesh read off a shape or out of a
file, in the frame and the unit it is found in.

A mesh is ``(points, triangles)``: each point ``(x, y, z)``, each triangle three
indices into the points, wound counter-clockwise seen from outside.
"""

from __future__ import annotations

import math
import struct
from pathlib import Path

Point = tuple[float, float, float]
Mesh = tuple[list[Point], list[tuple[int, int, int]]]

#: A binary STL: an 80-byte header, a count, then per triangle a normal, three
#: corners and two bytes nothing reads.
_STL_HEADER = 84
_STL_TRIANGLE = struct.Struct("<12fH")

#: How finely points are told apart where a mesh is welded, as a part of its
#: extent: wider than the last bit of a float32 corner, far narrower than a gap.
_WELD = 1e-6


def _faces(shape) -> list:
    from OCP.TopAbs import TopAbs_ShapeEnum
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    found = []
    explorer = TopExp_Explorer(shape, TopAbs_ShapeEnum.TopAbs_FACE)
    while explorer.More():
        found.append(TopoDS.Face_s(explorer.Current()))
        explorer.Next()
    return found


def kernel_mesher_module():
    """The module the engine starts the kernel's mesher through: ``OCP.BRepMesh`` as
    it is once build123d is loaded.

    The binding holds the kernel's module as two objects: one of its own, and a
    package of the same name that copies the first one's names when it is
    loaded. build123d's imports load that package, and ``from OCP import
    BRepMesh`` is the package from then on, which is when the engine asks. A
    stand-in set before that lands on the first object, is copied into the
    package and into build123d's modules as they load, and is still in all of
    them once it has been taken off the first: every later mesh in the process
    then goes through it. So a test that stands in for the mesher asks for its
    module here, after build123d is in, or for every holder from
    ``mesher_holders``.
    """
    import build123d  # noqa: F401 - loads the package the engine's import then finds
    from OCP import BRepMesh

    return BRepMesh


def mesher_holders() -> list:
    """Every loaded module that holds the kernel's mesher under a name of its own.

    A caller starts the mesher by the name its own module imported, so a test
    that counts the mesher's starts, or forbids them, stands in for each of
    those names. They are found rather than listed: a list goes out of date with
    the library whose modules import the name, and a start through a name nobody
    listed is a start nobody counts. Asked before any name is stood in for, and
    of the modules' own names alone, so nothing is computed by looking. Each
    module once, however many names it is loaded under: stood in for twice, one
    start would be counted twice.
    """
    import sys
    import types

    mesher = kernel_mesher_module().BRepMesh_IncrementalMesh
    holders: dict[int, types.ModuleType] = {}
    for module in list(sys.modules.values()):
        if isinstance(module, types.ModuleType):
            if vars(module).get("BRepMesh_IncrementalMesh") is mesher:
                holders[id(module)] = module
    return list(holders.values())


def face_meshes(shape) -> list:
    """The mesh each face of an OCCT ``shape`` carries, in face order: the kernel's
    own object, or ``None`` for a face that carries none.

    For whoever compares two readings, and keeps the first: read again, a mesh
    that was left alone is the same object, and one that was cut again is
    another, however alike the two are. A count cannot tell those apart.
    """
    from OCP.BRep import BRep_Tool
    from OCP.TopLoc import TopLoc_Location

    return [BRep_Tool.Triangulation_s(face, TopLoc_Location()) for face in _faces(shape)]


def strip_a_face(shape) -> None:
    """Take the mesh off the first face of an OCCT ``shape`` and leave the others'.

    What a mesher that gives up on one face leaves behind, and what a check that
    asks whether a shape has any mesh at all cannot tell from a whole one.
    """
    from OCP.BRep import BRep_Builder

    BRep_Builder().UpdateFace(_faces(shape)[0], None)


def cut_points(shape) -> list[Point]:
    """Points on the skin of an OCCT ``shape`` that carries no mesh: those of a mesh
    cut on it here.

    For a shape read back from a file, whose own vertices can lie on its mirror
    image too: a hole's rim has no vertex but the one its seam starts at, while a
    mesh has points all the way round it.
    """
    kernel_mesher_module().BRepMesh_IncrementalMesh(shape, 0.1, True, 0.1, True)
    return shape_mesh(shape)[0]


def shape_mesh(shape) -> Mesh:
    """The mesh an OCCT ``shape`` carries, its faces' meshes put together where the
    shape is. Raises ``ValueError`` where a face carries none."""
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_Orientation
    from OCP.TopLoc import TopLoc_Location

    points: list[Point] = []
    triangles: list[tuple[int, int, int]] = []
    for face in _faces(shape):
        location = TopLoc_Location()
        mesh = BRep_Tool.Triangulation_s(face, location)
        if mesh is None:
            raise ValueError("a face carries no mesh")
        placed = location.Transformation()
        start = len(points)
        for index in range(1, mesh.NbNodes() + 1):
            node = mesh.Node(index).Transformed(placed)
            points.append((node.X(), node.Y(), node.Z()))
        inside_out = face.Orientation() == TopAbs_Orientation.TopAbs_REVERSED
        for index in range(1, mesh.NbTriangles() + 1):
            triangle = mesh.Triangle(index)
            a, b, c = (triangle.Value(corner) + start - 1 for corner in (1, 2, 3))
            triangles.append((a, c, b) if inside_out else (a, b, c))
    return points, triangles


def stl_mesh(path: str | Path) -> Mesh:
    """A binary STL's triangles, each with corners of its own, as the file holds them."""
    data = Path(path).read_bytes()
    (count,) = struct.unpack_from("<I", data, 80)
    if len(data) != _STL_HEADER + _STL_TRIANGLE.size * count:
        raise ValueError(f"{path}: not a binary STL of the {count} triangles it counts")
    points: list[Point] = []
    for index in range(count):
        record = _STL_TRIANGLE.unpack_from(data, _STL_HEADER + _STL_TRIANGLE.size * index)
        points.extend((record[3:6], record[6:9], record[9:12]))
    return points, [(3 * index, 3 * index + 1, 3 * index + 2) for index in range(count)]


def obj_mesh(path: str | Path) -> Mesh:
    """A Wavefront OBJ's ``v`` and ``f`` lines, the indices counted from zero."""
    points: list[Point] = []
    triangles: list[tuple[int, int, int]] = []
    for line in Path(path).read_text().splitlines():
        if line.startswith("v "):
            x, y, z = (float(value) for value in line.split()[1:4])
            points.append((x, y, z))
        elif line.startswith("f "):
            a, b, c = (int(value) - 1 for value in line.split()[1:4])
            triangles.append((a, b, c))
    return points, triangles


def signed_volume(mesh: Mesh) -> float:
    """What the mesh encloses: positive where it is wound outside out, negative
    where it is wound inside out, and no volume at all where it is not closed."""
    points, triangles = mesh
    total = 0.0
    for i, j, k in triangles:
        a, b, c = points[i], points[j], points[k]
        total += (
            a[0] * (b[1] * c[2] - b[2] * c[1])
            - a[1] * (b[0] * c[2] - b[2] * c[0])
            + a[2] * (b[0] * c[1] - b[1] * c[0])
        ) / 6.0
    return total


def open_edges(mesh: Mesh) -> int:
    """How many edges of the mesh are not walked once each way.

    None in a closed mesh wound one way throughout. Corners at one place are one
    point whichever face or triangle they came with, so a mesh whose faces each
    bring their own points, or whose triangles do, is read as the surface it is.
    The welding is done twice, on grids half a step apart, and the smaller count
    stands: two corners a rounding apart can fall either side of one grid's
    line, not of both.
    """
    points, triangles = mesh
    if not triangles:
        return 0
    lows = [min(p[axis] for p in points) for axis in range(3)]
    highs = [max(p[axis] for p in points) for axis in range(3)]
    step = (max(high - low for low, high in zip(lows, highs, strict=True)) or 1.0) * _WELD
    counts = []
    for shift in (0.0, 0.5):
        welded = [tuple(math.floor(value / step + shift) for value in p) for p in points]
        walked: dict[tuple, int] = {}
        for i, j, k in triangles:
            a, b, c = welded[i], welded[j], welded[k]
            if a == b or b == c or a == c:
                continue  # a triangle the welding closes up
            for edge in ((a, b), (b, c), (c, a)):
                walked[edge] = walked.get(edge, 0) + 1
        counts.append(sum(1 for (p, q), times in walked.items() if walked.get((q, p), 0) != times))
    return min(counts)


def volume_of(shape) -> float:
    """The volume of an OCCT ``shape``, from its geometry and no mesh."""
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    properties = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, properties)
    return properties.Mass()


def furthest_from(solid, points: list[Point], sample: int = 40) -> float:
    """How far the furthest of ``points`` lies from the skin of the OCCT ``solid``.

    Of ``sample`` points taken evenly through the list: a mesh that is somewhere
    else, turned another way or mirrored is off by its whole size at most of
    them, and asking the kernel for every point of a fine mesh is slow. Raises
    ``ValueError`` for no points at all, which would otherwise be no distance.
    """
    from OCP.BRep import BRep_Builder
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.gp import gp_Pnt
    from OCP.TopoDS import TopoDS_Compound

    if not points:
        raise ValueError("no points to hold against the solid")
    builder = BRep_Builder()
    skin = TopoDS_Compound()
    builder.MakeCompound(skin)
    for face in _faces(solid):
        builder.Add(skin, face)
    stride = max(1, len(points) // sample)
    furthest = 0.0
    for x, y, z in points[::stride]:
        vertex = BRepBuilderAPI_MakeVertex(gp_Pnt(float(x), float(y), float(z))).Vertex()
        furthest = max(furthest, BRepExtrema_DistShapeShape(vertex, skin).Value())
    return furthest
