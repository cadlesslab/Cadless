"""Artifact export: STEP, glTF/GLB, STL and OBJ.

- STEP: the authoritative engineering format, downloadable.
- GLB: tessellated mesh for the three.js viewport; deflection
  (mesh fineness) is configurable.
- STL / OBJ: mesh formats for 3D printing and generic interchange.

STEP and GLB are written by the OCCT writers from a document built here
rather than through build123d's writers (see ``_xcaf_document``); STL wraps
build123d's writer; build123d has no OBJ writer, so ``export_obj`` is written
directly from ``Shape.tessellate`` (a trivial ``v``/``f`` text format — no extra
dependency). Every member of ``EXPORTERS`` shares the signature
``(result, out_dir, name="model") -> path`` so the registry can drive them
uniformly; ``export_assembly``, the whole build as one file of a kind, is outside
it. ``read_kinds`` reads which of the registry's kinds a caller asks a run for.

A build of several parts is prepared before its files are written
(``prepare``): its parts are grouped by the solid each places and each distinct
solid is meshed once. The kinds of ``MESHED_KINDS`` write such a part, handed
as it was prepared, from the mesh it carries and start no mesher, so its STL is
written by the kernel's writer alone and its OBJ is read off that mesh rather
than tessellated. The whole-assembly files hold a solid several parts place
once.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import shutil
import struct
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cadless.artifact_kinds import ASSEMBLY_FILES as ASSEMBLY_FILES
from cadless.artifact_kinds import LEVEL_FILES, SOLID_KINDS, solid_file, solid_file_number
from cadless.config import settings

#: How one part of a build is named, and how that name is read back.
#:
#: The process that writes these files and whatever later copies them in are not
#: the same code, and they have to agree exactly: the order of the numbers in
#: these names is the order the parts are filed in, and so the ordinal each one
#: ends up with. A name the reader cannot parse is a part
#: either dropped or filed under another part's number, and neither failure says
#: anything at the time. So both halves live here, together, rather than as a
#: format in one place and a pattern that has to match it in another. Only the
#: writer's own spelling is read -- ASCII digits, no leading zero, nothing after
#: -- so no two names claim one part, and a name the writer never writes is no
#: part at all.
_PART_STEM = re.compile(r"model_p(0|[1-9][0-9]*)", re.ASCII)


def part_name(index: int, total: int) -> str:
    """The base filename for one part of a build, without its extension.

    A one-solid build keeps ``model``, byte for byte what every build wrote before
    parts existed. That is the upgrade path: an installation that never asks for
    an assembly sees the tree it has always had, so anything that went looking for
    that name still finds it. Numbering starts at zero and is not padded, because
    the reader parses the number rather than sorting the string.
    """
    return "model" if total == 1 else f"model_p{index}"


def part_index(stem: str) -> int | None:
    """The part number carried by an exported file's stem, or ``None``."""
    match = _PART_STEM.fullmatch(stem)
    return int(match.group(1)) if match else None


def exported_parts(src_dir: Path, kind: str) -> list[Path]:
    """Every file of ``kind`` this build wrote, in part order.

    Beside the writer and the pattern on purpose: a reader kept elsewhere is a
    second place the naming can be spelled, and the two drifting apart is not a
    failure anything raises on -- each half stays individually well formed while
    a part is dropped or filed under another's number. Everything that asks what
    a build wrote asks here, so they cannot disagree.

    Ordered on the number parsed out of the name, never on the name itself: as
    text ``model_p10`` sorts before ``model_p2``, and since this order decides the
    ordinal each file is filed under, a lexicographic sort would quietly file part
    ten as part one. A file whose stem carries no number is skipped rather than
    guessed at.

    A one-solid build wrote ``model.{kind}`` and is returned as the single part it
    is. Finding the plain name settles the question, so the two namings sharing a
    directory would be a build written on top of another's leftovers -- which the
    export step is responsible for not leaving. What this does in that case is
    pinned by a test rather than left to the reader.
    """
    single = src_dir / f"model.{kind}"
    if single.exists():
        return [single]
    numbered: list[tuple[int, Path]] = []
    for path in src_dir.glob(f"model_p*.{kind}"):
        index = part_index(path.stem)
        if index is not None:
            numbered.append((index, path))
    return [path for _, path in sorted(numbered)]


def solid_files(src_dir: Path, kind: str) -> list[Path]:
    """Every file of ``kind``, one of ``SOLID_KINDS``, a build kept of its distinct
    solids, in the solids' order; none where they are not numbered from nought
    without a gap.

    Beside :func:`exported_parts` for the reason it gives. The store numbers a
    kind's files in the order they are added, and a part names the solid it
    places by that number, so a list with a gap in it would have every part
    after the gap place another part's solid. Such a list is taken as no list:
    the parts' placements then have no files, and their readers keep to the
    part files.
    """
    numbered: list[tuple[int, Path]] = []
    for path in Path(src_dir).iterdir():
        number = solid_file_number(kind, path.name)
        if number is not None:
            numbered.append((number, path))
    numbered.sort()
    if [number for number, _ in numbered] != list(range(len(numbered))):
        return []
    return [path for _, path in numbered]


#: The length one unit of a build stands for, in metres: builds are in mm.
_METRES_PER_UNIT = 0.001

#: The angle a tessellated curve may turn between segments, in radians: the
#: value every build's GLB has been meshed at, so its mesh stays as fine as it was.
_ANGULAR_DEFLECTION = 0.1

#: STEP settings the files have always been written with: each edge's curves on
#: the faces it bounds written too, and the file's uncertainty taken from the
#: shapes' average tolerance.
_STEP_WRITE_PCURVES = 1
_STEP_PRECISION_AVERAGE = 0


def _quiet_occt() -> None:
    """Quieten OCCT's default messenger to failures, for the rest of the
    process, as build123d's writers did.

    OCCT's writers otherwise print a report of every transfer, path included,
    onto the standard output a worker's result is read from.
    """
    from OCP.Message import Message, Message_Gravity

    for printer in Message.DefaultMessenger_s().Printers():
        printer.SetTraceLevel(Message_Gravity.Message_Fail)


def _char_class(char: str) -> str:
    """``L`` for a letter, ``N`` for a number character, and ``""`` for anything else."""
    major = unicodedata.category(char)[0]
    return major if major in ("L", "N") else ""


def _words(name: str) -> list[str]:
    """``name`` cut into its words: each run of letters, of number characters, or of
    anything else.

    Read by Unicode category rather than by ``\\w``, which takes a vowel sign, or
    an accent written as a mark of its own, for a separator and so ends a word in
    the middle of a letter. A mark stays in the run it follows.
    """
    words: list[str] = []
    for char in name:
        mark = unicodedata.category(char)[0] == "M"
        if words and (mark or _char_class(char) == _char_class(words[-1][0])):
            words[-1] += char
        else:
            words.append(char)
    return words


def _definition_name(names: list[str]) -> str:
    """The name of a solid placed under ``names``, or ``""`` where they share none.

    The name every placement has; else the whole words they all begin with;
    else the whole words they all end with. Never more of a name than every
    placement's name holds: the solid is each of them. Whole words, so
    that ``bracket`` and ``brace`` share nothing; without the separator the
    shared words end or begin on; and only a name that holds a letter, because
    a number alone is what the placements are told apart by, not what they are.
    """
    if len(set(names)) == 1:
        return names[0]
    split = [_words(name) for name in names]
    first = split[0]
    fewest = min(len(words) for words in split)
    begun = 0
    while begun < fewest and all(words[begun] == first[begun] for words in split):
        begun += 1
    ended = 0
    while ended < fewest and all(words[-1 - ended] == first[-1 - ended] for words in split):
        ended += 1
    for shared in (first[:begun], first[len(first) - ended :]):
        # Words alternate in class, so at most one separator sits at each end.
        if shared and not _char_class(shared[0][0]):
            shared = shared[1:]
        if shared and not _char_class(shared[-1][0]):
            shared = shared[:-1]
        text = "".join(shared)
        if any(_char_class(char) == "L" for char in text):
            return text
    return ""


def _xcaf_document(shape, *, auto_naming: bool, instanced: bool = False):
    """An XCAF document of ``shape``'s tree: a label per node, named and
    coloured as its shape is.

    Built here rather than by build123d's writers, which make every name from
    the label's UTF-8 bytes read one to a character, so a name outside ASCII
    reaches the file as other characters. A name is made here by the multibyte
    constructor, which reads it as the text it is. The document holds a root
    shape, a component per child in tree order, and a name and a colour on each
    instance and on the shape it refers to, in the build's length unit.

    The document is initialised here and never opened by the XCAF application:
    the application's ``NewDocument`` opens a document of its own, which it then
    holds for as long as the process lives, one per file written.

    ``auto_naming`` is the shape tool's own naming of what has no label: off for
    the GLB, where it would put its names on nodes that have none, and on for the
    STEP, where every product carries a name and one with no label is given the
    shape tool's.

    ``instanced`` is for a tree that places one shape several times. The shape
    tool keeps such a shape once, with an instance per placement, so a name or a
    colour written on what an instance refers to is written for every placement
    at once, and the last one written is what they are all read as. With
    ``instanced``, a leaf placing a shape another leaf places too is named and
    coloured on its instance alone; the shape they share is named by
    ``_definition_name`` where that gives a name, and coloured only where they
    are all one colour. Which leaves share is asked of the document once it
    holds them, not of the shapes: the shape tool's answer is the one that
    decides where a name lands. Without ``instanced`` every label is written as
    it always was, which is what keeps the file of a build's own result, placing
    one shape twice or not, the one it has been.
    """
    from OCP.TCollection import TCollection_AsciiString, TCollection_ExtendedString
    from OCP.TDataStd import TDataStd_Name
    from OCP.TDF import TDF_Label, TDF_Tool
    from OCP.TDocStd import TDocStd_Document
    from OCP.XCAFApp import XCAFApp_Application
    from OCP.XCAFDoc import XCAFDoc_ColorType, XCAFDoc_DocumentTool, XCAFDoc_ShapeTool

    doc = TDocStd_Document(TCollection_ExtendedString("XmlOcaf"))
    XCAFApp_Application.GetApplication_s().InitDocument(doc)
    XCAFDoc_DocumentTool.SetLengthUnit_s(doc, _METRES_PER_UNIT)
    shape_tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    color_tool = XCAFDoc_DocumentTool.ColorTool_s(doc.Main())
    shape_tool.SetAutoNaming_s(auto_naming)

    def referred(label):
        """The shape a component refers to, or the label itself."""
        if XCAFDoc_ShapeTool.IsReference_s(label):
            shape = TDF_Label()
            if XCAFDoc_ShapeTool.GetReferredShape_s(label, shape) and not shape.IsNull():
                return shape
        return label

    def entry(label) -> str:
        """What tells a label from every other in the document."""
        text = TCollection_AsciiString()
        TDF_Tool.Entry_s(label, text)
        return text.ToCString()

    def name(label, text: str) -> None:
        TDataStd_Name.Set_s(label, TCollection_ExtendedString(text, True))

    def paint(label, colour) -> None:
        color_tool.SetColor(label, colour.wrapped, XCAFDoc_ColorType.XCAFDoc_ColorGen)

    def write(node, label) -> None:
        """``node``'s own name and colour, onto ``label``."""
        if node.label:
            name(label, node.label)
        if node.color is not None:
            paint(label, node.color)

    added: list = []  # each node with its label, in tree order

    def add(node, parent) -> None:
        if node.wrapped is None:
            return
        if parent is None:
            label = shape_tool.AddShape(node.wrapped, False)
        else:
            label = shape_tool.AddComponent(referred(parent), node.wrapped)
        if label.IsNull():
            return
        added.append((node, label))
        for child in getattr(node, "children", ()) or ():
            add(child, label)

    add(shape, None)

    # The leaves placing each shape, by the label of the shape they refer to.
    placing: dict[str, list] = {}
    if instanced:
        for node, label in added:
            if not (getattr(node, "children", ()) or ()):
                placing.setdefault(entry(referred(label)), []).append((node, label))
    several = [placements for placements in placing.values() if len(placements) > 1]
    apart = {id(node) for placements in several for node, _ in placements}

    for node, label in added:
        write(node, label)
        if id(node) not in apart:
            # On the shape the instance refers to as well, as STEP keeps a
            # product's name and colour there.
            write(node, referred(label))

    for placements in several:
        leaves = [node for node, _ in placements]
        definition = referred(placements[0][1])
        for_all = _definition_name([leaf.label or "" for leaf in leaves])
        if for_all:
            name(definition, for_all)
        colours = {None if leaf.color is None else tuple(leaf.color) for leaf in leaves}
        if len(colours) == 1 and colours != {None}:
            paint(definition, leaves[0].color)

    shape_tool.UpdateAssemblies()
    return doc


def _has_a_bare_face(shape) -> bool:
    """Whether a face of the OCCT ``shape`` carries no mesh."""
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_ShapeEnum
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS

    faces = TopExp_Explorer(shape, TopAbs_ShapeEnum.TopAbs_FACE)
    while faces.More():
        face = TopoDS.Face_s(faces.Current())
        if BRep_Tool.Triangulation_s(face, TopLoc_Location()) is None:
            return True
        faces.Next()
    return False


def _carries_its_mesh(result) -> bool:
    """Whether ``result`` is marked as a part ``prepare`` meshed and has a mesh on
    every face.

    Both are asked. A copy of such a part keeps what ``prepare`` noted on it and
    not its mesh, and is then a shape like any other: there is no mesh to write
    it from. And a mesh on a shape nobody here marked was cut for something
    else, at a fineness nobody chose for these files.
    """
    if getattr(result, "mesh_is_prepared", False) is not True:
        return False
    return not _has_a_bare_face(result.wrapped)


def _leaves(shape):
    """The shapes of ``shape``'s tree that hold no other, in tree order."""
    below = getattr(shape, "children", ()) or ()
    if not below:
        yield shape
    for child in below:
        yield from _leaves(child)


def _to_cut_anew(result):
    """``result`` for a writer that meshes what it is handed: itself, or a copy with
    no mesh where it is a part that carries its mesh, or holds one as a child
    anywhere in its tree.

    Such a writer meshes in place, and the GLB's takes the mesh off again
    afterwards. The mesh a prepared part carries is what its files of the kinds
    in ``MESHED_KINDS`` written after this one are written from, so there it is
    a copy that is cut and the part is left as it was: asked for a fineness of
    its own, or handed as a child of a shape of a caller's. That is as far as
    it is looked for. A part whose faces are another shape's own geometry, as
    they are in a compound made of shapes rather than of children, or in one
    moved afterwards, is that shape's to a writer. The GLB writer meshes and
    cleans it, unless the shape has a location of its own, which the writer
    writes from a copy; the STL and OBJ writers cut its mesh again where they
    judge it too coarse or are asked for a finer one, and its later files are
    written from the mesh cut again. The whole GLB refuses a preparation any of
    whose parts has lost its mesh.
    """
    if any(_carries_its_mesh(leaf) for leaf in _leaves(result)):
        return copy.deepcopy(result)
    return result


def _mesh_of(result) -> tuple[list[tuple[float, float, float]], list[tuple[int, int, int]]]:
    """The mesh ``result`` carries, as points and triangles.

    As ``Shape.tessellate`` gives them, face by face in its order with a
    reversed face's triangles turned over, but read and never cut:
    ``tessellate`` cuts the mesh again where it judges the one it finds too
    coarse, and it judges by a length, so every mesh of a large part is.
    """
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_Orientation
    from OCP.TopLoc import TopLoc_Location

    points: list[tuple[float, float, float]] = []
    triangles: list[tuple[int, int, int]] = []
    for face in result.faces():
        location = TopLoc_Location()
        mesh = BRep_Tool.Triangulation_s(face.wrapped, location)
        placed = location.Transformation()
        first = len(points)
        for index in range(1, mesh.NbNodes() + 1):
            node = mesh.Node(index).Transformed(placed)
            points.append((node.X(), node.Y(), node.Z()))
        turned = face.wrapped.Orientation() == TopAbs_Orientation.TopAbs_REVERSED
        for index in range(1, mesh.NbTriangles() + 1):
            triangle = mesh.Triangle(index)
            a, b, c = (triangle.Value(corner) + first - 1 for corner in (1, 2, 3))
            triangles.append((a, c, b) if turned else (a, b, c))
    return points, triangles


def _write_glb(
    shape,
    path: str,
    deflection: float,
    *,
    angular: float = _ANGULAR_DEFLECTION,
    instanced: bool = False,
    meshed: bool = False,
) -> None:
    """Write ``shape`` to ``path`` as a binary glTF, from ``_xcaf_document``, which
    is handed ``instanced``.

    Turned from the build's Z up to glTF's Y up by a rotation on the right of
    the root's own location, as build123d's writer turns it, so every file is
    drawn in the frame it always was. The mesh is taken off the shape again
    afterwards, as build123d's writer took it off: an STL or OBJ written from the
    same shape later would otherwise be cut from this mesh rather than its own.
    Raises when the writer reports it wrote nothing: a path returned for a file
    that is not there would be served as one that is.

    ``meshed`` says every shape of the tree carries the mesh it is to be written
    from. Then none is meshed here, whatever ``deflection`` is, and none has its
    mesh taken off: the mesh is there for the files written after this one too.
    It is not taken at its word: the writer draws nothing for a face with no
    mesh and says nothing of it, so a shape that carries none on a face raises
    ``RuntimeError`` naming it before anything is written, rather than be left
    out of a file that is returned as written.
    """
    from build123d import Location
    from OCP.BRepTools import BRepTools
    from OCP.Message import Message_ProgressRange
    from OCP.RWGltf import RWGltf_CafWriter
    from OCP.TCollection import TCollection_AsciiString
    from OCP.TColStd import TColStd_IndexedDataMapOfStringString

    if meshed:
        for leaf in _leaves(shape):
            if leaf.wrapped is not None and _has_a_bare_face(leaf.wrapped):
                named = leaf.label or "a shape"
                raise RuntimeError(
                    f"{named}: a face of it carries no mesh to write {str(path)!r} from"
                )
    _quiet_occt()
    placed = shape.location
    shape.location = placed * Location((0, 0, 0), (1, 0, 0), -90)
    try:
        stack = [] if meshed else [shape]
        while stack:
            node = stack.pop()
            if node.wrapped is not None:
                node.mesh(deflection, angular)
            stack.extend(getattr(node, "children", ()) or ())
        doc = _xcaf_document(shape, auto_naming=False, instanced=instanced)
        writer = RWGltf_CafWriter(TCollection_AsciiString(path), True)
        writer.SetParallel(True)
        written = writer.Perform(
            doc, TColStd_IndexedDataMapOfStringString(), Message_ProgressRange()
        )
    finally:
        if not meshed:
            BRepTools.Clean_s(shape.wrapped)
        shape.location = placed
    if not written:
        raise RuntimeError(f"the glTF writer did not write {str(path)!r}")


def _write_step(shape, path: str, *, instanced: bool = False) -> None:
    """Write ``shape`` to ``path`` as STEP, from ``_xcaf_document``, which is
    handed ``instanced``, with the names and colours of its products. Raises
    unless the writer reports the file written."""
    from OCP.APIHeaderSection import APIHeaderSection_MakeHeader
    from OCP.IFSelect import IFSelect_ReturnStatus
    from OCP.Interface import Interface_Static
    from OCP.STEPCAFControl import STEPCAFControl_Controller, STEPCAFControl_Writer
    from OCP.STEPControl import STEPControl_Controller, STEPControl_StepModelType
    from OCP.TCollection import TCollection_HAsciiString
    from OCP.XSControl import XSControl_WorkSession

    _quiet_occt()
    doc = _xcaf_document(shape, auto_naming=True, instanced=instanced)
    writer = STEPCAFControl_Writer(XSControl_WorkSession(), False)
    writer.SetColorMode(True)
    writer.SetLayerMode(True)
    writer.SetNameMode(True)
    header = APIHeaderSection_MakeHeader(writer.Writer().Model())
    if not header.IsDone():
        header = APIHeaderSection_MakeHeader(0)
        header.Apply(writer.Writer().Model())
    if shape.label:
        header.SetName(TCollection_HAsciiString(shape.label))
    header.SetOriginatingSystem(TCollection_HAsciiString("Cadless"))
    STEPCAFControl_Controller.Init_s()
    STEPControl_Controller.Init_s()
    Interface_Static.SetIVal_s("write.surfacecurve.mode", _STEP_WRITE_PCURVES)
    Interface_Static.SetIVal_s("write.precision.mode", _STEP_PRECISION_AVERAGE)
    writer.Transfer(doc, STEPControl_StepModelType.STEPControl_AsIs)
    if writer.Write(path) != IFSelect_ReturnStatus.IFSelect_RetDone:
        raise RuntimeError(f"the STEP writer did not write {str(path)!r}")


def export_step(result, out_dir: str, name: str = "model") -> str:
    """Write `result` to ``<out_dir>/<name>.step`` and return the path."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{name}.step")
    _write_step(result, path)
    return path


def _location_as_a_child(shape):
    """`shape` with any Location of its own moved one level down, as a child's.

    ``_write_glb`` turns a Z-up model into glTF's Y-up by multiplying the
    rotation onto the right of the exported shape's own Location. That is the
    right side for the geometry and the wrong side for the Location: a shape
    that sits where it is because of its Location keeps its geometry turned but
    has its placement written unturned, so it is drawn somewhere else -- as a
    one-part build placed with ``Pos(...) * shape`` would be. Inside a compound
    with no Location of its own, the turn lands on the compound and the shape's
    Location is composed beneath it, which is the order a viewer needs.

    A shape already at the identity is handed back as it is. Its file is then
    the one it has always been, and a level of nesting added to every build
    would change files nothing was wrong with.

    The compound holds a deep copy, never the caller's object. build123d moves
    a child into the compound that adopts it, which would take the shape out of
    any assembly it belongs to; and a shallow copy shares the caller's
    underlying OCCT shape, which OCCT freezes once it is put into a compound,
    after which nothing can be added to it or taken out.
    """
    from build123d import Compound

    if shape.location.wrapped.IsIdentity():
        return shape
    return Compound(children=[copy.deepcopy(shape)])


def export_glb(
    result,
    out_dir: str,
    name: str = "model",
    *,
    deflection: float | None = None,
    angular: float | None = None,
) -> str:
    """Tessellate `result` to a binary glTF (.glb) and return the path.

    `deflection` is the OCCT linear deflection (smaller = finer mesh); defaults to
    ``settings.gltf_deflection``. ``angular`` is the angle a curve may turn
    between segments, in radians, defaulting to the one every build's GLB has
    been meshed at. A part ``prepare`` meshed, handed as ``prepare`` made it, is
    written from the mesh it carries. Asked for either fineness it is meshed for
    that on a copy (``_to_cut_anew``): the mesh it carries was cut at the
    default. Given a location of its own it is written as any located shape is,
    from the copy ``_location_as_a_child`` makes, which carries no mesh.
    """
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{name}.glb")
    shape = _location_as_a_child(result)
    # Only as it was handed: put under a compound, it is a copy without the mesh.
    as_it_is = (
        deflection is None and angular is None and shape is result and _carries_its_mesh(result)
    )
    if shape is result and not as_it_is:
        shape = _to_cut_anew(result)
    _write_glb(
        shape,
        path,
        deflection if deflection is not None else settings.gltf_deflection,
        angular=angular if angular is not None else _ANGULAR_DEFLECTION,
        meshed=as_it_is,
    )
    return path


#: A stored solid's coarser meshes, as (linear, angular) deflections, coarsest
#: last, each written beside the fine ``model.glb`` under ``LEVEL_FILES``. The
#: angle coarsens with the length: the linear deflection is relative to each
#: edge's size, so a curve is held to the angle first, and a coarser length
#: alone leaves a curved part as fine as before.
COARSE_LEVELS = ((0.8, 0.5), (2.0, 1.0))

#: How a stored mesh was cut and written, before the versions that name it.
_MESHER = "BRepMesh_IncrementalMesh/relative+RWGltf_CafWriter"

#: A binary glTF's header and the header of its first chunk, which holds its JSON.
_GLB_HEADER = struct.Struct("<4sII")
_GLB_CHUNK = struct.Struct("<I4s")
_TRIANGLES = 4


def glb_triangles(path: str | os.PathLike) -> int:
    """How many triangles the binary glTF at ``path`` holds, read from its own accessors.

    Each mesh counted once, however many nodes draw it: what the file holds,
    not what a viewer draws. Raises ``ValueError`` where the file is no binary
    glTF, or one of its meshes draws something other than triangles, which no
    count of triangles describes; ``OSError`` where it cannot be read.
    """
    with open(path, "rb") as fh:
        head = fh.read(_GLB_HEADER.size + _GLB_CHUNK.size)
        if len(head) < _GLB_HEADER.size + _GLB_CHUNK.size:
            raise ValueError(f"{str(path)!r} is too short to be a binary glTF")
        magic, _version, _length = _GLB_HEADER.unpack_from(head)
        size, kind = _GLB_CHUNK.unpack_from(head, _GLB_HEADER.size)
        if magic != b"glTF" or kind != b"JSON":
            raise ValueError(f"{str(path)!r} is no binary glTF")
        text = fh.read(size)
    if len(text) != size:
        raise ValueError(f"{str(path)!r} ends inside its own JSON")
    try:
        document = json.loads(text)
        accessors = document.get("accessors", [])
        total = 0
        for mesh in document.get("meshes", []):
            for primitive in mesh["primitives"]:
                if primitive.get("mode", _TRIANGLES) != _TRIANGLES:
                    raise ValueError(f"{str(path)!r} draws something other than triangles")
                at = primitive.get("indices", primitive["attributes"]["POSITION"])
                total += accessors[at]["count"] // 3
    except (KeyError, IndexError, TypeError, AttributeError) as unread:
        raise ValueError(f"{str(path)!r} does not read as a glTF's meshes: {unread!r}") from None
    return total


def mesher() -> str:
    """What cuts and writes a stored mesh, as the text a mesh is named by beside its deflections.

    The kernel parts of :func:`cadless.item_key.toolchain_identity`, and the
    digest of this file, which writes the mesh, so a mesh names what wrote it
    whatever key it is stored under. Fields are joined with commas, never
    semicolons, which part a stored mesh's name.
    """
    from cadless.item_key import toolchain_identity  # noqa: PLC0415 - lazy, as the kernel is

    kernel = [
        part for part in toolchain_identity().split(";") if part.startswith(("build123d=", "ocp="))
    ]
    digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return ",".join([_MESHER, *kernel, f"exporters={digest}"])


def export_levels(result, out_dir: str) -> list[dict]:
    """Write ``result``'s coarser meshes beside its ``model.glb``, and describe all three.

    ``model.glb`` is read as level 0: it must already be in ``out_dir``, written
    by :func:`export_glb` at the default fineness. Each level of
    ``COARSE_LEVELS`` is then cut from a deep copy of ``result``, which carries
    no mesh: the mesher keeps a mesh at least as fine as the one asked for, so
    a shape still carrying a finer one would be written fine again. A level that comes
    out with more triangles or bytes than the level finer than it is written as
    that finer level, and described as it, so no coarser file is ever the larger.

    Returns ``[{level, file, linear, angular, triangles, mesher}]`` for levels 0,
    1 and 2, each file by its name in ``out_dir``. Raises ``FileNotFoundError``
    where there is no ``model.glb`` to read.
    """
    out = Path(out_dir)
    named = mesher()

    def level(number: int, file: str, linear: float, angular: float) -> dict:
        return {
            "level": number,
            "file": file,
            "linear": linear,
            "angular": angular,
            "triangles": glb_triangles(out / file),
            "mesher": named,
        }

    levels = [level(0, "model.glb", settings.gltf_deflection, _ANGULAR_DEFLECTION)]
    for number, ((linear, angular), file) in enumerate(
        zip(COARSE_LEVELS, LEVEL_FILES, strict=True), 1
    ):
        finer = levels[-1]
        bare = copy.deepcopy(result)
        export_glb(bare, out_dir, Path(file).stem, deflection=linear, angular=angular)
        cut = level(number, file, linear, angular)
        larger = (out / file).stat().st_size > (out / finer["file"]).stat().st_size
        if larger or cut["triangles"] > finer["triangles"]:
            shutil.copyfile(out / finer["file"], out / file)
            cut = finer | {"level": number, "file": file}
        levels.append(cut)
    return levels


def export_stl(
    result,
    out_dir: str,
    name: str = "model",
    *,
    tolerance: float | None = None,
) -> str:
    """Write `result` to a binary STL (.stl) and return the path.

    `tolerance` is the OCCT linear deflection (smaller = finer mesh); defaults to
    ``settings.gltf_deflection`` so STL and GLB share one mesh-fineness knob. A
    part ``prepare`` meshed is written from the mesh it carries, unless a
    tolerance is asked, by the kernel's writer alone: build123d's starts the
    mesher on whatever it is handed, and the mesher cuts again what it judges
    too coarse for the place the part is in. A tolerance asked of such a part is
    cut on a copy (``_to_cut_anew``).
    """
    from build123d import export_stl as _export_stl

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{name}.stl")
    if tolerance is None and _carries_its_mesh(result):
        from OCP.StlAPI import StlAPI_Writer

        writer = StlAPI_Writer()
        writer.ASCIIMode = False
        if not writer.Write(result.wrapped, path):
            raise RuntimeError(f"the STL writer did not write {str(path)!r}")
        return path
    _export_stl(
        _to_cut_anew(result),
        path,
        tolerance=tolerance if tolerance is not None else settings.gltf_deflection,
    )
    return path


def export_obj(
    result,
    out_dir: str,
    name: str = "model",
    *,
    tolerance: float | None = None,
) -> str:
    """Write `result` to a Wavefront OBJ (.obj) and return the path.

    build123d has no OBJ writer, so we tessellate to triangles and emit the
    minimal ``v``/``f`` form (OBJ face indices are 1-based). `tolerance` is the
    tessellation linear deflection; defaults to ``settings.gltf_deflection``. A
    part ``prepare`` meshed is written from the mesh it carries, unless a
    tolerance is asked, which is cut on a copy (``_to_cut_anew``).
    """
    import numpy as np

    from cadless.mesh_files import write_obj

    if tolerance is None and _carries_its_mesh(result):
        points, triangles = _mesh_of(result)
    else:
        tol = tolerance if tolerance is not None else settings.gltf_deflection
        vertices, triangles = _to_cut_anew(result).tessellate(tol)
        points = [(v.X, v.Y, v.Z) for v in vertices]

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{name}.obj")
    write_obj(
        path,
        np.asarray(points, dtype=np.float64).reshape(-1, 3),
        np.asarray(triangles, dtype=np.int64).reshape(-1, 3),
        name,
    )
    return path


#: The kinds written on request from the meshes a build kept of its solids, by
#: :func:`derive`. Not kept with a version: each is written when it is asked for.
DERIVED_KINDS = ("stl", "obj", "3mf")


#: The most bytes of kept meshes one derive reads, all its solids' files together:
#: more than a plate's triangles take, read whole before a triangle is counted.
DERIVE_MOST_BYTES = 256 * 1024 * 1024


def _placed_meshes(
    keys: Sequence[int],
    solids: Sequence[str | os.PathLike],
    parts: Sequence[dict],
    most_triangles: int,
) -> list[tuple[str, Any, Any]]:
    """``(name, points, triangles)`` of each part ``keys`` names, placed as the build
    placed it.

    Each solid's GLB is read once however many parts place it, no larger than
    a build's file may be. Every part's triangles are counted from the files'
    JSON first, each use of a solid again, and past ``most_triangles`` nothing
    of any binary is decoded.
    """
    from cadless import mesh_files
    from cadless.artifact_kinds import placements

    placed = placements(list(parts))
    if placed is None:
        raise ValueError("the parts say nothing of the solids they place")
    for key in keys:
        if not 0 <= key < len(placed):
            raise ValueError(f"part {key} is not one of the {len(placed)} parts")
        solid = placed[key][0]
        if not 0 <= solid < len(solids):
            raise ValueError(f"part {key} places solid {solid}, which is not kept")
    used = sorted({placed[key][0] for key in keys})
    # Weighed by what the files list before any is read, as their triangles are.
    listed = sum(os.lstat(solids[solid]).st_size for solid in used)
    if listed > DERIVE_MOST_BYTES:
        raise mesh_files.MeshTooLarge(listed, DERIVE_MOST_BYTES, "bytes")
    files = {
        solid: mesh_files.glb_bytes(solids[solid], settings.worker_file_max_bytes) for solid in used
    }
    counted = {
        solid: mesh_files.drawn_counts(data, most_triangles=most_triangles)
        for solid, data in files.items()
    }
    held = sum(counted[placed[key][0]][0] for key in keys)
    if held > most_triangles:
        raise mesh_files.MeshTooLarge(held, most_triangles)
    # Every placement is a copy of its solid's points: counted over all of them,
    # as they will be built, before any file's binary is decoded.
    most_points = mesh_files.POINTS_A_TRIANGLE * most_triangles
    points_held = sum(counted[placed[key][0]][1] for key in keys)
    if points_held > most_points:
        raise mesh_files.MeshTooLarge(points_held, most_points, "points")
    read = {
        solid: _corners_alone(*mesh_files.glb_mesh(data, most_triangles=most_triangles))
        for solid, data in files.items()
    }
    meshes: list[tuple[str, Any, Any]] = []
    for key in keys:
        solid, location = placed[key]
        points, triangles = read[solid]
        name = parts[key].get("name")
        meshes.append(
            (
                name if isinstance(name, str) else f"part{key}",
                mesh_files.placed(points, location),
                triangles,
            )
        )
    return meshes


def _corners_alone(points: Any, triangles: Any) -> tuple[Any, Any]:
    """``points`` cut to those ``triangles`` name, and ``triangles`` renumbered to them,
    so a placement copies no point a triangle does not use."""
    import numpy as np

    used, renumbered = np.unique(triangles, return_inverse=True)
    return points[used], renumbered.reshape(-1, 3)


def _write_derived(kind: str, path: str, meshes: list[tuple[str, Any, Any]], name: str) -> str:
    import numpy as np

    from cadless import mesh_files

    if kind == "3mf":
        mesh_files.write_3mf(path, meshes)
        return path
    offsets = np.cumsum([0, *(len(points) for _, points, _ in meshes[:-1])])
    points = np.concatenate([points for _, points, _ in meshes])
    triangles = np.concatenate([t + at for (_, _, t), at in zip(meshes, offsets, strict=True)])
    if kind == "stl":
        mesh_files.write_stl(path, points, triangles)
    else:
        mesh_files.write_obj(path, points, triangles, name)
    return path


def _derivable(kind: str) -> None:
    if kind not in DERIVED_KINDS:
        raise ValueError(f"{_echo(kind)} is not written on request ({', '.join(DERIVED_KINDS)})")


def derive(
    kind: str,
    key: int | None,
    solids: Sequence[str | os.PathLike],
    parts: Sequence[dict],
    out_dir: str,
    name: str = "model",
    *,
    most_triangles: int,
) -> str:
    """Write part ``key`` of a build kept in solids, or the whole of it where ``key``
    is ``None``, as ``<out_dir>/<name>.<kind>``; return its path.

    ``kind`` is one of :data:`DERIVED_KINDS`; ``solids`` the build's kept GLBs in
    the solids' order, as :func:`solid_files` lists them; ``parts`` its part
    list, each part placing one of them where its ``location`` says. A part is
    written where the build placed it, in millimetres, as its own part file was:
    from the very mesh its solid's GLB keeps, read back once however many parts
    place it, and moved. Nothing is meshed and no STEP is read, so the file
    costs no kernel. A whole STL or OBJ holds every part in one mesh; a 3MF
    holds each part as an object of its own, under the part's name.

    Raises ``ValueError`` where ``kind`` is not derived, the parts carry no
    placements, ``key`` names no part, or a part places a solid ``solids`` does
    not hold; :class:`~cadless.mesh_files.MeshTooLarge` where the parts asked
    for hold more than ``most_triangles``, or would copy more than three times
    as many points, counted before any mesh is decoded or any file written; and :class:`~cadless.mesh_files.MeshUnread`
    for a GLB it does not read. The bound has no default: every caller says how
    much it will build, since a stored file's claims are a stranger's.
    """
    _derivable(kind)
    keys = range(len(parts)) if key is None else [key]
    meshes = _placed_meshes(keys, solids, parts, most_triangles)
    os.makedirs(out_dir, exist_ok=True)
    return _write_derived(kind, os.path.join(out_dir, f"{name}.{kind}"), meshes, name)


def derive_each(
    kind: str,
    solids: Sequence[str | os.PathLike],
    parts: Sequence[dict],
    out_dir: str,
    *,
    most_triangles: int,
) -> list[str]:
    """Write every part as :func:`derive` writes one, a file apiece in part order,
    ``part<n>.<kind>``; return their paths.

    Every solid's GLB is read once for all of them, and ``most_triangles`` holds
    across them all, checked before any file is written.
    """
    _derivable(kind)
    meshes = _placed_meshes(range(len(parts)), solids, parts, most_triangles)
    os.makedirs(out_dir, exist_ok=True)
    return [
        _write_derived(kind, os.path.join(out_dir, f"part{n}.{kind}"), [mesh], f"part{n}")
        for n, mesh in enumerate(meshes)
    ]


# Registry of all artifact exporters, keyed by artifact ``kind``. The worker
# walks this for the formats a run writes, every one unless a caller asked for
# fewer; the API serves the same kinds.
EXPORTERS = {
    "step": export_step,
    "glb": export_glb,
    "stl": export_stl,
    "obj": export_obj,
}

#: The kinds written from the mesh a part carries. A run of a build of several
#: parts hands each of them a part of ``Prepared.meshed``, and every other kind
#: the tree's own part.
MESHED_KINDS = ("glb", "stl", "obj")

#: How much of a name a refusal repeats.
_ECHOED = 40


def _echo(text: str) -> str:
    """``text`` as a refusal repeats it: on one line, and cut where it runs long.

    What is repeated came from whoever made the request and goes into a
    sentence of one line, so it is written with its line breaks and control
    characters escaped, and never longer than a name needs. Only its start is
    read, so a text of any length costs what a name does, and that start is
    taken as plain text: a text of the caller's own kind writes itself with
    the caller's code, and the name of a type can be such a text.
    """
    # One character past what is kept, so that a text cut short is known to be.
    shown = repr(str.__getitem__(text, slice(0, _ECHOED + 1)))[1:-1]
    return shown if len(shown) <= _ECHOED else shown[:_ECHOED] + "..."


def _kind_of_whole_file(name: str) -> str:
    """The kind a whole-assembly file is written with: the one its name ends in."""
    return name.rsplit(".", 1)[1]


def read_kinds(data) -> tuple[str, ...] | None:
    """The export kinds a caller asks a run for, or ``None`` where it asks for none.

    ``None`` is no request, which is every kind. Otherwise a list or a tuple of
    kinds from ``EXPORTERS`` as it stands when this is called, returned as the
    registry's own names in the registry's order, a name given twice counting
    once. Anything else raises ``ValueError`` naming the fault.

    It raises nothing but that, whatever it is handed: only a list or a tuple
    itself is walked, each entry is found to be text before anything looks it
    up, and a caller's own kind of text is copied to plain text before it is
    looked up or repeated. So no code of the caller's runs here, and none of
    its objects is handed on. That is why every question below is put to the
    type an object really has and never to the object: what it says its class
    is, how its class answers a comparison and what its class says its name is
    are all the caller's to write, and so is the text a type is named in.

    An empty list is refused rather than read as every kind: a caller whose own
    filter left it no kind did not ask for all of them.
    """
    if data is None:
        return None
    kind_of_data = type(data)
    if kind_of_data is not list and kind_of_data is not tuple:
        if issubclass(kind_of_data, str):
            text = _echo(data)
            raise ValueError(f"the kinds are the text '{text}' rather than a list of names")
        name_of_kind = _echo(type.__dict__["__name__"].__get__(kind_of_data))
        raise ValueError(f"the kinds are of type {name_of_kind} rather than a list of names")
    asked: set[str] = set()
    for place, entry in enumerate(data):
        if not issubclass(type(entry), str):
            raise ValueError(f"entry {place} is not text")
        name = str.__str__(entry)
        if name in ASSEMBLY_FILES or name in ASSEMBLY_FILES.values():
            whole = ASSEMBLY_FILES.get(name, name)
            raise ValueError(
                f"{_echo(name)} is a whole-assembly file, "
                f"written with its kind {_kind_of_whole_file(whole)}"
            )
        if name not in EXPORTERS:
            raise ValueError(f"{_echo(name)} is not an export kind ({', '.join(EXPORTERS)})")
        asked.add(name)
    if not asked:
        raise ValueError("the list names no kind")
    return tuple(kind for kind in EXPORTERS if kind in asked)


@dataclass(frozen=True)
class Prepared:
    """A tree's parts grouped by the solid each places, for the files written of them.

    What ``prepare`` returns. Every shape here is a copy made for the files:
    nothing of the build's own and nothing of the tree's is meshed, has a mesh
    taken off it, or is put into a compound. The lists that are per part follow
    the tree's own list of parts, place for place. The shapes are for this
    module's writers, each part handed as it is here: the mesh on it is the one
    the part's files of the kinds in ``MESHED_KINDS`` are written from, and a
    copy of its solid's, which the whole GLB draws the part from where other
    parts place that solid too. No STEP is written from a mesh.
    """

    tree: Any  # the tree it was made from
    definitions: list  # per distinct solid: an OCCT solid at no location, in export units
    owner: list[int]  # per part: the definition it places
    where: list  # per part: where it places it, an OCCT location in export units
    meshed: list | None  # per part: a build123d Solid where the part is, carrying its mesh


def _rigid(location) -> bool:
    """Whether ``location`` only moves and turns what it places.

    A location can scale as well, and a mirror is a scale of minus one. The
    scale of one that does neither is one to within the kernel's own precision
    for a location and not to the last bit: a turn a build worked out in
    numbers is not exactly a turn.
    """
    from OCP.TopLoc import TopLoc_Location

    scale = location.Transformation().ScaleFactor()
    return abs(scale - 1.0) <= TopLoc_Location.ScalePrec_s()


def _placement(location, scale: float):
    """Where a rigid ``location`` places a shape once every length is ``scale`` times
    longer, as a transformation: the same turn, the translation ``scale`` times."""
    from OCP.gp import gp_Trsf, gp_Vec

    trsf = location.Transformation()
    placement = gp_Trsf()
    placement.SetTransformation(
        trsf.GetRotation(), gp_Vec(trsf.TranslationPart().Multiplied(scale))
    )
    return placement


#: How far apart two points may lie and be one point of one shape reached by two
#: routes, as a part of one plus the sizes of the coordinates of the point they
#: should be: well above what rounding leaves between turning and growing in one
#: order or the other, and far below any change of the shape.
_SAME_POINT = 1e-9


def _vertex_marks(shape) -> tuple[int, list]:
    """How many vertices ``shape`` has, and its first and last, in the order it holds
    them: an order a copy of the shape keeps."""
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_ShapeEnum
    from OCP.TopExp import TopExp
    from OCP.TopoDS import TopoDS
    from OCP.TopTools import TopTools_IndexedMapOfShape

    found = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape, TopAbs_ShapeEnum.TopAbs_VERTEX, found)
    count = found.Extent()
    ends = (1, count) if count else ()
    return count, [BRep_Tool.Pnt_s(TopoDS.Vertex_s(found.FindKey(i))) for i in ends]


def _marks_agree(marks: tuple[int, list], at, bake: tuple[int, list]) -> bool:
    """Whether a solid with ``marks``, placed by ``at``, agrees with the part's bake:
    as many vertices, and the first and the last of them where the bake's are.

    A part's placement and scale are what its bake was made from, and a solid
    several parts place is written from them. A part whose solid disagrees, as
    one whose solid was swapped and its placement kept, is written from the
    solid it holds. A solid that agrees in all three is taken for the one they
    make: a swap that keeps the count and both vertices is not seen. Three marks
    rather than every vertex, so that the comparison here is the same few steps
    for a part of any size, where comparing every vertex would be a loop as long
    as the part.
    """
    count, points = marks
    if count != bake[0]:
        return False
    placement = at.Transformation()
    for point, theirs in zip(points, bake[1], strict=True):
        size = 1.0 + abs(theirs.X()) + abs(theirs.Y()) + abs(theirs.Z())
        if point.Transformed(placement).Distance(theirs) > _SAME_POINT * size:
            return False
    return True


def prepare(tree, *, mesh: bool) -> Prepared:
    """Group ``tree``'s parts by the solid each places, and mesh each solid once.

    Two parts place one solid where the build placed one shape twice: the same
    shape, the same way round, each by a location that only moves and turns it,
    and each read at the same scale. A shape copied, built again or placed by a
    mirror or a scale is another solid, and so is every part that kept no
    placement or no scale to read it at, or holds a solid that by its count of
    vertices or its first or last vertex is not the one they make: it is
    prepared from its bake, which is the solid it holds. The parts stay in
    the tree's order, and are read by their place in its list rather than by
    the number each carries, which a tree made by hand need not keep in step
    with it.

    A solid is made here once, as a copy at no location in the units the files
    are written in, and meshed once where ``mesh`` asks. The scale is the
    part's own, the one its bake was grown by, so a part that keeps both is
    prepared as it was baked whichever tree it stands in. Scaled before it is
    meshed: the fineness a mesh is cut at is a length in the shape's own units,
    so a solid authored in metres would be cut far coarser than the same solid
    in millimetres. Each part then gets the solid placed where the part is, its
    mesh carried over, as a shape of its own: writing one part's file leaves
    every other part's mesh as it was.

    Nothing of the build's is meshed, and nothing of the tree's: the tree's
    parts are what the measurement and the STEP files read, and a mesh left on
    one would be read by whichever writer came next. Raises ``RuntimeError``
    naming the part where the mesher leaves a face of its solid without a mesh,
    since a file written from it would be a file of something else.
    """
    from build123d import Solid
    from OCP import BRepMesh
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.gp import gp_Pnt, gp_Trsf
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopTools import TopTools_IndexedMapOfShape

    # Shapes at no location, so that two are one entry where they are one shape
    # however each is placed. The map takes no account of which way round a
    # shape is, nor of what it is grown by, so both are kept beside its place
    # in the map.
    shapes = TopTools_IndexedMapOfShape()
    known: dict[tuple, int] = {}
    grown: dict[tuple, tuple] = {}  # by key: the solid grown, and its vertex marks
    definitions: list = []
    owner: list[int] = []
    where: list = []
    for part in tree.parts:
        placed = None if part.placed is None or part.scale is None else part.placed.wrapped
        at = None
        if placed is not None and _rigid(placed.Location()):
            own = placed.Located(TopLoc_Location())
            key = (shapes.Add(own), own.Orientation(), part.scale)
            if key not in grown:
                grow = gp_Trsf()
                if part.scale != 1.0:
                    grow.SetScale(gp_Pnt(0, 0, 0), part.scale)
                solid = BRepBuilderAPI_Transform(own, grow, True).Shape()
                grown[key] = (solid, _vertex_marks(solid))
            at = TopLoc_Location(_placement(placed.Location(), part.scale))
            if not _marks_agree(grown[key][1], at, _vertex_marks(part.solid.wrapped)):
                at = None
        if at is None:
            # No placement, no scale to read it at, a mirror or a scale in the
            # placement, or a solid that is not what they make: the tree's bake
            # is the part, every one of those in its geometry.
            owner.append(len(definitions))
            definitions.append(
                BRepBuilderAPI_Transform(part.solid.wrapped, gp_Trsf(), True).Shape()
            )
            where.append(TopLoc_Location())
            continue
        if key not in known:
            known[key] = len(definitions)
            definitions.append(grown[key][0])
        owner.append(known[key])
        where.append(at)
    if not mesh:
        return Prepared(tree, definitions, owner, where, None)

    for place, definition in enumerate(definitions):
        # By the module's name at the time of the call, the one name every mesh
        # made here goes through.
        BRepMesh.BRepMesh_IncrementalMesh(
            definition, settings.gltf_deflection, True, _ANGULAR_DEFLECTION, True
        )
        if _has_a_bare_face(definition):
            name = tree.parts[owner.index(place)].name
            raise RuntimeError(f"{name}: the mesher left a face of it without a mesh")
    meshed = []
    for owned, at in zip(owner, where, strict=True):
        moved = BRepBuilderAPI_Transform(definitions[owned], at.Transformation(), True, True)
        solid = Solid(moved.Shape())
        solid.mesh_is_prepared = True
        meshed.append(solid)
    return Prepared(tree, definitions, owner, where, meshed)


def location_numbers(prepared: Prepared, place: int) -> list[float]:
    """Where the part at ``place`` in the tree's list places its solid, as twelve
    numbers: the three rows of the transformation, each three of the turn and then
    one of the move, in the units the files are written in."""
    at = prepared.where[place].Transformation()
    return [at.Value(row, column) for row in (1, 2, 3) for column in (1, 2, 3, 4)]


def export_solid(prepared: Prepared, number: int, kind: str, out_dir: str) -> str:
    """Write the distinct solid ``number`` of ``prepared`` at its own origin as a file of
    ``kind``, a kind of ``SOLID_KINDS``; return its path.

    Every part placing the solid is then that file placed at the part's
    :func:`location_numbers`. A solid ``prepare`` meshed is written to GLB from
    that one mesh, the one its parts' mesh files were cut from, so the stored
    mesh and the files written of a part agree; one it did not mesh is meshed
    here as any shape is. The STEP is written from the solid itself. One file a
    call, so a caller holding each file to a cap can stop at the first past it.
    """
    from build123d import Solid

    stem = Path(solid_file(kind, number)).stem
    solid = Solid(prepared.definitions[number])
    if SOLID_KINDS[kind] == "glb":
        solid.mesh_is_prepared = prepared.meshed is not None
        return export_glb(solid, out_dir, stem)
    return export_step(solid, out_dir, stem)


def assembly_compound(tree, prepared: Prepared | None = None, *, meshed: bool = False):
    """The tree's parts as one Compound: each named and coloured, under its groups.

    Built from the parts rather than from the build's own ``result``, because
    the parts are already what the part files hold -- placed, scaled and in
    part order -- and a file of the whole should agree with the files of its
    pieces. Handed no preparation, each part is a deep copy, as it always was,
    so putting it in a compound neither moves nor freezes the tree's own.

    Handed what ``prepare`` made of the tree, a part whose solid several parts
    place goes in as that solid at the part's own location, so the compound
    holds the solid once however often it is placed. A part alone in placing
    its solid goes in as a deep copy still, and with ``meshed`` as the shape
    that carries its mesh instead, under a wrapper of its own: the prepared
    part is not what gets the name, the colour and the parent. ``meshed`` is
    for the file that reads a mesh, and raises ``ValueError`` where the
    preparation holds none.

    Groups are told apart by ``group_ids`` rather than by label: two sibling
    sub-assemblies may share one, and keyed by label they would merge into one
    node and pull the second one's parts ahead of what lies between them. A
    group's parts are consecutive in part order, so each group is one run. A
    part is looked up in the preparation by its place in the tree's list, as
    ``prepare`` filed it.
    """
    from build123d import Color, Compound, Solid

    if meshed and (prepared is None or prepared.meshed is None):
        raise ValueError("the preparation holds no mesh to write the whole from")
    placing: dict[int, int] = {}
    if prepared is not None:
        for definition in prepared.owner:
            placing[definition] = placing.get(definition, 0) + 1

    def named(part, place: int):
        definition = None if prepared is None else prepared.owner[place]
        if definition is not None and placing[definition] > 1:
            where = prepared.where[place]
            solid = Solid(prepared.definitions[definition].Located(where))
        elif meshed:
            solid = Solid(prepared.meshed[place].wrapped)
        else:
            solid = copy.deepcopy(part.solid)
        solid.label = part.name
        if part.color is not None:
            solid.color = Color(*part.color)
        return solid

    def gather(members: list, depth: int, first: int) -> list:
        """``members`` under their groups from ``depth`` down; ``first`` is the
        place of the first of them in the tree's list."""
        children: list = []
        start = 0
        while start < len(members):
            part = members[start]
            if len(part.group_ids) == depth:
                children.append(named(part, first + start))
                start += 1
                continue
            group = part.group_ids[depth]
            end = start
            while (
                end < len(members)
                and len(members[end].group_ids) > depth
                and members[end].group_ids[depth] == group
            ):
                end += 1
            inner = gather(members[start:end], depth + 1, first + start)
            children.append(Compound(children=inner, label=part.path[depth]))
            start = end
        return children

    parts = list(tree.parts)
    # The root is a group of its own when the build labelled its result: the
    # first group the walk meets, holding every part.
    if tree.name and parts and all(part.group_ids[:1] == (0,) for part in parts):
        return Compound(children=gather(parts, 1, 0), label=tree.name)
    return Compound(children=gather(parts, 0, 0), label=tree.name)


def export_assembly(
    tree,
    out_dir: str,
    kinds: tuple[str, ...] | None = None,
    *,
    prepared: Prepared | None = None,
) -> dict[str, str]:
    """Write the whole build as one file of each kind asked; return ``{kind: path}``.

    ``kinds`` is what ``read_kinds`` returns. ``None`` writes one GLB and one
    STEP. Otherwise a whole file is written only where the kind it is written
    with is among them, and only the files written are returned. Where neither
    is asked, the whole is not put together at all: it is made for these files
    alone.

    The GLB carries a node per part and per labelled group, named as the tree
    names them, and a material per colour; the STEP names its products the same
    way. A solid several parts place is in each file once: the GLB's nodes for
    those parts read one mesh's data, and the STEP places one product once per
    part, named by ``_definition_name``, or as any product with no label where
    that gives no name. Each part still has a node or a placement of its own,
    in part order, under its own name and colour. Raises when a file it was to
    write is not written.

    ``prepared`` is what ``prepare`` made of this tree, where the caller has
    it: the files are then written from the meshes the part files were, and
    nothing is meshed again. A preparation of another tree raises
    ``ValueError``. Handed none, or one with no mesh where the GLB is asked,
    the files are written from one made here, meshed only if the GLB is asked.
    A preparation that has lost a mesh since it was made raises
    ``RuntimeError`` naming the part, where the GLB is asked, before either
    file is written: a part it could not draw is not left out of a file
    returned as the whole, and a part drawn from its solid's mesh while its own
    files are cut anew from no mesh is not a part the two files agree on.
    """
    wanted = {
        kind: name
        for kind, name in ASSEMBLY_FILES.items()
        if kinds is None or _kind_of_whole_file(name) in kinds
    }
    if not wanted:
        return {}
    if prepared is not None and prepared.tree is not tree:
        raise ValueError("the preparation was made from another tree")
    reads_a_mesh = "assembly_glb" in wanted
    if prepared is None or (reads_a_mesh and prepared.meshed is None):
        prepared = prepare(tree, mesh=reads_a_mesh)
    os.makedirs(out_dir, exist_ok=True)
    paths = {kind: os.path.join(out_dir, name) for kind, name in wanted.items()}
    if "assembly_glb" in paths:
        # Every part's own mesh, and not only those the file is drawn from: the
        # leaves are checked as the file is written, each solid's mesh among them.
        for part, carried in zip(tree.parts, prepared.meshed, strict=True):
            if _has_a_bare_face(carried.wrapped):
                whole = paths["assembly_glb"]
                raise RuntimeError(
                    f"{part.name}: a face of it carries no mesh to write {whole} from"
                )
        _write_glb(
            assembly_compound(tree, prepared, meshed=True),
            paths["assembly_glb"],
            settings.gltf_deflection,
            instanced=True,
            meshed=True,
        )
    if "assembly_step" in paths:
        _write_step(assembly_compound(tree, prepared), paths["assembly_step"], instanced=True)
    return paths
